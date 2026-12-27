"""`text_encoder_on_device`: what every text encoder node gets around its forward."""

from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import gguf
import numpy as np
import pytest
import torch

from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.taxonomy import ModelFormat
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.text_encoder import EncoderLoras, text_encoder_on_device

PREFIX = "lora_te_"


class _Encoder(torch.nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(8, 8, bias=False).to(dtype)
        self.dtype = dtype


def _gguf_encoder() -> _Encoder:
    encoder = _Encoder()
    raw = gguf.quantize(np.ones((8, 64), np.float32), gguf.GGMLQuantizationType.Q8_0)
    encoder.proj = torch.nn.Linear(64, 8, bias=False)
    encoder.proj.weight = torch.nn.Parameter(
        GGMLTensor(torch.from_numpy(raw), gguf.GGMLQuantizationType.Q8_0, torch.Size((8, 64)), torch.float32),
        requires_grad=False,
    )
    return encoder


@pytest.fixture
def cache() -> Iterator[ModelCache]:
    cache = ModelCache(
        execution_device="cpu",
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        max_ram_cache_size_gb=1,
        shared_cpu_weights=None,
    )
    yield cache
    cache.shutdown()


def _loaded(cache: ModelCache, model: torch.nn.Module, model_format: ModelFormat = ModelFormat.Diffusers):
    cache.put("encoder", model)
    record, claim = cache.get_with_first_use_claim("encoder")
    return LoadedModel(SimpleNamespace(format=model_format), record, cache, first_use_claim=claim)


@pytest.fixture
def weights_on_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """On CPU the patcher wraps every layer, since its weights are in RAM. This makes it choose as it does for
    weights on an accelerator, so a direct patch and a sidecar can be told apart."""
    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _module: False))


def _lora(in_features: int = 8, out_features: int = 8, key: str = "proj") -> ModelPatchRaw:
    layer = LoRALayer(up=torch.ones(out_features, 2), mid=None, down=torch.ones(2, in_features), alpha=None, bias=None)
    return ModelPatchRaw({f"{PREFIX}{key}": layer})


def _entries(*entries: tuple[str, ModelPatchRaw, float]) -> EncoderLoras[str]:
    return EncoderLoras([(name, (patch, weight)) for name, patch, weight in entries], PREFIX)


@contextmanager
def _state_at_unlock(cache: ModelCache, monkeypatch: pytest.MonkeyPatch, proj: torch.nn.Module) -> Iterator[list]:
    seen: list[tuple[int, torch.Tensor]] = []
    unlock = cache.unlock

    def record(*args, **kwargs):
        seen.append((proj.get_num_patches(), proj.weight.detach().clone()))
        unlock(*args, **kwargs)

    monkeypatch.setattr(cache, "unlock", record)
    yield seen


def test_the_device_is_the_compute_device_with_every_weight_in_ram() -> None:
    encoder = _Encoder()
    apply_custom_layers_to_model(encoder)
    # "meta" stands in for an accelerator.
    accelerator = torch.device("meta")
    CachedModelWithPartialLoad(encoder, accelerator).partial_load_to_vram(0)

    @contextmanager
    def model_on_device(working_mem_bytes=None):
        yield None, encoder

    info = SimpleNamespace(model=encoder, compute_device=accelerator, model_on_device=model_on_device)

    with text_encoder_on_device(info) as locked:
        assert next(locked.model.parameters()).device.type == "cpu"
        output = locked.model.proj(torch.ones(1, 8, device=locked.device))
        assert output.device == accelerator
        assert locked.applied_loras == []


def test_the_patcher_gets_the_cached_weights_and_the_device_it_allocates_on(monkeypatch: pytest.MonkeyPatch) -> None:
    encoder = _Encoder()
    cached_weights = {"proj.weight": torch.zeros(8, 8)}
    accelerator = torch.device("meta")

    @contextmanager
    def model_on_device(working_mem_bytes=None):
        yield cached_weights, encoder

    seen: dict = {}
    monkeypatch.setattr(
        LayerPatcher, "apply_smart_model_patches", lambda **kwargs: seen.update(kwargs) or nullcontext()
    )
    info = SimpleNamespace(
        model=encoder,
        compute_device=accelerator,
        model_on_device=model_on_device,
        config=SimpleNamespace(format=ModelFormat.Diffusers),
    )

    with text_encoder_on_device(info, loras=_entries()):
        assert seen["cached_weights"] is cached_weights
        assert seen["admission_device"] == accelerator


def test_the_reservation_adds_the_model_transients_to_the_activations(
    cache: ModelCache, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = _Encoder(torch.bfloat16)
    encoder.packed = NVFP4Linear(
        torch.zeros(128, 32, dtype=torch.uint8), torch.ones(128, 4).to(torch.float8_e4m3fn), torch.tensor(1.0)
    )
    encoder.fp8 = torch.nn.Linear(32, 16, bias=False)
    encoder.fp8.weight = torch.nn.Parameter(encoder.fp8.weight.detach().to(torch.float8_e4m3fn), requires_grad=False)
    # The packed 128x64 weight: its bfloat16 copy, a second one while scaling, and the bfloat16 block scales.
    dequantization = 128 * 64 * (2 + 2) + (128 * 64 // 16) * 2
    fp8_cast = 32 * 16 * 2
    locks: list[int | None] = []
    lock = cache.lock

    def record(entry, working_mem_bytes, *args, **kwargs):
        locks.append(working_mem_bytes)
        return lock(entry, working_mem_bytes, *args, **kwargs)

    monkeypatch.setattr(cache, "lock", record)

    with text_encoder_on_device(_loaded(cache, encoder), activation_bytes=1000) as locked:
        assert locked.working_mem_bytes == dequantization + fp8_cast + 1000

    assert locks == [dequantization + fp8_cast + 1000]


def test_a_dense_encoder_is_patched_directly_and_restored_before_the_unlock(
    cache: ModelCache, monkeypatch: pytest.MonkeyPatch, weights_on_device: None
) -> None:
    encoder = _Encoder()
    info = _loaded(cache, encoder)
    original = encoder.proj.weight.detach().clone()

    with _state_at_unlock(cache, monkeypatch, encoder.proj) as at_unlock:
        with text_encoder_on_device(info, loras=_entries(("a", _lora(), 0.5))):
            assert encoder.proj.get_num_patches() == 0
            # up @ down is 2 everywhere, at weight 0.5.
            torch.testing.assert_close(encoder.proj.weight.detach(), original + 1.0)

    assert [patches for patches, _ in at_unlock] == [0]
    torch.testing.assert_close(at_unlock[0][1], original)


def test_a_packed_encoder_gets_sidecars(cache: ModelCache, weights_on_device: None) -> None:
    encoder = _gguf_encoder()
    info = _loaded(cache, encoder, ModelFormat.GGUFQuantized)

    with text_encoder_on_device(info, loras=_entries(("a", _lora(in_features=64), 0.5))) as locked:
        assert encoder.proj.get_num_patches() == 1
        assert locked.applied_loras == ["a"]

    assert encoder.proj.get_num_patches() == 0


def test_an_nvfp4_checkpoint_gets_sidecars(cache: ModelCache, weights_on_device: None) -> None:
    encoder = _Encoder(torch.bfloat16)
    encoder.proj = NVFP4Linear(
        torch.zeros(128, 32, dtype=torch.uint8), torch.ones(128, 4).to(torch.float8_e4m3fn), torch.tensor(1.0)
    )
    info = _loaded(cache, encoder, ModelFormat.Checkpoint)

    with text_encoder_on_device(info, loras=_entries(("a", _lora(64, 128), 0.5))) as locked:
        assert encoder.proj.get_num_patches() == 1
        assert locked.applied_loras == ["a"]


@pytest.mark.parametrize("stated", [None, torch.float64], ids=["model", "stated"])
def test_sidecar_weights_take_the_stated_dtype_or_the_one_the_model_computes_in(
    cache: ModelCache, stated: torch.dtype | None
) -> None:
    encoder = _Encoder(torch.bfloat16)
    info = _loaded(cache, encoder)
    loras = EncoderLoras([("a", (_lora(), 1.0))], PREFIX, dtype=stated)

    with text_encoder_on_device(info, loras=loras):
        ((layer, _),) = encoder.proj._patches_and_weights
        assert layer.up.dtype == (stated or torch.bfloat16)


def test_applied_loras_names_only_those_that_patched_something(cache: ModelCache) -> None:
    info = _loaded(cache, _Encoder())
    loras = _entries(
        ("elsewhere", _lora(key="missing"), 1.0),
        ("first", _lora(), 0.5),
        ("zero", _lora(), 0.0),
        ("second", _lora(), 0.25),
    )

    with text_encoder_on_device(info, loras=loras) as locked:
        assert locked.applied_loras == ["first", "second"]


def test_loras_load_after_the_encoder_is_locked(cache: ModelCache) -> None:
    info = _loaded(cache, _Encoder())
    locks_at_load: list[int] = []

    def entries():
        locks_at_load.append(cache.locks_held())
        yield "a", (_lora(), 1.0)

    with text_encoder_on_device(info, loras=EncoderLoras(entries(), PREFIX)):
        pass

    assert locks_at_load == [1]


@pytest.mark.parametrize("failing", ["patching", "body"])
def test_a_failure_leaves_the_weights_restored_before_the_unlock(
    cache: ModelCache, monkeypatch: pytest.MonkeyPatch, weights_on_device: None, failing: str
) -> None:
    encoder = _Encoder()
    info = _loaded(cache, encoder)
    original = encoder.proj.weight.detach().clone()
    if failing == "patching":
        apply_patch = LayerPatcher.apply_smart_model_patch
        applied: list[bool] = []

        def fail_on_the_second(**kwargs):
            if applied:
                raise RuntimeError("simulated")
            applied.append(apply_patch(**kwargs))
            return applied[0]

        monkeypatch.setattr(LayerPatcher, "apply_smart_model_patch", fail_on_the_second)

    with _state_at_unlock(cache, monkeypatch, encoder.proj) as at_unlock:
        with pytest.raises(RuntimeError, match="simulated"):
            with text_encoder_on_device(info, loras=_entries(("a", _lora(), 1.0), ("b", _lora(), 1.0))):
                raise RuntimeError("simulated")

    assert len(at_unlock) == 1
    torch.testing.assert_close(at_unlock[0][1], original)
    assert cache.locks_held() == 0
