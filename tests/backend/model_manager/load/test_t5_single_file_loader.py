"""Loading a T5 encoder from one safetensors file in the layouts ComfyUI distributes T5-XXL in.

A tiny T5 v1.1 stands in for the 4.7B encoder: the loader reads the architecture from tensor shapes, so the
same code path builds both. Each file is written the way ComfyUI writes it -- the token embedding twice, and
for the fp8 builds either every tensor in float8 (``t5xxl_fp8_e4m3fn``) or the Linear weights in float8 with a
per-tensor ``scale_weight`` and a ``scaled_fp8`` marker beside fp16 norms (``t5xxl_fp8_e4m3fn_scaled``).

Forwards run in float32: CPU bf16 matmuls fault on part of the hosted Windows fleet.
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import T5Config, T5EncoderModel

from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_Checkpoint_Config
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.load_default import put_in_eval_mode
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.load.model_loaders.flux import T5EncoderSingleFileLoader
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.quantized_payloads import comfy_quant_marker
from tests.fixtures.safetensors_files import record_reads

FP8 = torch.float8_e4m3fn
LINEAR_SUFFIXES = (
    "SelfAttention.q.weight",
    "SelfAttention.k.weight",
    "SelfAttention.v.weight",
    "SelfAttention.o.weight",
    "DenseReluDense.wi_0.weight",
    "DenseReluDense.wi_1.weight",
    "DenseReluDense.wo.weight",
)


def _is_linear_weight(key: str) -> bool:
    return key.endswith(LINEAR_SUFFIXES)


def _tiny_reference() -> T5EncoderModel:
    torch.manual_seed(0)
    config = T5Config(
        vocab_size=32,
        d_model=16,
        d_kv=4,
        d_ff=32,
        num_layers=2,
        num_heads=4,
        feed_forward_proj="gated-gelu",
        is_gated_act=True,
        dense_act_fn="gelu_new",
        use_cache=False,
    )
    model = T5EncoderModel(config).eval()
    # T5 initializes some weights near zero; spread them so fp8 rounding and a lost scale are both visible.
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn_like(param) * 0.5)
    return model


def _comfy_state_dict(reference: T5EncoderModel) -> dict[str, torch.Tensor]:
    """The reference's state dict as ComfyUI saves it: `shared` and `encoder.embed_tokens` both present."""
    sd = {key: value.detach().clone() for key, value in reference.state_dict().items()}
    sd["encoder.embed_tokens.weight"] = sd["shared.weight"].clone()
    return sd


def _write_fp16(reference: T5EncoderModel, path: Path) -> dict[str, torch.Tensor]:
    sd = {key: value.half() for key, value in _comfy_state_dict(reference).items()}
    save_file(sd, str(path))
    return {key: value.float() for key, value in sd.items()}


def _write_fp16_embed_tokens_only(reference: T5EncoderModel, path: Path) -> dict[str, torch.Tensor]:
    """A file that carries the token embedding only as the encoder's copy."""
    sd = {key: value.half() for key, value in _comfy_state_dict(reference).items() if key != "shared.weight"}
    save_file(sd, str(path))
    dequantized = {key: value.float() for key, value in sd.items()}
    dequantized["shared.weight"] = dequantized["encoder.embed_tokens.weight"]
    return dequantized


def _write_raw_fp8(reference: T5EncoderModel, path: Path) -> dict[str, torch.Tensor]:
    sd = {key: value.to(FP8) for key, value in _comfy_state_dict(reference).items()}
    save_file(sd, str(path))
    return {key: value.float() for key, value in sd.items()}


def _write_scaled_fp8(reference: T5EncoderModel, path: Path) -> dict[str, torch.Tensor]:
    file_sd: dict[str, torch.Tensor] = {"scaled_fp8": torch.empty(0, dtype=FP8)}
    dequantized: dict[str, torch.Tensor] = {}
    for key, value in _comfy_state_dict(reference).items():
        if _is_linear_weight(key):
            scale = (value.abs().max() / 448.0).float()
            quantized = (value / scale).to(FP8)
            file_sd[key] = quantized
            file_sd[key[: -len(".weight")] + ".scale_weight"] = scale
            dequantized[key] = quantized.float() * scale
        else:
            file_sd[key] = value.half()
            dequantized[key] = file_sd[key].float()
    save_file(file_sd, str(path))
    return dequantized


@pytest.fixture
def loader() -> T5EncoderSingleFileLoader:
    loader = object.__new__(T5EncoderSingleFileLoader)
    loader._ram_cache = MagicMock()
    loader._logger = InvokeAILogger.get_logger("test")
    loader._torch_device = torch.device("cpu")
    return loader


def _keep_fp8(monkeypatch: pytest.MonkeyPatch, keep: bool) -> None:
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: keep)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _device, _logger=None: keep)


def _load_encoder(loader: T5EncoderSingleFileLoader, path: Path) -> T5EncoderModel:
    # `put_in_eval_mode` is what `ModelLoader.load_model` wraps every `_load_model` in.
    return put_in_eval_mode(loader._load_model(_config(path), SubModelType.TextEncoder2))


def _config(path: Path) -> T5Encoder_Checkpoint_Config:
    return T5Encoder_Checkpoint_Config.model_construct(path=str(path), name=path.stem, cpu_only=None)


def _expected_output(dequantized: dict[str, torch.Tensor], reference: T5EncoderModel) -> torch.Tensor:
    """The encoder's output with the file's weights as they decode, built without the loader."""
    expected = T5EncoderModel(reference.config).eval()
    expected.load_state_dict(dequantized, strict=False)
    return _encode(expected)


def _encode(model: torch.nn.Module) -> torch.Tensor:
    input_ids = torch.tensor([[3, 7, 1, 30, 12, 0]])
    with torch.no_grad():
        return model(input_ids=input_ids).last_hidden_state


@pytest.mark.parametrize("writer", [_write_fp16, _write_fp16_embed_tokens_only, _write_raw_fp8, _write_scaled_fp8])
def test_a_folded_load_reproduces_the_weights_the_file_decodes_to(
    loader: T5EncoderSingleFileLoader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, writer
) -> None:
    _keep_fp8(monkeypatch, False)
    reference = _tiny_reference()
    path = tmp_path / "t5xxl.safetensors"
    dequantized = writer(reference, path)

    model = _load_encoder(loader, path)

    assert [name for name, p in model.named_parameters() if p.is_meta] == []
    assert all(p.dtype == torch.float32 for p in model.parameters())
    # One embedding, tied: the duplicate the file carries is not held twice.
    assert model.encoder.embed_tokens.weight is model.shared.weight
    for name, param in model.state_dict().items():
        assert torch.equal(param, dequantized[name]), name
    torch.testing.assert_close(_encode(model), _expected_output(dequantized, reference))


@pytest.mark.parametrize("writer", [_write_raw_fp8, _write_scaled_fp8])
def test_a_kept_load_holds_linear_weights_in_fp8_and_encodes_the_same(
    loader: T5EncoderSingleFileLoader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, writer
) -> None:
    _keep_fp8(monkeypatch, True)
    reference = _tiny_reference()
    path = tmp_path / "t5xxl.safetensors"
    dequantized = writer(reference, path)

    model = _load_encoder(loader, path)

    for name, param in model.named_parameters():
        # Only Linear weights may stay quantized: an fp8 norm or embedding would hand fp8 to the next layer.
        assert param.dtype == (FP8 if _is_linear_weight(name) else torch.float32), name
    assert model.encoder.embed_tokens.weight is model.shared.weight
    # Kept for storage only: the fp8 matmul would also quantize T5's outlier-heavy activations.
    fp8_linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear) and m.weight.dtype == FP8]
    assert fp8_linears and all(m._fp8_full_precision_matmul for m in fp8_linears)
    # `wo` reads its own weight's dtype; in fp8 the activations would be rounded to fp8 without the patch.
    apply_custom_layers_to_model(model)
    torch.testing.assert_close(_encode(model), _expected_output(dequantized, reference))


def test_keeping_fp8_reserves_less_than_folding(
    loader: T5EncoderSingleFileLoader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    reference = _tiny_reference()
    path = tmp_path / "t5xxl.safetensors"
    _write_scaled_fp8(reference, path)

    reserved = {}
    for keep in (False, True):
        _keep_fp8(monkeypatch, keep)
        loader._ram_cache = MagicMock()
        loader.__dict__.pop("_storage_format_decisions", None)  # a real load gets a fresh loader
        _load_encoder(loader, path)
        loader._ram_cache.make_room.assert_called_once()
        reserved[keep] = loader._ram_cache.make_room.call_args.args[0]

    assert 0 < reserved[True] < reserved[False]
    # Folding holds every tensor once at the compute dtype (float32 on the CPU; the duplicate embedding is never
    # read), plus the float32 scalar scale of each Linear, held until the fold consumes it.
    elements = sum(t.nelement() for key, t in reference.state_dict().items() if key != "encoder.embed_tokens.weight")
    scales = sum(1 for key in reference.state_dict() if _is_linear_weight(key))
    assert reserved[False] == (elements + scales) * torch.float32.itemsize


def test_a_stray_int8_marker_beside_a_float_weight_changes_nothing(
    loader: T5EncoderSingleFileLoader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With no int8 decode, an `int8_tensorwise` marker on a weight that is not int8 is a hint about nothing: the file
    loads exactly as it does without it, rather than switching to an int8 scheme that refuses it."""
    _keep_fp8(monkeypatch, False)
    reference = _tiny_reference()
    plain, marked = tmp_path / "t5xxl.safetensors", tmp_path / "t5xxl_marked.safetensors"
    _write_scaled_fp8(reference, plain)
    file_sd = load_file(str(plain))
    file_sd["encoder.block.0.layer.0.SelfAttention.q.comfy_quant"] = comfy_quant_marker(
        {"format": "int8_tensorwise", "convrot": False}
    )
    save_file(file_sd, str(marked))

    loaded = {}
    for path in (plain, marked):
        loader._ram_cache = MagicMock()
        loaded[path] = (_load_encoder(loader, path).state_dict(), loader._ram_cache.make_room.call_args.args[0])

    (plain_sd, plain_reserved), (marked_sd, marked_reserved) = loaded[plain], loaded[marked]
    assert marked_reserved == plain_reserved
    assert marked_sd.keys() == plain_sd.keys()
    for key, value in plain_sd.items():
        assert torch.equal(marked_sd[key], value), key


def test_an_int8_file_is_refused_before_room_is_reserved(
    loader: T5EncoderSingleFileLoader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """There is no int8 decode for T5, and an unrotated int8_tensorwise layer folds without error: refused, not
    loaded as its raw codes."""
    _keep_fp8(monkeypatch, False)
    file_sd = {key: value.half() for key, value in _comfy_state_dict(_tiny_reference()).items()}
    layer = "encoder.block.0.layer.0.SelfAttention.q"
    file_sd[f"{layer}.weight"] = torch.ones_like(file_sd[f"{layer}.weight"], dtype=torch.int8)
    file_sd[f"{layer}.weight_scale"] = torch.ones(file_sd[f"{layer}.weight"].shape[0], 1)
    file_sd[f"{layer}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise", "convrot": False})
    path = tmp_path / "t5xxl_int8.safetensors"
    save_file(file_sd, str(path))

    with pytest.raises(ValueError, match=r"marked 'int8_tensorwise'.*which T5 encoder does not load"):
        _load_encoder(loader, path)
    loader._ram_cache.make_room.assert_not_called()


def test_the_tokenizer_is_the_bundled_one_and_sizes_its_assets(
    loader: T5EncoderSingleFileLoader, tmp_path: Path
) -> None:
    from invokeai.backend.t5.t5_tokenizer import load_bundled_t5_tokenizer

    path = tmp_path / "t5xxl.safetensors"
    config = _config(path)

    assert loader._load_model(config, SubModelType.Tokenizer2) is load_bundled_t5_tokenizer()
    from invokeai.backend.model_manager.load.model_util import calc_tokenizer_size_by_fs
    from invokeai.backend.t5.t5_tokenizer import _TOKENIZER_DIR

    assert loader.get_size_fs(config, path, SubModelType.Tokenizer3) == calc_tokenizer_size_by_fs(_TOKENIZER_DIR)


def _device_loader(store, budget, device: str, tmp_path: Path) -> T5EncoderSingleFileLoader:
    """A loader on its own device cache that shares `store` with the others."""
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=InvokeAILogger.get_logger("test"),
        shared_cpu_weights=store,
        ram_budget=budget,
    )
    loader = object.__new__(T5EncoderSingleFileLoader)
    loader._app_config = MagicMock(log_memory_usage=False, models_path=tmp_path)
    loader._logger = InvokeAILogger.get_logger("test")
    loader._ram_cache = cache
    loader._torch_device = torch.device(device)
    return loader


@pytest.mark.parametrize("capable_first", [True, False], ids=["capable_loads_first", "incapable_loads_first"])
def test_device_caches_share_weights_only_with_a_device_that_builds_the_same_format(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capable_first: bool
) -> None:
    # Device caches share one canonical CPU copy per cache key and adopt it without rerunning the loader. Which
    # format the T5 is stored in depends on the device, so the second device must neither adopt float8 it cannot
    # run nor the folded copy that throws away a capable device's saving.
    from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
    from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
    from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType

    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _: torch.float32))
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda device: device.type == "cuda")
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda device, _logger=None: False)
    path = tmp_path / "t5xxl.safetensors"
    _write_scaled_fp8(_tiny_reference(), path)
    config = T5Encoder_Checkpoint_Config.model_construct(
        key="t5", path=path.name, name="t5xxl", base=BaseModelType.Any, type=ModelType.T5Encoder, cpu_only=None
    )

    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)

    capable, incapable = (
        _device_loader(store, budget, "cuda:0", tmp_path),
        _device_loader(store, budget, "cpu", tmp_path),
    )

    def weight_dtype(loader: T5EncoderSingleFileLoader) -> torch.dtype:
        record, _claim = loader._load_and_cache(config, SubModelType.TextEncoder2)
        return record.cached_model.model.encoder.block[0].layer[0].SelfAttention.q.weight.dtype

    dtypes = {}
    for name, loader in (
        [("capable", capable), ("incapable", incapable)]
        if capable_first
        else [("incapable", incapable), ("capable", capable)]
    ):
        dtypes[name] = weight_dtype(loader)

    assert dtypes == {"capable": FP8, "incapable": torch.float32}


def test_the_cache_key_and_the_stored_format_come_from_one_capability_decision(
    loader: T5EncoderSingleFileLoader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # The key is computed before the load lock and the build runs under it; a probe that turns positive in
    # between must not store float8 under a key that says folded, where an incapable device would adopt it.
    path = tmp_path / "t5xxl.safetensors"
    _write_scaled_fp8(_tiny_reference(), path)
    config = _config(path)
    _keep_fp8(monkeypatch, False)
    assert loader._cache_key_variant(config, SubModelType.TextEncoder2) == "float32"

    _keep_fp8(monkeypatch, True)
    model = loader._load_model(config, SubModelType.TextEncoder2)

    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_a_cpu_only_t5_on_a_gpu_box_holds_float32(
    loader: T5EncoderSingleFileLoader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # `cpu_only` runs the encoder on the CPU while the loader's own device is the GPU; the dtype follows the
    # execution device, not `_torch_device`. The dtype choice is patched to float16 so a GPU decision shows.
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _: torch.float16))
    _keep_fp8(monkeypatch, False)
    path = tmp_path / "t5xxl.safetensors"
    _write_fp16(_tiny_reference(), path)
    loader._torch_device = torch.device("cuda:0")
    config = T5Encoder_Checkpoint_Config.model_construct(path=str(path), name=path.stem, cpu_only=True)

    assert loader._cache_key_variant(config, SubModelType.TextEncoder2) == "float32"
    model = loader._load_model(config, SubModelType.TextEncoder2)
    assert all(p.dtype == torch.float32 for p in model.parameters())


@pytest.mark.parametrize("cpu_first", [True, False], ids=["cpu_loads_first", "cuda_loads_first"])
def test_device_caches_do_not_share_folded_weights_of_different_dtypes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cpu_first: bool
) -> None:
    # Both devices fold, but CPU holds float32 and a CUDA device without bf16 holds float16: the shared CPU
    # store must not hand one device the other's dtype.
    from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
    from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
    from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType

    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _: torch.float16))
    _keep_fp8(monkeypatch, False)
    path = tmp_path / "t5xxl.safetensors"
    _write_scaled_fp8(_tiny_reference(), path)
    config = T5Encoder_Checkpoint_Config.model_construct(
        key="t5", path=path.name, name="t5xxl", base=BaseModelType.Any, type=ModelType.T5Encoder, cpu_only=None
    )
    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**12, shared_store=store)

    loaders = {}  # a device's cache entry holds the shared weights only while its cache lives

    def weight_dtype(device: str) -> torch.dtype:
        loaders[device] = _device_loader(store, budget, device, tmp_path)
        record, _claim = loaders[device]._load_and_cache(config, SubModelType.TextEncoder2)
        return record.cached_model.model.encoder.block[0].layer[0].SelfAttention.q.weight.dtype

    dtypes = {}
    for name, device in [("cpu", "cpu"), ("cuda", "cuda:0")] if cpu_first else [("cuda", "cuda:0"), ("cpu", "cpu")]:
        dtypes[name] = weight_dtype(device)

    assert dtypes == {"cpu": torch.float32, "cuda": torch.float16}


def test_the_duplicate_embedding_of_a_comfyui_file_is_never_read(
    loader: T5EncoderSingleFileLoader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`shared` and `encoder.embed_tokens` are one tied parameter. Read through ``pread``, the second copy would cost
    the embedding's size in process memory only to be dropped; a file with only the encoder's copy still reads it."""
    _keep_fp8(monkeypatch, False)
    reference = _tiny_reference()
    both = tmp_path / "both.safetensors"
    only_encoder = tmp_path / "only_encoder.safetensors"
    _write_raw_fp8(reference, both)
    _write_fp16_embed_tokens_only(reference, only_encoder)
    log = record_reads(monkeypatch)

    _load_encoder(loader, both)
    read_from_both = set(log.tensors)
    log.tensors.clear()
    _load_encoder(loader, only_encoder)

    assert "shared.weight" in read_from_both
    assert not {key for key in read_from_both if key.startswith("encoder.embed_tokens.")}
    assert "encoder.embed_tokens.weight" in log.tensors
