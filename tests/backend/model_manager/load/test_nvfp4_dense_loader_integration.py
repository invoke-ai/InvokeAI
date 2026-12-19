"""Tiny real-checkpoint coverage for opt-in dense NVFP4 storage at the loader boundary."""

import json
import traceback
import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_Krea2_Config, Main_Checkpoint_ZImage_Config
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.model_manager.load.model_loaders.krea2 import Krea2CheckpointModel
from invokeai.backend.model_manager.load.model_loaders.z_image import ZImageCheckpointModel
from invokeai.backend.model_manager.taxonomy import Krea2VariantType, SubModelType
from invokeai.backend.quantization import dense_nvfp4, nvfp4_matmul
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors, quantize_scaled_fp8

_ROWS, _COLS = 128, 64
_MODEL_KEY = "shared-loader-integration"


class _TinyKrea2(torch.nn.Module):
    _skip_layerwise_casting_patterns = ["time_embed", "norm"]

    def __init__(self, **_kwargs) -> None:
        super().__init__()
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.to_q = torch.nn.Linear(_COLS, _ROWS, bias=False)
        block.attn.to_k = torch.nn.Linear(_COLS, _ROWS, bias=False)
        block.ff = torch.nn.Module()
        block.ff.up = torch.nn.Linear(_COLS, _ROWS, bias=False)
        self.transformer_blocks = torch.nn.ModuleList([block])
        self.time_embed = torch.nn.Module()
        self.time_embed.linear_1 = torch.nn.Linear(_COLS, _ROWS, bias=False)


class _TinyZImage(torch.nn.Module):
    _skip_layerwise_casting_patterns = ["t_embedder", "cap_embedder"]

    def __init__(self, **_kwargs) -> None:
        super().__init__()
        block = torch.nn.Module()
        block.attention = torch.nn.Module()
        block.attention.to_q = torch.nn.Linear(_COLS, _ROWS, bias=False)
        block.attention.to_k = torch.nn.Linear(_COLS, _ROWS, bias=False)
        block.feed_forward = torch.nn.Module()
        block.feed_forward.proj = torch.nn.Linear(_COLS, _ROWS, bias=False)
        self.layers = torch.nn.ModuleList([block])
        self.t_embedder = torch.nn.Module()
        self.t_embedder.mlp = torch.nn.ModuleList([torch.nn.Linear(_COLS, _ROWS, bias=False)])


_CASES = {
    "krea": (
        Krea2CheckpointModel,
        Main_Checkpoint_Krea2_Config,
        _TinyKrea2,
        {
            "blocks.0.attn.wq.weight": "transformer_blocks.0.attn.to_q",
            "blocks.0.attn.wk.weight": "transformer_blocks.0.attn.to_k",
            "blocks.0.mlp.up.weight": "transformer_blocks.0.ff.up",
            "tmlp.0.weight": "time_embed.linear_1",
        },
        "blocks.0.attn.wk",
        {"attn", "ff", "ff_context"},
    ),
    "z_image": (
        ZImageCheckpointModel,
        Main_Checkpoint_ZImage_Config,
        _TinyZImage,
        {
            "layers.0.attention.to_q.weight": "layers.0.attention.to_q",
            "layers.0.attention.to_k.weight": "layers.0.attention.to_k",
            "layers.0.feed_forward.proj.weight": "layers.0.feed_forward.proj",
            "t_embedder.mlp.0.weight": "t_embedder.mlp.0",
        },
        "layers.0.attention.to_k",
        {"attention", "feed_forward"},
    ),
}


def _fixture(family: str, path, settings: MainModelDefaultSettings, *, mixed: bool = False):
    loader_cls, config_cls, _model_cls, keys, packed_path, _targets = _CASES[family]
    tensors = {
        key: torch.linspace(-1, 1, _ROWS * _COLS).reshape(_ROWS, _COLS) + index for index, key in enumerate(keys)
    }
    metadata = None
    if mixed:
        packed, _expected = nvfp4_signed_tensors(packed_path, torch.ones((_ROWS, _COLS), dtype=torch.bool))
        tensors.update(packed)
        metadata = {"_quantization_metadata": json.dumps({"layers": {packed_path: {"format": "nvfp4"}}})}
    save_file(tensors, str(path), metadata=metadata)
    config_values = {
        "key": _MODEL_KEY,
        "name": family,
        "path": str(path),
        "default_settings": settings,
    }
    if family == "krea":
        config_values["variant"] = Krea2VariantType.Turbo
    config = config_cls.model_construct(**config_values)
    return loader_cls, config, keys, packed_path


def _loader(loader_cls, tmp_path, *, device="cpu", store=None, budget=None):
    store = store or SharedCpuWeightsStore()
    budget = budget or RamBudget(max_bytes=10**9, shared_store=store)
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=InvokeAILogger.get_logger("test-nvfp4-dense-loader"),
        shared_cpu_weights=store,
        ram_budget=budget,
    )
    loader = object.__new__(loader_cls)
    loader._ram_cache = cache
    loader._torch_device = torch.device(device)
    loader._torch_dtype = torch.float32
    loader._logger = InvokeAILogger.get_logger("test-nvfp4-dense-loader")
    loader._app_config = SimpleNamespace(log_memory_usage=False, models_path=tmp_path)
    return loader, store, budget


def _patch_model(monkeypatch, family: str) -> None:
    import diffusers

    attr = "Krea2Transformer2DModel" if family == "krea" else "ZImageTransformer2DModel"
    monkeypatch.setattr(diffusers, attr, _CASES[family][2], raising=False)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.float32))
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: True)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args: True)


def _load(loader: ModelLoader, config):
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TorchDevice, "choose_torch_device", staticmethod(lambda: loader._torch_device))
        record, claim = loader._load_and_cache(config, SubModelType.Transformer)
    if claim is not None:
        claim.release()
    return record.cached_model.model


def _packed_modules(family: str) -> tuple[str, ...]:
    return (
        ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_k", "transformer_blocks.0.ff.up")
        if family == "krea"
        else ("layers.0.attention.to_q", "layers.0.attention.to_k", "layers.0.feed_forward.proj")
    )


def _protected_module(family: str) -> str:
    return "time_embed.linear_1" if family == "krea" else "t_embedder.mlp.0"


@pytest.mark.parametrize("family", list(_CASES))
def test_dense_nvfp4_is_built_once_at_the_supported_loader_boundary(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}.safetensors"
    settings = MainModelDefaultSettings(fp8_storage=True, weight_storage="nvfp4", cpu_only=True)
    loader_cls, config, keys, _packed_path = _fixture(family, path, settings)
    _patch_model(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)
    conversions = []
    quantize = dense_nvfp4.quantize_dense_to_nvfp4

    def counted_quantize(weight, name, **kwargs):
        conversions.append(name)
        return quantize(weight, name, **kwargs)

    monkeypatch.setattr(dense_nvfp4, "quantize_dense_to_nvfp4", counted_quantize)
    try:
        monkeypatch.setattr(nvfp4_matmul, "_nvfp4_compute_override", False)
        cold = _load(loader, config)
        key = loader._get_cache_key(config, SubModelType.Transformer)
        assert key.endswith("nvfp4-float32-fp8")
        for name in _packed_modules(family):
            module = cold.get_submodule(name)
            assert isinstance(module, NVFP4Linear), name
            assert module.weight.dtype is torch.uint8
            assert module.weight_scale.dtype is torch.uint8
            assert module.weight_scale_2.dtype is torch.float32
        protected = cold.get_submodule(_protected_module(family))
        assert isinstance(protected, torch.nn.Linear)
        assert protected.weight.dtype is torch.float32
        protected_source = next(key for key, module_path in keys.items() if module_path == _protected_module(family))
        protected_value = torch.linspace(-1, 1, _ROWS * _COLS).reshape(_ROWS, _COLS) + list(keys).index(
            protected_source
        )
        torch.testing.assert_close(protected.weight, protected_value)
        assert set(conversions) == set(_packed_modules(family))
        assert len(conversions) == len(_packed_modules(family))

        monkeypatch.setattr(nvfp4_matmul, "_nvfp4_compute_override", True)
        warm = _load(loader, config)
        assert warm is cold
        assert loader._get_cache_key(config, SubModelType.Transformer) == key
        assert len(conversions) == len(_packed_modules(family))

        # The explicit default selector wins over the stale legacy FP8 bool and receives its own cache entry.
        default_path = tmp_path / f"{family}-default.safetensors"
        default_config = _fixture(
            family,
            default_path,
            MainModelDefaultSettings(fp8_storage=True, weight_storage="default"),
        )[1]
        assert loader._get_cache_key(default_config, SubModelType.Transformer) != key
        default_model = _load(loader, default_config)
        for name in _packed_modules(family):
            module = default_model.get_submodule(name)
            assert isinstance(module, torch.nn.Linear), name
            assert not isinstance(module, NVFP4Linear), name
            assert module.weight.dtype is torch.float32
        assert len(conversions) == len(_packed_modules(family))
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_mixed_checkpoint_keeps_its_packed_layer_and_does_not_encode_dense_neighbors(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-mixed.safetensors"
    settings = MainModelDefaultSettings(fp8_storage=True, weight_storage="nvfp4")
    loader_cls, config, keys, packed_path = _fixture(family, path, settings, mixed=True)
    _patch_model(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    def unexpected_encode(*_args, **_kwargs):
        raise AssertionError("a mixed checkpoint must retain its shipped dense and packed layers")

    monkeypatch.setattr(dense_nvfp4, "quantize_dense_to_nvfp4", unexpected_encode)
    try:
        model = _load(loader, config)
        packed = model.get_submodule(_CASES[family][3][packed_path + ".weight"])
        dense_key = next(key for key in keys if key.endswith("wq.weight") or key.endswith("to_q.weight"))
        dense = model.get_submodule(_CASES[family][3][dense_key])
        assert isinstance(packed, NVFP4Linear)
        assert isinstance(dense, torch.nn.Linear)
        assert not isinstance(dense, NVFP4Linear)
        assert dense.weight.dtype is torch.float32
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_failed_dense_encoding_leaves_no_cache_entry_and_can_retry(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-retry.safetensors"
    settings = MainModelDefaultSettings(weight_storage="nvfp4")
    loader_cls, config, _keys, _packed_path = _fixture(family, path, settings)
    _patch_model(monkeypatch, family)
    loader, _store, budget = _loader(loader_cls, tmp_path)
    quantize = dense_nvfp4.quantize_dense_to_nvfp4
    retained = []
    calls = 0

    def fail_second_layer(weight, name, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            payload = quantize(weight, name, **kwargs)
            retained.append(weakref.ref(payload.weight))
            return payload
        retained.append(weakref.ref(weight))
        try:
            raise ValueError("inner dense encoder failure")
        except ValueError as cause:
            raise RuntimeError("injected second-layer failure") from cause

    monkeypatch.setattr(dense_nvfp4, "quantize_dense_to_nvfp4", fail_second_layer)
    try:
        with pytest.raises(RuntimeError, match="injected second-layer failure") as raised:
            _load(loader, config)
        assert raised.value.__cause__ is not None
        assert raised.value.__traceback__ is not None
        assert any(frame.name == "fail_second_layer" for frame in traceback.extract_tb(raised.value.__traceback__))
        assert len(retained) == 2 and all(reference() is None for reference in retained)
        assert loader._ram_cache.cached_model_keys() == set()
        assert budget.total_in_use() == 0

        monkeypatch.setattr(dense_nvfp4, "quantize_dense_to_nvfp4", quantize)
        model = _load(loader, config)
        assert isinstance(model.get_submodule(_packed_modules(family)[0]), NVFP4Linear)
        assert budget.total_in_use() > 0
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
@pytest.mark.parametrize("capable_first", [True, False])
def test_mixed_raw_and_scaled_fp8_stays_packed_when_storage_is_supported(family, capable_first, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-mixed-fp8.safetensors"
    loader_cls, config_cls, _model_cls, keys, _packed_path, _targets = _CASES[family]
    names = list(keys)
    raw_key, scaled_key = names[0], names[1]
    raw_value = torch.linspace(-0.5, 0.5, _ROWS * _COLS).reshape(_ROWS, _COLS)
    scaled_value = torch.linspace(-1, 1, _ROWS * _COLS).reshape(_ROWS, _COLS)
    scaled = quantize_scaled_fp8(scaled_value)
    tensors = {
        raw_key: raw_value.to(torch.float8_e4m3fn),
        scaled_key: scaled.codes,
        scaled_key.removesuffix(".weight") + ".weight_scale": scaled.scale,
    }
    for key in names[2:]:
        tensors[key] = torch.ones((_ROWS, _COLS))
    save_file(tensors, str(path))
    config_values = {
        "key": _MODEL_KEY,
        "name": family,
        "path": str(path),
        "default_settings": MainModelDefaultSettings(weight_storage="nvfp4"),
    }
    if family == "krea":
        config_values["variant"] = Krea2VariantType.Turbo
    config = config_cls.model_construct(**config_values)
    _patch_model(monkeypatch, family)
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: False)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda device, _logger: device.index == 0)

    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=10**9, shared_store=store)
    capable, _store, _budget = _loader(loader_cls, tmp_path, device="cuda:0", store=store, budget=budget)
    incapable, _store, _budget = _loader(loader_cls, tmp_path, device="cuda:1", store=store, budget=budget)
    by_path = dict(keys)
    raw_module, scaled_module = by_path[raw_key], by_path[scaled_key]
    order = [capable, incapable] if capable_first else [incapable, capable]
    try:
        models = [_load(loader, config) for loader in order]
        loaded = dict(zip(order, models, strict=True))
        kept = loaded[capable]
        widened = loaded[incapable]
        capable_decision = capable._decision(config, SubModelType.Transformer)
        incapable_decision = incapable._decision(config, SubModelType.Transformer)
        assert capable_decision.fp8_compute is False
        assert capable_decision.storage_supported and capable_decision.keep_checkpoint_fp8
        assert not capable_decision.layerwise_storage
        assert not incapable_decision.storage_supported and not incapable_decision.keep_checkpoint_fp8
        assert capable._cache_key_variant(config, SubModelType.Transformer) == "nvfp4-float32-fp8"
        assert incapable._cache_key_variant(config, SubModelType.Transformer) == "nvfp4-float32"

        for dense_key in names[2:]:
            dense_model_key = by_path[dense_key]
            for model in (kept, widened):
                dense_module = model.get_submodule(dense_model_key)
                assert isinstance(dense_module, torch.nn.Linear)
                assert dense_module.weight.dtype is torch.float32
                torch.testing.assert_close(dense_module.weight, torch.ones_like(dense_module.weight))

        raw_kept = kept.get_submodule(raw_module)
        scaled_kept = kept.get_submodule(scaled_module)
        assert raw_kept.weight.dtype is torch.float8_e4m3fn
        assert scaled_kept.weight.dtype is torch.float8_e4m3fn
        assert torch.equal(scaled_kept.weight_scale, scaled.scale)

        raw_widened = widened.get_submodule(raw_module)
        scaled_widened = widened.get_submodule(scaled_module)
        assert raw_widened.weight.dtype is torch.float32
        assert scaled_widened.weight.dtype is torch.float32
        assert torch.allclose(scaled_widened.weight, scaled.dequantized, atol=0.01, rtol=0.01)
        assert not hasattr(scaled_widened, "weight_scale")
    finally:
        capable._ram_cache.shutdown()
        incapable._ram_cache.shutdown()


@pytest.mark.parametrize("mixed", [False, True])
def test_nvfp4_admits_before_payload_reads_and_only_dense_avoids_file_sized_admission(mixed, monkeypatch, tmp_path):
    path = tmp_path / f"admission-{mixed}.safetensors"
    settings = MainModelDefaultSettings(weight_storage="nvfp4")
    loader_cls, config, _keys, _packed_path = _fixture("krea", path, settings, mixed=mixed)
    _patch_model(monkeypatch, "krea")
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    import safetensors

    actual_safe_open = safetensors.safe_open
    payload_reads = []
    admissions = []

    class ObservedFile:
        def __init__(self, inner):
            self.inner = inner

        def __enter__(self):
            self.inner.__enter__()
            return self

        def __exit__(self, exc_type, exc_value, exc_traceback):
            return self.inner.__exit__(exc_type, exc_value, exc_traceback)

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def get_tensor(self, key):
            payload_reads.append(key)
            return self.inner.get_tensor(key)

    def observed_safe_open(*args, **kwargs):
        return ObservedFile(actual_safe_open(*args, **kwargs))

    monkeypatch.setattr(safetensors, "safe_open", observed_safe_open)
    original_admit = loader._ram_cache.memory_manager.admit_construction

    def record_admission(cache_bytes, *, host_bytes_needed=None):
        admissions.append((cache_bytes, bool(payload_reads)))
        return original_admit(cache_bytes, host_bytes_needed=host_bytes_needed)

    monkeypatch.setattr(loader._ram_cache.memory_manager, "admit_construction", record_admission)
    try:
        _load(loader, config)
        assert admissions
        assert admissions[0][1] is False
        assert payload_reads
        if mixed:
            assert admissions[0][0] >= path.stat().st_size
        else:
            assert admissions[0][0] < path.stat().st_size
    finally:
        loader._ram_cache.shutdown()
