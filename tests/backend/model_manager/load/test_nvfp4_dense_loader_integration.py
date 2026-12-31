"""Tiny real-checkpoint coverage for published-source Dense storage and NVFP4 conversion."""

import json
import logging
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
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules import custom_linear
from invokeai.backend.model_manager.load.model_loaders import krea2, z_image
from invokeai.backend.model_manager.load.model_loaders.krea2 import Krea2CheckpointModel
from invokeai.backend.model_manager.load.model_loaders.z_image import ZImageCheckpointModel
from invokeai.backend.model_manager.taxonomy import Krea2VariantType, SubModelType
from invokeai.backend.quantization import dense_weights, fp8_scaled, nvfp4_matmul, single_file_checkpoint
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.quantized_payloads import (
    comfy_quant_marker,
    nvfp4_signed_tensors,
    quantize_convrot,
    quantize_scaled_fp8,
)

_ROWS, _COLS = 128, 256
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


def _fixture(
    family: str,
    path,
    settings: MainModelDefaultSettings | None,
    *,
    mixed: bool = False,
    source_scheme: str | None = None,
    protected_nvfp4: bool = False,
    source_dtype: torch.dtype = torch.float32,
    metadata_layers_override: dict[str, dict[str, object]] | None = None,
):
    loader_cls, config_cls, _model_cls, keys, packed_path, _targets = _CASES[family]
    tensors = {
        key: (torch.linspace(-1, 1, _ROWS * _COLS).reshape(_ROWS, _COLS) + index).to(source_dtype)
        for index, key in enumerate(keys)
    }
    metadata_layers = {}
    packed_expected = None
    if mixed:
        packed, packed_expected = nvfp4_signed_tensors(packed_path, torch.ones((_ROWS, _COLS), dtype=torch.bool))
        tensors.update(packed)
        metadata_layers[packed_path] = {"format": "nvfp4"}
    if protected_nvfp4:
        protected_path = _protected_module(family)
        protected_source_key = next(key for key, value in keys.items() if value == protected_path)
        del tensors[protected_source_key]
        protected_payload, _ = nvfp4_signed_tensors(protected_path, torch.ones((_ROWS, _COLS), dtype=torch.bool))
        tensors.update(protected_payload)
        metadata_layers[protected_path] = {"format": "nvfp4"}

    source_expected = None
    if source_scheme:
        source_key = next(key for key, module_path in keys.items() if module_path != _protected_module(family))
        source_path = source_key.removesuffix(".weight")
        dense_weight = tensors[source_key]
        if source_scheme == "fp8":
            payload = quantize_scaled_fp8(dense_weight)
            tensors[source_key] = payload.codes
            scale_suffix = "scale_weight" if family == "z_image" else "weight_scale"
            tensors[f"{source_path}.{scale_suffix}"] = payload.scale
            if family == "z_image":
                tensors["scaled_fp8"] = torch.zeros(2, dtype=torch.float8_e4m3fn)
            source_expected = payload.dequantized
        elif source_scheme == "int8":
            scale = dense_weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-10) / 127
            codes = torch.clamp(torch.round(dense_weight / scale), -128, 127).to(torch.int8)
            tensors[source_key] = codes
            tensors[f"{source_path}.weight_scale"] = scale.to(torch.float32)
            tensors[f"{source_path}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise", "convrot": False})
            source_expected = codes.float() * scale
        elif source_scheme == "nvfp4":
            payload, source_expected = nvfp4_signed_tensors(source_path, dense_weight >= 0)
            tensors.pop(source_key)
            tensors.update(payload)
            metadata_layers[source_path] = {"format": "nvfp4"}
        else:
            raise ValueError(f"Unsupported test source scheme: {source_scheme}")
    if metadata_layers_override is not None:
        metadata_layers = metadata_layers_override
    metadata = {"_quantization_metadata": json.dumps({"layers": metadata_layers})} if metadata_layers else None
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
    return loader_cls, config, keys, packed_path, source_expected, packed_expected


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


def _reverse_checkpoint_source_order(monkeypatch, family: str) -> None:
    module = krea2 if family == "krea" else z_image
    read = module.load_safetensors_checkpoint

    def reversed_read(*args, **kwargs):
        return dict(reversed(tuple(read(*args, **kwargs).items())))

    monkeypatch.setattr(module, "load_safetensors_checkpoint", reversed_read)


def _source_remainder_fixture(family: str, path, *, source_scheme: str):
    loader_cls, config_cls, _model_cls, keys, _packed_path, _targets = _CASES[family]
    dense_value = torch.full((_ROWS, _COLS), 1e-4, dtype=torch.bfloat16)
    tensors = {key: dense_value.clone() for key in keys}
    metadata_layers = {}

    if source_scheme == "int8-protected":
        protected_path = _protected_module(family)
        protected_key = next(key for key, module_path in keys.items() if module_path == protected_path)
        source_path = protected_key.removesuffix(".weight")
        tensors[protected_key] = torch.ones((_ROWS, _COLS), dtype=torch.int8)
        tensors[f"{source_path}.weight_scale"] = torch.full((_ROWS, 1), 1e-4, dtype=torch.float32)
        tensors[f"{source_path}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise", "convrot": False})
    elif source_scheme == "int4-protected":
        from tests.fixtures.quantized_payloads import int4_tensorwise_marker, quantize_convrot_int4

        protected_path = _protected_module(family)
        protected_key = next(key for key, module_path in keys.items() if module_path == protected_path)
        source_path = protected_key.removesuffix(".weight")
        packed = quantize_convrot_int4(torch.ones((_ROWS, _COLS)))
        tensors[protected_key] = packed.packed
        tensors[f"{source_path}.weight_scale"] = packed.scale
        tensors[f"{source_path}.comfy_quant"] = comfy_quant_marker(int4_tensorwise_marker())
    elif source_scheme == "nvfp4-protected":
        protected_path = _protected_module(family)
        protected_key = next(key for key, module_path in keys.items() if module_path == protected_path)
        del tensors[protected_key]
        payload, _expected = nvfp4_signed_tensors(protected_path, torch.ones((_ROWS, _COLS), dtype=torch.bool))
        tensors.update(payload)
        metadata_layers[protected_path] = {"format": "nvfp4"}
    elif source_scheme in {"fp8-block", "fp8-e5m2", "fp8-scalar"}:
        source_key = next(iter(keys))
        source_path = source_key.removesuffix(".weight")
        fp8_dtype = torch.float8_e5m2 if source_scheme == "fp8-e5m2" else torch.float8_e4m3fn
        tensors[source_key] = torch.ones((_ROWS, _COLS), dtype=fp8_dtype)
        scale = (
            torch.full((2, 2), 1e-4, dtype=torch.float32)
            if source_scheme == "fp8-block"
            else torch.tensor(1e-4 if source_scheme == "fp8-e5m2" else 1.0, dtype=torch.float32)
        )
        tensors[f"{source_path}.weight_scale"] = scale
    elif source_scheme == "foreign-fp8":
        tensors["text_encoders.0.model.layers.0.weight"] = torch.ones((_ROWS, _COLS), dtype=torch.float8_e4m3fn)
        tensors["text_encoders.0.model.layers.0.weight_scale"] = torch.tensor(1.0, dtype=torch.float32)
    elif source_scheme != "dense":
        raise ValueError(f"Unsupported source scheme: {source_scheme}")

    metadata = {"_quantization_metadata": json.dumps({"layers": metadata_layers})} if metadata_layers else None
    save_file(tensors, str(path), metadata=metadata)
    config_values = {
        "key": _MODEL_KEY,
        "name": family,
        "path": str(path),
        "default_settings": MainModelDefaultSettings(fp8_storage=True),
    }
    if family == "krea":
        config_values["variant"] = Krea2VariantType.Turbo
    config = config_cls.model_construct(**config_values)
    return loader_cls, config, keys


@pytest.mark.parametrize("family", list(_CASES))
@pytest.mark.parametrize("source_scheme", ["int8-protected", "fp8-block", "fp8-e5m2"])
@pytest.mark.parametrize("reverse_source_order", [False, True])
def test_legacy_fp8_preserves_dense_remainder_for_protected_and_forced_fold_sources(
    family, source_scheme, reverse_source_order, monkeypatch, tmp_path
):
    path = tmp_path / f"{family}-{source_scheme}-{reverse_source_order}.safetensors"
    loader_cls, config, keys = _source_remainder_fixture(family, path, source_scheme=source_scheme)
    _patch_model(monkeypatch, family)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    if reverse_source_order:
        _reverse_checkpoint_source_order(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        for module_path in _packed_modules(family):
            weight = model.get_submodule(module_path).weight
            assert weight.dtype is torch.bfloat16
            assert torch.count_nonzero(weight).item() == weight.numel()
            torch.testing.assert_close(weight, torch.full_like(weight, 1e-4), atol=0, rtol=0)

        if source_scheme == "int8-protected":
            protected = model.get_submodule(_protected_module(family)).weight
            assert protected.dtype is torch.bfloat16
            torch.testing.assert_close(protected, torch.full_like(protected, 1e-4), atol=0, rtol=0)
        else:
            q_module = model.get_submodule(_CASES[family][3][next(iter(keys))])
            assert q_module.weight.dtype is torch.bfloat16
            assert not hasattr(q_module, "weight_scale")
            torch.testing.assert_close(q_module.weight, torch.full_like(q_module.weight, 1e-4), atol=0, rtol=0)
    finally:
        loader._ram_cache.shutdown()


def test_krea_legacy_fp8_preserves_the_dense_remainder_of_a_protected_int4_source(monkeypatch, tmp_path):
    path = tmp_path / "krea-protected-int4.safetensors"
    loader_cls, config, keys = _source_remainder_fixture("krea", path, source_scheme="int4-protected")
    _patch_model(monkeypatch, "krea")
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        for module_path in _packed_modules("krea"):
            weight = model.get_submodule(module_path).weight
            assert weight.dtype is torch.bfloat16
            assert torch.count_nonzero(weight).item() == weight.numel()
            torch.testing.assert_close(weight, torch.full_like(weight, 1e-4), atol=0, rtol=0)
        protected = model.get_submodule(_protected_module("krea"))
        assert isinstance(protected, torch.nn.Linear)
        assert protected.weight.dtype is torch.bfloat16
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_legacy_fp8_keeps_supported_scaled_checkpoint_weights_and_dense_neighbors(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-published-fp8.safetensors"
    loader_cls, config, keys = _source_remainder_fixture(family, path, source_scheme="fp8-scalar")
    _patch_model(monkeypatch, family)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        source_key = next(iter(keys))
        q_module = model.get_submodule(keys[source_key])
        assert q_module.weight.dtype is torch.float8_e4m3fn
        assert q_module.weight_scale.dtype is torch.float32
        assert q_module.weight_scale.item() == 1.0
        for module_path in _packed_modules(family)[1:]:
            weight = model.get_submodule(module_path).weight
            assert weight.dtype is torch.bfloat16
            torch.testing.assert_close(weight, torch.full_like(weight, 1e-4), atol=0, rtol=0)
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_legacy_fp8_still_casts_an_all_dense_checkpoint(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-all-dense.safetensors"
    loader_cls, config, keys = _source_remainder_fixture(family, path, source_scheme="dense")
    _patch_model(monkeypatch, family)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        q_module = model.get_submodule(keys[next(iter(keys))])
        assert q_module.weight.dtype is torch.float8_e4m3fn
        assert torch.count_nonzero(q_module.weight.float()).item() == 0
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_legacy_fp8_keeps_the_qualified_protected_nvfp4_remainder_exception(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-protected-nvfp4.safetensors"
    loader_cls, config, keys = _source_remainder_fixture(family, path, source_scheme="nvfp4-protected")
    _patch_model(monkeypatch, family)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        q_module = model.get_submodule(keys[next(iter(keys))])
        assert q_module.weight.dtype is torch.float8_e4m3fn
        assert torch.count_nonzero(q_module.weight.float()).item() == 0
        protected = model.get_submodule(_protected_module(family)).weight
        assert protected.dtype is torch.bfloat16
    finally:
        loader._ram_cache.shutdown()


def test_krea_legacy_fp8_ignores_a_bundled_encoder_fp8_layer_when_deciding_transformer_remainder(monkeypatch, tmp_path):
    path = tmp_path / "krea-bundled-encoder-fp8.safetensors"
    loader_cls, config, keys = _source_remainder_fixture("krea", path, source_scheme="foreign-fp8")
    _patch_model(monkeypatch, "krea")
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        q_module = model.get_submodule(keys[next(iter(keys))])
        assert q_module.weight.dtype is torch.float8_e4m3fn
        assert torch.count_nonzero(q_module.weight.float()).item() == 0
        assert not any("text_encoders" in key for key in model.state_dict())
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_dense_nvfp4_is_built_once_at_the_supported_loader_boundary(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}.safetensors"
    settings = MainModelDefaultSettings(fp8_storage=True, weight_storage="nvfp4", cpu_only=True)
    loader_cls, config, keys, _packed_path, _source_expected, _packed_expected = _fixture(family, path, settings)
    _patch_model(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)
    conversions = []
    quantize = dense_weights.quantize_dense_to_nvfp4

    def counted_quantize(weight, name, **kwargs):
        conversions.append(name)
        return quantize(weight, name, **kwargs)

    monkeypatch.setattr(dense_weights, "quantize_dense_to_nvfp4", counted_quantize)
    try:
        monkeypatch.setattr(nvfp4_matmul, "_nvfp4_compute_override", False)
        cold = _load(loader, config)
        key = loader._get_cache_key(config, SubModelType.Transformer)
        assert key.endswith("storage=weights-nvfp4-fp8-float32")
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
def test_default_storage_line_counts_the_packed_layer_it_kept_and_the_protected_one_it_decoded(
    family, monkeypatch, tmp_path, caplog
):
    """Two layers are marked nvfp4 and the model protects one: kept and marked differ, and the reason is named."""
    caplog.set_level(logging.INFO)
    path = tmp_path / f"{family}-default-protected.safetensors"
    settings = MainModelDefaultSettings(weight_storage="default")
    loader_cls, config, _keys, packed_path, _source, _packed = _fixture(
        family, path, settings, mixed=True, protected_nvfp4=True
    )
    _patch_model(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)
    try:
        model = _load(loader, config)

        assert isinstance(model.get_submodule(_CASES[family][3][packed_path + ".weight"]), NVFP4Linear)
        label, reason = (
            ("Krea-2", "protected module paths")
            if family == "krea"
            else ("Z-Image", "precision-sensitive or not a Linear")
        )
        assert f"{label}: kept 1 of 2 marked nvfp4 layer(s) packed; decoded 1 to float32 ({reason})." in caplog.text
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
@pytest.mark.parametrize("reverse_source_order", [False, True])
def test_mixed_checkpoint_keeps_its_packed_layer_and_does_not_encode_dense_neighbors(
    family, reverse_source_order, monkeypatch, tmp_path
):
    path = tmp_path / f"{family}-mixed.safetensors"
    settings = MainModelDefaultSettings(fp8_storage=True, weight_storage="nvfp4")
    loader_cls, config, keys, packed_path, _source_expected, packed_expected = _fixture(
        family, path, settings, mixed=True, protected_nvfp4=True
    )
    _patch_model(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    def unexpected_encode(*_args, **_kwargs):
        raise AssertionError("a mixed checkpoint must retain its shipped dense and packed layers")

    monkeypatch.setattr(dense_weights, "quantize_dense_to_nvfp4", unexpected_encode)
    if reverse_source_order:
        _reverse_checkpoint_source_order(monkeypatch, family)
    try:
        model = _load(loader, config)
        packed = model.get_submodule(_CASES[family][3][packed_path + ".weight"])
        dense_key = next(key for key in keys if key.endswith("wq.weight") or key.endswith("to_q.weight"))
        dense = model.get_submodule(_CASES[family][3][dense_key])
        assert isinstance(packed, NVFP4Linear)
        assert isinstance(dense, torch.nn.Linear)
        assert not isinstance(dense, NVFP4Linear)
        assert dense.weight.dtype is torch.float32
        protected = model.get_submodule(_protected_module(family))
        assert isinstance(protected, torch.nn.Linear)
        assert protected.weight.dtype is torch.float32
        torch.testing.assert_close(protected.weight, packed_expected)
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
@pytest.mark.parametrize("reverse_metadata_order", [False, True], ids=["precision_alias_first", "plain_alias_first"])
def test_nvfp4_precision_alias_veto_survives_normalization_order(family, reverse_metadata_order, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-nvfp4-precision-alias.safetensors"
    settings = MainModelDefaultSettings(weight_storage="nvfp4", cpu_only=True)
    entries = [
        (f"model.diffusion_model.{_CASES[family][4]}", {"format": "nvfp4", "full_precision_matrix_mult": True}),
        (_CASES[family][4], {"format": "nvfp4"}),
    ]
    if reverse_metadata_order:
        entries.reverse()
    loader_cls, config, _keys, packed_path, _source_expected, _packed_expected = _fixture(
        family, path, settings, mixed=True, metadata_layers_override=dict(entries)
    )
    _patch_model(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        layer = model.get_submodule(_CASES[family][3][packed_path + ".weight"])
        assert isinstance(layer, NVFP4Linear)
        assert layer.full_precision_matmul
        assert layer.native_ineligibility_reason == "static_hint"
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_nvfp4_rejects_incompatible_normalized_format_aliases(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-nvfp4-format-alias.safetensors"
    settings = MainModelDefaultSettings(weight_storage="nvfp4", cpu_only=True)
    packed_path = _CASES[family][4]
    metadata_layers = {
        f"model.diffusion_model.{packed_path}": {"format": "nvfp4"},
        packed_path: {"format": "float8_e4m3fn"},
    }
    loader_cls, config, _keys, packed_path, _source_expected, _packed_expected = _fixture(
        family, path, settings, mixed=True, metadata_layers_override=metadata_layers
    )
    _patch_model(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        with pytest.raises(ValueError, match="conflicting formats"):
            _load(loader, config)
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
@pytest.mark.parametrize("reverse_source_order", [False, True])
def test_dense_decodes_mixed_nvfp4_and_int8_regardless_of_source_order(
    family, reverse_source_order, monkeypatch, tmp_path
):
    path = tmp_path / f"{family}-nvfp4-int8-dense.safetensors"
    settings = MainModelDefaultSettings(weight_storage="dense", cpu_only=True)
    loader_cls, config, keys, packed_path, int8_expected, nvfp4_expected = _fixture(
        family, path, settings, mixed=True, source_scheme="int8"
    )
    _patch_model(monkeypatch, family)
    if reverse_source_order:
        _reverse_checkpoint_source_order(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        int8_source_key = next(key for key in keys if key.endswith("wq.weight") or key.endswith("to_q.weight"))
        int8_module = model.get_submodule(keys[int8_source_key])
        nvfp4_module = model.get_submodule(_CASES[family][3][packed_path + ".weight"])
        assert isinstance(int8_module, torch.nn.Linear)
        assert isinstance(nvfp4_module, torch.nn.Linear)
        torch.testing.assert_close(int8_module.weight, int8_expected)
        torch.testing.assert_close(nvfp4_module.weight, nvfp4_expected)
        assert not any(isinstance(module, (NVFP4Linear, Int8ConvrotLinear)) for module in model.modules())
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
@pytest.mark.parametrize("source_scheme", ["fp8", "int8", "nvfp4"])
@pytest.mark.parametrize("reverse_source_order", [False, True])
def test_dense_storage_decodes_supported_published_weights_once_at_load(
    family, source_scheme, reverse_source_order, monkeypatch, tmp_path, caplog
):
    caplog.set_level(logging.INFO)
    path = tmp_path / f"{family}-{source_scheme}-dense.safetensors"
    settings = MainModelDefaultSettings(weight_storage="dense", cpu_only=True)
    loader_cls, config, keys, _packed_path, expected, _ = _fixture(family, path, settings, source_scheme=source_scheme)
    _patch_model(monkeypatch, family)
    fp8_decodes = []
    original_dequantize_fp8 = single_file_checkpoint.dequantize_fp8_scaled

    def count_fp8_decode(state_dict, layers, *args, **kwargs):
        fp8_decodes.extend(layers)
        return original_dequantize_fp8(state_dict, layers, *args, **kwargs)

    monkeypatch.setattr(single_file_checkpoint, "dequantize_fp8_scaled", count_fp8_decode)
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda *_args: pytest.fail("Dense probed fp8 compute"))
    monkeypatch.setattr(
        load_default, "_device_supports_fp8_storage", lambda *_args: pytest.fail("Dense probed fp8 storage")
    )
    monkeypatch.setattr(
        dense_weights,
        "quantize_dense_to_nvfp4",
        lambda *_args, **_kwargs: pytest.fail("Dense storage attempted a fresh NVFP4 conversion"),
    )
    if reverse_source_order:
        _reverse_checkpoint_source_order(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        source_key = next(key for key, module_path in keys.items() if module_path != _protected_module(family))
        source_module = model.get_submodule(keys[source_key])
        assert isinstance(source_module, torch.nn.Linear)
        assert source_module.weight.dtype is torch.float32
        assert getattr(source_module, "weight_scale", None) is None
        torch.testing.assert_close(source_module.weight, expected)
        if source_scheme == "fp8":
            assert len(fp8_decodes) == 1
            input = torch.linspace(-1, 1, _COLS).reshape(1, _COLS)
            torch.testing.assert_close(
                source_module(input), torch.nn.functional.linear(input, expected, source_module.bias)
            )
            assert len(fp8_decodes) == 1, "Dense storage decoded the source again during forward"
        assert not any(isinstance(module, (NVFP4Linear, Int8ConvrotLinear)) for module in model.modules())
        assert not any(
            module.weight.dtype in {torch.float8_e4m3fn, torch.float8_e5m2}
            for module in model.modules()
            if isinstance(module, torch.nn.Linear)
        )
        assert loader._decision(config, SubModelType.Transformer).weight_storage == "dense"
        # The one packed source layer was decoded, and the storage line says so, with the reason.
        label = "Krea-2" if family == "krea" else "Z-Image"
        expected_line = {
            "int8": f"{label}: kept 0 of 1 marked int8{'/int4' if family == 'krea' else ''} layer(s) packed "
            "(int8_tensorwise checkpoint); decoded 1 to float32 (Dense storage).",
            "nvfp4": f"{label}: kept 0 of 1 marked nvfp4 layer(s) packed; decoded 1 to float32 (Dense storage).",
        }.get(source_scheme)
        if expected_line is None:
            assert "marked" not in caplog.text
        else:
            assert expected_line in caplog.text
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
@pytest.mark.parametrize(
    ("settings", "expected_storage"),
    [
        pytest.param(None, "default", id="settings-absent"),
        pytest.param(MainModelDefaultSettings(), "default", id="legacy-null"),
        pytest.param(MainModelDefaultSettings(fp8_storage=False), "default", id="legacy-false"),
        pytest.param(MainModelDefaultSettings(fp8_storage=True), "fp8", id="legacy-true"),
        pytest.param(
            MainModelDefaultSettings(fp8_storage=True, weight_storage="default"), "default", id="explicit-default"
        ),
        pytest.param(
            MainModelDefaultSettings(fp8_storage=False, weight_storage="fp8_invokeai"),
            "fp8_invokeai",
            id="explicit-scaled-fp8",
        ),
    ],
)
def test_published_scaled_fp8_storage_is_independent_of_compute(
    family, settings, expected_storage, monkeypatch, tmp_path, caplog
):
    path = tmp_path / f"{family}-fp8-storage-choice.safetensors"
    loader_cls, default_config, keys, _packed_path, expected, _ = _fixture(family, path, settings, source_scheme="fp8")
    _patch_model(monkeypatch, family)
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: False)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args: True)
    loader, _store, _budget = _loader(loader_cls, tmp_path)
    dense_config = default_config.model_copy(
        update={"default_settings": MainModelDefaultSettings(weight_storage="dense", cpu_only=True)}
    )

    try:
        default_model = _load(loader, default_config)
        dense_model = _load(loader, dense_config)
        source_key = next(key for key, module_path in keys.items() if module_path != _protected_module(family))
        source_path = keys[source_key]
        retained = default_model.get_submodule(source_path)
        decoded = dense_model.get_submodule(source_path)
        decision = loader._decision(default_config, SubModelType.Transformer)
        assert decision.weight_storage == expected_storage
        assert decision.fp8_compute is False
        assert decision.keep_checkpoint_fp8 is True
        assert retained.weight.dtype is torch.float8_e4m3fn
        assert retained.weight_scale.dtype is torch.float32
        torch.testing.assert_close(retained.weight.float() * retained.weight_scale, expected)
        assert not getattr(retained, "_fp8_generated", False), "a published payload was re-quantized"

        decode_calls = 0
        dequantize = custom_linear.dequantize_weight

        def count_decode(*args, **kwargs):
            nonlocal decode_calls
            decode_calls += 1
            return dequantize(*args, **kwargs)

        monkeypatch.setattr(custom_linear, "dequantize_weight", count_decode)
        input = torch.linspace(-1, 1, _COLS).reshape(1, _COLS)
        expected_output = torch.nn.functional.linear(input, expected, retained.bias)
        try:
            for enabled in (False, True):
                fp8_scaled.set_fp8_matmul_enabled(enabled)
                torch.testing.assert_close(retained(input), expected_output)
                assert decode_calls == (2 if enabled else 1)
                assert retained.weight.dtype is torch.float8_e4m3fn
                torch.testing.assert_close(retained.weight.float() * retained.weight_scale, expected)
        finally:
            fp8_scaled.set_fp8_matmul_enabled(None)

        assert isinstance(decoded, torch.nn.Linear)
        assert decoded.weight.dtype is torch.float32
        torch.testing.assert_close(decoded.weight, expected)
        assert loader._decision(dense_config, SubModelType.Transformer).weight_storage == "dense"
        assert "1 published from checkpoint" in caplog.text
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_fp8_invokeai_storage_generates_scaled_weights_from_dense_source(family, monkeypatch, tmp_path, caplog):
    path = tmp_path / f"{family}-generated-fp8.safetensors"
    settings = MainModelDefaultSettings(weight_storage="fp8_invokeai", cpu_only=True)
    loader_cls, config, keys, _packed_path, _source_expected, _packed_expected = _fixture(
        family, path, settings, source_dtype=torch.bfloat16
    )
    _patch_model(monkeypatch, family)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda *_args: pytest.fail("FP8 compute was probed"))
    loader, _store, _budget = _loader(loader_cls, tmp_path)
    monkeypatch.setattr(
        loader,
        "_apply_fp8_layerwise_casting",
        lambda *_args, **_kwargs: pytest.fail("generated FP8 weights reached layerwise casting"),
    )

    try:
        model = _load(loader, config)
        decision = loader._decision(config, SubModelType.Transformer)
        assert decision.fp8_compute is False
        assert decision.scaled_fp8_storage and decision.keep_checkpoint_fp8
        generated_paths = {module_path for module_path in keys.values() if module_path != _protected_module(family)}
        actual_generated_paths = set()
        for source_key, module_path in keys.items():
            module = model.get_submodule(module_path)
            if module_path == _protected_module(family):
                assert module.weight.dtype is torch.bfloat16
                continue

            source_weight = (
                torch.linspace(-1, 1, _ROWS * _COLS).reshape(_ROWS, _COLS) + list(keys).index(source_key)
            ).to(torch.bfloat16)
            scale = source_weight.float().abs().max().div(448).to(torch.float32)
            codes = (source_weight.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            decoded_weight = codes.float() * scale
            assert isinstance(module, torch.nn.Linear)
            assert module.weight.dtype is torch.float8_e4m3fn
            assert module.weight_scale.dtype is torch.float32
            assert module.weight_scale.numel() == 1
            torch.testing.assert_close(module.weight, codes)
            torch.testing.assert_close(module.weight_scale, scale)
            assert getattr(module, "_fp8_generated", False)
            actual_generated_paths.add(module_path)
            assert f"{module_path}.weight_scale" not in model.state_dict()

            input = torch.linspace(-1, 1, _COLS).reshape(1, _COLS)
            actual = module(input)
            reference = torch.nn.functional.linear(input, decoded_weight.to(input.dtype), module.bias)
            torch.testing.assert_close(actual, reference)

        assert actual_generated_paths == generated_paths
        assert f"{len(generated_paths)} generated from dense weights" in caplog.text
    finally:
        loader._ram_cache.shutdown()


def _krea_fp8_invokeai_with_bundled_component(path, *, wrapped: bool, bundled_payload: str):
    loader_cls, config_cls, _model_cls, keys, _packed_path, _targets = _CASES["krea"]
    tensors = {key: torch.full((_ROWS, _COLS), index + 1, dtype=torch.bfloat16) for index, key in enumerate(keys)}
    if wrapped:
        tensors = {f"model.diffusion_model.{key}": value for key, value in tensors.items()}

    metadata = None
    if bundled_payload == "fp8":
        tensors["text_encoders.foo.weight"] = torch.ones((_ROWS, _COLS), dtype=torch.float8_e4m3fn)
        tensors["text_encoders.foo.weight_scale"] = torch.tensor(1.0, dtype=torch.float32)
        metadata = {
            "_quantization_metadata": json.dumps({"layers": {"text_encoders.foo": {"format": "float8_e4m3fn"}}})
        }
    elif bundled_payload == "token_ids":
        tensors["text_encoders.token_type_ids"] = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    else:
        raise ValueError(f"Unsupported bundled payload: {bundled_payload}")

    save_file(tensors, str(path), metadata=metadata)
    config = config_cls.model_construct(
        key=_MODEL_KEY,
        name="krea",
        path=str(path),
        default_settings=MainModelDefaultSettings(weight_storage="fp8_invokeai", cpu_only=True),
        variant=Krea2VariantType.Turbo,
    )
    return loader_cls, config, keys


@pytest.mark.parametrize("wrapped", [False, True], ids=["bare", "wrapped"])
@pytest.mark.parametrize("bundled_payload", ["fp8", "token_ids"], ids=["foreign-fp8-metadata", "foreign-int64"])
def test_krea_fp8_invokeai_reader_filters_bundled_components_before_header_checks(
    wrapped, bundled_payload, monkeypatch, tmp_path
):
    path = tmp_path / f"krea-{bundled_payload}-{wrapped}.safetensors"
    loader_cls, config, keys = _krea_fp8_invokeai_with_bundled_component(
        path, wrapped=wrapped, bundled_payload=bundled_payload
    )
    _patch_model(monkeypatch, "krea")
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda *_args: pytest.fail("FP8 compute was probed"))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        assert loader._decision(config, SubModelType.Transformer).scaled_fp8_storage
        generated_paths = {module_path for module_path in keys.values() if module_path != _protected_module("krea")}
        actual_generated_paths = set()
        for module_path in generated_paths:
            module = model.get_submodule(module_path)
            assert module.weight.dtype is torch.float8_e4m3fn
            assert module.weight_scale.dtype is torch.float32
            assert getattr(module, "_fp8_generated", False)
            actual_generated_paths.add(module_path)
        assert actual_generated_paths == generated_paths

        protected = model.get_submodule(_protected_module("krea"))
        assert protected.weight.dtype is torch.bfloat16
        assert not any(key.startswith("text_encoders.") for key in model.state_dict())
    finally:
        loader._ram_cache.shutdown()


def _wrapped_krea_fixture(
    path,
    *,
    weight_storage: str,
    bare_keys: dict[str, torch.Tensor],
    wrapped_keys: dict[str, torch.Tensor] | None = None,
):
    loader_cls, config_cls, _model_cls, keys, _packed_path, _targets = _CASES["krea"]
    tensors = {
        f"model.diffusion_model.{key}": torch.full((_ROWS, _COLS), index + 1, dtype=torch.bfloat16)
        for index, key in enumerate(keys)
    }
    tensors.update(bare_keys)
    tensors.update({f"model.diffusion_model.{key}": value for key, value in (wrapped_keys or {}).items()})
    save_file(tensors, str(path))
    config = config_cls.model_construct(
        key=_MODEL_KEY,
        name="krea",
        path=str(path),
        default_settings=MainModelDefaultSettings(weight_storage=weight_storage, cpu_only=True),
        variant=Krea2VariantType.Turbo,
    )
    return loader_cls, config, keys


def test_krea_keeps_a_bare_fp8_scale_beside_wrapped_transformer_weight(monkeypatch, tmp_path):
    source_weight = torch.ones((_ROWS, _COLS), dtype=torch.float8_e4m3fn)
    bare_keys = {"blocks.0.attn.wq.weight_scale": torch.tensor(0.125, dtype=torch.float32)}
    loader_cls, config, keys = _wrapped_krea_fixture(
        tmp_path / "wrapped-krea-bare-fp8-scale.safetensors",
        weight_storage="fp8_invokeai",
        bare_keys=bare_keys,
        wrapped_keys={"blocks.0.attn.wq.weight": source_weight},
    )
    # The matching weight is wrapped while its scale is bare, as in the mixed-prefix repack.

    _patch_model(monkeypatch, "krea")
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        q_module = model.get_submodule(keys["blocks.0.attn.wq.weight"])
        assert q_module.weight.dtype is torch.float8_e4m3fn
        assert torch.equal(q_module.weight, source_weight)
        assert q_module.weight_scale.item() == 0.125
    finally:
        loader._ram_cache.shutdown()


def test_krea_keeps_a_bare_full_precision_hint_beside_wrapped_int8_transformer_weight(monkeypatch, tmp_path):
    from tests.fixtures.quantized_payloads import comfy_quant_marker, quantize_convrot

    source = torch.linspace(-1, 1, _ROWS * _COLS).reshape(_ROWS, _COLS)
    quantized = quantize_convrot(source)
    bare_keys = {
        "blocks.0.attn.wk.weight_scale": quantized.scale,
        "blocks.0.attn.wk.comfy_quant": comfy_quant_marker(
            {
                "format": "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": _COLS,
                "full_precision_matrix_mult": True,
            }
        ),
    }
    loader_cls, config, keys = _wrapped_krea_fixture(
        tmp_path / "wrapped-krea-bare-int8-marker.safetensors",
        weight_storage="int8",
        bare_keys=bare_keys,
        wrapped_keys={"blocks.0.attn.wk.weight": quantized.codes},
    )

    _patch_model(monkeypatch, "krea")
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        k_module = model.get_submodule(keys["blocks.0.attn.wk.weight"])
        assert isinstance(k_module, Int8ConvrotLinear)
        assert k_module.full_precision_matmul
        assert torch.equal(k_module.weight, quantized.codes)
        assert torch.equal(k_module.weight_scale, quantized.scale)
    finally:
        loader._ram_cache.shutdown()


def test_krea_rejects_ambiguous_bare_and_wrapped_transformer_weights(monkeypatch, tmp_path):
    loader_cls, config, _keys = _wrapped_krea_fixture(
        tmp_path / "wrapped-krea-duplicate-transformer-weight.safetensors",
        weight_storage="fp8_invokeai",
        bare_keys={"blocks.0.attn.wq.weight": torch.ones((_ROWS, _COLS), dtype=torch.bfloat16)},
    )
    _patch_model(monkeypatch, "krea")
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        with pytest.raises(ValueError, match="ambiguous wrapped and bare transformer keys"):
            _load(loader, config)
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_int8_storage_generates_rotated_int8_weights_from_dense_source(family, monkeypatch, tmp_path, caplog):
    path = tmp_path / f"{family}-generated-int8.safetensors"
    settings = MainModelDefaultSettings(weight_storage="int8", cpu_only=True)
    loader_cls, config, keys, _packed_path, _source_expected, _packed_expected = _fixture(
        family, path, settings, source_dtype=torch.bfloat16
    )
    _patch_model(monkeypatch, family)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda *_args: pytest.fail("FP8 compute was probed"))
    loader, _store, _budget = _loader(loader_cls, tmp_path)

    try:
        model = _load(loader, config)
        decision = loader._decision(config, SubModelType.Transformer)
        assert decision.int8_storage
        assert decision.fp8_compute is False
        for source_key, module_path in keys.items():
            module = model.get_submodule(module_path)
            if module_path == _protected_module(family):
                assert isinstance(module, torch.nn.Linear)
                assert module.weight.dtype is torch.bfloat16
                continue

            source_weight = (
                torch.linspace(-1, 1, _ROWS * _COLS).reshape(_ROWS, _COLS) + list(keys).index(source_key)
            ).to(torch.bfloat16)
            expected = quantize_convrot(source_weight.float())
            assert isinstance(module, Int8ConvrotLinear)
            assert module.weight.dtype is torch.int8
            assert module.weight_scale.dtype is torch.float32
            assert module.weight_scale.shape == (_ROWS, 1)
            assert module.convrot is True
            assert module.group_size == 256
            decoded = module._dequantized_weight(torch.device("cpu"), torch.bfloat16)
            torch.testing.assert_close(decoded, expected.dequantized.to(torch.bfloat16), atol=0.06, rtol=0.06)

            input = torch.linspace(-1, 1, _COLS).reshape(1, _COLS).to(torch.bfloat16)
            actual = module(input)
            reference = torch.nn.functional.linear(input, decoded, module.bias)
            torch.testing.assert_close(actual, reference, atol=0.02, rtol=0.02)

        assert "kept 3 of 3 marked int8" in caplog.text and "3 converted from dense weights" in caplog.text
        assert not any(
            module.weight.dtype in {torch.float8_e4m3fn, torch.float8_e5m2}
            for module in model.modules()
            if isinstance(module, torch.nn.Linear)
        )
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
def test_mixed_scaled_source_fallback_admits_before_full_reader(family, storage, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-mixed-{storage}-source.safetensors"
    settings = MainModelDefaultSettings(weight_storage=storage, cpu_only=True)
    loader_cls, config, keys, _packed_path, expected, _packed_expected = _fixture(
        family, path, settings, source_scheme="fp8"
    )
    _patch_model(monkeypatch, family)
    loader, _store, _budget = _loader(loader_cls, tmp_path)
    module = krea2 if family == "krea" else z_image
    events = []
    admit = loader._admit_cold_load
    read = module.load_safetensors_checkpoint

    def observed_admit(*args, **kwargs):
        events.append("admit")
        return admit(*args, **kwargs)

    def observed_read(*args, **kwargs):
        events.append("full-reader")
        return read(*args, **kwargs)

    monkeypatch.setattr(loader, "_admit_cold_load", observed_admit)
    monkeypatch.setattr(module, "load_safetensors_checkpoint", observed_read)

    try:
        model = _load(loader, config)
        assert events[:2] == ["admit", "full-reader"]
        source_key = next(key for key, module_path in keys.items() if module_path != _protected_module(family))
        source_module = model.get_submodule(keys[source_key])
        assert source_module.weight.dtype is torch.float8_e4m3fn
        assert source_module.weight_scale.dtype is torch.float32
        torch.testing.assert_close(source_module.weight.float() * source_module.weight_scale, expected)
    finally:
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("family", list(_CASES))
def test_failed_dense_encoding_leaves_no_cache_entry_and_can_retry(family, monkeypatch, tmp_path):
    path = tmp_path / f"{family}-retry.safetensors"
    settings = MainModelDefaultSettings(weight_storage="nvfp4")
    loader_cls, config, _keys, _packed_path, _source_expected, _packed_expected = _fixture(family, path, settings)
    _patch_model(monkeypatch, family)
    loader, _store, budget = _loader(loader_cls, tmp_path)
    quantize = dense_weights.quantize_dense_to_nvfp4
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

    monkeypatch.setattr(dense_weights, "quantize_dense_to_nvfp4", fail_second_layer)
    try:
        with pytest.raises(RuntimeError, match="injected second-layer failure") as raised:
            _load(loader, config)
        assert raised.value.__cause__ is not None
        assert raised.value.__traceback__ is not None
        assert any(frame.name == "fail_second_layer" for frame in traceback.extract_tb(raised.value.__traceback__))
        assert len(retained) == 2 and all(reference() is None for reference in retained)
        assert loader._ram_cache.cached_model_keys() == set()
        assert budget.total_in_use() == 0

        monkeypatch.setattr(dense_weights, "quantize_dense_to_nvfp4", quantize)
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
        assert capable._cache_key_variant(config, SubModelType.Transformer).startswith("weights-nvfp4-fp8-")
        assert incapable._cache_key_variant(config, SubModelType.Transformer).startswith("weights-nvfp4-no-fp8-")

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
    loader_cls, config, _keys, _packed_path, _source_expected, _packed_expected = _fixture(
        "krea", path, settings, mixed=mixed
    )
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
