"""Installed storage representations stay independent of the three compute switches."""

import itertools
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules import custom_linear
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_dequantizing_linear import (
    CustomInt8ConvrotLinear,
    CustomNVFP4Linear,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_linear import (
    CustomLinear,
)
from invokeai.backend.quantization import fp8_scaled, int8_convrot, int8_matmul, nvfp4, nvfp4_matmul
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.fp8 import FP8_COMPUTE_DTYPE_ATTR
from tests.backend.model_manager.load.test_nvfp4_dense_loader_integration import _CASES, _load, _loader

_ROWS, _COLS = 128, 256
_STORAGE_TOKENS = ("default", "dense", "fp8_scaled", "int8", "nvfp4", "fp8")
_SWITCHES = tuple(itertools.product((False, True), repeat=3))
_Q_PATH = "layers.0.attention.to_q"


class _WideTinyZImage(torch.nn.Module):
    _skip_layerwise_casting_patterns = ["t_embedder", "cap_embedder"]

    def __init__(self, **_kwargs):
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


def _wide_checkpoint(path, settings):
    loader_cls, config_cls, _model_cls, keys, *_ = _CASES["z_image"]
    source = {
        key: (torch.linspace(-1, 1, _ROWS * _COLS).reshape(_ROWS, _COLS) + index).to(torch.bfloat16)
        for index, key in enumerate(keys)
    }
    save_file(source, str(path))
    config = config_cls.model_construct(
        key=f"weight-storage-{settings.weight_storage}",
        name="tiny-z-image-weight-storage-matrix",
        path=str(path),
        default_settings=settings,
    )
    return loader_cls, config, keys, source


def _storage_expectations(token: str) -> tuple[type[torch.nn.Module], int, int, int]:
    """Expected q-layer type, total model bytes, scale tensor count and scale elements."""
    elements = _ROWS * _COLS
    dense_protected_bytes = elements * torch.bfloat16.itemsize
    if token in ("default", "dense"):
        return CustomLinear, 4 * elements * 2, 0, 0
    if token == "fp8_scaled":
        return CustomLinear, 3 * (elements + 4) + dense_protected_bytes, 3, 3
    if token == "int8":
        return CustomInt8ConvrotLinear, 3 * (elements + _ROWS * 4) + dense_protected_bytes, 3, 3 * _ROWS
    if token == "nvfp4":
        return (
            CustomNVFP4Linear,
            3 * (elements // 2 + elements // 16 + 4) + dense_protected_bytes,
            6,
            3 * (elements // 16 + 1),
        )
    assert token == "fp8"
    return CustomLinear, 3 * elements + dense_protected_bytes, 0, 0


@pytest.mark.parametrize("token", _STORAGE_TOKENS, ids=_STORAGE_TOKENS)
def test_each_storage_token_keeps_its_installed_representation_for_all_compute_switches(token, monkeypatch, tmp_path):
    """Exercise every selector on real loader-installed modules and all 2^3 runtime switch states."""
    import diffusers

    from invokeai.backend.model_manager.load.model_util import calc_module_size

    settings = MainModelDefaultSettings(weight_storage=token, fp8_storage=token == "fp8", cpu_only=True)
    path = tmp_path / f"{token}.safetensors"
    loader_cls, config, keys, source = _wide_checkpoint(path, settings)
    monkeypatch.setattr(diffusers, "ZImageTransformer2DModel", _WideTinyZImage, raising=False)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: True)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args: True)
    loader, _store, _budget = _loader(loader_cls, tmp_path)
    loader._torch_dtype = torch.bfloat16

    native_calls = {"fp8": 0, "int8": 0, "nvfp4": 0}
    decode_calls = {"fp8": 0, "int8": 0, "nvfp4": 0}
    original_scaled_mm = torch._scaled_mm
    original_int8_linear = int8_convrot.int8_linear
    original_nvfp4_linear = nvfp4.nvfp4_native_linear
    original_generated_decode = custom_linear.dequantize_generated_fp8_weight

    def count_scaled_mm(*args, **kwargs):
        native_calls["fp8"] += 1
        return original_scaled_mm(*args, **kwargs)

    def count_int8_linear(*args, **kwargs):
        native_calls["int8"] += 1
        return original_int8_linear(*args, **kwargs)

    def count_nvfp4_linear(*args, **kwargs):
        native_calls["nvfp4"] += 1
        return original_nvfp4_linear(*args, **kwargs)

    def count_generated_decode(*args, **kwargs):
        decode_calls["fp8"] += 1
        return original_generated_decode(*args, **kwargs)

    monkeypatch.setattr(torch, "_scaled_mm", count_scaled_mm)
    monkeypatch.setattr(int8_convrot, "int8_linear", count_int8_linear)
    monkeypatch.setattr(nvfp4, "nvfp4_native_linear", count_nvfp4_linear)
    monkeypatch.setattr(custom_linear, "dequantize_generated_fp8_weight", count_generated_decode)

    try:
        model = _load(loader, config)
        layer = model.get_submodule(_Q_PATH)
        expected_type, expected_model_bytes, expected_scale_tensors, expected_scale_elements = _storage_expectations(
            token
        )
        assert isinstance(layer, expected_type)
        assert calc_module_size(model) == expected_model_bytes
        scales = [
            (name, value) for name, value in model.named_buffers() if name.endswith(("weight_scale", "weight_scale_2"))
        ]
        assert len(scales) == expected_scale_tensors
        assert sum(value.numel() for _name, value in scales) == expected_scale_elements

        source_key = next(key for key, module_path in keys.items() if module_path == _Q_PATH)
        source_weight = source[source_key].float()
        input = torch.linspace(-0.5, 0.5, 2 * _COLS).reshape(2, _COLS)
        if token in ("default", "dense"):
            expected_weight = source_weight
        elif token == "fp8":
            expected_weight = source_weight.to(torch.float8_e4m3fn).float()
            assert model.get_submodule(_Q_PATH).weight.dtype is torch.float8_e4m3fn
            assert getattr(model, FP8_COMPUTE_DTYPE_ATTR, None) is torch.bfloat16
        elif token == "fp8_scaled":
            scale = source_weight.abs().amax() / 448.0
            expected_weight = (source_weight / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
            assert layer.weight.dtype is torch.float8_e4m3fn
            assert layer.weight_scale.dtype is torch.float32 and layer.weight_scale.numel() == 1
            assert getattr(layer, "_fp8_generated", False)
        elif token == "int8":
            expected_weight = int8_convrot.dequantize_convrot_weight(
                layer.weight, layer.weight_scale, layer.convrot, torch.float32, layer.group_size
            )
            assert layer.weight.dtype is torch.int8 and layer.weight_scale.dtype is torch.float32
            assert layer.group_size == 256 and layer.convrot
        else:
            expected_weight = nvfp4.dequantize_nvfp4_weight(
                layer.weight,
                layer.weight_scale.view(torch.float8_e4m3fn),
                layer.weight_scale_2,
                torch.float32,
            )
            assert layer.weight.dtype is torch.uint8
            assert layer.weight_scale.dtype is torch.uint8 and layer.weight_scale_2.dtype is torch.float32

        expected_output = F.linear(input, expected_weight)
        installed_bytes = calc_module_size(model)
        for fp8_on, int8_on, nvfp4_on in _SWITCHES:
            fp8_scaled.set_fp8_matmul_enabled(fp8_on)
            int8_matmul.set_int8_compute_enabled(int8_on)
            nvfp4_matmul.set_nvfp4_compute_enabled(nvfp4_on)
            assert _load(loader, config) is model

            calls_before = native_calls.copy()
            decoded_before = decode_calls.copy()
            dequant_before = None
            if token in ("int8", "nvfp4"):
                original_dequant = layer._dequantized_weight

                def count_dequant(device, dtype, *, _original=original_dequant, _token=token):
                    decode_calls[_token] += 1
                    return _original(device, dtype)

                layer._dequantized_weight = count_dequant
                dequant_before = decode_calls[token]
            try:
                output = layer(input)
            finally:
                if token in ("int8", "nvfp4"):
                    del layer._dequantized_weight
            torch.testing.assert_close(output, expected_output, rtol=0.025, atol=0.015)
            assert calc_module_size(model) == installed_bytes
            assert native_calls == calls_before, (
                f"CPU unexpectedly dispatched native {token} with switches {(fp8_on, int8_on, nvfp4_on)}"
            )
            assert decode_calls["fp8"] == decoded_before["fp8"] + (token == "fp8_scaled")
            if token in ("int8", "nvfp4"):
                assert decode_calls[token] == dequant_before + 1
            if token == "fp8":
                assert layer.weight.dtype is torch.float8_e4m3fn
                assert getattr(layer, "_invokeai_fp8_stored_weights", None) is None

    finally:
        fp8_scaled.set_fp8_matmul_enabled(None)
        int8_matmul.set_int8_compute_enabled(None)
        nvfp4_matmul.set_nvfp4_compute_enabled(None)
        loader._ram_cache.shutdown()


@pytest.mark.parametrize("respect_hint", [True, False], ids=["honor-hint", "ignore-hint"])
def test_scaled_fp8_precision_hint_controls_native_eligibility_setting(monkeypatch, tmp_path, respect_hint):
    """A producer hint is carried to the installed layer and follows the user setting."""
    import diffusers

    from invokeai.backend.model_manager.load.model_util import calc_module_size
    from tests.fixtures.quantized_payloads import quantize_scaled_fp8

    path = tmp_path / "published-scaled-fp8.safetensors"
    loader_cls, config, keys, source = _wide_checkpoint(
        path, MainModelDefaultSettings(weight_storage="default", cpu_only=True)
    )
    hinted_source_key = next(key for key, module_path in keys.items() if module_path == _Q_PATH)
    hinted_path = hinted_source_key.removesuffix(".weight")
    payload = quantize_scaled_fp8(source[hinted_source_key])
    source[hinted_source_key] = payload.codes
    source[f"{hinted_path}.weight_scale"] = payload.scale
    save_file(
        source,
        str(path),
        metadata={
            "_quantization_metadata": json.dumps(
                {
                    "layers": {
                        hinted_path: {
                            "format": "float8_e4m3fn",
                            "full_precision_matrix_mult": True,
                        }
                    }
                }
            )
        },
    )

    monkeypatch.setattr(diffusers, "ZImageTransformer2DModel", _WideTinyZImage, raising=False)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: False)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args: True)
    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", respect_hint)
    loader, _store, _budget = _loader(loader_cls, tmp_path)
    loader._torch_dtype = torch.bfloat16

    try:
        model = _load(loader, config)
        layer = model.get_submodule(_Q_PATH)
        assert isinstance(layer, CustomLinear)
        assert getattr(layer, "_fp8_full_precision_matmul", False) is respect_hint
        assert layer.weight.dtype is torch.float8_e4m3fn and layer.weight_scale.dtype is torch.float32
        expected_bytes = calc_module_size(model)
        fp8_scaled.set_fp8_matmul_enabled(True)
        output = layer(torch.ones((2, _COLS), dtype=torch.float32))
        assert output.shape == (2, _ROWS)
        assert torch.isfinite(output).all()
        assert calc_module_size(model) == expected_bytes
    finally:
        fp8_scaled.set_fp8_matmul_enabled(None)
        fp8_scaled.set_full_precision_hints_respected(None)
        loader._ram_cache.shutdown()
