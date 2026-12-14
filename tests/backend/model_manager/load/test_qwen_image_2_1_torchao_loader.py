"""Qwen-Image-2.1's single-file loader reads unsloth's torchao FP8 build as a ComfyUI scaled-fp8 checkpoint, and
ComfyUI's int8 build as int8.

The file stores each quantized Linear as `<layer>._weight_qdata` plus a `[out, 1]` scale. What these tests pin is the
end state of the module: the layer keeps its fp8 codes with a flat per-row scale when something uses fp8, and is folded
to exactly `codes * scale` when nothing does.
"""

from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_QwenImage21_Config
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.model_loaders import qwen_image_2_1
from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21CheckpointModel
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.quantization import single_file_checkpoint
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from tests.fixtures.loader_seams import Seam, prepare
from tests.fixtures.quantized_payloads import comfy_quant_marker
from tests.fixtures.safetensors_files import (
    needs_mapping_that_shows_file_writes,
    record_reads,
    tensors_reading_the_file,
)

FP8 = torch.float8_e4m3fn


class _TinyTransformer(torch.nn.Module):
    """The module paths of the released model that matter here, at toy width: a quantized attention Linear, the
    `norm_out.linear` that matches the `norm` skip pattern, and a dense input projection."""

    _skip_layerwise_casting_patterns = ["norm"]

    def __init__(self) -> None:
        super().__init__()
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.to_q = torch.nn.Linear(16, 32)
        block.img_mlp = torch.nn.Module()
        block.img_mlp.gate_layer = torch.nn.Linear(16, 32)
        block.img_mlp.proj = torch.nn.Linear(16, 32)
        self.transformer_blocks = torch.nn.ModuleList([block])
        self.norm_out = torch.nn.Module()
        self.norm_out.linear = torch.nn.Linear(16, 32)
        self.img_in = torch.nn.Linear(16, 32)


SEAM = Seam(
    loader=QwenImage21CheckpointModel,
    module=qwen_image_2_1,
    entry="_load_model",
    compute_dtype=torch.bfloat16,
    patches_device=True,
)

CHECKPOINT = "Qwen-Image-2.1-FP8.safetensors"
QUANTIZED = ("transformer_blocks.0.attn.to_q", "norm_out.linear")
# ComfyUI-layout fused projection, gate rows first; the loader splits it into `gate_layer` and `proj`.
FUSED = "transformer_blocks.0.img_mlp.gate_up"


def _checkpoint() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The file's tensors, its codes and its per-row scales, keyed by layer path."""
    torch.manual_seed(0)
    state_dict: dict[str, torch.Tensor] = {
        # Already in the compute dtype, so the cast leaves them as they are.
        "img_in.weight": torch.randn(32, 16).to(torch.bfloat16),
        "img_in.bias": torch.randn(32).to(torch.bfloat16),
    }
    codes: dict[str, torch.Tensor] = {}
    scales: dict[str, torch.Tensor] = {}
    for path in QUANTIZED:
        codes[path] = (torch.randn(32, 16) * 40).to(FP8)
        scales[path] = torch.rand(32, 1) + 0.5
        state_dict[f"{path}._weight_qdata"] = codes[path]
        state_dict[f"{path}._weight_scale"] = scales[path]
        state_dict[f"{path}.bias"] = torch.randn(32)
    codes[FUSED] = (torch.randn(64, 16) * 40).to(FP8)
    scales[FUSED] = torch.rand(64, 1) + 0.5
    state_dict[f"{FUSED}._weight_qdata"] = codes[FUSED]
    state_dict[f"{FUSED}._weight_scale"] = scales[FUSED]
    state_dict[f"{FUSED}.bias"] = torch.randn(64)
    return {f"model.diffusion_model.{key}": value for key, value in state_dict.items()}, codes, scales


def _load(
    monkeypatch: pytest.MonkeyPatch, tmp_path, *, keep_fp8: bool, make_room=None
) -> tuple[torch.nn.Module, dict[str, torch.Tensor], object, object]:
    """The model, tensors read from the real file, and the loader seam record."""
    state_dict, _, _ = _checkpoint()
    checkpoint = tmp_path / CHECKPOINT
    safetensors.torch.save_file(state_dict, checkpoint)
    read_log = record_reads(monkeypatch)
    config = Main_Checkpoint_QwenImage21_Config.model_construct(
        path=str(checkpoint), name="qwen21", default_settings=MainModelDefaultSettings(fp8_storage=False)
    )

    def install(patch: pytest.MonkeyPatch) -> None:
        patch.setattr(load_default, "should_keep_fp8_weights", lambda _device: keep_fp8)
        patch.setattr(qwen_image_2_1, "_build_transformer", lambda _sd: _TinyTransformer())

    run = prepare(SEAM, monkeypatch, metadata=None, geometry=install)
    if make_room is not None:
        run.loader._ram_cache.make_room = make_room
    return run.load(config, SubModelType.Transformer), read_log.tensors, run, read_log


def test_the_fp8_layers_stay_quantized_with_a_flat_per_row_scale(monkeypatch, tmp_path) -> None:
    model, _, _, _ = _load(monkeypatch, tmp_path, keep_fp8=True)
    _, codes, scales = _checkpoint()

    layer = model.transformer_blocks[0].attn.to_q
    assert layer.weight.dtype is FP8
    assert torch.equal(layer.weight.view(torch.uint8), codes["transformer_blocks.0.attn.to_q"].view(torch.uint8))
    assert layer.weight_scale.shape == (32,)
    assert torch.equal(layer.weight_scale, scales["transformer_blocks.0.attn.to_q"].reshape(-1))
    # The fused projection is split after the translation: each half keeps its rows' codes and scales.
    mlp = model.transformer_blocks[0].img_mlp
    for half, rows in ((mlp.gate_layer, slice(0, 32)), (mlp.proj, slice(32, 64))):
        assert half.weight.dtype is FP8
        assert torch.equal(half.weight.view(torch.uint8), codes[FUSED][rows].view(torch.uint8))
        assert half.weight_scale.shape == (32,)
        assert torch.equal(half.weight_scale, scales[FUSED][rows].reshape(-1))
    # `norm_out.linear` matches the `norm` skip pattern, so it is folded with its scale rather than kept.
    assert model.norm_out.linear.weight.dtype is torch.bfloat16
    assert model.img_in.weight.dtype is torch.bfloat16


@pytest.mark.parametrize("keep_fp8", [True, False])
def test_a_folded_layer_is_exactly_the_codes_times_the_scale(monkeypatch, tmp_path, keep_fp8: bool) -> None:
    model, _, _, _ = _load(monkeypatch, tmp_path, keep_fp8=keep_fp8)
    _, codes, scales = _checkpoint()

    folded = codes["norm_out.linear"].float() * scales["norm_out.linear"]
    assert torch.equal(model.norm_out.linear.weight, folded.to(torch.bfloat16))
    if not keep_fp8:
        assert model.transformer_blocks[0].attn.to_q.weight.dtype is torch.bfloat16


PREFIX = "model.diffusion_model."


@needs_mapping_that_shows_file_writes
@pytest.mark.parametrize("keep_fp8", [False, True], ids=["folded", "kept"])
def test_no_parameter_reads_the_file_after_the_load(monkeypatch, tmp_path, keep_fp8: bool) -> None:
    """A loaded parameter must not pin the checkpoint mapping outside cache accounting."""
    model, _, run, read_log = _load(monkeypatch, tmp_path, keep_fp8=keep_fp8)

    assert read_log.backends == ["pread"]
    assert run.reservation_kwargs[-1]["source_tensors_mapped"] is False
    assert tensors_reading_the_file(model, tmp_path / CHECKPOINT) == []


def test_a_pread_fp8_load_fits_a_32k_host_admission(monkeypatch, tmp_path) -> None:
    requested: list[int] = []

    def admit(_reserved: int, *, host_bytes_needed: int = 0) -> object:
        requested.append(host_bytes_needed)
        if host_bytes_needed > 32 * 1024:
            raise AssertionError(f"pread FP8 load requested {host_bytes_needed} host bytes")
        return object()

    _model, _loaded, run, read_log = _load(monkeypatch, tmp_path, keep_fp8=False, make_room=admit)

    assert read_log.backends == ["pread"]
    # The conversion peak is seven BF16 copies of one 32x16 fixture output.
    expected_host_bytes = 7 * _TinyTransformer().img_in.weight.numel() * torch.bfloat16.itemsize
    assert requested == [expected_host_bytes]
    assert run.reservation_kwargs[-1]["source_tensors_mapped"] is False


def test_mxfp8_decode_admission_precedes_scale_extraction(monkeypatch, tmp_path) -> None:
    """The decoder's host estimate must be admitted before extraction expands a compact scale grid."""
    requested: list[tuple[int, int]] = []

    def admit(reserved: int, *, host_bytes_needed: int = 0):
        requested.append((reserved, host_bytes_needed))
        return SimpleNamespace(ram_headroom_satisfied=False)

    extracted = False
    original_extract = single_file_checkpoint.extract_fp8_scaled_layers

    def observe_extract(*args, **kwargs):
        nonlocal extracted
        extracted = True
        return original_extract(*args, **kwargs)

    monkeypatch.setattr(
        "invokeai.backend.quantization.fp8_scaled.fp8_scale_extraction_host_bytes", lambda _sd, _hints: 1234
    )
    monkeypatch.setattr(single_file_checkpoint, "extract_fp8_scaled_layers", observe_extract)

    with pytest.raises(MemoryError, match="Insufficient host memory"):
        _load(monkeypatch, tmp_path, keep_fp8=False, make_room=admit)

    assert requested == [(0, 1234)]
    assert extracted is False


def test_a_kept_fp8_load_does_not_copy_the_codes(monkeypatch, tmp_path) -> None:
    model, loaded, _, _ = _load(monkeypatch, tmp_path, keep_fp8=True)

    codes = model.transformer_blocks[0].attn.to_q.weight
    assert codes.data_ptr() == loaded[PREFIX + "transformer_blocks.0.attn.to_q._weight_qdata"].data_ptr()


def test_an_int8_build_keeps_each_half_of_its_fused_projection_int8_and_is_not_offered_to_fp8_storage(
    monkeypatch, tmp_path
) -> None:
    """The fused `gate_up` is split with its per-row scale before the int8 layers are read, so each half becomes an
    `Int8ConvrotLinear` holding its own rows. An int8 build is already one byte per quantized weight: the FP8
    Storage pass is not offered it even when the model asks for FP8 Storage."""
    torch.manual_seed(1)
    codes = torch.randint(-127, 128, (64, 16), dtype=torch.int8)
    scale = torch.rand(64, 1) * 0.01 + 0.005
    bias = torch.randn(64)
    state_dict = {
        f"{FUSED}.weight": codes,
        f"{FUSED}.weight_scale": scale,
        f"{FUSED}.bias": bias,
        f"{FUSED}.comfy_quant": comfy_quant_marker({"format": "int8_tensorwise"}),
    }
    for path in ("transformer_blocks.0.attn.to_q", "norm_out.linear", "img_in"):
        state_dict[f"{path}.weight"] = torch.randn(32, 16).to(torch.bfloat16)
        state_dict[f"{path}.bias"] = torch.randn(32).to(torch.bfloat16)
    checkpoint = tmp_path / "Qwen-Image-2.1-int8.safetensors"
    safetensors.torch.save_file({PREFIX + key: value for key, value in state_dict.items()}, checkpoint)
    config = Main_Checkpoint_QwenImage21_Config.model_construct(
        path=str(checkpoint),
        name="qwen21_int8",
        default_settings=MainModelDefaultSettings(fp8_storage=True),
    )

    def install(patch: pytest.MonkeyPatch) -> None:
        patch.setattr(load_default, "should_keep_fp8_weights", lambda _device: False)
        patch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args: True)
        patch.setattr(qwen_image_2_1, "_build_transformer", lambda _sd: _TinyTransformer())

    run = prepare(SEAM, monkeypatch, metadata=None, geometry=install)

    model = run.load(config, SubModelType.Transformer)

    mlp = model.transformer_blocks[0].img_mlp
    for half, rows in ((mlp.gate_layer, slice(0, 32)), (mlp.proj, slice(32, 64))):
        assert isinstance(half, Int8ConvrotLinear)
        assert torch.equal(half.weight, codes[rows])
        # A float32 activation: torch's CPU bf16 GEMM faults on part of the windows runner fleet.
        x = torch.randn(3, 16)
        reference = codes[rows].float() * scale[rows]
        expected = torch.nn.functional.linear(x, reference, bias[rows].to(torch.bfloat16).float())
        torch.testing.assert_close(half(x), expected, rtol=1e-4, atol=1e-4)
    assert run.casting_calls == 0
    # The int8 codes at one byte, their fp32 per-row scales, and every other tensor at the bf16 compute width.
    dense = 3 * (32 * 16 + 32) + 64
    assert run.reserved == [64 * 16 + 64 * 4 + dense * 2]
