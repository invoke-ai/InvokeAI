"""QKV splits keep producer scales intact and dense encodings use each installed projection's range.

Dynamic activation scales are per logical input for FP8 and NVFP4, so another batch row can change the
normalization of a fixed row. Calibrated scales stay fixed. INT8 uses one scale per token instead.
"""

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.quantization import dense_weights
from invokeai.backend.quantization.block_scale_tiles import unblock_scale_grid
from invokeai.backend.quantization.fp8_scaled import _fp8_activation_codes
from invokeai.backend.quantization.nvfp4 import (
    NVFP4Payload,
    dequantize_nvfp4_weight,
    in_comfyui_layout,
    quantize_dense_to_nvfp4,
    split_nvfp4_rows,
)
from invokeai.backend.quantization.nvfp4_matmul import _pack_activation
from tests.fixtures.quantized_payloads import nvfp4_modelopt_tensors, nvfp4_tensors, stored_layout

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
_PROJECTION_NAMES = ("q", "k", "v")


def _published_fused_payloads() -> tuple[NVFP4Payload, NVFP4Payload, torch.Tensor, torch.Tensor]:
    rows, columns = 384, 64
    codes = (torch.arange(rows * columns, dtype=torch.int64).mul(5).add(3).remainder(16)).reshape(rows, columns)
    row_scales = torch.tensor([1.0, 1.25, 1.5, 1.75]).repeat(rows, 1)
    projection_scale = torch.repeat_interleave(torch.tensor([1.0, 2.0, 4.0]), rows // 3)
    block_scales = row_scales * projection_scale[:, None]
    input_scale = torch.tensor(0.25, dtype=torch.float32)
    global_scale = 0.125

    comfy = nvfp4_tensors(
        "qkv", codes.to(torch.uint8), block_scale=stored_layout(block_scales), global_scale=global_scale
    )
    modelopt = nvfp4_modelopt_tensors("qkv", codes.to(torch.uint8), grid=block_scales, global_scale=global_scale)

    comfy_payload = NVFP4Payload(
        comfy["qkv.weight"],
        comfy["qkv.weight_scale"],
        comfy["qkv.weight_scale_2"],
        input_scale=input_scale,
        full_precision_matmul=True,
    )
    modelopt_payload = NVFP4Payload(
        modelopt["qkv.weight"],
        modelopt["qkv.weight_scale"],
        modelopt["qkv.weight_scale_2"],
        modelopt_layout=True,
        input_scale=input_scale,
        full_precision_matmul=True,
    )
    return comfy_payload, modelopt_payload, codes.to(torch.uint8), block_scales


@pytest.mark.parametrize("source_layout", ["comfy", "modelopt"])
def test_published_fused_qkv_split_preserves_shared_scales_and_normalizes_layout(source_layout: str) -> None:
    comfy, modelopt, codes, block_scales = _published_fused_payloads()
    payload = comfy if source_layout == "comfy" else modelopt

    parts = split_nvfp4_rows("qkv", payload, 3)
    normalized = [in_comfyui_layout(part) for part in parts]

    assert [part.out_features for part in normalized] == [128, 128, 128]
    assert [part.modelopt_layout for part in normalized] == [False, False, False]
    assert all(part.input_scale is payload.input_scale for part in normalized)
    assert all(part.weight_scale_2 is payload.weight_scale_2 for part in normalized)
    assert all(part.full_precision_matmul for part in normalized)

    for index, part in enumerate(normalized):
        row_start = index * 128
        row_end = row_start + 128
        expected_weight = (
            _E2M1[codes[row_start:row_end].long()]
            * block_scales[row_start:row_end].repeat_interleave(16, dim=1)
            * 0.125
        )
        decoded = dequantize_nvfp4_weight(part.weight, part.weight_scale, part.weight_scale_2, torch.float32)
        torch.testing.assert_close(decoded, expected_weight, rtol=0, atol=0)

    if source_layout == "modelopt":
        comfy_parts = [in_comfyui_layout(part) for part in split_nvfp4_rows("qkv", comfy, 3)]
        for part, expected in zip(normalized, comfy_parts, strict=True):
            assert torch.equal(part.weight, expected.weight)
            assert torch.equal(part.weight_scale.view(torch.uint8), expected.weight_scale.view(torch.uint8))


def test_published_fused_nvfp4_refuses_a_split_that_cuts_scale_tiles() -> None:
    comfy, _, _, _ = _published_fused_payloads()

    with pytest.raises(ValueError, match="whole 128-row scale tiles"):
        split_nvfp4_rows("qkv", comfy, 2)


def test_dense_fused_qkv_reader_splits_before_projected_nvfp4_encoding(tmp_path) -> None:
    projections = []
    for floor, peak in ((0.25, 1.0), (0.5, 2.0), (1.0, 4.0)):
        weight = torch.full((256, 64), floor, dtype=torch.float32)
        weight[-1, -1] = peak
        projections.append(weight)
    fused = torch.cat(projections)
    path = tmp_path / "dense-qkv.safetensors"
    raw_key = "transformer.layers.0.attention.qkv.weight"
    save_file({raw_key: fused}, path)

    model = torch.nn.Module()
    _add_linears(model, ("q", "k", "v"))

    def split_qkv(state_dict):
        q, k, v = state_dict[raw_key].chunk(3, dim=0)
        prefix = "transformer.layers.0.attention.to_"
        return {f"{prefix}q.weight": q, f"{prefix}k.weight": k, f"{prefix}v.weight": v}

    result = dense_weights.read_dense_weights(
        path,
        model,
        torch.bfloat16,
        storage="nvfp4",
        device=torch.device("cpu"),
        targets=frozenset({"attention"}),
        skip_patterns=(),
        reserve=lambda *_args, **_kwargs: None,
        select=None,
        convert=split_qkv,
    )

    assert result is not None
    payloads = result.nvfp4_payloads
    keys = [f"transformer.layers.0.attention.to_{name}" for name in _PROJECTION_NAMES]
    assert set(payloads) == set(keys)
    projection_scales = [payloads[key].weight_scale_2.item() for key in keys]
    expected_projection_scales = [
        (torch.tensor(peak, dtype=torch.float32) / (6.0 * 448.0)).item() for peak in (1.0, 2.0, 4.0)
    ]
    assert projection_scales == expected_projection_scales
    assert len(set(projection_scales)) == 3

    for key, projection, installed in zip(keys, projections, (payloads[key] for key in keys), strict=True):
        first_chunk = quantize_dense_to_nvfp4(projection, key, row_chunk=128)
        second_chunk = quantize_dense_to_nvfp4(projection, key, row_chunk=256)
        assert torch.equal(first_chunk.weight, second_chunk.weight)
        assert torch.equal(first_chunk.weight_scale.view(torch.uint8), second_chunk.weight_scale.view(torch.uint8))
        torch.testing.assert_close(first_chunk.weight_scale_2, installed.weight_scale_2, rtol=0, atol=0)
        torch.testing.assert_close(first_chunk.weight_scale_2, second_chunk.weight_scale_2, rtol=0, atol=0)

    fused_model = torch.nn.Module()
    _add_linears(fused_model, ("qkv",), rows=fused.shape[0])
    fused_result = dense_weights.read_dense_weights(
        path,
        fused_model,
        torch.bfloat16,
        storage="nvfp4",
        device=torch.device("cpu"),
        targets=frozenset({"attention"}),
        skip_patterns=(),
        reserve=lambda *_args, **_kwargs: None,
        select=None,
        convert=None,
    )

    assert fused_result is not None
    expected_fused_scale = (torch.tensor(4.0, dtype=torch.float32) / (6.0 * 448.0)).item()
    assert (
        fused_result.nvfp4_payloads["transformer.layers.0.attention.qkv"].weight_scale_2.item() == expected_fused_scale
    )


def _add_linears(model: torch.nn.Module, names: tuple[str, ...], *, rows: int = 256, cols: int = 64) -> None:
    parent = model
    for part in ("transformer", "layers", "0", "attention"):
        if not hasattr(parent, part):
            parent.add_module(part, torch.nn.Module())
        parent = getattr(parent, part)
    for name in names:
        parent.add_module(f"to_{name}" if name != "qkv" else name, torch.nn.Linear(cols, rows, bias=False))


def _fixed_activation_row() -> torch.Tensor:
    row = torch.zeros((1, 64), dtype=torch.float32)
    row[0, :16] = torch.tensor([0.11, 0.17, 0.23, 0.31, 0.43, 0.56, 0.72, 0.91, 1.2, 1.7, 2.1, 2.7, 3.1, 4.2, 5.3, 6.7])
    return row


def test_dynamic_fp8_and_nvfp4_activation_scales_follow_the_whole_batch_but_calibrated_scales_do_not() -> None:
    row = _fixed_activation_row()
    larger_row = row * 20
    batch = torch.cat((row, larger_row))

    dynamic_fp8_alone, fp8_scale_alone = _fp8_activation_codes(row, None)
    dynamic_fp8_batch, fp8_scale_batch = _fp8_activation_codes(batch, None)
    expected_fp8_scale_alone = row.abs().amax().clamp_min(1e-12) / 448.0
    expected_fp8_scale_batch = batch.abs().amax().clamp_min(1e-12) / 448.0
    torch.testing.assert_close(fp8_scale_alone, expected_fp8_scale_alone.reshape(1, 1), rtol=0, atol=0)
    torch.testing.assert_close(fp8_scale_batch, expected_fp8_scale_batch.reshape(1, 1), rtol=0, atol=0)
    assert not torch.equal(dynamic_fp8_alone[0].view(torch.uint8), dynamic_fp8_batch[0].view(torch.uint8))

    calibrated = torch.tensor(0.25, dtype=torch.float32)
    fixed_fp8_alone, fixed_fp8_scale_alone = _fp8_activation_codes(row, calibrated)
    fixed_fp8_batch, fixed_fp8_scale_batch = _fp8_activation_codes(batch, calibrated)
    assert torch.equal(fixed_fp8_scale_alone, fixed_fp8_scale_batch)
    assert fixed_fp8_scale_batch.item() == calibrated.item()
    assert torch.equal(fixed_fp8_alone[0].view(torch.uint8), fixed_fp8_batch[0].view(torch.uint8))

    _, dynamic_nvfp4_grid_alone, nvfp4_scale_alone = _pack_activation(row, None)
    _, dynamic_nvfp4_grid_batch, nvfp4_scale_batch = _pack_activation(batch, None)
    expected_nvfp4_scale_alone = row.abs().amax().clamp_min(1e-12) / (6.0 * 448.0)
    expected_nvfp4_scale_batch = batch.abs().amax().clamp_min(1e-12) / (6.0 * 448.0)
    torch.testing.assert_close(nvfp4_scale_alone, expected_nvfp4_scale_alone, rtol=0, atol=0)
    torch.testing.assert_close(nvfp4_scale_batch, expected_nvfp4_scale_batch, rtol=0, atol=0)
    assert not torch.equal(dynamic_nvfp4_grid_alone.view(torch.uint8), dynamic_nvfp4_grid_batch.view(torch.uint8))

    fixed_nvfp4_codes_alone, fixed_nvfp4_grid_alone, nvfp4_calibrated_alone = _pack_activation(row, calibrated)
    fixed_nvfp4_codes_batch, fixed_nvfp4_grid_batch, nvfp4_calibrated_batch = _pack_activation(batch, calibrated)
    assert nvfp4_calibrated_alone.item() == calibrated.item() == nvfp4_calibrated_batch.item()
    assert torch.equal(fixed_nvfp4_codes_alone[0], fixed_nvfp4_codes_batch[0])
    calibrated_grid_alone = unblock_scale_grid(fixed_nvfp4_grid_alone.view(torch.uint8))
    calibrated_grid_batch = unblock_scale_grid(fixed_nvfp4_grid_batch.view(torch.uint8))
    assert torch.equal(calibrated_grid_alone[0], calibrated_grid_batch[0])


def _int8_cuda_unavailable_reason() -> str | None:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return "needs an NVIDIA GPU"
    if torch.cuda.get_device_capability(0) < (8, 0):
        return "needs compute capability 8.0 or newer"
    try:
        import triton  # noqa: F401
    except ImportError:
        return "needs Triton"
    return None


@pytest.mark.slow
@pytest.mark.skipif(_int8_cuda_unavailable_reason() is not None, reason=str(_int8_cuda_unavailable_reason()))
def test_int8_activation_kernel_scales_each_token_independently() -> None:
    from invokeai.backend.quantization.int8_matmul_kernels import quantize_activations

    row = torch.linspace(-3.2, 5.7, 256, device="cuda", dtype=torch.float32).reshape(1, 256)
    batch = torch.cat((row, row * 20.0))

    codes_alone, scales_alone = quantize_activations(row)
    codes_batch, scales_batch = quantize_activations(batch)

    torch.testing.assert_close(scales_alone[0], scales_batch[0], rtol=0, atol=0)
    assert scales_batch[1] > scales_batch[0]
    assert torch.equal(codes_alone[0], codes_batch[0])
