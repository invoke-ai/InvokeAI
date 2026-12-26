"""The automatic NVFP4 weight encoder: a dense weight in, the packed payload the loaders read out.

No expected value here comes from ``nvfp4.py``. Every byte is held to the independent numpy reference the
project checklist ships as its runnable reference -- ``encode_nv``, ``decode_nv``, ``nearest`` and their
E4M3FN/E2M1 tables, mirrored below -- and the boundary matrix of checklist §4 pins the two decisions a
plausible implementation gets wrong: FP32 division and nearest-even ties. Under FP32 the second value of
``[1, 0.125]`` normalizes to the exact tie 0.75, which resolves up to E2M1 index 2 (byte 0x72); the
checklist notes FP64 division lands below the tie instead (byte 0x71). These two bytes pin the arithmetic
width of the encoder, not just its packing.
"""

import numpy as np
import pytest
import torch

from invokeai.backend.quantization.nvfp4 import (
    NVFP4_BLOCK_SIZE,
    dequantize_nvfp4_weight,
    quantize_dense_to_nvfp4,
)

# --- The checklist's runnable reference, mirrored. Independent of the module under test by construction. ---

# Positive, finite E4M3FN values by byte index. Byte 127 is NaN.
_i = np.arange(127)
_E4 = np.where(_i < 8, _i / 512, (1 + (_i % 8) / 8) * np.exp2((_i >> 3) - 7)).astype(np.float32)
_E2 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)


def _nearest(x: np.ndarray, levels: np.ndarray) -> np.ndarray:
    hi = np.searchsorted(levels, x).clip(1, len(levels) - 1)
    a, b = x - levels[hi - 1], levels[hi] - x
    use_lo = (a < b) | ((a == b) & (hi % 2 == 1))
    return (hi - use_lo.astype(int)).astype(np.uint8)


def _reference_encode(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.float32]:
    x = np.asarray(x, dtype=np.float32)
    m, k = x.shape
    blocks = x.reshape(m, -1, NVFP4_BLOCK_SIZE)
    peak = np.abs(blocks).max(axis=-1)
    g = np.maximum(peak.max() / np.float32(2688), np.finfo(np.float32).tiny)
    scales = _nearest(peak / (np.float32(6) * g), _E4).clip(1, 126)
    norm = np.clip(blocks / (g * _E4[scales])[..., None], -6, 6)
    code = _nearest(np.abs(norm), _E2) | (np.signbit(norm).astype(np.uint8) << 3)
    code = code.reshape(m, k)
    packed = (code[:, ::2] << 4) | code[:, 1::2]
    s = np.pad(scales, ((0, -m % 128), (0, 0)))
    tiled = s.reshape(-1, 4, 32, k // 64, 4).transpose(0, 3, 2, 1, 4)
    return packed, np.ascontiguousarray(tiled).ravel(), g


def _reference_decode(packed: np.ndarray, tiles: np.ndarray, g: float, *, dtype=np.float64) -> np.ndarray:
    m, half_k = packed.shape
    pair = (packed >> 4, packed & 15)
    q = np.stack(pair, axis=-1).reshape(m, -1, NVFP4_BLOCK_SIZE)
    row, col = np.indices(q.shape[:2])
    tile = (row // 128) * (half_k // 32) + col // 4
    index = 512 * tile + 16 * (row % 32) + 4 * ((row // 32) % 4) + col % 4
    values = np.r_[_E2, -_E2][q].astype(dtype)
    grid = _E4[tiles[index]].astype(dtype) * dtype(g)
    return (values * grid[..., None]).reshape(m, -1)


# --- Fixtures ------------------------------------------------------------------------------


def _make_weight(rows: int, cols: int, seed: int, flavor: str, dtype: torch.dtype) -> torch.Tensor:
    """A deterministic matrix per flavor: plain noise, a zero row beside large outliers, tiny values, or zero."""
    torch.manual_seed(seed)
    weight = torch.randn(rows, cols)
    if flavor == "zero_row_and_outliers":
        weight[0] = 0
        weight[5, 7] = 1000.0
        weight[9, :] = -30000.0
    elif flavor == "tiny":
        weight = weight * 1e-6
    elif flavor == "zero":
        weight = torch.zeros(rows, cols)
    return weight.to(dtype)


# --- The acceptance criteria ---------------------------------------------------------------


def test_the_boundary_matrix_encodes_the_fp32_tie_to_scale_byte_0x7e_and_data_byte_0x72() -> None:
    """Checklist §4: a [128, 64] matrix starting with [1, 0.125] and zeros elsewhere. The first block's
    scale code lands on 448 (byte 0x7E), and the second value normalizes to the exact tie 0.75, which
    nearest-even resolves up to index 2: the first packed byte is 6 then 2, 0x72."""
    weight = torch.zeros(128, 64)
    weight[0, 0] = 1.0
    weight[0, 1] = 0.125

    payload = quantize_dense_to_nvfp4(weight, "boundary")

    assert payload.weight[0, 0].item() == 0x72
    assert payload.weight_scale.view(torch.uint8)[0, 0].item() == 0x7E
    assert not payload.weight[0, 1:].any()
    assert not payload.weight[1:].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize(
    ("rows", "cols", "seed", "flavor"),
    [
        (128, 64, 1, "normal"),
        (256, 128, 2, "zero_row_and_outliers"),
        (128, 256, 3, "tiny"),
        (384, 64, 4, "zero"),
    ],
    ids=["normal", "zero_row_and_outliers", "tiny", "all_zero"],
)
def test_the_payload_matches_the_reference_encoder_byte_for_byte(
    rows: int, cols: int, seed: int, flavor: str, dtype: torch.dtype
) -> None:
    weight = _make_weight(rows, cols, seed, flavor, dtype)

    payload = quantize_dense_to_nvfp4(weight, "blocks.0.proj")

    packed, tiles, g = _reference_encode(weight.float().numpy())
    assert payload.weight.dtype is torch.uint8
    assert payload.weight.shape == (rows, cols // 2)
    assert torch.equal(payload.weight, torch.from_numpy(packed))
    assert payload.weight_scale.dtype is torch.float8_e4m3fn
    assert payload.weight_scale.shape == (rows, cols // NVFP4_BLOCK_SIZE)
    assert torch.equal(payload.weight_scale.view(torch.uint8).flatten(), torch.from_numpy(tiles))
    assert payload.weight_scale_2.dtype is torch.float32
    assert payload.weight_scale_2.shape == ()
    assert payload.weight_scale_2.item() == float(g)
    assert not payload.modelopt_layout


def test_round_trip_recovers_the_weight_within_nvfp4_tolerance() -> None:
    """Decode through the reference's independent FP64 decoder and through Invoke's own: both agree with
    the source within the bound the reference itself applies to weight round trips, and the zero row
    stays exactly zero rather than picking up the global scale's residue."""
    torch.manual_seed(7)
    weight = torch.randn(256, 128)
    weight[0] = 0

    payload = quantize_dense_to_nvfp4(weight, "round_trip")

    tiles = payload.weight_scale.view(torch.uint8).flatten().numpy()
    decoded = _reference_decode(payload.weight.numpy(), tiles, payload.weight_scale_2.item())
    original = weight.numpy()
    relative_error = np.linalg.norm(decoded - original) / np.linalg.norm(original)
    assert relative_error < 0.15
    assert np.isfinite(decoded).all()
    assert np.linalg.norm(decoded[0]) == 0
    # Invoke's decoder reads the same payload to the same numbers.
    invoke_decoded = dequantize_nvfp4_weight(
        payload.weight, payload.weight_scale, payload.weight_scale_2, torch.float32
    )
    assert invoke_decoded.shape == (256, 128)
    assert torch.allclose(invoke_decoded, torch.from_numpy(decoded.astype(np.float32)), rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("row_chunk", [1, 7, 32, 128, 256, 1024])
def test_no_byte_of_the_payload_depends_on_the_row_chunk_size(row_chunk: int) -> None:
    """The global scale is the one maximum over the whole layer and every block is rounded on its own, so
    encoding a layer in whole tiles, in one pass, or one row at a time yields the same payload."""
    torch.manual_seed(11)
    weight = torch.randn(256, 128)

    whole = quantize_dense_to_nvfp4(weight, "chunked")
    chunked = quantize_dense_to_nvfp4(weight, "chunked", row_chunk=row_chunk)

    assert torch.equal(chunked.weight, whole.weight)
    assert torch.equal(chunked.weight_scale.view(torch.uint8), whole.weight_scale.view(torch.uint8))
    assert chunked.weight_scale_2.item() == whole.weight_scale_2.item()


@pytest.mark.parametrize("row_chunk", [0, -1])
def test_a_nonpositive_row_chunk_is_refused(row_chunk: int) -> None:
    weight = torch.zeros(128, 64)

    with pytest.raises(ValueError, match="row_chunk"):
        quantize_dense_to_nvfp4(weight, "layer", row_chunk=row_chunk)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "neg_inf"])
def test_a_nonfinite_weight_is_refused_naming_the_layer(bad: float) -> None:
    weight = torch.zeros(128, 64)
    weight[9, 3] = bad

    with pytest.raises(ValueError, match=r"blocks\.2\.mlp"):
        quantize_dense_to_nvfp4(weight, "blocks.2.mlp")


@pytest.mark.parametrize(
    ("rows", "cols"),
    [(127, 64), (255, 64), (128, 32), (128, 96)],
    ids=["rows_not_a_tile_multiple", "rows_over_one_tile", "cols_not_a_block_multiple", "cols_over_one_tile"],
)
def test_a_shape_the_scale_tiles_cannot_address_is_refused_without_padding(rows: int, cols: int) -> None:
    weight = torch.zeros(rows, cols)

    with pytest.raises(ValueError, match=r"blocks\.0\.proj"):
        quantize_dense_to_nvfp4(weight, "blocks.0.proj")


def test_a_weight_that_is_not_a_matrix_is_refused() -> None:
    with pytest.raises(ValueError, match="2-D"):
        quantize_dense_to_nvfp4(torch.zeros(64), "flat")


def test_an_all_zero_layer_encodes_and_decodes_to_all_zeros() -> None:
    weight = torch.zeros(256, 64, dtype=torch.bfloat16)

    payload = quantize_dense_to_nvfp4(weight, "zero")

    decoded = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, torch.float32)
    assert decoded.shape == (256, 64)
    assert not decoded.any()


def test_the_fp16_maximum_layer_decodes_to_finite_fp16_values() -> None:
    """Checklist §4: a matrix filled with 65504 -- the largest finite fp16 value -- must decode to finite
    fp16. The encoder half is already met: the payload below is byte for byte the reference encoder's. What
    overflows today is the decode's fp16 intermediate math: the block-scale grid rounds ``448 * g = 65504 / 6``
    up to 10920 in fp16, and ``6 * 10920`` leaves the finite range -- while the reference's own fp32 decode
    with one final cast recovers 65504 exactly."""
    weight = torch.full((128, 64), 65504.0, dtype=torch.float16)

    payload = quantize_dense_to_nvfp4(weight, "fp16_max")

    packed, tiles, g = _reference_encode(weight.float().numpy())
    assert torch.equal(payload.weight, torch.from_numpy(packed))
    assert torch.equal(payload.weight_scale.view(torch.uint8).flatten(), torch.from_numpy(tiles))
    assert payload.weight_scale_2.item() == float(g)
    decoded = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, torch.float16)
    assert torch.isfinite(decoded).all()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_a_narrow_decode_is_the_fp32_decode_with_one_final_cast(dtype: torch.dtype) -> None:
    """Checklist §4: the decode multiplies the two scales and the E2M1 value in FP32 and casts once at the
    end, so a narrow decode is exactly the FP32 decode cast to it -- no intermediate rounding of the
    scale grid at the narrow width. An ordinary random layer exercises every E2M1 level under a grid
    that is not exact at the narrow width, which is where a per-dtype intermediate diverges."""
    torch.manual_seed(13)
    weight = torch.randn(128, 64)

    payload = quantize_dense_to_nvfp4(weight, "equivalence")

    fp32 = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, torch.float32)
    decoded = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, dtype)

    assert torch.equal(decoded, fp32.to(dtype))


def test_the_fp16_maximum_layer_decodes_to_a_finite_bf16_value() -> None:
    """Checklist §4 at the bf16 width: 65504 decodes finite, and the one final cast lands on the nearest
    bf16 value, 65536.0 -- the FP32 decode's own cast, not a round trip through fp16 intermediates."""
    weight = torch.full((128, 64), 65504.0, dtype=torch.float16)

    payload = quantize_dense_to_nvfp4(weight, "bf16_maximum")

    fp32 = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, torch.float32)
    decoded = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, torch.bfloat16)

    assert torch.isfinite(decoded).all()
    assert torch.equal(decoded, fp32.to(torch.bfloat16))
    assert decoded[0, 0].item() == 65536.0
