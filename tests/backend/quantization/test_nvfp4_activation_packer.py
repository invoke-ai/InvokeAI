"""The activation packer behind the native NVFP4 launch (`nvfp4_matmul._pack_activation`).

No expected value here comes from production code. Every byte is held to the independent numpy
reference the project checklist ships as its runnable reference -- ``encode_nv``, ``nearest`` and
their E4M3FN/E2M1 tables, mirrored below -- the same oracle ``test_nvfp4_encoder.py` pins the weight
encoder against, so the two operands of the native multiply are pinned against the SAME statement of
the packing: Invoke's nibble order (the earlier value in the HIGH nibble), the FP32 global-scale
derivation (or the layer's validated static scale in its place), per-16-block E4M3 scales clipped to
bytes 1..126, nearest-even E2M1 codes with the sign in bit 3, and the cuBLAS tile swizzle.

What only this file pins beyond the weight encoder's coverage: arbitrary row counts (the activation
row count is whatever the forward produced -- data rows pad to the GEMM's 16-row alignment and the
SCALE GRID pads to whole 128-row tiles, and the padding is the packer's contract), the static
activation scale as a replacement for the derivation, and the byte the FP32 tie resolves to.
"""

import numpy as np
import pytest
import torch

from invokeai.backend.quantization.block_scale_tiles import unblock_scale_grid
from invokeai.backend.quantization.nvfp4 import quantize_dense_to_nvfp4
from invokeai.backend.quantization.nvfp4_matmul import _pack_activation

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


def _reference_encode(x: np.ndarray, global_scale: float | None = None) -> tuple[np.ndarray, np.ndarray, np.float32]:
    """``encode_nv`` with the global scale optionally replaced -- a calibrated producer scale takes
    the derivation's place, and the per-block scales still follow peak / (6 g)."""
    x = np.asarray(x, dtype=np.float32)
    m, k = x.shape
    blocks = x.reshape(m, -1, 16)
    peak = np.abs(blocks).max(axis=-1)
    g = (
        np.float32(global_scale)
        if global_scale is not None
        else np.maximum(peak.max() / np.float32(2688), np.finfo(np.float32).tiny)
    )
    scales = _nearest(peak / (np.float32(6) * g), _E4).clip(1, 126)
    norm = np.clip(blocks / (g * _E4[scales])[..., None], -6, 6)
    code = _nearest(np.abs(norm), _E2) | (np.signbit(norm).astype(np.uint8) << 3)
    code = code.reshape(m, k)
    packed = (code[:, ::2] << 4) | code[:, 1::2]
    s = np.pad(scales, ((0, -m % 128), (0, 0)))
    tiled = s.reshape(-1, 4, 32, k // 64, 4).transpose(0, 3, 2, 1, 4)
    return packed, np.ascontiguousarray(tiled).ravel(), g


def _make_activation(rows: int, cols: int, seed: int, flavor: str, dtype: torch.dtype) -> torch.Tensor:
    """A deterministic matrix per flavor, mirroring the weight encoder's test flavors."""
    torch.manual_seed(seed)
    x = torch.randn(rows, cols)
    if flavor == "zero_row_and_outliers":
        x[0] = 0
        x[5 % rows, 7 % cols] = 1000.0
        if rows > 9:
            x[9] = -30000.0
    elif flavor == "tiny":
        x = x * 1e-6
    elif flavor == "zero":
        x = torch.zeros(rows, cols)
    elif flavor == "negative_zero":
        x = torch.where(x > 0, x, -0.0 * torch.ones_like(x))
    return x.to(dtype)


# --- The acceptance criteria ---------------------------------------------------------------


def test_the_boundary_matrix_encodes_the_fp32_tie_to_scale_byte_0x7e_and_data_byte_0x72() -> None:
    """The checklist's boundary case, on the activation side: a [128, 64] input starting with
    [1, 0.125] and zeros elsewhere. The first block's scale code lands on 448 (byte 0x7E), and the
    second value normalizes to the exact tie 0.75, which nearest-even resolves up to E2M1 index 2:
    the first packed byte is 6 then 2, 0x72. Under FP32 -- the arithmetic width is pinned here too."""
    x = torch.zeros(128, 64)
    x[0, 0] = 1.0
    x[0, 1] = 0.125

    packed, grid, g = _pack_activation(x, None)

    assert packed[0, 0].item() == 0x72
    assert grid.view(torch.uint8)[0, 0].item() == 0x7E
    assert not packed[0, 1:].any()
    assert not packed[1:].any()
    assert g.item() == float(_reference_encode(x.numpy())[2])  # the same fp32 derivation, bit for bit


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize(
    ("rows", "cols", "seed", "flavor"),
    [
        (128, 64, 1, "normal"),
        (256, 128, 2, "zero_row_and_outliers"),
        (128, 256, 3, "tiny"),
        (64, 64, 4, "zero"),
        (128, 64, 5, "negative_zero"),
    ],
    ids=["normal", "zero_row_and_outliers", "tiny", "all_zero", "negative_zero"],
)
def test_the_payload_matches_the_reference_encoder_byte_for_byte(
    rows: int, cols: int, seed: int, flavor: str, dtype: torch.dtype
) -> None:
    """Whole payloads -- data bytes, tiled scale-grid bytes, global scale -- against the oracle."""
    x = _make_activation(rows, cols, seed, flavor, dtype)

    packed, grid, g = _pack_activation(x, None)

    ref_packed, ref_tiles, ref_g = _reference_encode(x.float().numpy())
    assert packed.dtype is torch.uint8
    assert torch.equal(packed, torch.from_numpy(ref_packed))
    assert torch.equal(grid, torch.from_numpy(ref_tiles.reshape(grid.shape)))
    assert g.dtype is torch.float32 and g.numel() == 1
    assert g.item() == float(ref_g)


def test_the_earlier_value_lands_in_the_high_nibble() -> None:
    """The packing detail (checklist line 229): Invoke stores the earlier value in the HIGH nibble,
    so the activation must be packed in the same order as the stored weights. The codes are worked
    out independently of the oracle: a static global scale of 0.25 with a block peak of 6.0 rounds
    peak / (6 g) = 4.0 -- exactly E4M3FN byte 72 -- so the block's effective scale is 1.0 and the
    values normalize to themselves: 6.0 -> E2M1 index 7, 3.0 -> index 5, the sign in bit 3. The
    earlier value of each pair is the high nibble: (7 << 4) | 5 and (15 << 4) | 13 -- a one-sided
    swap against the weights' order would land the later value in the high nibble instead."""
    x = torch.zeros(2, 64)
    x[0, :2] = torch.tensor([6.0, 3.0])
    x[1, :2] = torch.tensor([-6.0, -3.0])

    packed, _, _ = _pack_activation(x, torch.tensor(0.25, dtype=torch.float32))

    assert packed[0, 0].item() == (7 << 4) | 5  # earlier value 6.0 (code 7) in the high nibble
    assert packed[1, 0].item() == (15 << 4) | 13  # earlier value -6.0 (code 15) in the high nibble
    assert not packed[:, 1:].any()  # the rest of every row is zero codes


@pytest.mark.parametrize("rows", [1, 31, 128, 129, 255], ids=["1", "31", "128", "129", "255"])
def test_an_arbitrary_row_count_pads_the_scale_grid_and_the_data_rows(rows: int) -> None:
    """The scale grid pads to whole 128-row tiles (the reference pads scale rows to a multiple of
    128; block_scale_grid refuses unaligned grids), and the data rows pad to the GEMM's 16-row
    alignment. The padded grid rows are zero bytes; the padded data rows pack to zero codes; the
    real rows are untouched by the padding."""
    torch.manual_seed(13)
    x = torch.randn(rows, 64)

    packed, grid, g = _pack_activation(x, None)

    scale_rows = -(-rows // 128) * 128
    data_rows = -(-rows // 16) * 16
    assert grid.shape == (scale_rows, 4)  # K = 64 -> 4 blocks per row
    assert packed.shape == (data_rows, 32)
    ref_packed, ref_tiles, ref_g = _reference_encode(x.numpy())
    assert torch.equal(packed[:rows], torch.from_numpy(ref_packed))
    assert torch.equal(grid, torch.from_numpy(ref_tiles.reshape(grid.shape)))
    assert g.item() == float(ref_g)
    # The padding itself: whole grid rows past the input are byte 0; data rows past it are zero codes.
    assert not unblock_scale_grid(grid)[rows:].any()
    assert not packed[rows:].any()


@pytest.mark.parametrize(
    ("static_scale", "seed"),
    [(0.05, 1), (2.0, 2), (1e-38, 3)],
    ids=["below-the-peak", "above-the-peak", "fp32-tiny"],
)
def test_a_static_input_scale_replaces_the_derivation_and_the_blocks_follow_it(static_scale: float, seed: int) -> None:
    """A captured producer scale takes the derivation's place as the global scale; the per-block
    scales still round peak / (6 g) to E4M3FN. A tiny static scale saturates the blocks (norm
    clamps at +-6); a large one shrinks them. The oracle sees the same g override."""
    torch.manual_seed(seed)
    x = torch.randn(128, 64)
    scale = torch.tensor(static_scale, dtype=torch.float32)

    packed, grid, g = _pack_activation(x, scale)

    ref_packed, ref_tiles, ref_g = _reference_encode(x.numpy(), global_scale=static_scale)
    assert torch.equal(packed, torch.from_numpy(ref_packed))
    assert torch.equal(grid, torch.from_numpy(ref_tiles.reshape(grid.shape)))
    assert torch.equal(g, scale)  # the static scale IS the global scale, not a derivation of it
    assert float(ref_g) == float(np.float32(static_scale))


def test_an_all_zero_activation_encodes_to_zero_codes_and_the_fp32_tiny_global_scale() -> None:
    """Zero input: every block's peak is 0, the derived global floors at fp32 tiny, and the block
    scale code floors at 1 (the clip keeps byte 0 -- a zero multiplier -- out of the grid). The
    codes are all zero either way."""
    x = torch.zeros(16, 64)

    packed, grid, g = _pack_activation(x, None)

    assert not packed.any()
    assert g.item() == torch.finfo(torch.float32).tiny
    row_major = unblock_scale_grid(grid)  # the tile swizzle must not be restated here: unblock owns it
    assert (row_major[:16] == 1).all()  # the real rows' block codes floor at 1 (byte 0 is a zero multiplier)
    assert not row_major[16:].any()  # the grid's padding rows are zero bytes


def test_the_packer_leaves_its_input_untouched() -> None:
    """The packer reads the activation; it never writes to it (no in-place cast, no padding in
    place)."""
    torch.manual_seed(14)
    x = torch.randn(32, 64, dtype=torch.bfloat16)
    before = x.clone()

    _pack_activation(x, None)

    assert torch.equal(x, before)


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA for device scalar-division rounding")
def test_cuda_global_scale_division_matches_fp32_reference_for_activation_and_weight() -> None:
    """CUDA scalar division must preserve the FP32 reference's global scale and resulting bytes."""
    x = torch.zeros(128, 64, dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 312
    x[1, 16] = 234
    expected_data, expected_grid, expected_g = _reference_encode(x.cpu().float().numpy())

    activation_data, activation_grid, activation_g = _pack_activation(x, None)
    weight = quantize_dense_to_nvfp4(x, "cuda_rounding")

    assert torch.equal(activation_data.cpu(), torch.from_numpy(expected_data))
    assert torch.equal(activation_grid.cpu(), torch.from_numpy(expected_grid.reshape(128, 4)))
    assert activation_g.cpu().item() == float(expected_g)
    assert torch.equal(weight.weight.cpu(), torch.from_numpy(expected_data))
    assert torch.equal(
        weight.weight_scale.view(torch.uint8).cpu(),
        torch.from_numpy(expected_grid.reshape(128, 4)),
    )
    assert weight.weight_scale_2.cpu().item() == float(expected_g)
