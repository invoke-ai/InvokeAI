"""Fused Triton activation packing for native NVFP4 matmuls.

This module imports Triton at definition time and is loaded only by the NVFP4 matmul policy after its lazy
availability check. The eager packer remains the reference and fallback.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _e4m3_value(index):
    subnormal = index.to(tl.float32) * (1.0 / 512.0)
    exponent = (index // 8 + 120).to(tl.int32)
    fraction = (index % 8) << 20
    normal = ((exponent << 23) | fraction).to(tl.float32, bitcast=True)
    return tl.where(index < 8, subnormal, normal)


@triton.jit
def _nearest_e4m3_index(value):
    """Nearest positive finite E4M3FN byte, with the eager encoder's ties-to-even rule."""
    lo = tl.full(value.shape, 0, tl.int32)
    hi = tl.full(value.shape, 127, tl.int32)
    for _ in range(7):
        middle = (lo + hi) // 2
        below = _e4m3_value(middle) <= value
        lo = tl.where(below, middle, lo)
        hi = tl.where(below, hi, middle)
    low_value = _e4m3_value(lo)
    high_value = _e4m3_value(hi)
    low_distance = value - low_value
    high_distance = high_value - value
    use_low = (low_distance < high_distance) | ((low_distance == high_distance) & ((hi & 1) == 1))
    return tl.where(value >= 448.0, 126, tl.where(use_low, lo, hi))


@triton.jit
def _nearest_e2m1_index(value):
    """Nearest positive E2M1 magnitude index, with half-way values going to an even index."""
    return tl.where(
        value <= 0.25,
        0,
        tl.where(
            value < 0.75,
            1,
            tl.where(
                value <= 1.25,
                2,
                tl.where(
                    value < 1.75, 3, tl.where(value <= 2.5, 4, tl.where(value < 3.5, 5, tl.where(value <= 5.0, 6, 7)))
                ),
            ),
        ),
    )


@triton.jit
def _pack_activation_kernel(
    X, PACKED, GRID, GLOBAL_SCALE, M, K, BLOCKS, DATA_ROWS, BLOCK_GROUPS, BLOCKS_PER_PROGRAM: tl.constexpr
):
    program = tl.program_id(0)
    row = program // BLOCK_GROUPS
    block_offsets = (program % BLOCK_GROUPS) * BLOCKS_PER_PROGRAM + tl.arange(0, BLOCKS_PER_PROGRAM)
    lanes = tl.arange(0, 16)
    valid_row = row < M
    valid_blocks = block_offsets < BLOCKS
    row64 = row.to(tl.int64)
    block64 = block_offsets.to(tl.int64)
    x_offset = row64 * K + block64[:, None] * 16 + lanes[None, :]
    values = tl.load(X + x_offset, mask=valid_row & valid_blocks[:, None], other=0.0).to(tl.float32)
    peak = tl.max(tl.abs(values), axis=1)

    global_scale = tl.load(GLOBAL_SCALE)
    block_scale = 6.0 * global_scale
    scale_value = tl.div_rn(peak, block_scale)
    scale_code = tl.minimum(tl.maximum(_nearest_e4m3_index(scale_value), 1), 126)
    scale = _e4m3_value(scale_code)
    effective = tl.where(valid_row, global_scale * scale, 1.0)

    normalized = tl.div_rn(values, effective[:, None])
    normalized = tl.where(normalized > 6.0, 6.0, tl.where(normalized < -6.0, -6.0, normalized))
    magnitude_code = _nearest_e2m1_index(tl.abs(normalized))
    sign = ((normalized.to(tl.int32, bitcast=True) >> 31) & 1) << 3
    codes = magnitude_code | sign

    pairs = tl.arange(0, 8)
    pair_indices = tl.broadcast_to(pairs[None, :], (BLOCKS_PER_PROGRAM, 8))
    high = tl.gather(codes, pair_indices * 2, axis=1)
    low = tl.gather(codes, pair_indices * 2 + 1, axis=1)
    packed = tl.where(valid_row, (high << 4) | low, 0).to(tl.uint8)
    packed_offset = row64 * (K // 2) + block64[:, None] * 8 + pairs[None, :]
    tl.store(PACKED + packed_offset, packed, mask=valid_blocks[:, None] & (row < DATA_ROWS))

    padded_code = tl.where(valid_row, scale_code, 0).to(tl.uint8)
    grid_offset = (
        (row64 // 128) * BLOCKS * 128
        + (block64 // 4) * 512
        + (row64 % 32) * 16
        + ((row64 % 128) // 32) * 4
        + (block64 % 4)
    )
    tl.store(GRID + grid_offset, padded_code, mask=valid_blocks)


def fused_activation(
    x: torch.Tensor, input_scale: torch.Tensor | None = None, *, source_checked: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack contiguous CUDA ``[M, K]`` activations into ``(packed bytes, tiled scale grid, global scale)``.

    Dynamic ``g`` is reduced once across the complete input using its native dtype extrema, then converted to FP32.
    The block pass reads input elements directly as FP32 registers and writes both packed values and the cuBLAS scale
    swizzle. A static ``input_scale`` is expected to have passed the caller's global-scale guard and to be a valid
    on-device FP32 scalar. Static-scale calls also reject nonfinite input values, matching the eager packer.
    """
    if x.ndim != 2 or not x.is_contiguous():
        raise ValueError("expected a contiguous 2-D activation")
    if x.device.type != "cuda" or torch.version.hip is not None:
        raise ValueError("fused NVFP4 activation packing requires an NVIDIA CUDA tensor")
    if x.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"expected a float16 or bfloat16 activation, got {x.dtype}")
    if x.is_neg():
        raise ValueError("activation must not be a lazy negative view")
    rows, cols = x.shape
    if rows < 1 or cols < 1 or cols % 64:
        raise ValueError(f"expected a nonempty activation with K a multiple of 64, got {tuple(x.shape)}")
    if input_scale is not None:
        if input_scale.device != x.device or input_scale.dtype is not torch.float32 or input_scale.numel() != 1:
            raise ValueError("input_scale must be an on-device FP32 scalar")
        if input_scale.is_neg():
            raise ValueError("input_scale must not be a lazy negative view")

    data_rows = triton.cdiv(rows, 16) * 16
    grid_rows = triton.cdiv(rows, 128) * 128
    blocks = cols // 16
    blocks_per_program = 16
    block_groups = triton.cdiv(blocks, blocks_per_program)
    with torch.no_grad(), torch.cuda.device(x.device):
        if input_scale is None or not source_checked:
            minimum, maximum = torch.aminmax(x)
        if (
            input_scale is not None
            and not source_checked
            and not (torch.isfinite(minimum) & torch.isfinite(maximum)).item()
        ):
            raise ValueError("nvfp4 activation values must be finite when using a static input_scale")
        if input_scale is None:
            from invokeai.backend.quantization.nvfp4 import _e4m3_values_on, _nvfp4_global_scale

            peak = torch.maximum(minimum.float().abs(), maximum.float().abs())
            e4 = _e4m3_values_on(x.device).flatten()[:127]
            global_scale = _nvfp4_global_scale(peak, e4)
        else:
            global_scale = input_scale

        packed = torch.empty((data_rows, cols // 2), dtype=torch.uint8, device=x.device)
        grid = torch.empty((grid_rows, blocks), dtype=torch.uint8, device=x.device)
        _pack_activation_kernel[(grid_rows * block_groups,)](
            x,
            packed,
            grid,
            global_scale,
            rows,
            cols,
            blocks,
            data_rows,
            block_groups,
            blocks_per_program,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return packed, grid, global_scale
