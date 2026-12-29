"""Triton scale validation and activation packing for native NVFP4 matmuls.

This module imports Triton at definition time and is loaded only by the NVFP4 matmul policy after its lazy
availability check. The eager packer remains the reference and fallback.
"""

import torch
import triton
import triton.language as tl

_FP32_TINY = 1.1754943508222875e-38
_FP32_MAX = 3.4028234663852886e38


@triton.jit
def _source_finite(minimum, maximum, FP32_MAX: tl.constexpr):
    return (minimum == minimum) & (maximum == maximum) & (tl.abs(minimum) <= FP32_MAX) & (tl.abs(maximum) <= FP32_MAX)


@triton.jit
def _dynamic_scale(minimum, maximum, FP32_TINY: tl.constexpr, FP32_MAX: tl.constexpr):
    source_finite = _source_finite(minimum, maximum, FP32_MAX)
    peak = tl.maximum(tl.abs(minimum), tl.abs(maximum))
    return tl.maximum(tl.div_rn(peak, 2688.0), FP32_TINY), source_finite


@triton.jit
def _common_scale_status(
    global_scale,
    source_finite,
    DYNAMIC: tl.constexpr,
    FP32_MAX: tl.constexpr,
):
    valid_activation_scale = (global_scale > 0.0) & (global_scale == global_scale) & (tl.abs(global_scale) <= FP32_MAX)
    status = (~valid_activation_scale).to(tl.int32)
    if DYNAMIC:
        status = status | ((~source_finite).to(tl.int32))
    else:
        status = status | ((~source_finite).to(tl.int32) << 3)
    return status


@triton.jit
def _factor_status(global_scale, weight_scale_2, FP32_TINY: tl.constexpr, FP32_MAX: tl.constexpr):
    product = global_scale * weight_scale_2
    valid_weight_scale = (
        (weight_scale_2 > 0.0) & (weight_scale_2 == weight_scale_2) & (tl.abs(weight_scale_2) <= FP32_MAX)
    )
    valid_product = (product == product) & (tl.abs(product) <= FP32_MAX) & (tl.abs(product) >= FP32_TINY)
    return ((~valid_weight_scale).to(tl.int32) << 1) | ((~valid_product).to(tl.int32) << 2)


@triton.jit
def _scale_status(
    global_scale, weight_scale_2, source_finite, DYNAMIC: tl.constexpr, FP32_TINY: tl.constexpr, FP32_MAX: tl.constexpr
):
    return _common_scale_status(global_scale, source_finite, DYNAMIC, FP32_MAX) | _factor_status(
        global_scale, weight_scale_2, FP32_TINY, FP32_MAX
    )


@triton.jit
def _scale_and_check_kernel(
    MINIMUM,
    MAXIMUM,
    INPUT_SCALE,
    WEIGHT_SCALE_2,
    GLOBAL_SCALE,
    STATUS,
    DYNAMIC: tl.constexpr,
    FP32_TINY: tl.constexpr,
    FP32_MAX: tl.constexpr,
):
    minimum = tl.load(MINIMUM).to(tl.float32)
    maximum = tl.load(MAXIMUM).to(tl.float32)
    if DYNAMIC:
        global_scale, source_finite = _dynamic_scale(minimum, maximum, FP32_TINY, FP32_MAX)
    else:
        source_finite = _source_finite(minimum, maximum, FP32_MAX)
        global_scale = tl.load(INPUT_SCALE).to(tl.float32)

    weight_scale_2 = tl.load(WEIGHT_SCALE_2).to(tl.float32)
    status = _scale_status(global_scale, weight_scale_2, source_finite, DYNAMIC, FP32_TINY, FP32_MAX)
    if DYNAMIC:
        tl.store(GLOBAL_SCALE, global_scale)
    tl.store(STATUS, status)


@triton.jit
def _group_scale_and_check_kernel(
    MINIMUM,
    MAXIMUM,
    FACTOR_0,
    FACTOR_1,
    FACTOR_2,
    GLOBAL_SCALE,
    INPUT_SCALE_1,
    INPUT_SCALE_2,
    STATUS,
    COUNT: tl.constexpr,
    DYNAMIC: tl.constexpr,
    FP32_TINY: tl.constexpr,
    FP32_MAX: tl.constexpr,
):
    minimum = tl.load(MINIMUM).to(tl.float32)
    maximum = tl.load(MAXIMUM).to(tl.float32)
    if DYNAMIC:
        global_scale, source_finite = _dynamic_scale(minimum, maximum, FP32_TINY, FP32_MAX)
        scale_1 = global_scale
    else:
        source_finite = _source_finite(minimum, maximum, FP32_MAX)
        global_scale = tl.load(GLOBAL_SCALE).to(tl.float32)
        scale_1 = tl.load(INPUT_SCALE_1).to(tl.float32)
    factor_0 = tl.load(FACTOR_0).to(tl.float32)
    factor_1 = tl.load(FACTOR_1).to(tl.float32)
    combined_status = _common_scale_status(global_scale, source_finite, DYNAMIC, FP32_MAX)
    combined_status = combined_status | _factor_status(global_scale, factor_0, FP32_TINY, FP32_MAX)
    combined_status = combined_status | _factor_status(scale_1, factor_1, FP32_TINY, FP32_MAX)
    if not DYNAMIC:
        scale_bits = global_scale.to(tl.int32, bitcast=True)
        different = scale_bits != scale_1.to(tl.int32, bitcast=True)
    if COUNT == 3:
        factor_2 = tl.load(FACTOR_2).to(tl.float32)
        if DYNAMIC:
            scale_2 = global_scale
        else:
            scale_2 = tl.load(INPUT_SCALE_2).to(tl.float32)
            different = different | (scale_bits != scale_2.to(tl.int32, bitcast=True))
        combined_status = combined_status | _factor_status(scale_2, factor_2, FP32_TINY, FP32_MAX)
    if DYNAMIC:
        tl.store(GLOBAL_SCALE, global_scale)
    else:
        combined_status = combined_status | (different.to(tl.int32) << 4)
    tl.store(STATUS, combined_status)


def global_scale_and_check(
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    weight_scale_2: torch.Tensor,
    input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int]:
    """Derive/check one global pair from device extrema with one scalar host read.

    Status bits are activation-invalid, weight-invalid, product-unsafe, then static-input-nonfinite.
    """
    global_scale, status = global_scale_and_check_device(minimum, maximum, weight_scale_2, input_scale)
    return global_scale, int(status.item())


def global_scale_and_check_device(
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    weight_scale_2: torch.Tensor,
    input_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Queue the single-scale check on the current stream and return a fresh device status word."""
    dynamic = input_scale is None
    if dynamic:
        global_scale = torch.empty((), dtype=torch.float32, device=minimum.device)
    else:
        assert input_scale is not None
        global_scale = input_scale
    status = torch.empty((), dtype=torch.int32, device=minimum.device)
    with torch.cuda.device(minimum.device):
        _scale_and_check_kernel[(1,)](
            minimum,
            maximum,
            minimum if dynamic else input_scale,
            weight_scale_2,
            global_scale,
            status,
            dynamic,
            _FP32_TINY,
            _FP32_MAX,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return global_scale, status


def group_global_scale_and_check(
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    factors: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, int]:
    """Derive one dynamic scale and OR 2 or 3 FP32 factor statuses with one Triton launch/read."""
    global_scale, status = group_global_scale_and_check_device(minimum, maximum, factors)
    return global_scale, int(status.item())


def group_global_scale_and_check_device(
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    factors: tuple[torch.Tensor, ...],
    *,
    input_scales: tuple[torch.Tensor, ...] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Queue the grouped check on the current stream. Bit 4 flags unequal calibrated scales."""
    if not isinstance(factors, tuple) or len(factors) not in (2, 3):
        raise ValueError("factors must be a tuple of two or three scalar FP32 tensors")
    if (
        minimum.device.type != "cuda"
        or maximum.device != minimum.device
        or minimum.numel() != 1
        or maximum.numel() != 1
        or minimum.is_neg()
        or maximum.is_neg()
    ):
        raise ValueError("minimum and maximum must be scalar tensors on the same CUDA device")
    for factor in factors:
        if (
            factor.device != minimum.device
            or factor.dtype is not torch.float32
            or factor.numel() != 1
            or factor.is_neg()
        ):
            raise ValueError("factors must be scalar FP32 tensors on the extrema device")

    dynamic = input_scales is None
    if input_scales is None:
        global_scale = torch.empty((), dtype=torch.float32, device=minimum.device)
        scale_1 = scale_2 = global_scale
    else:
        if (
            not isinstance(input_scales, tuple)
            or len(input_scales) != len(factors)
            or any(
                not isinstance(scale, torch.Tensor)
                or scale.device != minimum.device
                or scale.dtype is not torch.float32
                or scale.layout != torch.strided
                or scale.numel() != 1
                or scale.is_neg()
                or scale.data_ptr() % 4
                for scale in input_scales
            )
        ):
            raise ValueError("input scales must be scalar FP32 tensors on the extrema device, one per factor")
        global_scale = input_scales[0].reshape(())
        scale_1, scale_2 = input_scales[1], input_scales[-1]
    status = torch.empty((), dtype=torch.int32, device=minimum.device)
    factor_2 = factors[2] if len(factors) == 3 else factors[0]
    with torch.cuda.device(minimum.device):
        _group_scale_and_check_kernel[(1,)](
            minimum,
            maximum,
            factors[0],
            factors[1],
            factor_2,
            global_scale,
            scale_1,
            scale_2,
            status,
            len(factors),
            dynamic,
            _FP32_TINY,
            _FP32_MAX,
            num_warps=1,
            enable_fp_fusion=False,
        )
    return global_scale, status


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
def _fp4_nan_as_signed_max(value):
    # The software packer encodes NaN as signed magnitude 7, while PTX converts it to zero.
    signed_max = tl.where(value.to(tl.int32, bitcast=True) < 0, -6.0, 6.0)
    return tl.where(value == value, value, signed_max)


@triton.jit
def _scale_grid_offset(row, block, blocks):
    return (row // 128) * blocks * 128 + (block // 4) * 512 + (row % 32) * 16 + ((row % 128) // 32) * 4 + (block % 4)


@triton.jit
def _pack_activation_kernel(
    X,
    PACKED,
    GRID,
    GLOBAL_SCALE,
    STATUS,
    M,
    K,
    BLOCKS,
    DATA_ROWS,
    BLOCK_GROUPS,
    BLOCKS_PER_PROGRAM: tl.constexpr,
    NATIVE_CONVERSION: tl.constexpr = False,
):
    if STATUS is not None:
        if tl.load(STATUS) != 0:
            return

    program = tl.program_id(0)
    row = program // BLOCK_GROUPS
    block_offsets = (program % BLOCK_GROUPS) * BLOCKS_PER_PROGRAM + tl.arange(0, BLOCKS_PER_PROGRAM)
    valid_row = row < M
    valid_blocks = block_offsets < BLOCKS
    row64 = row.to(tl.int64)
    block64 = block_offsets.to(tl.int64)
    pairs = tl.arange(0, 8)
    packed_offset = row64 * (K // 2) + block64[:, None] * 8 + pairs[None, :]
    if NATIVE_CONVERSION:
        pair_bits = tl.load(
            X.to(tl.pointer_type(tl.uint32)) + packed_offset, valid_row & valid_blocks[:, None], other=0
        )
        first = (pair_bits << 16).to(tl.float32, bitcast=True)
        second = (pair_bits & 0xFFFF0000).to(tl.float32, bitcast=True)
        peak = tl.max(tl.maximum(tl.abs(first), tl.abs(second)), axis=1)
    else:
        lanes = tl.arange(0, 16)
        x_offset = row64 * K + block64[:, None] * 16 + lanes[None, :]
        values = tl.load(X + x_offset, mask=valid_row & valid_blocks[:, None], other=0.0).to(tl.float32)
        peak = tl.max(tl.abs(values), axis=1)

    global_scale = tl.load(GLOBAL_SCALE)
    block_scale = 6.0 * global_scale
    scale_value = tl.div_rn(peak, block_scale)
    if NATIVE_CONVERSION:
        scale_code = (
            tl.minimum(scale_value, 448.0)
            .to(tl.float8e4nv, fp_downcast_rounding="rtne")
            .to(tl.uint8, bitcast=True)
            .to(tl.int32)
        )
    else:
        scale_code = _nearest_e4m3_index(scale_value)
    scale_code = tl.minimum(tl.maximum(scale_code, 1), 126)
    scale = _e4m3_value(scale_code)
    effective = tl.where(valid_row, global_scale * scale, 1.0)

    if NATIVE_CONVERSION:
        first = tl.div_rn(first, effective[:, None])
        second = tl.div_rn(second, effective[:, None])
        if global_scale.to(tl.int32, bitcast=True) <= 0x100:
            # At g <= 2^-141, g * (1 / 512) can round to zero.
            first = _fp4_nan_as_signed_max(first)
            second = _fp4_nan_as_signed_max(second)
        # PTX puts the first operand in the high nibble, matching the stored FP4 layout.
        codes = tl.inline_asm_elementwise(
            "{ .reg .b8 pair; cvt.rn.satfinite.e2m1x2.f32 pair, $1, $2; cvt.u32.u8 $0, pair; }",
            constraints="=r,f,f",
            args=(first, second),
            dtype=tl.uint32,
            is_pure=True,
            pack=1,
        )
    else:
        normalized = tl.div_rn(values, effective[:, None])
        normalized = tl.where(normalized > 6.0, 6.0, tl.where(normalized < -6.0, -6.0, normalized))
        magnitude_code = _nearest_e2m1_index(tl.abs(normalized))
        sign = ((normalized.to(tl.int32, bitcast=True) >> 31) & 1) << 3
        codes = magnitude_code | sign
        pair_indices = tl.broadcast_to(pairs[None, :], (BLOCKS_PER_PROGRAM, 8))
        high = tl.gather(codes, pair_indices * 2, axis=1)
        low = tl.gather(codes, pair_indices * 2 + 1, axis=1)
        codes = (high << 4) | low
    packed = tl.where(valid_row, codes, 0).to(tl.uint8)
    tl.store(PACKED + packed_offset, packed, mask=valid_blocks[:, None] & (row < DATA_ROWS))

    padded_code = tl.where(valid_row, scale_code, 0).to(tl.uint8)
    grid_offset = _scale_grid_offset(row64, block64, BLOCKS)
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

        packed, grid = _pack_activation(x, global_scale, None)
    return packed, grid, global_scale


def guarded_pack_activation(
    x: torch.Tensor, global_scale: torch.Tensor, status: torch.Tensor, *, native_conversion: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack an eligible activation, writing buffers only after a successful device scale check.

    The caller qualifies the native conversion path for its device and build. Paired loads require
    BF16 with four-byte alignment, so other eligible inputs use the software conversion.
    """
    native_conversion = native_conversion and x.dtype is torch.bfloat16 and x.data_ptr() % 4 == 0
    with torch.cuda.device(x.device):
        return _pack_activation(x, global_scale, status, native_conversion=native_conversion)


def _pack_activation(
    x: torch.Tensor, global_scale: torch.Tensor, status: torch.Tensor | None, *, native_conversion: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    data_rows = triton.cdiv(rows, 16) * 16
    grid_rows = triton.cdiv(rows, 128) * 128
    blocks = cols // 16
    blocks_per_program = 16
    block_groups = triton.cdiv(blocks, blocks_per_program)
    packed = torch.empty((data_rows, cols // 2), dtype=torch.uint8, device=x.device)
    grid = torch.empty((grid_rows, blocks), dtype=torch.uint8, device=x.device)
    _pack_activation_kernel[(grid_rows * block_groups,)](
        x,
        packed,
        grid,
        global_scale,
        status,
        rows,
        cols,
        blocks,
        data_rows,
        block_groups,
        blocks_per_program,
        native_conversion,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return packed, grid
