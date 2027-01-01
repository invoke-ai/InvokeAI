"""Real-device comparisons for the lazily imported Triton NVFP4 kernels."""

import importlib
import importlib.util
import math
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from invokeai.backend.quantization.block_scale_tiles import block_scale_grid, unblock_scale_grid
from invokeai.backend.quantization.nvfp4_matmul import _check_global_scale_pair, _pack_activation, _scaled_mm

_HAS_CUDA_TRITON = (
    torch.cuda.is_available() and torch.version.hip is None and importlib.util.find_spec("triton") is not None
)
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires an NVIDIA CUDA device and Triton"),
]


def _fused_activation():
    return importlib.import_module("invokeai.backend.quantization.nvfp4_matmul_kernels").fused_activation


def _global_scale_and_check():
    return importlib.import_module("invokeai.backend.quantization.nvfp4_matmul_kernels").global_scale_and_check


def _group_global_scale_and_check():
    return importlib.import_module("invokeai.backend.quantization.nvfp4_matmul_kernels").group_global_scale_and_check


def _offset_factors(values: list[float], storage: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
    if storage is None:
        storage = torch.tensor([91.0, *values, 0.0], dtype=torch.float32, device="cuda")
    return tuple(storage[index + 1 : index + 2].view(()) for index in range(len(values)))


def _assert_group_matches_scalar_checks(
    minimum: torch.Tensor, maximum: torch.Tensor, factors: tuple[torch.Tensor, ...]
):
    def same_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
        return torch.equal(left.reshape(1).view(torch.uint8), right.reshape(1).view(torch.uint8))

    expected_scale, expected_status = _global_scale_and_check()(minimum, maximum, factors[0])
    for factor in factors[1:]:
        scale, status = _global_scale_and_check()(minimum, maximum, factor)
        assert same_bits(expected_scale, scale)
        expected_status |= status

    actual_scale, actual_status = _group_global_scale_and_check()(minimum, maximum, factors)
    assert same_bits(actual_scale, expected_scale)
    assert actual_status == expected_status


def _reconstruct(packed: torch.Tensor, grid: torch.Tensor, g: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    codes = torch.empty((packed.shape[0], cols), dtype=torch.uint8, device=packed.device)
    codes[:, ::2] = packed >> 4
    codes[:, 1::2] = packed & 0x0F
    magnitudes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=packed.device)
    values = magnitudes[(codes & 0x07).long()]
    values = torch.where((codes & 0x08) != 0, -values, values)
    scales = unblock_scale_grid(grid).view(torch.float8_e4m3fn).float()[:rows]
    return (values[:rows].reshape(rows, cols // 16, 16) * (g * scales).unsqueeze(-1)).reshape(rows, cols)


def _assert_matches_reference(x: torch.Tensor, input_scale: torch.Tensor | None = None) -> None:
    expected_packed, expected_grid, expected_g = _pack_activation(x, input_scale)
    packed, grid, g = _fused_activation()(x, input_scale)

    assert packed.dtype is torch.uint8
    assert grid.dtype is torch.uint8
    assert packed.shape == expected_packed.shape
    assert grid.shape == expected_grid.shape
    assert torch.equal(packed, expected_packed)
    assert torch.equal(grid, expected_grid)
    assert torch.equal(g, expected_g)
    assert torch.equal(
        _reconstruct(packed, grid, g, x.shape[0], x.shape[1]),
        _reconstruct(expected_packed, expected_grid, expected_g, x.shape[0], x.shape[1]),
    )


@pytest.mark.parametrize(
    ("source", "weight_scale_2"),
    [
        (0.0, 2.0),
        (1e-40, 2.0),
        (1.0, 0.25),
        # BF16 0x064f exposes the scalar-divisor reciprocal difference: 10,335,964 vs 10,335,963.
        (float.fromhex("0x1.9ep-115"), 2.0),
        (-1.0, 0.25),
        (float(torch.finfo(torch.bfloat16).max), 0.25),
        (float("-inf"), 0.25),
        (float("nan"), 0.25),
    ],
    ids=[
        "zero-clamps-to-tiny",
        "subnormal-peak-clamps-to-tiny",
        "normal-positive",
        "reciprocal-sensitive-bf16-peak",
        "normal-negative",
        "max-bf16",
        "infinity",
        "nan",
    ],
)
def test_fused_dynamic_scale_matches_eager_and_reports_invalid_source(source: float, weight_scale_2: float) -> None:
    x = torch.full((16, 64), source, dtype=torch.bfloat16, device="cuda")
    minimum, maximum = torch.aminmax(x)
    weight = torch.tensor(weight_scale_2, dtype=torch.float32, device="cuda")

    g, status = _global_scale_and_check()(minimum, maximum, weight)

    if not math.isfinite(source):
        assert status & 1
        assert not status & 2
        return
    from invokeai.backend.quantization.nvfp4 import _e4m3_values_on, _nvfp4_global_scale

    peak = torch.maximum(minimum.float().abs(), maximum.float().abs())
    expected = _nvfp4_global_scale(peak, _e4m3_values_on(x.device).flatten()[:127])
    assert torch.equal(g, expected)
    assert status == 0


@pytest.mark.parametrize("count", [2, 3], ids=["pair", "triple"])
def test_group_guard_matches_scalar_reference_order_and_offset_factor_tails(count: int) -> None:
    x = torch.zeros((17, 64), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = -3.5
    x[-1, -1] = float.fromhex("0x1.9ep-115")
    minimum, maximum = torch.aminmax(x)
    values = [0.75, 1.125, 1.375][:count]
    storage = torch.tensor([91.0, *values, 0.0], dtype=torch.float32, device="cuda")
    before = storage.clone()
    factors = _offset_factors(values, storage)
    assert len({factor.data_ptr() % 16 for factor in factors}) > 1

    _assert_group_matches_scalar_checks(minimum, maximum, factors)
    _assert_group_matches_scalar_checks(minimum, maximum, tuple(reversed(factors)))
    assert len(factors) == count
    assert [factor.item() for factor in factors] == values
    assert torch.equal(storage, before)


@pytest.mark.parametrize("count", [2, 3], ids=["pair", "triple"])
def test_group_guard_rejects_each_invalid_factor_slot_and_recovers(count: int) -> None:
    x = torch.ones((17, 64), dtype=torch.bfloat16, device="cuda")
    minimum, maximum = torch.aminmax(x)
    for invalid_slot in range(count):
        values = [0.75, 1.0, 1.25][:count]
        values[invalid_slot] = 2.0**-126
        factors = _offset_factors(values)
        _assert_group_matches_scalar_checks(minimum, maximum, factors)
        _, status = _group_global_scale_and_check()(minimum, maximum, factors)
        assert status == 4

        for invalid in (0.0, float("nan")):
            values[invalid_slot] = invalid
            invalid_factors = _offset_factors(values)
            _assert_group_matches_scalar_checks(minimum, maximum, invalid_factors)
            _, invalid_status = _group_global_scale_and_check()(minimum, maximum, invalid_factors)
            assert invalid_status & 6 == 6

        values[invalid_slot] = 1.125
        recovered = _offset_factors(values)
        _assert_group_matches_scalar_checks(minimum, maximum, recovered)
        _, status = _group_global_scale_and_check()(minimum, maximum, recovered)
        assert status == 0


def test_group_guard_rejects_lazy_negative_views_before_launch() -> None:
    x = torch.ones((17, 64), dtype=torch.bfloat16, device="cuda")
    minimum, maximum = torch.aminmax(x)
    factors = _offset_factors([0.75, 1.0])
    negative_minimum = torch._neg_view(minimum)
    negative_factor_storage = torch.tensor([-0.75, -1.0], dtype=torch.float32, device="cuda")
    negative_factor = torch._neg_view(negative_factor_storage)[0]
    assert negative_minimum.is_neg() and negative_factor.is_neg()

    with pytest.raises(ValueError, match="minimum and maximum"):
        _group_global_scale_and_check()(negative_minimum, maximum, factors)
    with pytest.raises(ValueError, match="factors must be scalar FP32"):
        _group_global_scale_and_check()(minimum, maximum, (negative_factor, factors[1]))


def test_calibrated_group_guard_checks_the_product_of_each_live_scale() -> None:
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    x = torch.ones((17, 64), dtype=torch.bfloat16, device="cuda")
    extrema = torch.aminmax(x)
    factors = _offset_factors([1.0, 1.0, torch.finfo(torch.float32).tiny])
    scales = _offset_factors([1.0, 1.0, 0.5])
    g, status = kernels.group_global_scale_and_check_device(*extrema, factors, input_scales=scales)
    assert g.data_ptr() == scales[0].data_ptr()
    assert status.item() == 16 | 4

    scales[-1].copy_(scales[0])
    _, recovered = kernels.group_global_scale_and_check_device(*extrema, factors, input_scales=scales)
    assert recovered.item() == 0


@pytest.mark.parametrize(
    ("source_min", "source_max", "factor", "required_status"),
    [
        (0.0, 0.0, 2.0**-149, 4),
        (-float(torch.finfo(torch.bfloat16).max), float(torch.finfo(torch.bfloat16).max), 2.0**127, 4),
        (float("nan"), 1.0, 0.75, 1),
        (-float("inf"), float("inf"), 0.75, 1),
    ],
    ids=["subnormal-product", "overflow-product", "nan-extremum", "infinite-extrema"],
)
def test_group_guard_matches_scalar_status_for_nonfinite_and_product_boundaries(
    source_min: float, source_max: float, factor: float, required_status: int
) -> None:
    minimum = torch.tensor(source_min, dtype=torch.bfloat16, device="cuda")
    maximum = torch.tensor(source_max, dtype=torch.bfloat16, device="cuda")
    factors = _offset_factors([factor, 1.0, 1.25])
    _assert_group_matches_scalar_checks(minimum, maximum, factors)
    _, status = _group_global_scale_and_check()(minimum, maximum, factors)
    assert status & required_status == required_status


@pytest.mark.parametrize(
    ("activation_scale", "weight_scale_2", "expected_status"),
    [
        (2.0**-141, 2.0**15, 0),
        (2.0**-149, 2.0**23, 0),
        (2.0**-149, 2.0**22, 4),
        (1e-30, 1e-30, 4),
        (1e25, 1e25, 4),
        (0.0, 0.5, 5),
        (-1.0, 0.5, 1),
        (0.5, -1.0, 2),
        (0.5, float("nan"), 6),
    ],
    ids=[
        "product-at-tiny",
        "min-subnormal-times-large",
        "product-subnormal",
        "product-zero",
        "product-infinite",
        "zero-activation",
        "negative-activation",
        "negative-weight",
        "nan-weight",
    ],
)
def test_fused_static_scale_guard_matches_fp32_product_boundary(
    activation_scale: float, weight_scale_2: float, expected_status: int
) -> None:
    x = torch.zeros((16, 64), dtype=torch.bfloat16, device="cuda")
    minimum, maximum = torch.aminmax(x)
    scale = torch.tensor(activation_scale, dtype=torch.float32, device="cuda")
    weight = torch.tensor(weight_scale_2, dtype=torch.float32, device="cuda")

    _, status = _global_scale_and_check()(minimum, maximum, weight, scale)

    assert status == expected_status


def test_fused_static_guard_preserves_adjacent_scale_views_and_returns_the_same_pointer() -> None:
    x = torch.ones((16, 64), dtype=torch.bfloat16, device="cuda")
    minimum, maximum = torch.aminmax(x)
    storage = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float32, device="cuda")
    first_scale, adjacent_scale = (storage[index].detach() for index in (0, 1))
    assert first_scale.data_ptr() % 16 != adjacent_scale.data_ptr() % 16
    before = storage.clone()
    weight = torch.tensor(0.25, dtype=torch.float32, device="cuda")

    for scale in (first_scale, adjacent_scale):
        global_scale, status = _global_scale_and_check()(minimum, maximum, weight, scale)
        assert global_scale.data_ptr() == scale.data_ptr()
        assert status == 0

    assert torch.equal(storage, before)


@pytest.mark.parametrize("source", [float("inf"), float("nan")], ids=["infinity", "nan"])
def test_fused_static_scale_guard_reports_nonfinite_source_before_scale_errors(source: float) -> None:
    x = torch.zeros((16, 64), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = source
    minimum, maximum = torch.aminmax(x)
    scale = torch.tensor(0.5, dtype=torch.float32, device="cuda")
    weight = torch.tensor(0.25, dtype=torch.float32, device="cuda")

    _, status = _global_scale_and_check()(minimum, maximum, weight, scale)

    assert status == 8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows,cols", [(1, 64), (15, 128), (17, 64), (127, 64), (129, 192), (255, 256)])
def test_fused_packer_matches_eager_for_irregular_rows_and_shared_global_scale(
    dtype: torch.dtype, rows: int, cols: int
) -> None:
    generator = torch.Generator(device="cpu").manual_seed(rows * 1000 + cols)
    x = torch.randn((rows, cols), generator=generator, dtype=torch.float32).to(device="cuda", dtype=dtype)
    # The final row sets g for every earlier row, including rows beyond common chunk boundaries.
    x[-1, -1] = torch.finfo(dtype).max

    _assert_matches_reference(x)


def test_chunks_reuse_the_full_input_global_scale_at_unaligned_boundaries() -> None:
    x = torch.randn((257, 128), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 0.5
    x[-1, -1] = 2048.0
    full_packed, full_grid, global_scale = _pack_activation(x, None)
    full_reconstruction = _reconstruct(full_packed, full_grid, global_scale, x.shape[0], x.shape[1])

    for start, stop in ((0, 1), (1, 130), (130, 257)):
        chunk = x[start:stop]
        packed, grid, g = _fused_activation()(chunk, global_scale)
        expected_packed, expected_grid, expected_g = _pack_activation(chunk, global_scale)
        assert torch.equal(packed, expected_packed)
        assert torch.equal(grid, expected_grid)
        assert torch.equal(g, expected_g)
        assert torch.equal(_reconstruct(packed, grid, g, stop - start, x.shape[1]), full_reconstruction[start:stop])


def test_fused_packer_preserves_the_0x72_0x7e_fp32_fixture() -> None:
    x = torch.zeros((128, 64), dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 1.0
    x[0, 1] = 0.125

    packed, grid, g = _fused_activation()(x, None)
    expected_packed, expected_grid, expected_g = _pack_activation(x, None)

    assert packed[0, 0].item() == 0x72
    assert grid[0, 0].item() == 0x7E
    assert torch.equal(packed, expected_packed)
    assert torch.equal(grid, expected_grid)
    assert torch.equal(g, expected_g)


@pytest.mark.parametrize("input_scale", [0.05, 2.0, 1e-38], ids=["below-peak", "above-peak", "fp32-tiny"])
def test_fused_packer_matches_static_scale_reference(input_scale: float) -> None:
    x = torch.randn((129, 128), dtype=torch.float16, device="cuda")
    scale = torch.tensor(input_scale, dtype=torch.float32, device="cuda")

    _assert_matches_reference(x, scale)


def test_fused_packer_rounds_adversarial_ties_and_preserves_signed_zero() -> None:
    x = torch.zeros((16, 256), dtype=torch.bfloat16, device="cuda")
    ties = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32, device="cuda")
    for block in range(x.shape[1] // 16):
        x[0, block * 16] = ties[block % ties.numel()]
        x[0, block * 16 + 1] = -ties[block % ties.numel()]
        x[0, block * 16 + 2] = -0.0
        x[0, block * 16 + 15] = 6.0
    scale = torch.tensor(0.25, dtype=torch.float32, device="cuda")

    packed, grid, g = _fused_activation()(x, scale)
    expected_packed, expected_grid, expected_g = _pack_activation(x, scale)

    assert torch.equal(packed, expected_packed)
    assert torch.equal(grid, expected_grid)
    assert torch.equal(g, expected_g)
    assert packed[0, 1].item() >> 4 == 0x08


def test_static_scale_rejects_nonfinite_source() -> None:
    x = torch.zeros((16, 64), dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor(0.25, dtype=torch.float32, device="cuda")
    x[0, 0] = float("inf")
    with pytest.raises(ValueError, match="activation values must be finite"):
        _fused_activation()(x, scale)


@pytest.mark.parametrize(
    "input_scale,weight_scale_2", [(2.0**-141, 2.0**15), (2.0**-149, 2.0**23)], ids=["normal-product", "min-subnormal"]
)
def test_padding_stays_zero_when_static_scale_underflows_padding_normalization(
    input_scale: float, weight_scale_2: float
) -> None:
    x = torch.ones((17, 64), dtype=torch.bfloat16, device="cuda")
    scale = torch.tensor(input_scale, dtype=torch.float32, device="cuda")
    weight_scale = torch.tensor(weight_scale_2, dtype=torch.float32, device="cuda")
    _check_global_scale_pair(scale, weight_scale)

    packed, grid, g = _fused_activation()(x, scale)
    expected_packed, expected_grid, expected_g = _pack_activation(x, scale)

    assert torch.equal(packed, expected_packed)
    assert torch.equal(grid, expected_grid)
    assert torch.equal(g, expected_g)
    assert not packed[17:].any()


def test_fused_packer_rejects_lazy_negative_activations_and_scale_views() -> None:
    x = torch.ones((16, 64), dtype=torch.bfloat16, device="cuda")
    negative_x = torch._neg_view(x)
    assert negative_x.is_contiguous()
    with pytest.raises(ValueError, match="lazy negative view"):
        _fused_activation()(negative_x, None)

    scale_storage = torch.tensor([0.75, 0.25, 0.5, 0.125], dtype=torch.float32, device="cuda")
    for index in (1, 2, 3):
        _assert_matches_reference(x, scale_storage[index : index + 1])

    negative_scale_storage = torch.tensor([-0.25, -0.5], dtype=torch.float32, device="cuda")
    negative_scale = torch._neg_view(negative_scale_storage)[0]
    assert negative_scale.item() == 0.25
    with pytest.raises(ValueError, match="lazy negative view"):
        _fused_activation()(x, negative_scale)


@pytest.mark.parametrize("mode", ["dynamic-group", "calibrated-single", "calibrated-group"])
@pytest.mark.parametrize("native_conversion", [False, True], ids=["software", "native"])
def test_device_guarded_packer_preserves_bytes_for_full_and_tail_chunks(mode: str, native_conversion: bool) -> None:
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    if native_conversion:
        _require_sm12x()
    generator = torch.Generator(device="cpu").manual_seed(337)
    x = torch.randn((257, 192), generator=generator).to(device="cuda", dtype=torch.bfloat16)
    x[0, 1] = -0.0
    x[-1, -1] = 2048.0
    minimum, maximum = torch.aminmax(x)
    factors = _offset_factors([0.75, 1.125, 1.375])
    input_scales = _offset_factors([0.25] * 3) if mode != "dynamic-group" else None
    input_scale = input_scales[0] if input_scales is not None else None
    if mode == "calibrated-single":
        g, status = kernels.global_scale_and_check_device(minimum, maximum, factors[0], input_scale)
    else:
        g, status = kernels.group_global_scale_and_check_device(minimum, maximum, factors, input_scales=input_scales)
    _, _, expected_g = _pack_activation(x, input_scale)
    for chunk in x.split(128):
        packed, grid = kernels.guarded_pack_activation(chunk, g, status, native_conversion=native_conversion)
        expected_packed, expected_grid, _ = _pack_activation(chunk, expected_g)
        assert torch.equal(packed, expected_packed)
        assert torch.equal(grid, expected_grid)
    assert status.dtype is torch.int32
    assert status.device == x.device
    assert status.item() == 0
    assert torch.equal(g, expected_g)
    if input_scale is not None:
        assert g.data_ptr() == input_scale.data_ptr()


@pytest.mark.parametrize(
    "mode,bad_source,factors,expected_status",
    [
        ("dynamic", float("nan"), [1.0], 1),
        ("calibrated", float("inf"), [1.0], 8),
        ("group", 1.0, [1.0, 2.0, 0.0], 6),
        ("group", 1.0, [1.0, 2.0**-126, 2.0], 4),
        ("unequal-calibrated-group", 1.0, [1.0, 2.0], 16),
    ],
)
@pytest.mark.parametrize("native_conversion", [False, True], ids=["software", "native"])
def test_validation_failure_skips_packing_and_next_call_gets_fresh_status(
    mode: str, bad_source: float, factors: list[float], expected_status: int, native_conversion: bool
) -> None:
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    if native_conversion:
        _require_sm12x()
    x = torch.ones((17, 64), dtype=torch.bfloat16, device="cuda")
    x[-1, -1] = bad_source
    minimum, maximum = torch.aminmax(x)
    weight_factors = _offset_factors(factors)
    if mode == "group":
        g, status = kernels.group_global_scale_and_check_device(minimum, maximum, weight_factors)
    elif mode == "unequal-calibrated-group":
        input_scales = _offset_factors([1.0, 1.0 + 2.0**-23])
        g, status = kernels.group_global_scale_and_check_device(
            minimum, maximum, weight_factors, input_scales=input_scales
        )
    else:
        input_scale = _offset_factors([1.0])[0] if mode == "calibrated" else None
        g, status = kernels.global_scale_and_check_device(minimum, maximum, weight_factors[0], input_scale)
    packed = torch.full((32, 32), 0xFF, dtype=torch.uint8, device=x.device)
    grid = torch.full((128, 4), 0xFF, dtype=torch.uint8, device=x.device)
    # Launch with prefilled buffers to see whether any CTA executes the packing body.
    kernels._pack_activation_kernel[(128,)](
        x, packed, grid, g, status, 17, 64, 4, 32, 1, 16, native_conversion, num_warps=4, enable_fp_fusion=False
    )
    x[-1, -1] = 2.0
    retry_input_scale = None
    if mode == "unequal-calibrated-group":
        input_scales[-1].copy_(input_scales[0])
        retry_input_scale = input_scales[0]
        good_g, good_status = kernels.group_global_scale_and_check_device(
            *torch.aminmax(x), weight_factors, input_scales=input_scales
        )
    else:
        (good_factor,) = _offset_factors([2.0])
        good_g, good_status = kernels.global_scale_and_check_device(*torch.aminmax(x), good_factor)
    retried_packed, retried_grid = kernels.guarded_pack_activation(
        x, good_g, good_status, native_conversion=native_conversion
    )

    assert torch.all(packed == 0xFF)
    assert torch.all(grid == 0xFF)
    assert status.item() & expected_status == expected_status
    assert good_status.item() == 0
    expected_packed, expected_grid, expected_g = _pack_activation(x, retry_input_scale)
    assert torch.equal(good_g, expected_g)
    assert torch.equal(retried_packed, expected_packed)
    assert torch.equal(retried_grid, expected_grid)


def _require_sm12x() -> None:
    if torch.cuda.get_device_capability() not in ((12, 0), (12, 1)):
        pytest.skip("requires NVIDIA SM 12.0 or SM 12.1 for native Triton NVFP4")


def test_native_packer_matches_eager_at_both_conversion_boundaries() -> None:
    _require_sm12x()
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    x = torch.zeros((129, 320), device="cuda", dtype=torch.bfloat16)
    x[0, :16] = x.new_tensor([0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5, -5, -0.0, 6])
    g, factor = _offset_factors([1.0, 1.0])
    _, status = kernels.global_scale_and_check_device(*torch.aminmax(x), factor, g)
    packed, grid = kernels.guarded_pack_activation(x, g, status, native_conversion=True)
    expected_packed, expected_grid, _ = _pack_activation(x, g)
    assert status.item() == 0
    assert packed[0, :8].tolist() == [0x08, 0x2A, 0x2A, 0x4C, 0x4C, 0x6E, 0x6E, 0x87]
    assert torch.equal(packed, expected_packed)
    assert torch.equal(grid, expected_grid)

    levels = torch.arange(127, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    ties = ((levels[:-1] + levels[1:]) * 0.5).to(torch.bfloat16).view(torch.int16)
    peaks = torch.stack((ties - 1, ties, ties + 1), dim=1).flatten().view(torch.bfloat16)
    blocks = x.view(-1, 16)
    blocks.zero_()
    blocks[: peaks.numel(), 0] = peaks
    g.fill_(1.0 / 6.0)
    _, status = kernels.global_scale_and_check_device(*torch.aminmax(x), factor, g)
    packed, grid = kernels.guarded_pack_activation(x, g, status, native_conversion=True)
    expected_packed, expected_grid, _ = _pack_activation(x, g)
    assert status.item() == 0
    assert torch.equal(packed, expected_packed)
    assert torch.equal(grid, expected_grid)


@pytest.mark.parametrize(
    "scale,weight_factor",
    [(2.0**-149, 2.0**24), (2.0**-141, 2.0**15), (2.0**-126, 2.0), (torch.finfo(torch.float32).max, 0.25)],
    ids=["effective-scale-rounds-to-zero", "effective-scale-zero-tie", "quotient-overflows", "quotient-underflows"],
)
def test_native_packer_matches_software_for_all_finite_bf16_values(scale: float, weight_factor: float) -> None:
    _require_sm12x()
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    bits = torch.arange(2**16, device="cuda", dtype=torch.int32)
    bits = torch.where((bits & 0x7FFF) < 0x7F80, bits, bits & 0x8000)
    x = bits.to(torch.int16).view(torch.bfloat16).view(-1, 64)
    g, factor = _offset_factors([scale, weight_factor])
    _, status = kernels.global_scale_and_check_device(*torch.aminmax(x), factor, g)

    packed, grid = kernels.guarded_pack_activation(x, g, status, native_conversion=True)
    expected_packed, expected_grid = kernels.guarded_pack_activation(x, g, status)

    assert status.item() == 0
    assert torch.equal(packed, expected_packed)
    assert torch.equal(grid, expected_grid)


@pytest.mark.parametrize(
    "dtype,offset",
    [(torch.bfloat16, 1), (torch.float16, 0)],
    ids=["unaligned-bf16-uses-software", "fp16-uses-software"],
)
def test_guarded_packer_accepts_native_conversion_request_for_offset_views_and_fp16(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, offset: int
) -> None:
    _require_sm12x()
    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    generator = torch.Generator(device="cuda").manual_seed(123)
    storage = torch.randn((17 * 320 + 2,), device="cuda", dtype=torch.bfloat16, generator=generator)
    aligned = storage[2:].view(17, 320)
    assert aligned.data_ptr() % 16 == 4
    fallback_storage = torch.empty((aligned.numel() + offset,), device="cuda", dtype=dtype)
    fallback = fallback_storage[offset:].view_as(aligned).copy_(aligned)
    assert fallback.data_ptr() % 16 == offset * fallback.element_size()
    (factor,) = _offset_factors([0.25])
    pack = Mock(wraps=kernels._pack_activation)
    monkeypatch.setattr(kernels, "_pack_activation", pack)

    for x, native in ((aligned, True), (fallback, False), (aligned, True)):
        pack.reset_mock()
        g, status = kernels.global_scale_and_check_device(*torch.aminmax(x), factor)
        packed, grid = kernels.guarded_pack_activation(x, g, status, native_conversion=True)
        expected_packed, expected_grid, _ = _pack_activation(x, None)

        pack.assert_called_once_with(x, g, status, native_conversion=native)
        assert status.item() == 0
        assert torch.equal(packed, expected_packed)
        assert torch.equal(grid, expected_grid)


@pytest.mark.parametrize(
    "m,n,k,tile,has_bias",
    [
        (16, 128, 128, (16, 128, 128, 4, 2), False),
        (129, 384, 192, (32, 256, 128, 4, 2), True),
    ],
    ids=["aligned", "m-n-k-tails-and-bias"],
)
def test_device_guarded_native_matmul_matches_protected_bits(
    m: int, n: int, k: int, tile: tuple[int, int, int, int, int], has_bias: bool
) -> None:
    _require_sm12x()
    from invokeai.backend.quantization.nvfp4_matmul_kernels import global_scale_and_check_device
    from invokeai.backend.quantization.nvfp4_triton_matmul import UnsupportedTritonNVFP4Error, triton_matmul
    from invokeai.backend.quantization.torch_builds import is_windows_n1x_build

    generator = torch.Generator(device="cuda").manual_seed(911)
    # Keep the block scales close in exponent to make the FP32 dot exact across reduction orders.
    packed = torch.randint(0, 256, ((m + 15) // 16 * 16, k // 2), dtype=torch.uint8, device="cuda", generator=generator)
    grid = block_scale_grid(
        torch.randint(44, 62, ((m + 127) // 128 * 128, k // 16), dtype=torch.uint8, device="cuda", generator=generator)
    )
    weight = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda", generator=generator)
    weight_grid = block_scale_grid(
        torch.randint(44, 62, (n, k // 16), dtype=torch.uint8, device="cuda", generator=generator)
    )
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda", generator=generator) if has_bias else None
    g, factor = _offset_factors([0.15, 0.55])
    extrema = torch.tensor(1.0, dtype=torch.bfloat16, device="cuda")
    _, status = global_scale_and_check_device(extrema, extrema, factor, g)
    output = torch.full((m + 2, n), 256, dtype=torch.bfloat16, device="cuda")
    pt = []
    refuse = has_bias and is_windows_n1x_build()
    with (
        pytest.raises(UnsupportedTritonNVFP4Error, match="unmeasured NVFP4 bias rounding") if refuse else nullcontext()
    ):
        y = triton_matmul(
            packed,
            grid,
            g,
            weight,
            weight_grid.view(torch.float8_e4m3fn),
            factor,
            bias,
            status,
            rows=m,
            tile=tile,
            out=output[1:-1],
            inspect_kernel=pt.append,
        )
    assert status.item() == 0
    if refuse:
        assert not pt
        assert torch.all(output == 256)
        return

    expected = _scaled_mm(packed, grid, g, weight, weight_grid, factor, bias, torch.bfloat16)[:m]

    assert len(pt) == 1 and "mma.sync.aligned" in pt[0] and "kind::mxf4nvf4" in pt[0] and "ue4m3" in pt[0]
    assert y.data_ptr() == output[1].data_ptr()
    assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
    assert torch.all(output[0] == 256) and torch.all(output[-1] == 256)


def test_measured_n1x_padded_chunk_matches_protected_bias_rounding() -> None:
    _require_sm12x()
    from invokeai.backend.quantization import nvfp4_capability, nvfp4_tuning
    from invokeai.backend.quantization.nvfp4_matmul_kernels import global_scale_and_check_device
    from invokeai.backend.quantization.nvfp4_triton_matmul import triton_matmul

    device = torch.device("cuda", torch.cuda.current_device())
    context = nvfp4_capability._capability_key_for(device, torch.bfloat16)
    if nvfp4_tuning.stack_fingerprint(context) != nvfp4_tuning._N1X_STACK:
        pytest.skip("requires the measured Windows N1X build and device")

    m, n, k = 9, 2048, 2048
    packed = torch.zeros((16, k // 2), dtype=torch.uint8, device=device)
    weight = torch.zeros((n, k // 2), dtype=torch.uint8, device=device)
    packed[:m, 0] = 0x50
    weight[:, 0] = 0x20
    grid = torch.full((128, k // 16), 0x38, dtype=torch.uint8, device=device)
    weight_grid = torch.full((n, k // 16), 0x38, dtype=torch.uint8, device=device)
    scale = torch.tensor(1.0, dtype=torch.float32, device=device)
    factor = torch.tensor(1 / 3, dtype=torch.float32, device=device)
    extrema = torch.tensor(1.0, dtype=torch.bfloat16, device=device)
    bias = torch.full((n,), -1.0, dtype=torch.bfloat16, device=device)
    g, status = global_scale_and_check_device(extrema, extrema, factor, scale)
    output = torch.full((m + 2, n), 256, dtype=torch.bfloat16, device=device)
    pt = []
    y = triton_matmul(
        packed,
        grid,
        g,
        weight,
        weight_grid.view(torch.float8_e4m3fn),
        factor,
        bias,
        status,
        rows=m,
        tile=(16, 64, 64, 4, 2),
        out=output[1:-1],
        inspect_kernel=pt.append,
    )
    expected = _scaled_mm(packed, grid, g, weight, weight_grid, factor, bias, torch.bfloat16)[:m]

    assert status.item() == 0
    assert len(pt) == 1 and "mma.sync.aligned" in pt[0] and "kind::mxf4nvf4" in pt[0] and "ue4m3" in pt[0]
    assert "mul.rn.f32" in pt[0] and "add.rn.f32" in pt[0] and "fma.rn.f32" not in pt[0]
    assert y.data_ptr() == output[1].data_ptr()
    # Every logical dot is exactly 3. A separate FP32 multiply rounds 3 * FP32(1/3) to 1 before adding -1.
    assert torch.equal(expected.view(torch.int16), torch.zeros_like(expected, dtype=torch.int16))
    assert torch.equal(y.view(torch.int16), expected.view(torch.int16))
    assert torch.all(output[0] == 256) and torch.all(output[-1] == 256)


def test_device_guarded_native_matmul_leaves_failed_output_unwritten() -> None:
    _require_sm12x()
    from invokeai.backend.quantization.nvfp4_matmul_kernels import global_scale_and_check_device
    from invokeai.backend.quantization.nvfp4_triton_matmul import triton_matmul

    x = torch.ones((17, 64), dtype=torch.bfloat16, device="cuda")
    x[-1, -1] = float("inf")
    (factor,) = _offset_factors([0.25])
    g, status = global_scale_and_check_device(*torch.aminmax(x), factor)
    packed = torch.empty((32, 32), dtype=torch.uint8, device=x.device)
    weight = torch.empty((128, 32), dtype=torch.uint8, device=x.device)
    grid = torch.empty((128, 4), dtype=torch.uint8, device=x.device)
    out = torch.full((17, 128), 43, dtype=torch.bfloat16, device=x.device)

    triton_matmul(packed, grid, g, weight, grid, factor, None, status, rows=17, tile=(16, 64, 64, 4, 2), out=out)

    assert status.item() & 1
    assert torch.all(out == 43)
