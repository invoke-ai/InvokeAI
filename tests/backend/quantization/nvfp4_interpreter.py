"""Run explicitly in a fresh pytest process with TRITON_INTERPRET=1 and CUDA_VISIBLE_DEVICES=''."""

import sys
from collections.abc import Iterator
from importlib.metadata import version
from math import prod
from types import ModuleType

import numpy as np
import pytest
import torch
import triton
import triton.language as tl


@pytest.fixture(scope="module", autouse=True)
def kernels() -> Iterator[ModuleType]:
    package, required = ("triton-windows", "3.8.0.post29") if sys.platform == "win32" else ("triton", "3.8.0")
    installed = version(package)
    assert installed == required, f"NVFP4 interpreter tests require locked {package}=={required}, found {installed}"
    assert triton.knobs.runtime.interpret, "Set TRITON_INTERPRET=1 before starting pytest"
    assert not torch.cuda.is_initialized()

    from invokeai.backend.quantization import nvfp4_matmul_kernels

    yield nvfp4_matmul_kernels

    assert not torch.cuda.is_initialized()


def _scalar_guard(
    kernels: ModuleType,
    extrema: tuple[torch.Tensor, torch.Tensor],
    factor: torch.Tensor,
    input_scale: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    minimum, maximum = extrema
    dynamic = input_scale is None
    g = torch.full((), -1.0, dtype=torch.float32, device="cpu") if input_scale is None else input_scale
    status = torch.full((), -1, dtype=torch.int32, device="cpu")
    # The CUDA wrapper owns device dispatch. Run the same kernel directly on CPU tensors.
    with np.errstate(invalid="ignore", under="ignore", over="ignore"):
        kernels._scale_and_check_kernel[(1,)](
            minimum, maximum, input_scale, factor, g, status, dynamic, kernels._FP32_TINY, kernels._FP32_MAX
        )
    return g, status


_FP32_TINY = torch.finfo(torch.float32).tiny


@pytest.mark.parametrize(
    ("extrema", "scale", "factor", "expected_g", "expected_status"),
    [
        pytest.param((-2688.0, 1.0), None, 0.5, 1.0, 0, id="dynamic-negative-peak"),
        pytest.param((0.0, 0.0), None, 1.0, _FP32_TINY, 0, id="dynamic-zero-clamp"),
        pytest.param((float("nan"), float("nan")), None, 1.0, _FP32_TINY, 1, id="dynamic-nan"),
        pytest.param((-float("inf"), 1.0), None, 0.5, float("inf"), 1 | 4, id="dynamic-infinity"),
        pytest.param((0.0, float("inf")), 1.0, 1.0, 1.0, 8, id="calibrated-nonfinite-maximum"),
        pytest.param((-float("inf"), 1.0), 1.0, 1.0, 1.0, 8, id="calibrated-nonfinite-minimum"),
        pytest.param((0.0, 1.0), float("nan"), 1.0, float("nan"), 1 | 4, id="calibrated-nan-scale"),
        pytest.param((0.0, 1.0), float("inf"), 1.0, float("inf"), 1 | 4, id="calibrated-infinite-scale"),
        pytest.param((0.0, 1.0), -1.0, 1.0, -1.0, 1, id="calibrated-negative-scale"),
        pytest.param((0.0, 1.0), 1.0, -1.0, 1.0, 2, id="negative-factor"),
        pytest.param((0.0, 1.0), 1.0, 0.0, 1.0, 2 | 4, id="zero-factor"),
        pytest.param((0.0, 1.0), 2.0**-149, 2.0**23, 2.0**-149, 0, id="product-at-tiny"),
        pytest.param((0.0, 1.0), 2.0**-149, 2.0**22, 2.0**-149, 4, id="subnormal-product"),
        pytest.param((0.0, 1.0), 2.0**-100, 2.0**-100, 2.0**-100, 4, id="underflow-product"),
        pytest.param((0.0, 1.0), 2.0**100, 2.0**100, 2.0**100, 4, id="overflow-product"),
    ],
)
def test_scalar_guard_reports_exact_status(
    kernels: ModuleType,
    extrema: tuple[float, float],
    scale: float | None,
    factor: float,
    expected_g: float,
    expected_status: int,
) -> None:
    minimum, maximum = torch.tensor(extrema, dtype=torch.bfloat16, device="cpu")
    input_scale = None if scale is None else torch.tensor(scale, dtype=torch.float32, device="cpu")
    weight_scale = torch.tensor(factor, dtype=torch.float32, device="cpu")

    g, status = _scalar_guard(kernels, (minimum, maximum), weight_scale, input_scale)

    assert status.item() == expected_status
    torch.testing.assert_close(g.item(), expected_g, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    ("scales", "factors", "expected_status"),
    [
        pytest.param(None, (0.5, 2.0), 0, id="dynamic-pair"),
        pytest.param(None, (1.0, 2.0, 2.0**-127), 4, id="dynamic-triple-last-product"),
        pytest.param((1.0, 1.0), (0.5, 2.0), 0, id="calibrated-equal-pair"),
        pytest.param((0.5, 0.5, 0.5), (1.0, 2.0, 1.0), 0, id="calibrated-equal-triple"),
        pytest.param((0.0, -0.0), (1.0, 1.0), 1 | 4 | 16, id="calibrated-signed-zero"),
        pytest.param((1.0, 1.0 + 2.0**-23, 1.0), (1.0, 1.0, 1.0), 16, id="calibrated-second-scale-one-ulp"),
        pytest.param((1.0, 1.0, 1.0 + 2.0**-23), (1.0, 1.0, 1.0), 16, id="calibrated-third-scale-one-ulp"),
        pytest.param((1.0, 0.5), (1.0, _FP32_TINY), 4 | 16, id="calibrated-second-live-product"),
        pytest.param((1.0, 1.0, 0.5), (1.0, 1.0, _FP32_TINY), 4 | 16, id="calibrated-third-live-product"),
        pytest.param((1.0, 1.0), (float("inf"), 1.0), 2 | 4, id="invalid-first-factor"),
        pytest.param((1.0, 1.0), (1.0, float("nan")), 2 | 4, id="invalid-second-factor"),
        pytest.param((1.0, 1.0, 1.0), (1.0, 1.0, -1.0), 2, id="invalid-third-factor"),
    ],
)
def test_group_guard_checks_each_live_scale_and_factor(
    kernels: ModuleType, scales: tuple[float, ...] | None, factors: tuple[float, ...], expected_status: int
) -> None:
    minimum, maximum = torch.tensor([-2688.0, 1.0], dtype=torch.bfloat16, device="cpu")
    factor_0, factor_1, *later_factors = torch.tensor(factors, dtype=torch.float32, device="cpu")
    factor_2 = later_factors[0] if later_factors else factor_0
    status = torch.full((), -1, dtype=torch.int32, device="cpu")
    if scales is None:
        g = torch.full((), -1.0, dtype=torch.float32, device="cpu")
        scale_1 = scale_2 = g
    else:
        scale_tensors = torch.tensor(scales, dtype=torch.float32, device="cpu")
        g, scale_1, scale_2 = scale_tensors[0], scale_tensors[1], scale_tensors[-1]

    with np.errstate(invalid="ignore", under="ignore", over="ignore"):
        kernels._group_scale_and_check_kernel[(1,)](
            minimum,
            maximum,
            factor_0,
            factor_1,
            factor_2,
            g,
            scale_1,
            scale_2,
            status,
            len(factors),
            scales is None,
            kernels._FP32_TINY,
            kernels._FP32_MAX,
        )

    assert status.item() == expected_status
    assert g.item() == (1.0 if scales is None else scales[0])


@pytest.mark.parametrize(
    ("shape", "scale"),
    [
        pytest.param((17, 320), 1.0, id="calibrated-tail-ties-and-saturation"),
        pytest.param((129, 64), None, id="dynamic-second-grid-tile"),
    ],
)
def test_software_activation_packer_matches_eager_bytes(
    kernels: ModuleType, monkeypatch: pytest.MonkeyPatch, shape: tuple[int, int], scale: float | None
) -> None:
    from invokeai.backend.quantization.nvfp4_matmul import _pack_activation as eager_pack

    generator = torch.Generator(device="cpu").manual_seed(91)
    x = torch.randn(shape, generator=generator, dtype=torch.bfloat16, device="cpu")
    # The first block has effective scale 1 with the calibrated g, retaining each E2M1 tie.
    x[0, :16] = torch.tensor(
        [0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, -5.0, -0.0, 6.0],
        dtype=x.dtype,
        device="cpu",
    )
    # These peaks put the next two E4M3 scales on ties that round down and up respectively.
    x[0, 16:48] = 0
    x[0, 16] = 6.375
    x[0, 32] = 7.125
    if scale is not None:
        x[0, 48] = 3000.0  # Even after BF16 rounding, peak / (6 * g) exceeds 448.
    input_scale = None if scale is None else torch.tensor(scale, dtype=torch.float32, device="cpu")
    factor = torch.tensor(1.0, dtype=torch.float32, device="cpu")
    expected_packed, expected_grid, expected_g = eager_pack(x, input_scale)

    g, status = _scalar_guard(kernels, torch.aminmax(x), factor, input_scale)
    assert status.item() == 0

    # Back output views with enough storage for every launched row and block, even with missing store masks.
    grid_rows, blocks = expected_grid.shape
    launched_blocks = triton.cdiv(blocks, 16) * 16
    capacities = {
        expected_packed.shape: grid_rows * launched_blocks * 8,
        expected_grid.shape: grid_rows * launched_blocks,
    }
    canaries: dict[tuple[int, int], torch.Tensor] = {}

    def allocate_with_canary(shape: tuple[int, int], **kwargs) -> torch.Tensor:
        elements = prod(shape)
        storage = torch.empty((capacities[shape],), **kwargs).fill_(254)
        canaries[shape] = storage[elements:]
        return storage[:elements].view(shape)

    torch_with_canary = ModuleType(torch.__name__)
    vars(torch_with_canary).update(vars(torch), empty=allocate_with_canary)
    monkeypatch.setattr(kernels, "torch", torch_with_canary)
    packed, grid = kernels._pack_activation(x, g, status, native_conversion=False)

    assert (canaries[expected_packed.shape] == 254).all(), "packed store wrote past the output"
    assert (canaries[expected_grid.shape] == 254).all(), "grid store wrote past the output"
    if scale is not None:
        assert grid[0, 3].item() == 126  # Row 0, block 3 in the first swizzle tile.

    torch.testing.assert_close(g, expected_g, rtol=0, atol=0)
    torch.testing.assert_close(packed, expected_packed, rtol=0, atol=0)
    torch.testing.assert_close(grid, expected_grid, rtol=0, atol=0)


def test_software_activation_packer_leaves_failed_output_unwritten(kernels: ModuleType) -> None:
    x = torch.ones((1, 64), dtype=torch.bfloat16, device="cpu")
    factor = torch.tensor(0.0, dtype=torch.float32, device="cpu")
    g, status = _scalar_guard(kernels, torch.aminmax(x), factor, None)
    packed = torch.full((16, 32), 254, dtype=torch.uint8, device="cpu")
    grid = torch.full((128, 4), 254, dtype=torch.uint8, device="cpu")

    kernels._pack_activation_kernel[(128,)](x, packed, grid, g, status, 1, 64, 4, 16, 1, 16, False)

    assert status.item() == 2 | 4
    assert (packed == 254).all()
    assert (grid == 254).all()


@pytest.mark.parametrize(
    ("scale_bits", "expected_magnitude"),
    [
        pytest.param(255, 6, id="below"),
        pytest.param(256, 6, id="tie"),
        pytest.param(257, 0, id="above"),
    ],
)
def test_native_activation_packer_fixes_nan_before_ptx(
    kernels: ModuleType, monkeypatch: pytest.MonkeyPatch, scale_bits: int, expected_magnitude: int
) -> None:
    # Replace the hardware-only instruction with a diagnostic tag for both operands in every pair.
    def tag_conversion_operands(_asm, *, args, dtype, **_kwargs):
        first, second = args
        both_at_max = (tl.abs(first) == 6) & (tl.abs(second) == 6)
        both_zero = (first == 0) & (second == 0)
        return tl.where(both_at_max, 6, tl.where(both_zero, 0, 255)).to(dtype)

    monkeypatch.setattr(tl, "inline_asm_elementwise", tag_conversion_operands)
    x = torch.zeros((1, 256), dtype=torch.bfloat16, device="cpu")
    packed = torch.full((1, 128), 254, dtype=torch.uint8, device="cpu")
    scale_grid = torch.empty((128, 16), dtype=torch.uint8, device="cpu")
    global_scale = torch.tensor(scale_bits, dtype=torch.int32, device="cpu").view(torch.float32)

    # Zero blocks use an E4M3 scale of 1/512. The product rounds to zero through the FP32 tie at 2**-141.
    with np.errstate(invalid="ignore", under="ignore"):
        kernels._pack_activation_kernel[(1,)](x, packed, scale_grid, global_scale, None, 1, 256, 16, 1, 1, 16, True)

    assert packed.unique().tolist() == [expected_magnitude]
