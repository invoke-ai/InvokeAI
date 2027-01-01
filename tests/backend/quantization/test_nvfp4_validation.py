"""First-use checks must catch local corruption even when a global dot-product comparison passes."""

from weakref import WeakValueDictionary

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from invokeai.backend.quantization.block_scale_tiles import block_scale_grid
from invokeai.backend.quantization.nvfp4_validation import (
    VALIDATION_SCRATCH_BYTES,
    NVFP4PackingError,
    NVFP4ValidationError,
    validate_nvfp4_device_guard,
    validate_nvfp4_global_scale,
    validate_nvfp4_output,
    validate_nvfp4_result,
)


def _case(rows=129, cols=128, k=128):
    """Exactly representable pairs [6, -1] and [3, 2], with different power-of-two scales on each block."""
    blocks = torch.arange(k // 16)
    a = (torch.arange(rows)[:, None] + blocks) % 4 - 1
    b = (torch.arange(cols)[:, None] * 2 + blocks) % 3 - 1
    a_scales = 0.25 * a.float().exp2()
    b_scales = 0.5 * b.float().exp2()
    x = a_scales[:, :, None] * torch.tensor([6.0, -1.0] * 8)
    bias = torch.arange(cols).remainder(9).bfloat16()
    # Each block contributes eight copies of 6 * 3 - 1 * 2 times both scales.
    result = 128 * (a_scales @ b_scales.t()) + bias
    return {
        "x": x.reshape(rows, k).bfloat16(),
        "packed": torch.full((rows, k // 2), 0x7A, dtype=torch.uint8),
        "grid": block_scale_grid(torch.nn.functional.pad((56 + 8 * a).byte(), (0, 0, 0, -rows % 128))),
        "g": torch.tensor(0.25),
        "weight": torch.full((cols, k // 2), 0x54, dtype=torch.uint8),
        "weight_scale": block_scale_grid((56 + 8 * b).byte()),
        "weight_scale_2": torch.tensor([0.5]),
        "bias": bias,
        "result": result.bfloat16(),
    }


@pytest.mark.parametrize("rows", [1, 31, 127, 128, 129, 255, 256, 769])
def test_packed_dot_product_includes_bias_once_and_ignores_padded_outputs(rows):
    case = _case(rows, cols=384, k=1088)
    case["result"] = torch.nn.functional.pad(case["result"], (0, 0, 0, -rows % 16), value=float("nan"))
    validate_nvfp4_result(**case)


def test_dynamic_fp32_tie_and_signed_zero_are_compared_as_bytes():
    case = _case(1, k=64)
    case["x"].zero_()
    case["x"][0, :3] = torch.tensor([1.0, 0.125, -0.0])
    case["g"] = torch.tensor(1.0 / 2688)
    case["packed"].zero_()
    case["packed"][0, :2] = torch.tensor([0x72, 0x80])
    case["grid"][0] = torch.tensor([0x7E, 1, 1, 1])
    case["bias"] = None
    # First weight pair is [3, 2] with block scale 0.5 and global 0.5.
    case["weight_scale"].fill_(48)
    case["result"].fill_((6 * 3 + 1 * 2) / 6 * 0.25)
    validate_nvfp4_result(**case)
    case["packed"][0, 1] = 0
    with pytest.raises(NVFP4PackingError):
        validate_nvfp4_result(**case)


def test_a_single_bad_element_on_row_129_can_pass_the_global_norm():
    case = _case()
    actual = case["result"]
    damaged = actual.clone()
    damaged[-1, 1] = 0
    assert (actual.float() - damaged.float()).norm() < 0.01 * actual.float().norm()
    with pytest.raises(NVFP4ValidationError):
        validate_nvfp4_result(**{**case, "result": damaged})


@pytest.mark.parametrize("row,col", [(0, 0), (127, 128), (128, 127), (255, 256), (256, 255), (-256, 0), (-1, -1)])
def test_large_samples_keep_the_first_last_boundary_and_trailing_rows(row, col):
    case = _case(897, cols=768, k=64)
    case["result"][row, col] = 0
    with pytest.raises(NVFP4ValidationError):
        validate_nvfp4_result(**case)


@pytest.mark.parametrize("change", ["nibbles", "activation_scale", "weight_nibbles", "weight_scale", "double_bias"])
def test_wrong_packing_is_distinct_from_wrong_kernel_arithmetic(change):
    case = _case()
    if change == "nibbles":
        case["packed"][-1, 0] = 0xA7
    elif change == "activation_scale":
        case["grid"] = case["grid"].roll(1)
    elif change == "weight_nibbles":
        case["weight"][-1] = 0x45
    elif change == "weight_scale":
        case["weight_scale"] = case["weight_scale"].roll(1)
    else:
        case["result"] += case["bias"]
    with pytest.raises(NVFP4ValidationError) as error:
        validate_nvfp4_result(**case)
    assert isinstance(error.value, NVFP4PackingError) == (change in ("nibbles", "activation_scale"))


def test_complete_input_reduction_on_strided_batches_and_static_override():
    x = torch.ones(3, 1024, 64, dtype=torch.bfloat16).transpose(0, 1)
    x[389, 2, -1] = -1344
    validate_nvfp4_global_scale(x=x, g=torch.tensor([0.5]), input_scale=None)
    with pytest.raises(NVFP4PackingError):
        validate_nvfp4_global_scale(x=x, g=torch.tensor(1 / 2688), input_scale=None)
    calibrated = torch.tensor([0.125])
    validate_nvfp4_global_scale(x=x, g=calibrated, input_scale=calibrated)
    with pytest.raises(NVFP4PackingError):
        validate_nvfp4_global_scale(x=x, g=torch.tensor(0.5), input_scale=calibrated)
    x.zero_()
    validate_nvfp4_global_scale(x=x, g=torch.tensor(torch.finfo(torch.float32).tiny), input_scale=None)
    x[389, 2, -1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        validate_nvfp4_global_scale(x=x, g=calibrated, input_scale=calibrated)


@pytest.mark.parametrize(
    "minimum,expected_scale,expected_status,wrong_scale,wrong_status",
    [(-2688.0, 1.0, 0, 0.5, 4), (-1344.0, 0.5, 4, 1.0, 0)],
    ids=["false-rejection-at-fp32-tiny", "false-acceptance-below-fp32-tiny"],
)
def test_dynamic_guard_checks_product_against_the_scale_from_extrema(
    minimum, expected_scale, expected_status, wrong_scale, wrong_status
):
    # Only the last product changes verdict when g moves across the FP32 normal boundary.
    extrema = {
        "minimum": torch.tensor(minimum, dtype=torch.bfloat16),
        "maximum": torch.tensor(1.0, dtype=torch.bfloat16),
    }
    factors = (torch.tensor(0.75), torch.tensor(1.125), torch.tensor(torch.finfo(torch.float32).tiny))
    validate_nvfp4_device_guard(
        **extrema, calibrated=False, factors=factors, g=torch.tensor(expected_scale), status=expected_status
    )
    with pytest.raises(NVFP4ValidationError, match="deferred scale status"):
        validate_nvfp4_device_guard(
            **extrema, calibrated=False, factors=factors, g=torch.tensor(wrong_scale), status=wrong_status
        )


def test_calibrated_guard_marks_nonfinite_input_separately_from_invalid_scale():
    kwargs = {
        "minimum": torch.tensor(0.0),
        "maximum": torch.tensor(float("inf")),
        "g": torch.tensor(0.5),
        "factors": (torch.tensor(0.25),),
        "calibrated": True,
    }
    validate_nvfp4_device_guard(**kwargs, status=8)
    with pytest.raises(NVFP4ValidationError, match="deferred scale status"):
        validate_nvfp4_device_guard(**kwargs, status=1)
    validate_nvfp4_device_guard(**{**kwargs, "maximum": torch.tensor(1.0)}, status=0)


def test_dynamic_guard_handles_nan_extrema_with_a_finite_kernel_scale():
    nan = torch.tensor(float("nan"))
    validate_nvfp4_device_guard(
        minimum=nan,
        maximum=nan,
        calibrated=False,
        g=torch.tensor(torch.finfo(torch.float32).tiny),
        factors=(torch.tensor(2.0),),
        status=1,
    )


def test_output_enforces_local_and_row_limits_including_zero_rows_and_extreme_magnitudes():
    ref = torch.tensor([[0.0, 0.0], [0.0, 100.0], [1e30, 1e30], [1e-30, 1e-30]])
    actual = ref.clone()
    actual[1, 0] = 0.14  # Below 0.002 * RMS for this row.
    validate_nvfp4_output(actual, ref)
    for row, value in [(0, 1e-30), (1, 0.15), (2, float("inf")), (3, float("nan"))]:
        actual = ref.clone()
        actual[row, 0] = value
        with pytest.raises(NVFP4ValidationError):
            validate_nvfp4_output(actual, ref)
    for row in (2, 3):
        actual = ref.clone()
        actual[row] *= 1.011  # Each element passes its 1.2% limit, but the row exceeds 1%.
        with pytest.raises(NVFP4ValidationError):
            validate_nvfp4_output(actual, ref)


def test_large_operands_never_need_a_full_width_dense_copy_or_a_tf32_gemm():
    class CheckScratch(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.live = WeakValueDictionary()
            self.peak = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func not in (torch.ops.aten.mm.default, torch.ops.aten.bmm.default)
            inputs = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs)) if torch.is_tensor(t)}
            result = func(*args, **(kwargs or {}))
            for t in tree_leaves(result):
                if torch.is_tensor(t) and (s := t.untyped_storage()).data_ptr() not in inputs:
                    self.live[s.data_ptr()] = s
            self.peak = max(self.peak, sum(s.nbytes() for s in self.live.values()))
            return result

    rows, cols, k = 1025, 1152, 4160
    x = torch.full((1, k), 6.0, dtype=torch.bfloat16).expand(rows, -1)
    with CheckScratch() as scratch:
        validate_nvfp4_global_scale(x=x, g=torch.tensor(1.0), input_scale=torch.tensor(1.0))
        validate_nvfp4_result(
            x=x,
            packed=torch.full((1, k // 2), 0x77, dtype=torch.uint8).expand(rows, -1),
            grid=torch.full((1152, k // 16), 56, dtype=torch.uint8),
            g=torch.tensor(1.0),
            weight=torch.full((1, k // 2), 0x22, dtype=torch.uint8).expand(cols, -1),
            weight_scale=torch.full((cols, k // 16), 56, dtype=torch.uint8),
            weight_scale_2=torch.tensor(1.0),
            bias=None,
            result=torch.full((1, 1), 6.0 * k, dtype=torch.bfloat16).expand(rows, cols),
        )
    assert 0 < scratch.peak <= VALIDATION_SCRATCH_BYTES
