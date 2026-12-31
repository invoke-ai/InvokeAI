"""Run explicitly in a fresh pytest process with TRITON_INTERPRET=1 and CUDA_VISIBLE_DEVICES=''."""

import numpy as np
import pytest
import torch
import triton
import triton.language as tl


@pytest.mark.parametrize(
    ("scale_bits", "expected_magnitude"),
    [
        pytest.param(255, 6, id="below"),
        pytest.param(256, 6, id="tie"),
        pytest.param(257, 0, id="above"),
    ],
)
def test_native_activation_packer_fixes_nan_before_ptx(
    monkeypatch: pytest.MonkeyPatch, scale_bits: int, expected_magnitude: int
) -> None:
    assert triton.knobs.runtime.interpret, "Set TRITON_INTERPRET=1 before starting pytest"
    assert not torch.cuda.is_initialized()

    from invokeai.backend.quantization.nvfp4_matmul_kernels import _pack_activation_kernel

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
        _pack_activation_kernel[(1,)](x, packed, scale_grid, global_scale, None, 1, 256, 16, 1, 1, 16, True)

    assert not torch.cuda.is_initialized()
    assert packed.unique().tolist() == [expected_magnitude]
