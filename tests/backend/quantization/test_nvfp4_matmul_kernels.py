"""Real-device comparisons for the lazily imported fused NVFP4 activation packer."""

import importlib
import importlib.util

import pytest
import torch

from invokeai.backend.quantization.block_scale_tiles import unblock_scale_grid
from invokeai.backend.quantization.nvfp4_matmul import _check_global_scale_pair, _pack_activation

_HAS_CUDA_TRITON = (
    torch.cuda.is_available() and torch.version.hip is None and importlib.util.find_spec("triton") is not None
)
pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _HAS_CUDA_TRITON, reason="requires an NVIDIA CUDA device and Triton"),
]


def _fused_activation():
    return importlib.import_module("invokeai.backend.quantization.nvfp4_matmul_kernels").fused_activation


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
