"""Experimental native NVFP4 multiply for qualified Blackwell CUDA streams."""

from collections.abc import Callable
from functools import lru_cache

import torch
import triton
import triton.language as tl
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from invokeai.backend.quantization import nvfp4_tuning
from invokeai.backend.quantization.nvfp4_matmul_kernels import _scale_grid_offset


class UnsupportedTritonNVFP4Error(RuntimeError):
    """This tile specialization cannot execute as native NVFP4."""


class NonNativeTritonNVFP4Error(UnsupportedTritonNVFP4Error):
    """The native NVFP4 instruction could not be verified in this specialization."""


@triton.jit(do_not_specialize=["M"])
def _matmul_kernel(
    A,
    A_GRID,
    A_FACTOR,
    W,
    W_GRID,
    W_FACTOR,
    BIAS,
    STATUS,
    OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SEPARATE_BIAS: tl.constexpr,
):
    if STATUS is not None:
        if tl.load(STATUS) != 0:
            return

    m = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    n = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for i in range(tl.cdiv(K, BK)):
        k = i * (BK // 2) + tl.arange(0, BK // 2)
        block = i * (BK // 16) + tl.arange(0, BK // 16)
        a = tl.load(A + m[:, None] * (K // 2) + k[None, :], (m[:, None] < M) & (k[None, :] < K // 2), 0)
        w = tl.load(W + n[:, None] * (K // 2) + k[None, :], (n[:, None] < N) & (k[None, :] < K // 2), 0)
        a_scale = tl.load(
            A_GRID + _scale_grid_offset(m[:, None], block[None, :], K // 16),
            (m[:, None] < M) & (block[None, :] < K // 16),
            0,
        ).to(tl.float8e4nv, bitcast=True)
        w_scale = tl.load(
            W_GRID + _scale_grid_offset(n[:, None], block[None, :], K // 16),
            (n[:, None] < N) & (block[None, :] < K // 16),
            0,
        ).to(tl.float8e4nv, bitcast=True)
        # Both operands store the first element in the high nibble. Their common within-pair permutation cancels.
        acc = tl.dot_scaled(a, a_scale, "e2m1", tl.trans(w), w_scale, "e2m1", acc)

    alpha = tl.load(A_FACTOR) * tl.load(W_FACTOR)
    if BIAS is None:
        result = acc * alpha
    else:
        bias = tl.load(BIAS + n, n < N, 0).to(tl.float32)
        if SEPARATE_BIAS:
            result = acc * alpha + bias[None, :]
        else:
            result = tl.fma(acc, alpha, bias[None, :])
    tl.store(OUT + m[:, None] * N + n[None, :], result, (m[:, None] < M) & (n[None, :] < N))


@lru_cache(maxsize=128)
def _uses_native_nvfp4(ptx: str) -> bool:
    return any("mma.sync" in line and "kind::mxf4nvf4" in line and "ue4m3" in line for line in ptx.splitlines())


def triton_matmul(
    packed: torch.Tensor,
    grid: torch.Tensor,
    global_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_grid: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    status: torch.Tensor | None,
    *,
    rows: int,
    tile: tuple[int, int, int, int, int],
    out: torch.Tensor | None = None,
    inspect_kernel: Callable[[str], None] | None = None,
) -> torch.Tensor:
    """Queue a qualified packed multiply on the current stream.

    The caller owns operand eligibility, the matching scale check, and status resolution before any
    consumer can access the BF16 result. A failed check leaves the result untouched. A missing device
    status requires the caller to have checked the scales already.
    """
    n, packed_k = weight.shape
    separate_bias = False
    if bias is not None:
        # The protected multiply sees the 16-row-padded activation, including for the last chunk.
        packed_rows = packed.shape[0]
        separate_bias = nvfp4_tuning.separate_bias_rounding(packed_rows, n, packed_k * 2)
        if separate_bias is None:
            raise UnsupportedTritonNVFP4Error(f"unmeasured NVFP4 bias rounding for {(packed_rows, n, packed_k * 2)}")
    bm, bn, bk, warps, stages = tile
    if out is None:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=weight.device)
    elif (
        out.shape != (rows, n)
        or out.dtype is not torch.bfloat16
        or out.device != weight.device
        or not out.is_contiguous()
        or out.is_neg()
    ):
        raise ValueError("out must be a contiguous BF16 tensor with the logical output shape on the operand device")

    launch_grid = (triton.cdiv(rows, bm), triton.cdiv(n, bn), 1)
    args = (
        packed,
        grid,
        global_scale,
        weight if weight.dtype is torch.uint8 else weight.view(torch.uint8),
        weight_grid if weight_grid.dtype is torch.uint8 else weight_grid.view(torch.uint8),
        weight_scale_2,
        bias,
        status,
        out,
        rows,
        n,
        packed_k * 2,
        bm,
        bn,
        bk,
        separate_bias,
    )
    compile_options = {"num_warps": warps, "num_stages": stages}
    if separate_bias:
        compile_options["enable_fp_fusion"] = False
    with torch.cuda.device(weight.device):
        try:
            # Inspect the specialization for the actual pointer alignments before launching it.
            try:
                compiled = _matmul_kernel.warmup(*args, grid=launch_grid, **compile_options)
            except CompilationError as error:
                # Triton wraps Python failures raised during lowering, sometimes suppressing their context.
                cause = error
                while isinstance(cause, CompilationError):
                    nested = cause.__cause__ or cause.__context__
                    if nested is None:
                        raise UnsupportedTritonNVFP4Error(f"cannot compile NVFP4 tile {tile}: {error}") from error
                    cause = nested
                raise cause from None
            ptx = compiled.asm.get("ptx")
            if ptx is None or not _uses_native_nvfp4(ptx):
                raise NonNativeTritonNVFP4Error(f"cannot verify the native NVFP4 instruction for tile {tile}")
            if inspect_kernel is not None:
                inspect_kernel(ptx)
            compiled[launch_grid](*args)
        except OutOfResources as error:
            raise UnsupportedTritonNVFP4Error(f"NVFP4 tile {tile} exceeds a device resource limit: {error}") from error
    return out
