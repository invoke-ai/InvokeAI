"""Per-layer admission and partition for a native BF16 NVFP4 forward."""

from invokeai.backend.quantization.nvfp4_validation import VALIDATION_SCRATCH_BYTES

_MAX_NATIVE_BYTES = 128 * 2**20
# Includes the gathered BF16 row, FP32 magnitudes and distances, int64 lookup indices
# and tie-breaking temporaries in the eager nearest-level search.
_EAGER_BYTES_PER_ELEMENT = 64


def nvfp4_bf16_reserve(n: int, k: int, *, native: bool) -> int:
    """Retain the 4.125-byte BF16 fallback allowance, even with the smaller row-chunk decoder."""
    fallback = 33 * n * k // 8
    return max(16 * 2**20, fallback) if native else fallback


def nvfp4_fused_reference_rows(k: int) -> int:
    """The eager preflight and matmul validator use the same scratch at different times."""
    return VALIDATION_SCRATCH_BYTES // (_EAGER_BYTES_PER_ELEMENT * k)


def nvfp4_chunk_rows(n: int, k: int, *, fused: bool = False) -> int:
    """A fixed partition per packer, independent of residency. Zero declines the launch.

    The activation estimate owns the final layer output and common BLAS workspace. Reserve
    the provisional chunk output, a BF16 bias cast, scalar scratch and worst-case padding,
    including the fused packer's eager comparison. Scales pad to 128 and codes to 16 rows.
    """
    if n <= 0 or k <= 0 or (fused and not nvfp4_fused_reference_rows(k)):
        return 0
    padding = 3 * 127 * (k // 16) + 15 * (3 * k + 2 * n)
    fixed = VALIDATION_SCRATCH_BYTES + padding + 2 * n + 64 * 1024
    available = min(_MAX_NATIVE_BYTES, nvfp4_bf16_reserve(n, k, native=True)) - fixed
    if fused:
        # A strided gather can hold two int64 index arrays per dimension. These die
        # before the kernel writes packed bytes, swizzled scales and a BF16 result.
        row_bytes = 2 * k + max(2 * 64 * 8, k // 2 + k // 16 + 2 * n)
    else:
        row_bytes = _EAGER_BYTES_PER_ELEMENT * k + 2 * n
    rows = max(0, available // row_bytes)
    return rows // 16 * 16 if rows >= 16 else rows
