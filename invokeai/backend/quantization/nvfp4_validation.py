"""Independent first-use checks for the actual NVFP4 operands and provisional BF16 result."""

import math

import torch

# The FP32 product tile takes 4 MiB. The other 4 MiB cover packing, decoding and the
# sampled result (at most 261 x 256), including FP64 error metrics for extreme BF16 values.
_ROW_TILE, _COL_TILE, _K_TILE = 64, 16, 1024
VALIDATION_SCRATCH_BYTES = 8 * 1024 * 1024
_RELATIVE_LIMIT = 0.01
_RMS_LIMIT = 0.002


class NVFP4ValidationError(RuntimeError):
    """A native result failed its independent numerical check."""


class NVFP4PackingError(NVFP4ValidationError):
    """Activation packing failed before we could judge the multiply."""


def _dynamic_global_scale(peak: torch.Tensor) -> torch.Tensor:
    # Keep the divisor on the device: reciprocal multiplication can move a rounding tie.
    return (peak / torch.full_like(peak, 2688.0)).clamp_min_(torch.finfo(torch.float32).tiny)


@torch.no_grad()
def validate_nvfp4_device_guard(
    *,
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    g: torch.Tensor,
    factors: tuple[torch.Tensor, ...],
    calibrated: bool,
    status: int,
) -> None:
    """Check the deferred scale verdict with independent FP32 Torch operations."""
    nonfinite = ~(torch.isfinite(minimum) & torch.isfinite(maximum))
    if not calibrated:
        peak = torch.maximum(minimum.float().abs(), maximum.float().abs())
        # The source already failed when nonfinite, and Triton may suppress NaN in its maximum.
        g = torch.where(nonfinite, g, _dynamic_global_scale(peak))
    expected = (~torch.isfinite(g) | (g <= 0)).int()
    expected = expected | (nonfinite.int() << (3 if calibrated else 0))
    for factor in factors:
        invalid_weight = ~torch.isfinite(factor) | (factor <= 0)
        product = factor * g
        unsafe_product = ~torch.isfinite(product) | (product.abs() < torch.finfo(torch.float32).tiny)
        expected = expected | (invalid_weight.int() << 1) | (unsafe_product.int() << 2)
    if int(expected.item()) != status:
        raise NVFP4ValidationError("deferred scale status differs from the protected scale checks")


@torch.no_grad()
def validate_nvfp4_global_scale(*, x: torch.Tensor, g: torch.Tensor, input_scale: torch.Tensor | None) -> None:
    """Check the full, possibly strided, input before validating individual chunks."""
    with torch.autocast(device_type=x.device.type, enabled=False):
        peak = torch.linalg.vector_norm(x, ord=math.inf).float()
        if not torch.isfinite(peak).item():
            raise ValueError("nvfp4 activation values must be finite")
        if input_scale is None:
            expected = _dynamic_global_scale(peak)
        else:
            expected = input_scale.float().reshape(())
        if not torch.equal(g.reshape(()), expected):
            raise NVFP4PackingError("activation global scale differs from the complete-input scale")


@torch.no_grad()
def validate_nvfp4_output(result: torch.Tensor, expected: torch.Tensor) -> None:
    """Check a small probe or a complete set of sampled columns, including exact zeros on zero rows."""
    if result.shape != expected.shape:
        raise NVFP4ValidationError(f"unexpected result shape {tuple(result.shape)}, expected {tuple(expected.shape)}")
    ref = expected.double()
    error = (result.double() - ref).abs_()
    norm = torch.linalg.vector_norm(ref, dim=1)
    delta = torch.linalg.vector_norm(error, dim=1)
    total = torch.linalg.vector_norm(delta)
    rms = norm[:, None] / math.sqrt(ref.shape[1])
    checks = {
        "nonfinite result or reference": torch.isfinite(ref).all() & torch.isfinite(error).all(),
        "row relative L2": torch.where(norm == 0, delta == 0, delta < _RELATIVE_LIMIT * norm).all(),
        "element error": (error <= _RELATIVE_LIMIT * ref.abs() + _RMS_LIMIT * rms).all(),
        "global relative L2": (total < _RELATIVE_LIMIT * torch.linalg.vector_norm(norm)) | (total == 0),
    }
    passed = torch.stack(list(checks.values())).tolist()
    if not all(passed):
        reasons = ", ".join(name for name, ok in zip(checks, passed, strict=True) if not ok)
        raise NVFP4ValidationError(f"nvfp4 output failed validation ({reasons})")


def _pack_reference(x: torch.Tensor, g: torch.Tensor, midpoints: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Round E4M3 via the dtype itself, and E2M1 via its exact decision boundaries."""
    blocks = x.float().view(x.shape[0], -1, 16)
    scales = (blocks.abs().amax(-1) / (6 * g)).clamp_max_(448).to(torch.float8_e4m3fn).view(torch.uint8).clamp_min_(1)
    values = blocks / (g * scales.view(torch.float8_e4m3fn).float()).unsqueeze(-1)
    magnitude = values.abs()
    codes = torch.bucketize(magnitude, midpoints, out_int32=True).byte()
    # bucketize picks the lower code on ties. Round up when that code is odd.
    codes += ((magnitude == 0.75) | (magnitude == 1.75) | (magnitude == 3.5)).byte()
    codes |= torch.signbit(values).byte() << 3
    codes = codes.view(x.shape[0], -1)
    return (codes[:, ::2] << 4) | codes[:, 1::2], scales


def _selected_bytes(
    packed: torch.Tensor, grid: torch.Tensor, rows: torch.Tensor, start: int, stop: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Index original tile coordinates, including the row within each 32-row band."""
    tiles = grid.view(torch.uint8).view(-1, grid.shape[1] // 4, 32, 4, 4)
    scales = tiles[rows // 128, start // 64 : stop // 64, rows % 32, (rows // 32) % 4]
    return packed[rows, start // 2 : stop // 2], scales.reshape(rows.numel(), -1)


def _decode(data: torch.Tensor, scales: torch.Tensor, g: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    codes = torch.stack((data >> 4, data & 15), dim=-1)
    values = levels[codes.long()].view(data.shape[0], -1, 16)
    values.mul_((scales.view(torch.float8_e4m3fn).float() * g).unsqueeze(-1))
    return values.flatten(1)


@torch.no_grad()
def validate_nvfp4_result(
    *,
    x: torch.Tensor,
    packed: torch.Tensor,
    grid: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    result: torch.Tensor,
) -> None:
    """Validate one logical chunk with the original complete-input scale and any fused bias."""
    m, k = x.shape
    n = weight.shape[0]
    if result.device != x.device or result.dtype != x.dtype or result.shape not in ((m, n), (m + (-m % 16), n)):
        raise NVFP4ValidationError("unexpected nvfp4 output device, dtype or shape")

    rows = sorted({0, *range(max(0, m - 256), m), *(i for i in (127, 128, 255, 256) if i < m)})
    cols = (
        range(n)
        if n <= 256
        else sorted({0, 1, 15, 16, 31, 32, 127, 128, 255, 256, n // 3, n // 2, 2 * n // 3, n - 129, n - 128, n - 1})
    )
    with torch.autocast(device_type=x.device.type, enabled=False):
        ri = torch.tensor(rows, device=x.device)
        ci = torch.tensor(cols, device=x.device)
        midpoints = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
        positive = x.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
        levels = torch.cat((positive, -positive))
        expected = torch.zeros((len(rows), len(cols)), dtype=torch.float32, device=x.device)
        pack_ok = torch.ones((), device=x.device, dtype=torch.bool)
        for start in range(0, k, _K_TILE):
            stop = min(start + _K_TILE, k)
            for r in range(0, len(rows), _ROW_TILE):
                selected = ri[r : r + _ROW_TILE]
                data, scales = _selected_bytes(packed, grid, selected, start, stop)
                codes, block_scales = _pack_reference(x[selected, start:stop], g, midpoints)
                pack_ok &= (data == codes).all() & (scales == block_scales).all()
                a = _decode(data, scales, g, levels)
                for c in range(0, len(cols), _COL_TILE):
                    w, s = _selected_bytes(weight, weight_scale, ci[c : c + _COL_TILE], start, stop)
                    b = _decode(w, s, weight_scale_2, levels)
                    # FP32 multiply and sum avoids TF32 without changing any process-wide matmul setting.
                    expected[r : r + _ROW_TILE, c : c + _COL_TILE] += (a[:, None, :] * b).sum(dim=-1)
        if not pack_ok.item():
            raise NVFP4PackingError("activation E2M1 codes or E4M3 scales differ from independent packing")
        if bias is not None:
            expected += bias[ci].float()
        validate_nvfp4_output(result[ri[:, None], ci], expected)
