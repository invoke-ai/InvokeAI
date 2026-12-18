"""The INT8 convrot fp16 fallback decode: the round trip the checklist's boundary case pins.

A constant FP16 row of width 256 and value ``1e-6`` has the scale ``1e-6 / 127 ~ 7.9e-9``, below
fp16's smallest subnormal (5.96e-8). Widening the codes and multiplying the scale in fp16 flushes the
product to zero and the round trip decodes zeros; the fallback must apply the scale and the
derotation in fp32 and cast once per chunk -- the fp32 decode's numbers with the result's single
final cast, which is what the checklist's fp16 boundary cases pin. No expected value here comes from
``int8_convrot.py``: the reference round trip is the independent numpy reference the project
checklist ships as its runnable reference (``encode_int8``, mirrored below).
"""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from invokeai.backend.quantization.int8_convrot import (
    CONVROT_GROUP_SIZE,
    Int8ConvrotLinear,
    build_regular_hadamard,
    dequantize_convrot_weight,
)

GROUP = CONVROT_GROUP_SIZE
CPU = torch.device("cpu")

# --- The checklist's runnable reference, mirrored. Independent of the module under test by construction. ---


def _reference_encode(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(w, dtype=np.float32)
    assert w.ndim == 2 and w.shape[1] % 256 == 0 and np.isfinite(w).all()
    seed = np.ones((4, 4), dtype=np.float32) - 2 * np.eye(4, dtype=np.float32)[::-1]
    h16 = np.kron(seed, seed)
    h = np.kron(h16, h16) / 16
    r = (w.reshape(-1, 256) @ h.T).reshape(w.shape)
    scale = np.maximum(np.abs(r).max(axis=1, keepdims=True), 1e-8) / 127
    q = np.rint(r / scale).clip(-127, 127).astype(np.int8)
    return q, scale, h


def _make_weight(rows: int, cols: int, seed: int, flavor: str, dtype: torch.dtype) -> torch.Tensor:
    """A deterministic matrix per flavor: plain noise, a zero row beside large outliers, tiny values,
    all-negative values, zero, or groups of a different magnitude."""
    torch.manual_seed(seed)
    weight = torch.randn(rows, cols)
    if flavor == "zero_row_and_outliers":
        weight[0] = 0
        weight[min(5, rows - 1), 7 % cols] = 1000.0
        weight[min(9, rows - 1), :] = -30000.0
    elif flavor == "tiny":
        weight = weight * 1e-6
    elif flavor == "negative":
        weight = -weight.abs()
    elif flavor == "zero":
        weight = torch.zeros(rows, cols)
    elif flavor == "mixed_groups":
        for j in range(cols // 256):
            weight[:, j * 256 : (j + 1) * 256] *= 10.0 ** (j % 4)
    return weight.to(dtype)


def _quantize(weight: torch.Tensor, convrot: bool = True, group: int = GROUP) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel int8 the way Comfy's convrot builds store it: rotate, then quantize.
    Mirrors ``test_int8_matmul.py``'s helper -- the fp16 fallback tests must not depend on the encoder."""
    if convrot:
        out_features, in_features = weight.shape
        rotation = build_regular_hadamard(group)
        weight = (weight.view(out_features, in_features // group, group) @ rotation).view(out_features, in_features)
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    return (weight / scale).round().clamp(-127, 127).to(torch.int8), scale


# --- The fp16 fallback decode -------------------------------------------------------------------


def test_a_constant_fp16_row_survives_the_round_trip() -> None:
    """Checklist §3: a constant FP16 row of width 256 and value 1e-6 must survive the round trip.
    Its scale is 1e-6/127 ~ 7.9e-9 -- below fp16's smallest subnormal (5.96e-8) -- so widening the
    codes and multiplying the scale in fp16 flushes the product to zero and the decode is zeros.
    The reference's own fp32 round trip is exact; the fallback must meet the same criterion."""
    tiny = torch.full((1, GROUP), 1e-6, dtype=torch.float16)
    q_ref, s_ref, h = _reference_encode(tiny.numpy())
    np.testing.assert_array_equal(((q_ref * s_ref) @ h).astype(np.float16), tiny.numpy())

    q, s = _quantize(tiny.float())
    layer = Int8ConvrotLinear(q, s, convrot=True)

    decoded = layer._dequantized_weight(CPU, torch.float16)
    assert torch.equal(decoded, tiny)
    # End to end: the fallback's linear produces the decoded weight's result, not zeros'.
    x = torch.full((2, GROUP), 1e-3, dtype=torch.float16)
    assert torch.equal(layer(x), F.linear(x, tiny))


@pytest.mark.parametrize(
    ("rows", "cols", "flavor"),
    [(16, 256, "zero"), (33, 768, "tiny"), (48, 512, "normal"), (128, 256, "maximum_finite")],
    ids=["zero", "tiny", "normal", "maximum_finite"],
)
def test_the_fp16_fallback_decode_is_the_fp32_decode_with_one_final_cast(rows: int, cols: int, flavor: str) -> None:
    """Checklist's verification table, INT8 row: the fp16 decode is the FP32 decode with a single
    final cast -- no intermediate rounding at the narrow width. The maximum finite fp16 value
    (65504) must decode finite: its scale (~516) is representable, but the fp16-width intermediate
    math of a wrong implementation is not."""
    if flavor == "maximum_finite":
        weight = torch.full((rows, cols), 65504.0, dtype=torch.float16)
    else:
        weight = _make_weight(rows, cols, 21, flavor, torch.float16)
    q, s = _quantize(weight.float())
    layer = Int8ConvrotLinear(q, s, convrot=True)

    fp32 = layer._dequantized_weight(CPU, torch.float32)
    fp16 = layer._dequantized_weight(CPU, torch.float16)

    assert fp16.dtype is torch.float16
    assert torch.isfinite(fp16).all()
    assert torch.equal(fp16, fp32.to(torch.float16))


def test_the_fp16_decode_is_not_recast_by_a_callers_autocast() -> None:
    """The model cache runs forwards under autocast, and CPU autocast casts an fp32 matmul to bf16:
    an unguarded derotation would hand back a bf16 tensor from an fp16 request. A non-degenerate
    weight, where the recast shows in the values too."""
    torch.manual_seed(31)
    weight = torch.randn(48, 512) * 0.05
    q, s = _quantize(weight)
    layer = Int8ConvrotLinear(q, s, convrot=True)

    fp32 = layer._dequantized_weight(CPU, torch.float32)
    with torch.autocast(device_type="cpu", enabled=True):
        decoded = layer._dequantized_weight(CPU, torch.float16)

    assert decoded.dtype is torch.float16
    assert torch.equal(decoded, fp32.to(torch.float16))


def test_the_fp32_fallback_decode_is_unchanged() -> None:
    """The fp16 branch must leave every other width exactly as it was: the per-forward fp32 decode
    is still the module-level fp32 decode, bit for bit."""
    weight = _make_weight(48, 512, 33, "normal", torch.float32)
    q, s = _quantize(weight)
    layer = Int8ConvrotLinear(q, s, convrot=True)

    assert torch.equal(
        layer._dequantized_weight(CPU, torch.float32),
        dequantize_convrot_weight(q, s, convrot=True, dtype=torch.float32),
    )


# --- The streamed fp16 decode's memory bound ---------------------------------------------------


@pytest.mark.slow
@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures CUDA allocations")
def test_a_streamed_fp16_decode_stays_within_its_transient_estimate() -> None:
    """The fp16 counterpart of the bf16 streaming estimate test in ``test_int8_convrot.py``: under
    partial load the int8 codes stay in RAM and the fallback streams them per forward, widening in
    fp32 row chunks on the device. The streamed decode must be exactly what the resident layer
    computes, and its requested-byte peak must fit the estimate. Measured in requested bytes, as in
    that test: the resident decode runs first, which mints the shared Hadamard and the cuBLAS
    workspace a process's first matmul allocates; neither is part of the estimate."""
    device = torch.device("cuda")
    torch.manual_seed(5)
    q, scale = _quantize(torch.randn(1024, 4 * GROUP))
    streamed_layer = Int8ConvrotLinear(q, scale, convrot=True)
    resident = Int8ConvrotLinear(q.to(device), scale.to(device), convrot=True)
    expected = resident._dequantized_weight(device, torch.float16)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_stats()["requested_bytes.all.current"]

    streamed = streamed_layer._dequantized_weight(device, torch.float16)
    torch.cuda.synchronize()

    measured = torch.cuda.memory_stats()["requested_bytes.all.peak"] - baseline
    assert torch.equal(streamed, expected)
    if measured == 0:
        pytest.skip("this allocator backend (e.g. cudaMallocAsync) does not track requested bytes")
    # The estimate leaves out the per-row fp32 scale the streamed decode copies, 4 bytes per row.
    assert measured <= streamed_layer.dequant_transient_bytes(torch.float16) + 4 * streamed_layer.out_features
