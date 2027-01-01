"""The automatic INT8 convrot weight encoder, and the fp16 fallback decode it must feed.

No expected value here comes from ``int8_convrot.py``. The encoder's codes and scales are held byte
for byte to the independent numpy reference below --
``encode_int8``, mirrored below -- wherever the fp32 rotation is exact. That condition is why the
fixtures are built on a dyadic grid (see ``_make_weight``): the encoder and the decode rotate with an
fp32 BLAS matmul, and when the rotation is inexact its last bit follows the platform's BLAS (library,
CPU, thread count and the shape the matmul sees). Measured on x86 (AMD Zen 4), torch with MKL against
numpy with OpenBLAS, on fp32 randn weights up to 512x4096: codes off by one at near-ties (up to 29 of
2,097,152; one at an exact ratio of -10.4999984, 1.6e-6 from the tie), scales up to 12 ulps apart, and
changing the row chunk alone moved scales by up to 6 ulps (a code near a tie can flip by one there
too). These are observations, not bounds. None of them is a defect: no fp32 BLAS promises more. On exact
inputs every summation order lands on the same bits, so the comparisons below are strict and survive
any runner's BLAS. The boundary cases pin the decisions a plausible implementation gets wrong:

- The exact tie: a rotated row of ``[127, 2.5]`` gives the scale exactly 1.0 and the ratio exactly
  2.5, which round-to-nearest-EVEN resolves down to 2 while round-half-up would give 3 (and -2.5
  resolves to -2, not -3). The codes and the scale's bits are pinned: every partial sum of the
  rotation is an exact fp32 multiple of 1/512, so any accumulation order lands on the same bits.
- The fp16 fallback: a constant FP16 row of width 256 and value ``1e-6`` has the scale
  ``1e-6 / 127 ~ 7.9e-9``, below fp16's smallest subnormal (5.96e-8). Widening the codes and
  multiplying the scale in fp16 flushes the product to zero and the round trip decodes zeros; the
  fallback must apply the scale and the derotation in fp32 and cast once per chunk. Its comparisons
  with the fp32 decode use scales of 8 significant bits (the maximum-finite case keeps its own; see
  its test): ``code * scale`` then needs at most 15 bits, so it is exact in fp32 and every partial sum
  of the derotation stays below 2**24 quanta, and the fp16 decode's row chunks and the fp32 decode's
  whole-weight matmul agree whatever kernel each takes. The product does not fit fp16's 11 bits, so a
  decode that multiplies at fp16 width still rounds it.
- Chunk size: the rotation is row-independent, so on exact inputs no byte of the payload may depend
  on the row chunk a layer was encoded in -- pinned at a small shape and at a production width.

The routing fixtures mirror ``test_int8_matmul.py``: fake kernels stand in for the Triton ones on
the CPU, so they establish the policy and the routing, not how the kernels compute.
"""

import logging
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import invokeai.backend.quantization.int8_matmul as int8_matmul
from invokeai.backend.quantization import dense_weights, int8_convrot
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear
from invokeai.backend.quantization.int8_convrot import (
    CONVROT_GROUP_SIZE,
    Int8ConvrotLinear,
    Int8Rotation,
    build_regular_hadamard,
    dequantize_convrot_weight,
)
from invokeai.backend.util.triton_kernels import TritonKernelHealth
from tests.backend.quantization.int8_cuda_cases import planned_int8_cuda_geometries

GROUP = CONVROT_GROUP_SIZE
CPU = torch.device("cpu")

# --- Independent reference encoder, separate from the module under test. ---


def _reference_hadamard() -> np.ndarray:
    seed = np.ones((4, 4), dtype=np.float32) - 2 * np.eye(4, dtype=np.float32)[::-1]
    h16 = np.kron(seed, seed)
    return np.kron(h16, h16) / 16


def _reference_encode(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.asarray(w, dtype=np.float32)
    assert w.ndim == 2 and w.shape[1] % 256 == 0 and np.isfinite(w).all()
    h = _reference_hadamard()
    r = (w.reshape(-1, 256) @ h.T).reshape(w.shape)
    scale = np.maximum(np.abs(r).max(axis=1, keepdims=True), 1e-8) / 127
    q = np.rint(r / scale).clip(-127, 127).astype(np.int8)
    return q, scale, h


# --- Fixtures --------------------------------------------------------------------------------


def _assert_rotation_is_exact(weight: torch.Tensor) -> None:
    """The precondition of every strict comparison below, checked directly rather than by running one
    summation order: per 256-wide group, the values are multiples of a power of two q (the lowest set bit
    over the group) and their absolute values sum to at most ``2**24`` q, so every partial sum of the
    +-1/16 rotation is a multiple of q/16 of at most ``2**24`` of them, exact in fp32 in any order."""
    groups = weight.double().reshape(-1, GROUP)
    mantissa, exponent = torch.frexp(groups)
    significand = (mantissa.abs() * 2**24).long()  # exact: the values are fp32, bf16 or fp16 ones
    lowest_set_bit = torch.log2((significand & -significand).double())
    q_exponent = torch.where(groups != 0, exponent.double() - 24 + lowest_set_bit, torch.inf).amin(dim=1)
    assert (q_exponent >= -145).all()  # q/16 stays on fp32's grid
    assert (groups.abs().sum(dim=1) <= torch.exp2(q_exponent + 24)).all()


def _make_weight(rows: int, cols: int, seed: int, flavor: str, dtype: torch.dtype) -> torch.Tensor:
    """A deterministic matrix per flavor: plain noise, a zero row beside large outliers, tiny values,
    all-negative values, zero, groups of a different magnitude, or noise on a fine grid.

    The condition is per 256-wide group: its values are all multiples of some power of two q, and
    their absolute values sum to at most ``2**24`` q. Then every partial sum of the +-1/16 rotation is
    ``k * q/16`` with ``|k| <= 2**24`` (``|partial| <= 2**20`` q), so it is exactly representable in
    fp32, in any summation order: the rotation is the same on every BLAS, kernel and row chunk, and so
    are the codes and scales computed from it. The noise is a multiple of ``2**-6``; the constant -30000
    row has q = 16 (256 once bf16 rounds it to -29952 = -117 * 256); the 10**k groups have q = 2**-6 * 8
    at worst; rounding to bf16 or fp16 only coarsens q; the tiny flavor scales by ``2**-20`` (1e-6 would
    not be dyadic); the fine-grid flavor uses a ``2**-14`` grid, about 17 significant bits, so that a
    rotation whose input is rounded to TF32 or bf16 no longer reproduces the reference.
    The helper asserts this, so a new flavor cannot silently lose it."""
    torch.manual_seed(seed)
    grid = 2.0**-14 if flavor == "fine_grid" else 2.0**-6
    weight = torch.round(torch.randn(rows, cols) / grid) * grid
    if flavor == "zero_row_and_outliers":
        weight[0] = 0
        weight[min(5, rows - 1), 7 % cols] = 1000.0
        weight[min(9, rows - 1), :] = -30000.0
    elif flavor == "tiny":
        # Still far above the encoder's 1e-8 clamp on the row maximum.
        weight = weight * 2.0**-20
    elif flavor == "negative":
        weight = -weight.abs()
    elif flavor == "zero":
        weight = torch.zeros(rows, cols)
    elif flavor == "mixed_groups":
        for j in range(cols // 256):
            weight[:, j * 256 : (j + 1) * 256] *= 10.0 ** (j % 4)
    weight = weight.to(dtype)
    _assert_rotation_is_exact(weight)
    return weight


def _quantize(
    weight: torch.Tensor, convrot: bool = True, group: int = GROUP, eight_bit_scale: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-output-channel int8 the way Comfy's convrot builds store it: rotate, then quantize.
    Mirrors ``test_int8_matmul.py``'s helper -- the fp16 fallback tests must not depend on the encoder.

    ``eight_bit_scale`` rounds each scale to 8 significant bits before the codes are taken (clamped to
    127). ``code * scale`` then needs at most 15 bits, exact in fp32 though not in fp16, and every partial
    sum of its derotation stays at most ``256 * 127 * 256`` quanta, below 2**24: decodes that differ only
    in matmul kernel or row chunking agree bit for bit, while a decode that multiplies at fp16 width
    still rounds the product."""
    if convrot:
        out_features, in_features = weight.shape
        rotation = build_regular_hadamard(group)
        weight = (weight.view(out_features, in_features // group, group) @ rotation).view(out_features, in_features)
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    if eight_bit_scale:
        mantissa, exponent = torch.frexp(scale)
        scale = torch.ldexp(torch.round(mantissa * 256) / 256, exponent)
    return (weight / scale).round().clamp(-127, 127).to(torch.int8), scale


def _assert_decode_is_exact(q: torch.Tensor, scale: torch.Tensor) -> None:
    """The premise of the fp16-vs-fp32 decode comparisons: the fp32 decode's rotation input, ``code *
    scale`` as the decode forms it, rotates exactly in any summation order, so a row chunk and the whole
    weight cannot differ by the BLAS kernel each takes."""
    _assert_rotation_is_exact(q.float() * scale)


def _dequantized(layer: Int8ConvrotLinear, x: torch.Tensor) -> torch.Tensor:
    """The dequantized path's output."""
    return DequantizingLinear.forward(layer, x)


# Added to every output the fake kernels write: small enough to pass the first-call comparison, and a
# result the dequantized fallback cannot produce, so a test can tell which path an output came from.
MARK = 0.01


class FakeKernels:
    """Stands in for `int8_matmul_kernels` on the CPU: records each call and writes the dequantized
    result plus `MARK` into the output it is handed."""

    def __init__(self) -> None:
        self.calls: list[int] = []

    def w8a8_rows(self, rows, weight, weight_scale, bias, out, m_bucket) -> None:
        self.calls.append(rows.shape[0])
        dense = dequantize_convrot_weight(weight, weight_scale, True, rows.dtype)
        out.copy_(F.linear(rows, dense, bias.to(rows.dtype) if bias is not None else None) + MARK)


@pytest.fixture
def int8_compute(monkeypatch):
    """int8 compute switched on, with fresh per-device state."""
    monkeypatch.setattr(int8_matmul, "_health", TritonKernelHealth())
    monkeypatch.setattr(int8_matmul, "_available", {})
    int8_matmul.set_int8_compute_enabled(True)
    yield
    int8_matmul.set_int8_compute_enabled(None)


@pytest.fixture
def fake_kernels(monkeypatch, int8_compute, caplog) -> FakeKernels:
    """The CPU, in float32 (no CPU bf16 GEMM), treated as a device with the kernels."""
    kernels = FakeKernels()
    monkeypatch.setattr(int8_matmul, "_load_kernels", lambda: kernels)
    monkeypatch.setattr(int8_matmul, "_HALF_PRECISION", (torch.float32,))
    monkeypatch.setattr(int8_matmul, "_available", {CPU: True})
    caplog.set_level(logging.WARNING, logger=int8_matmul.__name__)
    return kernels


def _served_by_the_kernels(caplog) -> bool:
    """The kernel path completed: nothing was retired and nothing warned."""
    warnings = [r for r in caplog.records if r.name == int8_matmul.__name__ and r.levelno >= logging.WARNING]
    return not int8_matmul._health.is_retired(CPU) and not warnings


# --- The encoder: the numbers ------------------------------------------------------------------


def test_halves_rotation_keeps_a_term_lost_by_full_accumulation_at_a_near_tie(monkeypatch) -> None:
    h = _reference_hadamard()
    columns = [0, 128, 129, 130]
    weight = np.zeros((128, GROUP), dtype=np.float32)
    weight[0, columns] = h[columns, 0] * 16 * [1032, 2**-14, -996, 4]
    source = torch.from_numpy(weight).to(torch.bfloat16)
    np.testing.assert_array_equal(source.float().numpy(), weight)

    first, tiny, second, last = weight[0, columns, None] * h[columns]
    full = ((first + tiny) + second) + last
    split = first + ((tiny + second) + last)
    assert abs(full).max() == abs(split).max() == 127
    assert full[0] == 2.5 and split[0] == 2.5 + 2**-18
    expected = np.rint(split).astype(np.int8)

    second_halves = []

    def add_second_half(accumulator: torch.Tensor, rows: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
        # Model the qualified CUDA kernel's separate second sum using real FP32 CPU arithmetic.
        second_halves.append((rows.shape, matrix.shape))
        return accumulator.add_(torch.bmm(rows, matrix))

    monkeypatch.setattr(torch.Tensor, "baddbmm_", add_second_half)
    payload = int8_convrot.quantize_dense_to_int8convrot(source, "near-tie", rotation_strategy=Int8Rotation.HALVES)

    assert second_halves == [((1, 128, 128), (1, 128, 256))]
    assert payload.weight_scale[0].item() == 1.0
    assert payload.weight[0, 0].item() == 3
    np.testing.assert_array_equal(payload.weight[0].numpy(), expected)


def test_halves_rotation_matches_reference_on_exact_groups() -> None:
    weight = _make_weight(128, 512, 1, "normal", torch.bfloat16)
    payload = int8_convrot.quantize_dense_to_int8convrot(weight, "exact", rotation_strategy=Int8Rotation.HALVES)

    q_ref, s_ref, _ = _reference_encode(weight.float().numpy())
    np.testing.assert_array_equal(payload.weight.numpy(), q_ref)
    np.testing.assert_array_equal(payload.weight_scale.numpy(), s_ref)


@pytest.fixture
def cold_rotation_probe():
    int8_convrot._probe_int8_rotation.cache_clear()
    yield
    int8_convrot._probe_int8_rotation.cache_clear()


@pytest.mark.parametrize(
    ("terms_per_sum", "expected"),
    [(256, Int8Rotation.FULL), (128, Int8Rotation.HALVES), (64, None)],
    ids=["full", "halves", "quarters"],
)
def test_rotation_probe_classifies_only_supported_cpu_sums(
    monkeypatch, cold_rotation_probe, terms_per_sum, expected
) -> None:
    calls = 0

    def cpu_backend(source: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        nonlocal calls
        calls += 1
        assert source.device == h.device == CPU
        assert source.dtype == h.dtype == torch.float32
        assert not torch.is_autocast_enabled("cpu")
        assert torch.equal(source, source.to(torch.bfloat16).float())
        rows, inverse = torch.unique(source, dim=0, return_inverse=True)
        partials = []
        for weights, matrix in zip(rows.split(terms_per_sum, 1), h.split(terms_per_sum), strict=True):
            partial = torch.zeros_like(rows)
            for column, signs in zip(weights.unbind(1), matrix.unbind(), strict=True):
                partial += column[:, None] * signs
            partials.append(partial)
        return sum(partials[1:], partials[0])[inverse]

    monkeypatch.setattr(torch.Tensor, "__matmul__", cpu_backend)
    rng_state = torch.random.get_rng_state()
    with torch.device("meta"), torch.inference_mode(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert int8_convrot.detect_int8_rotation() is expected
        assert torch.is_autocast_enabled("cpu")
    assert torch.equal(rng_state, torch.random.get_rng_state())

    assert int8_convrot.detect_int8_rotation() is expected
    assert calls == 1
    monkeypatch.setattr(torch, "get_float32_matmul_precision", lambda: "high")
    assert int8_convrot.detect_int8_rotation() is None
    assert calls == 1


def test_rotation_probe_propagates_a_cpu_matmul_failure(monkeypatch, cold_rotation_probe) -> None:
    def failed_matmul(*args):
        raise RuntimeError("CPU GEMM failed")

    monkeypatch.setattr(torch.Tensor, "__matmul__", failed_matmul)
    with pytest.raises(RuntimeError, match="CPU GEMM failed"):
        int8_convrot.detect_int8_rotation()


def test_an_exact_tie_rounds_to_even_and_the_codes_stay_within_127() -> None:
    """A rotated row of [127, 2.5] gives the scale exactly 1.0 and the second element the exact tie
    2.5: round-to-nearest-EVEN keeps it at 2 (round-half-up would give 3), and -2.5 keeps -2 (away
    from zero would give -3). The scale itself must be exactly 1.0, in every chunking: the
    construction is chosen so every partial sum of the rotation is an exact fp32 multiple of 1/512,
    so any BLAS accumulation order lands on the same bits."""
    rotated_target = torch.zeros(2, GROUP)
    rotated_target[0, 0] = 127.0
    rotated_target[0, 1] = 2.5
    rotated_target[1, 0] = -127.0
    rotated_target[1, 1] = -2.5
    # H is symmetric and orthonormal, so rotating this weight lands exactly on the target.
    weight = rotated_target @ build_regular_hadamard(GROUP)

    for row_chunk in range(1, 49):
        payload = int8_convrot.quantize_dense_to_int8convrot(weight, "tie", row_chunk=row_chunk)
        assert payload.weight[0, :3].tolist() == [127, 2, 0]
        assert payload.weight[1, :3].tolist() == [-127, -2, 0]
        assert payload.weight_scale.shape == (2, 1)
        assert payload.weight_scale[0, 0].item() == 1.0
        assert payload.weight_scale[1, 0].item() == 1.0

    payload = int8_convrot.quantize_dense_to_int8convrot(weight, "tie")

    assert payload.weight[0, :3].tolist() == [127, 2, 0]
    assert payload.weight[1, :3].tolist() == [-127, -2, 0]
    assert payload.weight_scale.shape == (2, 1)
    assert payload.weight_scale[0, 0].item() == 1.0
    assert payload.weight_scale[1, 0].item() == 1.0
    q_ref, s_ref, _ = _reference_encode(weight.numpy())
    assert torch.equal(payload.weight, torch.from_numpy(q_ref))
    assert torch.equal(payload.weight_scale.view(torch.int32), torch.from_numpy(s_ref.view(np.int32)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize(
    ("rows", "cols", "seed", "flavor"),
    [
        (12, 256, 1, "normal"),
        (7, 512, 2, "zero_row_and_outliers"),
        (33, 768, 3, "tiny"),
        (128, 1024, 4, "negative"),
        (64, 4096, 5, "zero"),
        (12, 512, 6, "mixed_groups"),
        (128, 256, 7, "normal"),
        (16, 512, 8, "zero_row_and_outliers"),
        (64, 1024, 12, "fine_grid"),
    ],
    ids=[
        "single_group",
        "zero_row_and_outliers",
        "tiny_multiple_groups",
        "negative_4_groups",
        "all_zero_16_groups",
        "mixed_groups",
        "square",
        "outliers_second_group",
        "fine_grid",
    ],
)
def test_the_payload_matches_the_reference_encoder_byte_for_byte(
    rows: int, cols: int, seed: int, flavor: str, dtype: torch.dtype
) -> None:
    """Zero rows, outliers, multiple groups, single and many groups, at three source
    widths -- the codes and the scales byte for byte the reference's, and the payload shaped as the
    storage contract says: int8 codes [N, K], fp32 scales [N, 1], one resident byte per element plus
    4 per row. The fixtures rotate exactly (see ``_make_weight``), so the comparison holds on any
    BLAS."""
    weight = _make_weight(rows, cols, seed, flavor, dtype)

    payload = int8_convrot.quantize_dense_to_int8convrot(weight, "blocks.0.proj")

    q_ref, s_ref, _ = _reference_encode(weight.float().numpy())
    assert payload.weight.dtype is torch.int8
    assert payload.weight.shape == (rows, cols)
    assert torch.equal(payload.weight, torch.from_numpy(q_ref))
    assert payload.weight_scale.dtype is torch.float32
    assert payload.weight_scale.shape == (rows, 1)
    assert torch.equal(payload.weight_scale.view(torch.int32), torch.from_numpy(s_ref.view(np.int32)))
    assert payload.out_features == rows
    assert payload.in_features == cols
    assert payload.nbytes() == rows * cols + 4 * rows


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize(
    ("rows", "cols"),
    [(1, 256), (2, 256), (3, 256), (8, 256), (4, 512), (5, 512)],
    ids=["1_row", "2_rows", "3_rows", "8_rows", "4_rows_2_groups", "5_rows_2_groups"],
)
@pytest.mark.parametrize("flavor", ["normal", "tiny"], ids=["normal", "tiny"])
def test_a_tiny_layer_matches_the_reference_byte_for_byte(
    rows: int, cols: int, flavor: str, dtype: torch.dtype
) -> None:
    """Below ~11 rows torch and numpy pick other BLAS kernels (gemv against gemm, other ones again in
    MKL), which on inexact inputs disagree in the rotation's last bit. These layers rotate exactly,
    so codes and scales still match the reference bit for bit."""
    weight = _make_weight(rows, cols, 9, flavor, dtype)

    payload = int8_convrot.quantize_dense_to_int8convrot(weight, "tiny")

    q_ref, s_ref, _ = _reference_encode(weight.float().numpy())
    assert torch.equal(payload.weight, torch.from_numpy(q_ref))
    assert torch.equal(payload.weight_scale.view(torch.int32), torch.from_numpy(s_ref.view(np.int32)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("row_chunk", [1, 3, 7, 12, 16, 24, 48])
def test_no_byte_of_the_payload_depends_on_the_row_chunk_size(row_chunk: int, dtype: torch.dtype) -> None:
    """The rotation is row-independent, so encoding in one pass, in several, or one row at a time
    yields the same payload. Holds bit for bit where the rotation is exact; on other inputs the chunk
    size, with the BLAS library, the CPU and the thread count, decides which kernel runs and so the
    rotation's last bit: on x86 (AMD Zen 4) with MKL, changing the chunk alone moved scales by up to 6
    ulps, and a code near a rounding tie can flip by one."""
    weight = _make_weight(48, 512, 11, "normal", dtype)

    whole = int8_convrot.quantize_dense_to_int8convrot(weight, "chunked", row_chunk=48)
    chunked = int8_convrot.quantize_dense_to_int8convrot(weight, "chunked", row_chunk=row_chunk)

    assert torch.equal(chunked.weight, whole.weight)
    assert torch.equal(chunked.weight_scale.view(torch.int32), whole.weight_scale.view(torch.int32))


@pytest.mark.slow
@pytest.mark.parametrize(("row_chunk", "cols"), sorted(planned_int8_cuda_geometries()))
def test_integrated_cuda_candidate_matches_cpu_payload_bytes(monkeypatch, row_chunk: int, cols: int) -> None:
    """GB10 and N1X must keep CPU codes and scales at every qualified CUDA chunk shape."""
    if not torch.cuda.is_available():
        pytest.skip("requires a validated integrated-CUDA PyTorch build and CUDA")
    device = torch.device("cuda", torch.cuda.current_device())
    free_bytes = dense_weights._cuda_conversion_memory_free(device, "int8")
    if free_bytes is None:
        pytest.skip("requires the validated GB10 or N1X build, device, and CuBLAS settings")

    # Real projections have full CPU chunks even when a single CUDA chunk spans 640 or 1152 rows.
    rows = math.lcm(row_chunk, 256)
    source_bytes = rows * cols * torch.bfloat16.itemsize
    elements = rows * cols
    scratch = row_chunk * cols * 64 + GROUP**2 * torch.float32.itemsize
    peak = 2 * source_bytes + 2 * elements + 2 * rows * torch.float32.itemsize + scratch
    if free_bytes < peak + max(512 * 2**20, peak // 4):
        pytest.skip("insufficient integrated memory for the bounded integrated CUDA encoder check")
    generator = torch.Generator().manual_seed(cols)
    exponents = torch.linspace(-24, 24, rows).unsqueeze(1)
    weight = (torch.randn(rows, cols, generator=generator) * torch.exp2(exponents)).to(torch.bfloat16)
    weight[:, ::5] *= 2**-14
    weight[:, 1::7] *= 2**12
    weight[:5].zero_()
    weight[0, : 7 * GROUP : GROUP] = torch.tensor(
        [2032.0, 39.75, 40.0, 40.25, -39.75, -40.0, -40.25], dtype=torch.bfloat16
    )
    # Splitting the rotation into two sums would keep the tiny term and change the first code to 3.
    weight[1, [0, 128, 129, 130]] = torch.tensor([1032, 2**-14, -996, 4], dtype=torch.bfloat16)
    weight[2] = -weight[1]
    weight[3].fill_(131072.0)

    cpu = int8_convrot.quantize_dense_to_int8convrot(weight, "integrated", row_chunk=256)
    rotations = []
    rotate = Int8Rotation._rotate

    def observe_rotation(self: Int8Rotation, source: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        rotations.append((source.device, source.shape, self))
        return rotate(self, source, rotation)

    monkeypatch.setattr(Int8Rotation, "_rotate", observe_rotation)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        cuda = dense_weights._encode_int8_weight(
            weight,
            "integrated",
            torch.bfloat16,
            row_chunk,
            encode_device=device,
        )
        assert torch.is_autocast_enabled("cuda")
    torch.cuda.synchronize(device)

    assert rotations == [(device, (row_chunk * cols // GROUP, GROUP), Int8Rotation.FULL)] * (rows // row_chunk)
    assert cuda is not None
    assert not torch.is_autocast_enabled("cuda")
    assert cuda.weight.device == cuda.weight_scale.device == CPU
    assert cuda.weight.dtype == cpu.weight.dtype == torch.int8
    assert cuda.weight_scale.dtype == cpu.weight_scale.dtype == torch.float32
    assert torch.equal(cuda.weight, cpu.weight)
    assert torch.equal(cuda.weight_scale.view(torch.int32), cpu.weight_scale.view(torch.int32))
    assert cuda.weight[0, : 7 * GROUP : GROUP].tolist() == [127, 2, 2, 3, -2, -2, -3]
    assert cuda.weight[1:3, 0].tolist() == [2, -2]


def test_int8_payload_validation_disables_ambient_cpu_autocast_and_restores_it() -> None:
    weight = torch.full((1, GROUP), 131072.0, dtype=torch.bfloat16)
    reference = dense_weights._encode_int8_weight(weight, "autocast", torch.bfloat16, 1)

    with torch.autocast(device_type="cpu", dtype=torch.float16):
        assert torch.is_autocast_enabled("cpu")
        actual = dense_weights._encode_int8_weight(weight, "autocast", torch.bfloat16, 1)
        assert torch.is_autocast_enabled("cpu")

    assert not torch.is_autocast_enabled("cpu")
    assert actual is not None and reference is not None
    assert torch.equal(actual.weight, reference.weight)
    assert torch.equal(actual.weight_scale.view(torch.int32), reference.weight_scale.view(torch.int32))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16], ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("row_chunk", [128, 256, 512])
def test_a_production_sized_layer_is_chunk_invariant(row_chunk: int, dtype: torch.dtype) -> None:
    """The same, at a real layer's width: 512x4096 is what a transformer projection looks like, and
    the 256-row chunk is what production encodes with on the CPU."""
    weight = _make_weight(512, 4096, 0, "normal", dtype)

    whole = int8_convrot.quantize_dense_to_int8convrot(weight, "wide", row_chunk=512)
    chunked = int8_convrot.quantize_dense_to_int8convrot(weight, "wide", row_chunk=row_chunk)

    assert torch.equal(chunked.weight, whole.weight)
    assert torch.equal(chunked.weight_scale.view(torch.int32), whole.weight_scale.view(torch.int32))


# --- The encoder: refusals ----------------------------------------------------------------------


def test_a_weight_that_is_not_a_matrix_is_refused() -> None:
    with pytest.raises(ValueError, match=r"blocks\.0\.proj.*2-D"):
        int8_convrot.quantize_dense_to_int8convrot(torch.zeros(64), "blocks.0.proj")


@pytest.mark.parametrize(
    ("rows", "cols"),
    [(12, 250), (12, 255), (0, 256), (12, 0), (0, 0)],
    ids=["width_not_a_multiple", "width_one_short", "no_rows", "no_columns", "empty"],
)
def test_a_shape_the_rotation_cannot_divide_is_refused_naming_the_layer(rows: int, cols: int) -> None:
    with pytest.raises(ValueError, match=r"blocks\.0\.proj"):
        int8_convrot.quantize_dense_to_int8convrot(torch.zeros(rows, cols), "blocks.0.proj")


@pytest.mark.parametrize(
    "dtype",
    [torch.int64, torch.bool, torch.uint8, torch.float64],
    ids=["int64", "bool", "uint8", "float64"],
)
def test_a_weight_outside_the_storage_widths_is_refused_naming_the_layer(dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match=r"blocks\.2\.mlp"):
        int8_convrot.quantize_dense_to_int8convrot(torch.zeros(12, 512, dtype=dtype), "blocks.2.mlp")


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")], ids=["nan", "inf", "neg_inf"])
def test_a_nonfinite_weight_is_refused_naming_the_layer(bad: float) -> None:
    weight = torch.zeros(12, 512)
    weight[3, 7] = bad

    with pytest.raises(ValueError, match=r"blocks\.2\.mlp"):
        int8_convrot.quantize_dense_to_int8convrot(weight, "blocks.2.mlp")


@pytest.mark.parametrize(
    ("value", "dtype"),
    [(2.0e38, torch.float32), (float(torch.finfo(torch.bfloat16).max), torch.bfloat16)],
    ids=["fp32_extreme", "bf16_max"],
)
def test_extreme_finite_weights_are_refused_as_rotation_overflow(value: float, dtype: torch.dtype) -> None:
    """A row of 2e38 (fp32) or bf16's max, signed like the first column of the Hadamard matrix, is
    FINITE source whose fp32 rotation overflows: its exact rotated[0] is 16 times the value, and every
    term is positive, so no summation order can stay in range and the scale comes out non-finite.
    (A constant row would not do: its exact rotation is the value itself, and whether a partial sum
    overflows depends on the BLAS's summation order.) Refusing is correct -- the reference's own fp32
    arithmetic overflows the same way -- but the message must name the overflow cause: telling the
    caller their weights are non-finite misdescribes a finite source. A NaN source keeps the
    non-finite wording, so the two causes stay distinguishable. The layer stays dense either way."""
    pattern = torch.sign(build_regular_hadamard(GROUP)[:, 0]).repeat(2)
    extreme = (value * pattern).to(dtype).expand(12, 512).contiguous()

    with pytest.raises(ValueError) as refused:
        int8_convrot.quantize_dense_to_int8convrot(extreme, "blocks.3.mlp")
    message = str(refused.value)
    assert "blocks.3.mlp" in message
    assert "overflow" in message

    nan_weight = torch.zeros(12, 512)
    nan_weight[3, 7] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        int8_convrot.quantize_dense_to_int8convrot(nan_weight, "blocks.3.mlp")


@pytest.mark.parametrize("row_chunk", [0, -1])
def test_a_nonpositive_row_chunk_is_refused(row_chunk: int) -> None:
    weight = torch.zeros(12, 512)

    with pytest.raises(ValueError, match="row_chunk"):
        int8_convrot.quantize_dense_to_int8convrot(weight, "layer", row_chunk=row_chunk)


# --- The fp16 fallback decode -------------------------------------------------------------------


def test_a_constant_fp16_row_survives_the_round_trip() -> None:
    """A constant FP16 row of width 256 and value 1e-6 must survive the round trip.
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
    """The fp16 decode is the FP32 decode with a single
    final cast -- no intermediate rounding at the narrow width. The scales have 8 significant bits
    (``code * scale`` needs at most 15, so the fp32 decode is exact in any order, and the fp16
    decode's row chunks and the whole-weight fp32 matmul agree bit for bit on any BLAS), while the
    product does not fit fp16's 11 bits. The "tiny" scale stays below fp16's smallest subnormal. The
    maximum finite fp16 value (65504) must decode finite, and keeps its unrounded scale: fl32(65504 /
    127) is ~515.8, which fp16 rounds to 516, and 127 * 516 overflows, so a decode at fp16 width is
    caught. The fp32 decode is exact anyway: 127 * fl32(65504 / 127) rounds to exactly 65504.0 and
    the derotation adds at most 256 terms of +-4094, so every partial sum is exact in fp32."""
    if flavor == "maximum_finite":
        weight = torch.full((rows, cols), 65504.0, dtype=torch.float16)
    else:
        weight = _make_weight(rows, cols, 21, flavor, torch.float16)
    q, s = _quantize(weight.float(), eight_bit_scale=flavor != "maximum_finite")
    if flavor == "tiny":
        assert s.max().item() < 2.0**-24  # fp16 widening would flush code * scale to zero
    _assert_decode_is_exact(q, s)
    layer = Int8ConvrotLinear(q, s, convrot=True)

    fp32 = layer._dequantized_weight(CPU, torch.float32)
    fp16 = layer._dequantized_weight(CPU, torch.float16)

    assert fp16.dtype is torch.float16
    assert torch.isfinite(fp16).all()
    assert torch.equal(fp16, fp32.to(torch.float16))
    if flavor != "zero":
        assert fp16.any()  # the comparison is not between two all-zero decodes


@pytest.mark.parametrize(
    "scale",
    [torch.tensor(129 * 2.0**-14), torch.tensor([129 * 2.0**-14]), torch.tensor([[129 * 2.0**-14]])],
    ids=["scalar", "one_dimensional", "unit_square"],
)
def test_the_fp16_fallback_decode_handles_per_tensor_scales(scale: torch.Tensor) -> None:
    """``check_int8_scale_layout`` documents per-tensor scales -- a scalar, ``[1]``, ``[1, 1]`` -- as
    a supported layout, and the base decode slices only per-row scales (``dequantize_convrot_weight``'s
    ``per_row`` check), broadcasting a per-tensor scale whole. The fp16 fallback must do the same: a
    chunked slice of a per-tensor scale is out of range or empty from the second chunk on. 32 rows
    make the chunk 4, so the crash is reached rather than masked by a single-chunk layer. The scale
    has 8 significant bits (129 * 2**-14) so the chunked fp16 and whole-weight fp32 derotations are both
    exact, while ``code * scale`` still does not fit fp16."""
    torch.manual_seed(23)
    weight = torch.randn(32, 2 * GROUP)
    q, _ = _quantize(weight)
    _assert_decode_is_exact(q, scale)
    layer = Int8ConvrotLinear(q, scale, convrot=True)

    fp32 = layer._dequantized_weight(CPU, torch.float32)
    fp16 = layer._dequantized_weight(CPU, torch.float16)

    assert fp16.dtype is torch.float16
    assert torch.equal(fp16, fp32.to(torch.float16))


def test_the_fp16_fallback_decode_scales_a_one_dimensional_per_row_scale() -> None:
    """``check_int8_scale_layout`` also accepts the per-row scale as ``[out]``; ``as_column_scale``
    shapes it ``[out, 1]`` before the chunk loop, so the per-row slice is unchanged. Pinned next to
    the per-tensor test because that fix touches exactly this branch."""
    torch.manual_seed(24)
    weight = torch.randn(32, 2 * GROUP)
    q, s = _quantize(weight, eight_bit_scale=True)
    _assert_decode_is_exact(q, s)
    layer = Int8ConvrotLinear(q, s.squeeze(1), convrot=True)

    fp32 = layer._dequantized_weight(CPU, torch.float32)
    fp16 = layer._dequantized_weight(CPU, torch.float16)

    assert torch.equal(fp16, fp32.to(torch.float16))


def test_the_fp16_decode_is_not_recast_by_a_callers_autocast() -> None:
    """The model cache runs forwards under autocast, and CPU autocast casts an fp32 matmul to bf16:
    an unguarded derotation would hand back a bf16 tensor from an fp16 request. A non-degenerate
    weight, where the recast shows in the values too: the scales have 8 significant bits so the fp32
    decode is exact in any chunking and only a recast to bf16 can make the two differ."""
    torch.manual_seed(31)
    weight = torch.randn(48, 512) * 0.05
    q, s = _quantize(weight, eight_bit_scale=True)
    _assert_decode_is_exact(q, s)
    layer = Int8ConvrotLinear(q, s, convrot=True)

    fp32 = layer._dequantized_weight(CPU, torch.float32)
    with torch.autocast(device_type="cpu", enabled=True):
        decoded = layer._dequantized_weight(CPU, torch.float16)

    assert decoded.dtype is torch.float16
    assert torch.equal(decoded, fp32.to(torch.float16))


def test_the_fp16_fallback_decode_runs_on_meta_devices_where_bf16_does() -> None:
    """``torch.autocast`` rejects ``device_type="meta"``, so the fp16 branch's autocast guard must not
    apply there: meta carries no compute for autocast to recast, and the guardless bf16 path already
    decodes on meta shape-only (the streaming test in ``test_int8_convrot.py``). Same construction:
    CPU buffers, decode requested on the meta device."""
    torch.manual_seed(25)
    weight = torch.randn(16, GROUP)
    q, s = _quantize(weight)
    layer = Int8ConvrotLinear(q, s, convrot=True)
    meta = torch.device("meta")

    bf16 = layer._dequantized_weight(meta, torch.bfloat16)
    fp16 = layer._dequantized_weight(meta, torch.float16)

    assert bf16.shape == (16, GROUP) and bf16.device.type == "meta"
    assert fp16.dtype is torch.float16 and fp16.shape == (16, GROUP) and fp16.device.type == "meta"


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


# --- Install and forward -----------------------------------------------------------------------


def test_the_encoded_layer_matches_the_dense_weight_with_int8_compute_off() -> None:
    """Encode a dense weight, install it as Int8ConvrotLinear (convrot, group
    256), and with int8_compute off the forward matches the dense reference within the int8 floor:
    the per-element weight error stays under 2x the row scale, the zero row stays exactly zero, the
    round trip meets the reference's own relative bound, and the output error is bounded by the
    weight error carried through x."""
    weight = _make_weight(48, 512, 41, "normal", torch.float32)
    weight[0] = 0
    payload = int8_convrot.quantize_dense_to_int8convrot(weight, "blocks.0.attn.to_out")
    layer = Int8ConvrotLinear(payload.weight, payload.weight_scale, convrot=True, group_size=256)

    torch.manual_seed(42)
    x = torch.randn(5, 512)
    got = layer(x)
    ref = F.linear(x, weight)

    decoded = dequantize_convrot_weight(payload.weight, payload.weight_scale, convrot=True, dtype=torch.float32)
    assert (decoded - weight).abs().max().item() <= 2 * payload.weight_scale.max().item()
    assert not decoded[0].any()
    assert np.linalg.norm((decoded - weight).numpy()) < 0.02 * np.linalg.norm(weight.numpy())
    bound = x.abs().max().item() * (decoded - weight).abs().sum(dim=1).max().item()
    assert (got - ref).abs().max().item() <= bound


def test_int8_compute_on_routes_the_encoded_layer_to_the_kernels(fake_kernels, caplog) -> None:
    """The same encoded layer with int8_compute on: the rotated layer of a group-256 width takes the
    int8 kernels (the fake records the call and marks its output), and nothing retires or warns."""
    weight = _make_weight(48, 512, 43, "normal", torch.float32)
    payload = int8_convrot.quantize_dense_to_int8convrot(weight, "blocks.1.ffn")
    layer = Int8ConvrotLinear(payload.weight, payload.weight_scale, convrot=True, group_size=256)

    torch.manual_seed(44)
    x = torch.randn(2, 512)
    out = layer(x)

    assert fake_kernels.calls == [2]
    assert _served_by_the_kernels(caplog)
    torch.testing.assert_close(out, _dequantized(layer, x) + MARK)


def test_the_fallback_leaves_the_activation_unmodified() -> None:
    """The original activation reaches the fallback unmodified."""
    weight = _make_weight(48, 512, 45, "normal", torch.float32)
    payload = int8_convrot.quantize_dense_to_int8convrot(weight, "layer")
    layer = Int8ConvrotLinear(payload.weight, payload.weight_scale, convrot=True, group_size=256)

    torch.manual_seed(46)
    x = torch.randn(3, 512)
    before = x.clone()

    layer(x)

    assert torch.equal(x, before)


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
