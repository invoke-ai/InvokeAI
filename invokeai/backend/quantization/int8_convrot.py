"""Runtime support for Comfy "int8_tensorwise + convrot" quantized linears.

``int8_tensorwise`` is a ComfyUI-wide scheme, not one architecture's format: the same
spelling appears on MiniMax H3 (the first consumer here), Krea-2, and whatever Comfy-Org
publishes next. It therefore lives beside the other schemes in ``backend/quantization``
rather than in an architecture package, so a second architecture costs a call site and not
a second copy of the mathematics.

A quantized linear stores its weight as symmetric per-output-channel int8:

- ``<layer>.weight``: int8 ``[out, in]``
- ``<layer>.weight_scale``: float32 ``[out, 1]``
- ``<layer>.comfy_quant``: a uint8 JSON marker, e.g.
  ``{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}``

With ``convrot``, the weights were rotated along the input dimension before
quantization: ``W_rot = grouped_256(W) @ H^T`` where ``H`` is the normalized
REGULAR Hadamard matrix built from the 4x4 seed ``[[1,1,1,-1],[1,1,-1,1],
[1,-1,1,1],[-1,1,1,1]]`` by Kronecker powers (sizes are powers of 4) and scaled
by ``1/sqrt(size)``. This ``H`` is symmetric and orthonormal (``H == H.T``,
``H @ H == I``), so recovering the un-rotated weight is the SAME grouped matmul:
``W = grouped_256(W_rot) @ H``. (Semantics verified against
Comfy-Org/comfy-quants and comfy-kitchen ``tensor/int8_utils.py`` — reimplemented
here, not copied.)

By default we target bf16 compute with int8 *storage*: ``Int8ConvrotLinear`` keeps
the int8 weight and scale resident (4.6x smaller than bf16) and materializes the
dequantized, derotated bf16 weight per forward call. With ``int8_compute`` on, a
rotated layer instead rotates and quantizes the activation and runs an int8 GEMM, as
Comfy's W8A8 kernels do (see ``int8_matmul``). The derotation is a
``[out, in/256, 256] @ [256, 256]`` matmul — a rounding error next to the
transformer forward itself — and the transient bf16 weight (<= ~310 MB for H3's
largest layer) has to fit inside the calling node's working-memory reservation:
``dequantizing_linear.peak_dequant_transient_bytes`` is what a denoise node adds to
its estimate for that, since the model's resident size does not account for it.

The same scheme also exists at 4 bits, written under two names: ``convrot_w4a4``
(comfy-kitchen's released layout, always rotated) and ``int4_tensorwise`` (with a
``convrot`` flag, from comfy-kitchen's unreleased int4 PR). Both store
``<layer>.weight`` as int8 ``[out, in/2]`` holding two signed 4-bit codes per byte,
the LOW nibble first -- the opposite of nvfp4's order -- and a per-output-row scale.
Every other step is the int8 decode. ComfyUI-GGUF's ``Q4_CR`` is the same layout in a
GGUF container (see ``gguf.loaders``). Established against real Krea-2 Turbo builds of
all three: decoding them this way reaches cosine 0.984-0.987 against the bf16 weights,
the 4-bit floor, where the high nibble first lands at 0.00 and skipping the derotation
at 0.06. A loader opts into the 4-bit layouts (``accept_int4``): without a checkpoint
to check a model family against, it keeps refusing them.
"""

import contextlib
import functools
import json
import math
import struct
import sys
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import torch

from invokeai.backend.model_manager.memory_capacity import require_host_scratch
from invokeai.backend.quantization.dense_decode import (
    cast_dense_aliases,
    finite_check_scratch_bytes,
    require_finite_dense_weight,
    tensor_view_key,
)
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear
from invokeai.backend.quantization.fp8_scaled import (
    COMFY_QUANT_SUFFIX,
    FP8_WEIGHT_DTYPES,
    INPUT_SCALE_SUFFIXES,
    WEIGHT_SCALE_SUFFIXES,
    can_stay_quantized,
    is_castable_float,
    iter_weight_scale_pairs,
    strip_layer_path_prefix,
)
from invokeai.backend.quantization.int8_matmul import (
    KERNEL_ROTATION_GROUP_SIZE,
    can_use_int8_matmul,
    int8_linear,
)
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.ram import HostMemoryReserver, _source_is_mapped, reserve_host_room, state_dict_cast_bytes
from invokeai.backend.util.weight_transfer import copy_weight_to_device

logger = InvokeAILogger.get_logger(__name__)

_T = TypeVar("_T")

CONVROT_GROUP_SIZE = 256

_HADAMARD_SEED = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))

INT8_TENSORWISE_FORMAT = "int8_tensorwise"
CONVROT_W4A4_FORMAT = "convrot_w4a4"
INT4_TENSORWISE_FORMAT = "int4_tensorwise"
INT4_CONVROT_FORMATS = frozenset({CONVROT_W4A4_FORMAT, INT4_TENSORWISE_FORMAT})
# Formats whose layout is rotated by definition, so their markers carry no `convrot` flag.
_ALWAYS_ROTATED_FORMATS = frozenset({CONVROT_W4A4_FORMAT})


@dataclass(frozen=True)
class ConvrotLayout:
    """How a marked layer is stored, as far as decoding it is concerned."""

    packed_int4: bool
    convrot: bool
    group_size: int


def marker_layout(marker: Mapping[str, Any]) -> ConvrotLayout:
    """The storage a marker declares. The one place a marker's format is interpreted.

    Every step that touches a marked layer -- the size prediction, the split, the swap -- asks this, so they
    cannot disagree about whether a layer is packed or rotated. ``convrot_w4a4`` carries no ``convrot`` flag
    because the layout is always rotated; ``quant_group_size`` and ``linear_dtype`` beside it only steer
    Comfy's kernels and change nothing about the stored weight.
    """
    fmt = marker.get("format")
    if fmt not in INT4_CONVROT_FORMATS and fmt != INT8_TENSORWISE_FORMAT:
        raise ValueError(f"{marker!r} is not an int8 or int4 convrot marker.")
    convrot = fmt in _ALWAYS_ROTATED_FORMATS or bool(marker.get("convrot", False))
    group_size = marker.get("convrot_groupsize", CONVROT_GROUP_SIZE)
    if not isinstance(group_size, int) or isinstance(group_size, bool) or group_size <= 0:
        raise ValueError(f"{marker!r} declares no usable convrot_groupsize.")
    return ConvrotLayout(packed_int4=fmt in INT4_CONVROT_FORMATS, convrot=convrot, group_size=group_size)


def accepted_convrot_formats(accept_int4: bool) -> frozenset[str]:
    """The marker formats a loader decodes: always int8, and the 4-bit layouts where it opted in."""
    return INT4_CONVROT_FORMATS | {INT8_TENSORWISE_FORMAT} if accept_int4 else frozenset({INT8_TENSORWISE_FORMAT})


# Per-layer side-channel entries the int8 path reads elsewhere or cannot use at all; see
# `drop_unconsumed_quantization_sidecars`.
_UNCONSUMED_SIDECAR_SUFFIXES = (COMFY_QUANT_SUFFIX, *INPUT_SCALE_SUFFIXES)

# Rows `dequantize_convrot_weight` decodes per pass. Its float32 intermediates are two copies of what it decodes, so an
# LLM's embedding or LM head (248320 x 4096, widened on load) decoded whole would need 7.6 GiB of them on top of the
# result; 16384 rows of that width need 512 MiB. A weight of at most that many rows decodes in one pass, as before.
DEQUANTIZE_ROWS_PER_PASS = 16384


def check_hadamard_size(size: int) -> None:
    """Refuse a rotation width this scheme has no Hadamard for.

    Called at *construction* as well as at build time. The matrix itself is now minted lazily on
    the first forward, so without this a checkpoint declaring, say, ``convrot_groupsize: 512`` --
    a power of 2, not of 4, and divisible into plenty of real layer widths -- would load, cache and
    reach VRAM, then raise out of the middle of generation with no layer or file named.
    """
    if size < 4 or (size & (size - 1)) != 0 or (size.bit_length() - 1) % 2 != 0:
        raise ValueError(f"Regular Hadamard size must be a power of 4, got {size}")


def build_regular_hadamard(size: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Normalized regular Hadamard matrix of a power-of-4 size (CPU tensor)."""
    check_hadamard_size(size)
    h4 = torch.tensor(_HADAMARD_SEED, dtype=torch.float64, device="cpu")
    h = h4
    while h.shape[0] < size:
        h = torch.kron(h, h4)
    return (h / (size**0.5)).to(dtype)


def _hadamard_build_peak_bytes(size: int, dtype: torch.dtype = torch.float32) -> int:
    """Bound the float64 seed, product and normalization scratch, and the result."""
    return (len(_HADAMARD_SEED) ** 2 + 2 * size**2) * torch.float64.itemsize + size**2 * dtype.itemsize


# One derotation matrix per (size, device, dtype), shared by every layer that needs it.
#
# The matrix is a constant of the scheme, so a per-module copy was pure duplication: Krea-2's
# transformer has 264 Linears and the Qwen3-VL encoder several hundred more, at a 256x256 fp32
# buffer (262144 bytes) each. That cost was paid three times over:
#
#  - 69 MB / ~92 MB of byte-identical RAM, charged to the cache entry by `calc_module_size`, which
#    sums `model.buffers()`;
#  - the same again on the compute device and NOT charged, because `CachedModelWithPartialLoad`
#    sizes itself from `model.state_dict()` and a non-persistent buffer is not in it -- while
#    `_move_non_persistent_buffers_to_device` copies every one of them to the device on each lock;
#  - a fresh `.to(dtype)` copy per layer per forward, since the buffer was fp32 and compute is
#    bf16: tens of thousands of identical 128 KB allocations over a 50-step generation.
#
# Lifetime: entries are minted on demand and never evicted, and nothing here is tied to a model's
# lifetime -- an entry outliving the model that minted it is reused by the next load on the same
# device. The bound is the set of group sizes checkpoints actually declare (256 in every build
# seen; 64 is expressible) times the compute device and dtype, i.e. a handful of <=256 KB tensors
# for the life of the process. A checkpoint declaring an absurd group size would pin more, but it
# runs into `build_regular_hadamard` first, whose fp64 Kronecker build of the same matrix is the
# larger cost by far.
_HADAMARD_CACHE: dict[tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def shared_regular_hadamard(size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """The derotation matrix for ``size``, shared across every layer using it on ``(device, dtype)``.

    Returned tensors are shared and must be treated as read-only. :func:`build_regular_hadamard`
    stays pure and is what callers building their own (e.g. a quantizer's forward rotation) use.
    """
    key = (size, device, dtype)
    matrix = _HADAMARD_CACHE.get(key)
    if matrix is None:
        matrix = build_regular_hadamard(size, dtype).to(device=device)
        _HADAMARD_CACHE[key] = matrix
    return matrix


def parse_comfy_quant_bytes(raw: bytes, *, strict: bool = False) -> dict:
    """Decode the raw bytes of a ``<layer>.comfy_quant`` blob into its JSON dict, or ``{}``.

    Tolerant on purpose, and it has to be: this runs over *every* marker in the file before the
    loader knows which format it is dealing with, so a blob belonging to some other scheme decides
    whether an fp8 checkpoint loads at all. Comfy pads these to a fixed width with NUL bytes -- the
    fp8 reader documents that and strips it -- and a strict parse turns a padded marker into
    `JSONDecodeError: Extra data` out of the middle of a load, naming neither the file nor the key.

    Once the layer is known to carry NVFP4, strict decoding prevents a corrupt marker from
    silently discarding the producer's full-precision hint.

    Takes bytes rather than a tensor so the safetensors *header* reader -- which seeks to a blob's
    offsets and never materializes a tensor -- reads markers the same way the state-dict readers do.
    """
    try:
        parsed = json.loads(raw.decode("utf-8", errors="strict" if strict else "replace").rstrip("\x00"))
    except (ValueError, RecursionError) as e:
        if strict:
            raise ValueError("invalid comfy_quant marker") from e
        return {}
    if not isinstance(parsed, dict):
        if strict:
            raise ValueError("expected a JSON object in comfy_quant")
        return {}
    return parsed


def parse_comfy_quant_marker(blob: torch.Tensor, *, strict: bool = False) -> dict:
    """Decode a ``<layer>.comfy_quant`` uint8 tensor into its JSON dict, or ``{}`` unless strict."""
    if strict:
        if not isinstance(blob, torch.Tensor) or blob.dtype != torch.uint8:
            raise ValueError("expected a uint8 comfy_quant marker")
        return parse_comfy_quant_bytes(blob.cpu().numpy().tobytes(), strict=True)
    try:
        raw = blob.cpu().numpy().tobytes()
    except Exception:
        return {}
    return parse_comfy_quant_bytes(raw)


def full_precision_matmul_hint(path: str, *entries: Mapping[str, Any]) -> bool:
    """An INT8 or NVFP4 producer can require decoded compute in either the marker or the header."""
    required = False
    for entry in entries:
        hint = entry.get("full_precision_matrix_mult", False)
        if not isinstance(hint, bool):
            raise ValueError(f"Layer '{path}': full_precision_matrix_mult must be a boolean")
        required |= hint
    return required


def precision_hints_for_formats(header_layers: Mapping[str, Any], formats: Iterable[str]) -> dict[str, dict[str, bool]]:
    """Keep safety requirements for the listed formats, so absent hints cannot clear them across shards."""
    accepted = (None, *formats)
    return {
        path: {"full_precision_matrix_mult": True}
        for path, entry in header_layers.items()
        if isinstance(entry, Mapping) and entry.get("format") in accepted and full_precision_matmul_hint(path, entry)
    }


def int8_precision_hints(header_layers: Mapping[str, Any]) -> dict[str, dict[str, bool]]:
    """Keep only INT8 safety requirements, so later shards cannot clear them or declare new formats."""
    return precision_hints_for_formats(header_layers, (INT8_TENSORWISE_FORMAT,))


def read_comfy_quant_markers(path: Path) -> dict[str, dict[str, Any]]:
    """Read every ``<layer>.comfy_quant`` marker from a safetensors file WITHOUT loading tensor
    data - header parse plus a seek per marker blob. Keys are the raw (un-renamed) layer names.

    Lets a loader reject unsupported quantization formats (e.g. the fp8_scaled repacks, which
    share this key layout) before committing to a ~20 GiB read, and model identification -- which
    sees only a header's dtypes and shapes -- check what a marker declares.

    Marker bytes go through the same tolerant parser the state-dict readers use. This reader runs
    FIRST, so a strict parse here is what a NUL-padded marker -- which Comfy writes, and which that
    parser exists to absorb -- would actually hit: a `JSONDecodeError` out of the middle of a load,
    naming neither the file nor the key.
    """
    markers: dict[str, dict[str, Any]] = {}
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
        header.pop("__metadata__", None)
        for key, entry in header.items():
            if not key.endswith(COMFY_QUANT_SUFFIX):
                continue
            start, end = entry["data_offsets"]
            f.seek(8 + header_len + start)
            markers[key[: -len(COMFY_QUANT_SUFFIX)]] = parse_comfy_quant_bytes(f.read(end - start))
    return markers


def as_column_scale(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """A per-output-channel scale shaped `[out, 1]`, so it multiplies down the rows.

    `check_int8_scale_layout` accepts `[out]` as well as `[out, 1]`, but broadcasting aligns
    *trailing* dimensions: `weight[out, in] * scale[out]` scales along the input axis instead. For a
    square weight that is silent -- measured at 0.82 correlation against the intended result, so the
    model loads and generates subtly wrong images -- and for every other shape it raises with a size
    mismatch that names neither the layer nor the cause.

    A scalar, `[1]` or `[1, 1]` is per-tensor and broadcasts correctly as it is, except `[1, 1]` on a 1-D
    weight, which would add a dimension to it (`[N] * [1, 1]` is `[1, N]`).

    The column is only for a 2-D weight. On a 1-D one -- the quantized norms a "quantize everything" repack ships
    -- a `[N]` scale is already elementwise, and making it `[N, 1]` broadcasts `[N] * [N, 1]` into an
    `[N, N]` matrix: a weight the model cannot load and, before it gets there, an allocation the
    load never reserved for (a 3072-wide norm becomes 9.4M elements).
    """
    if weight.dim() == 2 and scale.dim() == 1 and scale.shape[0] == weight.shape[0]:
        return scale.unsqueeze(1)
    if weight.dim() == 1 and scale.numel() == 1:
        return scale.reshape(1)
    return scale


def unpack_int4_codes(packed: torch.Tensor, dtype: torch.dtype = torch.int8) -> torch.Tensor:
    """The signed 4-bit codes ``[out, in]`` held two per byte in an int8 ``[out, in/2]`` tensor, as ``dtype``.

    Element ``2j`` is the LOW nibble, ``2j + 1`` the high one; reading them the other way round decodes to
    noise. Shifting left by four and back sign-extends the low nibble, the arithmetic right shift the high one,
    and each half is written straight into its interleaved slot of the result: no int8 copy of the codes and no
    separate cast, which measured 1.2-1.3x faster than unpacking to int8 first (RX 9060 XT, Krea-2 shapes).
    """
    codes = torch.empty(packed.shape[0], packed.shape[1], 2, dtype=dtype, device=packed.device)
    codes[..., 0] = (packed << 4) >> 4
    codes[..., 1] = packed >> 4
    return codes.view(packed.shape[0], packed.shape[1] * 2)


def dequantize_convrot_weight(
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    convrot: bool,
    dtype: torch.dtype,
    group_size: int = CONVROT_GROUP_SIZE,
    *,
    packed_int4: bool = False,
) -> torch.Tensor:
    """Recover the bf16/fp16 weight from int8 or packed int4 storage (and undo convrot if applied).

    A 2-D weight taller than `DEQUANTIZE_ROWS_PER_PASS` is decoded that many rows at a time into the result, which
    bounds the float32 intermediates. Scale, int4 packing and rotation all act within a row, so the passes decode the
    rows one pass would, bit for bit where the derotation is exact. Where it is inexact, a short last pass can take
    another BLAS kernel than a full one and differ in the last bits (measured on x86 with MKL at 512 columns: about
    450 of the fp32 elements of a last pass of 1, 3 or 5 rows after 16384 rows; the count depends on the width).
    """
    scale = as_column_scale(weight_q, weight_scale)
    rows = weight_q.shape[0] if weight_q.dim() == 2 else 0
    if weight_q.dim() != 2 or rows <= DEQUANTIZE_ROWS_PER_PASS:
        return _dequantize_convrot_rows(weight_q, scale, convrot, dtype, group_size, packed_int4)
    per_row = scale.dim() == 2 and scale.shape[0] == rows
    columns = weight_q.shape[1] * (2 if packed_int4 else 1)
    result = torch.empty((rows, columns), dtype=dtype, device=weight_q.device)
    for start in range(0, rows, DEQUANTIZE_ROWS_PER_PASS):
        block = slice(start, start + DEQUANTIZE_ROWS_PER_PASS)
        result[block] = _dequantize_convrot_rows(
            weight_q[block], scale[block] if per_row else scale, convrot, dtype, group_size, packed_int4
        )
    return result


def _dequantize_convrot_peak_bytes(
    weight_q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype, *, packed_int4: bool, convrot: bool
) -> int:
    """Peak bytes newly allocated while decoding one layer, excluding resident source tensors.

    Packed int4 keeps the float32 unpack tensor alive through multiplication and, for convrot, through the
    float32 derotation; those lifetimes are intentionally wider than the int8 path.
    """
    elements = weight_q.numel() * (2 if packed_int4 else 1)
    float_bytes = elements * torch.float32.itemsize
    output_bytes = elements * dtype.itemsize
    scale_cast_bytes = 0 if scale.dtype is torch.float32 else scale.numel() * torch.float32.itemsize
    if packed_int4:
        multiply_peak = 2 * float_bytes + scale_cast_bytes
        rotation_peak = (3 * float_bytes) if convrot else (2 * float_bytes + output_bytes)
        return max(multiply_peak, rotation_peak)
    return max(2 * float_bytes + scale_cast_bytes, float_bytes + output_bytes)


def _dequantize_layer_peak_bytes(
    weight_q: torch.Tensor, scale: torch.Tensor, layout: ConvrotLayout, dtype: torch.dtype
) -> int:
    """Peak bytes :func:`dequantize_convrot_weight` newly allocates for one layer, excluding resident source tensors
    and the derotation matrix. A weight taller than `DEQUANTIZE_ROWS_PER_PASS` is decoded in passes, but allocates the
    full result before the per-pass scratch, which `_dequantize_convrot_peak_bytes` sizes for one pass."""
    if weight_q.dim() == 2 and weight_q.shape[0] > DEQUANTIZE_ROWS_PER_PASS:
        rows = DEQUANTIZE_ROWS_PER_PASS
        chunk_scale = scale[:rows] if scale.dim() == 2 and scale.shape[0] == weight_q.shape[0] else scale
        output_bytes = weight_q.nelement() * (2 if layout.packed_int4 else 1) * dtype.itemsize
        return output_bytes + _dequantize_convrot_peak_bytes(
            weight_q[:rows], chunk_scale, dtype, packed_int4=layout.packed_int4, convrot=layout.convrot
        )
    return _dequantize_convrot_peak_bytes(
        weight_q, scale, dtype, packed_int4=layout.packed_int4, convrot=layout.convrot
    )


def dequantize_convrot_host_bytes(
    weight_q: torch.Tensor, scale: torch.Tensor, layout: ConvrotLayout, dtype: torch.dtype
) -> int:
    """Host bytes :func:`dequantize_convrot_weight` allocates to decode one marked layer to `dtype`: its result and
    scratch, and the derotation matrix a rotated 2-D layer builds. Charged whether or not the matrix is already
    shared, so an admission does not depend on what loaded before it."""
    peak = _dequantize_layer_peak_bytes(weight_q, scale, layout, dtype)
    if layout.convrot and weight_q.dim() == 2:
        peak += _hadamard_build_peak_bytes(layout.group_size)
    return peak


def _dequantize_convrot_rows(
    weight_q: torch.Tensor,
    scale: torch.Tensor,
    convrot: bool,
    dtype: torch.dtype,
    group_size: int,
    packed_int4: bool,
) -> torch.Tensor:
    if packed_int4:
        weight_q = unpack_int4_codes(weight_q, torch.float32)
    w = weight_q.to(torch.float32) * scale.to(torch.float32)
    if convrot:
        out_features, in_features = w.shape
        if in_features % group_size != 0:
            raise ValueError(f"convrot weight in_features {in_features} not divisible by {group_size}")
        h = shared_regular_hadamard(group_size, w.device, w.dtype)
        w = (w.view(out_features, in_features // group_size, group_size) @ h).view(out_features, in_features)
    return w.to(dtype)


@dataclass(frozen=True)
class Int8ConvrotPayload:
    """One layer's encoded tensors, held as the checkpoint's own storage layout says they are.

    ``weight`` is the int8 ``[out, in]`` codes of the rotated weight and ``weight_scale`` the fp32
    ``[out, 1]`` per-row scale -- the key names and shapes :class:`Int8ConvrotLinear` registers as
    buffers, so an encoder's payload installs under it exactly as a decoded checkpoint's does, and
    :func:`swap_in_int8_linears` can be handed either without knowing which produced it.
    """

    weight: torch.Tensor
    weight_scale: torch.Tensor

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[1]

    def nbytes(self) -> int:
        return sum(t.nelement() * t.element_size() for t in (self.weight, self.weight_scale))


class Int8Rotation(StrEnum):
    """Forward rotation reduction orders supported by the INT8 encoder."""

    FULL = "full"
    HALVES = "halves"

    def _rotate(self, source: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
        if self is Int8Rotation.FULL:
            return source @ rotation

        # These batch dimensions pin cuBLAS to the validated reduction for two independent K halves.
        half = CONVROT_GROUP_SIZE // 2
        grouped = source.view(-1, 128, CONVROT_GROUP_SIZE)
        matrix = rotation.expand(len(grouped), -1, -1)
        rotated = torch.bmm(grouped[..., :half], matrix[:, :half, :])
        rotated.baddbmm_(grouped[..., half:], matrix[:, half:, :])
        return rotated


def int8_cpu_matmul_settings() -> tuple[int, bool, bool, bool, tuple[str, ...]] | None:
    """Return the CPU settings that can affect results of the INT8 encoder's FP32 rotation."""
    mkldnn = torch.backends.mkldnn
    precisions = tuple(
        getattr(backend, "fp32_precision", "none")
        for backend in (torch.backends, mkldnn, getattr(mkldnn, "matmul", None))
    )
    # The legacy getter can raise after reduced precision is enabled through a backend setting.
    if set(precisions) - {"none", "ieee"} or torch.get_float32_matmul_precision() != "highest":
        return None
    return (
        torch.get_num_threads(),
        mkldnn.enabled,
        mkldnn.deterministic,
        torch.are_deterministic_algorithms_enabled(),
        precisions,
    )


def detect_int8_rotation() -> Int8Rotation | None:
    """Identify the CPU GEMM reduction for a representative group-of-256 INT8 encoding shape."""
    settings = int8_cpu_matmul_settings()
    return _probe_int8_rotation(settings) if settings is not None else None


@functools.lru_cache(maxsize=4)
def _probe_int8_rotation(_cpu_settings: tuple[int, bool, bool, bool, tuple[str, ...]]) -> Int8Rotation | None:
    # Only the classification is reused, and only for the same CPU matmul settings.
    with torch.no_grad(), torch.autocast(device_type="cpu", enabled=False):
        generator = torch.Generator(device="cpu").manual_seed(0)
        shape = (4, CONVROT_GROUP_SIZE)
        mantissa = torch.randint(-255, 256, shape, generator=generator, dtype=torch.int32, device="cpu")
        exponent = torch.randint(-24, 1, shape, generator=generator, dtype=torch.int32, device="cpu")
        # These signed, eight-bit mantissas are BF16-exact and have a wide enough spread to round in FP32.
        sample = torch.ldexp(mantissa.float(), exponent)
        rotation = build_regular_hadamard(CONVROT_GROUP_SIZE)
        # 256 weight rows at width 2560, with every GEMM row tile checked.
        observed = (sample.repeat(640, 1) @ rotation).reshape(-1, *shape)
        if observed.dtype != torch.float32:
            return None

        # Sample columns after the GEMM so it still dispatches for a full-width Hadamard.
        columns = slice(None, None, 7)
        # Multiplication by +/-1/16 is exact. accumulate adds in input order at the buffer's FP32 precision.
        terms = sample.numpy()[:, None, :] * rotation.numpy().T[columns]
        partials = np.add.accumulate(terms, axis=-1)
        half = CONVROT_GROUP_SIZE // 2
        full = partials[..., -1]
        halves = partials[..., half - 1] + np.add.accumulate(terms[..., half:], axis=-1)[..., -1]
        sampled = observed.numpy()[..., columns]
        matches_full = np.all(sampled == full)
        matches_halves = np.all(sampled == halves)
        if matches_full != matches_halves:
            return Int8Rotation.FULL if matches_full else Int8Rotation.HALVES
        return None


def quantize_dense_to_int8convrot(
    weight: torch.Tensor,
    name: str,
    *,
    row_chunk: int = CONVROT_GROUP_SIZE,
    check_cancelled: Callable[[], None] | None = None,
    report_progress: Callable[[float], None] | None = None,
    cuda_candidate: bool = False,
    rotation_strategy: Int8Rotation = Int8Rotation.FULL,
) -> Int8ConvrotPayload:
    """Encode one eligible dense linear weight ``W[N, K]`` into the int8 convrot payload this scheme stores.

    The numbers match an independent reference encoder (``encode_int8``): the normalized regular Hadamard
    rotated in groups of 256 along K, one
    fp32 scale per rotated output row -- ``max(abs(row).max(), 1e-8) / 127`` -- codes rounded to
    nearest even and clamped to [-127, 127], IEEE fp32 throughout with autocast off. They match the
    reference byte for byte wherever the fp32 rotation is exact. The rotation is an fp32 BLAS matmul,
    and where it is inexact its last bit follows the BLAS's summation order, which depends on the
    library (torch on x86 uses MKL, the reference's numpy uses OpenBLAS), the CPU, the thread count and
    the row chunk. A code within a few ulps of a rounding tie can then differ by one, and a scale by a
    few ulps. Measured on x86 (AMD Zen 4), torch with MKL against numpy with OpenBLAS, on fp32 randn
    weights up to 512x4096: up to 29 of 2,097,152 codes off by one at near-ties and scales up to 12
    ulps apart; changing the row chunk alone moved scales by up to 6 ulps. These are observations,
    not bounds.

    Rows are processed in chunks of ``row_chunk`` so a whole layer never holds an fp32 copy at once.
    The rotation is row-independent, but a chunk's shape can select another BLAS kernel, so the chunk
    size is one of the inputs of an inexact rotation's last bit: byte comparisons across runs need the
    same chunk size.

    The dedicated CUDA plan may choose ``HALVES`` to match the host reduction order. This strategy
    requires every flattened chunk to contain a multiple of 128 groups.

    Extreme finite magnitudes (fp32 near 2e38, or bf16's max) overflow the fp32 rotation, as they do
    the reference's, which emits a non-finite scale with undefined codes there; the encoder refuses
    such weights instead. The refusal triggers when the fp32 rotation overflows: always when an exact
    rotated value leaves fp32's range, and for some summation orders already when only a partial sum
    does.

    ``K`` must be a positive multiple of 256 -- the rotation group divides no other width -- and the
    weight must be a 2-D fp32/bf16/fp16 tensor of finite values. Anything else is refused naming
    ``name``; such a layer stays dense.
    """
    if weight.dim() != 2:
        raise ValueError(f"int8_convrot layer '{name}': expected a 2-D [out, in] weight, got {tuple(weight.shape)}.")
    rows, cols = weight.shape
    if cols % CONVROT_GROUP_SIZE or not rows or not cols:
        raise ValueError(
            f"int8_convrot layer '{name}': a {rows}x{cols} weight cannot be rotated -- the input width must be a "
            f"positive multiple of {CONVROT_GROUP_SIZE} so the Hadamard groups divide it. Leave such a layer dense."
        )
    if weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(
            f"int8_convrot layer '{name}': expected an fp32/bf16/fp16 weight, got {weight.dtype}. Only dense "
            "compute-dtype weights are encoded; anything else stays as the build ships it."
        )
    if row_chunk < 1:
        raise ValueError(f"int8_convrot layer '{name}': row_chunk must be at least 1, got {row_chunk}.")

    with torch.no_grad(), torch.autocast(device_type=weight.device.type, enabled=False):
        device = weight.device
        rotation = build_regular_hadamard(CONVROT_GROUP_SIZE).to(device)
        # Fixed chunks pin cuBLAS reduction order, and a device divisor avoids Python-scalar reciprocal lowering.
        scale_divisor = torch.tensor(127.0, dtype=torch.float32, device=device) if cuda_candidate else None
        codes = torch.empty(rows, cols, dtype=torch.int8, device=device)
        scales = torch.empty(rows, 1, dtype=torch.float32, device=device)
        chunks = math.ceil(rows / row_chunk)
        for index, start in enumerate(range(0, rows, row_chunk)):
            check_cancelled and check_cancelled()
            stop = min(start + row_chunk, rows)
            source = weight[start:stop]
            rotated = rotation_strategy._rotate(source.float().reshape(-1, CONVROT_GROUP_SIZE), rotation)
            rotated = rotated.reshape(stop - start, cols)
            maximum = rotated.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
            scale = maximum / scale_divisor if scale_divisor is not None else maximum / 127.0
            # A non-finite scale has two causes, and the refusal says which: a NaN or an infinite
            # source weight, or finite weights of extreme magnitude whose fp32 rotation overflowed
            # (the rotated partial sums leave fp32's range). The source check runs only on this
            # path, so the common path keeps its single pass.
            if not torch.isfinite(scale).all():
                if torch.isfinite(source).all():
                    raise ValueError(
                        f"int8_convrot layer '{name}': finite weights of extreme magnitude overflow the fp32 "
                        "rotation, so their scale would be non-finite; refusing to quantize them. Leave such a "
                        "layer dense."
                    )
                raise ValueError(f"int8_convrot layer '{name}': has non-finite weights; refusing to quantize them.")
            rotated.div_(scale).round_().clamp_(-127.0, 127.0)
            codes[start:stop] = rotated.to(torch.int8)
            scales[start:stop] = scale
            report_progress and report_progress((index + 1) / chunks)
    return Int8ConvrotPayload(weight=codes, weight_scale=scales)


class Int8ConvrotLinear(DequantizingLinear):
    """A linear layer storing Comfy int8_tensorwise(+convrot) weights, dequantized per forward unless int8 compute runs it.

    The int8 weight and fp32 scale are registered as PERSISTENT buffers named ``weight`` and
    ``weight_scale`` — exactly the converted checkpoint's key names — so ``load_state_dict``
    consumes the quantized tensors directly and the model cache moves them between devices
    like any other weight. The Hadamard matrix is neither loaded nor held per module: it is a
    constant of the scheme, so the dequantization takes it from :func:`shared_regular_hadamard`,
    which keeps one per ``(size, device, dtype)`` for every layer in the model.

    The model cache wraps this module as ``CustomInt8ConvrotLinear`` (see
    ``AUTOCAST_MODULE_TYPE_MAPPING``), which enables sidecar LoRA patches and lets a partial
    load leave some int8 buffers on the CPU — each forward then streams them
    (at half the bf16 byte count, being moved before they are widened) instead of failing outright. Fully-resident operation remains
    the intended regime (~20 GiB free VRAM for H3's pruned transformer); streamed layers pay a
    per-forward PCIe cost, and an unquantized model is still the better citizen on small cards.

    With ``int8_compute`` on, :meth:`forward` runs the int8 kernels instead wherever
    :meth:`_can_use_int8_matmul` allows -- rotated layers only -- and the dequantized path
    otherwise. ``full_precision_matmul`` is the producer's ``full_precision_matrix_mult``
    marker, which Comfy's quantized-layer config carries for every format: such a layer always
    dequantizes.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        convrot: bool,
        bias: torch.Tensor | None = None,
        group_size: int = CONVROT_GROUP_SIZE,
        full_precision_matmul: bool = False,
    ) -> None:
        super().__init__()
        if weight.dtype != torch.int8:
            raise ValueError(f"expected int8 weight, got {weight.dtype}")
        self.out_features, self.in_features = weight.shape
        self.convrot = convrot
        self.group_size = group_size
        self.full_precision_matmul = full_precision_matmul
        self._portable_bf16_rotation = False
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale.to(torch.float32))
        if convrot:
            check_hadamard_size(group_size)
            if self.in_features % group_size != 0:
                raise ValueError(f"convrot weight in_features {self.in_features} not divisible by {group_size}")
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    def _dequantized_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # The transfer is a no-op in the intended fully-resident regime. Under partial load
        # the model cache may leave these buffers on the CPU, in which case this call streams
        # the int8 weight to the compute device per forward (see the class docstring). The move
        # and the cast stay two steps: a single `.to(device=, dtype=)` from the CPU converts on
        # the CPU first and then copies the widened weight (~5x slower per streamed bf16 layer on an RTX 4090).
        #
        # Dequant + derotation run directly in the compute dtype: int8 values are exact in
        # bf16/fp16, the scale multiply adds ~0.2% relative rounding vs the ~0.4-0.8% int8
        # quantization floor, and the matmul accumulates fp32 internally. This keeps the
        # per-call transient at ~two weight-sized tensors (~620 MB peak for the fused-SwiGLU
        # fc1 in bf16) instead of tripling through an fp32 intermediate (~1.5 GiB). An fp32
        # compute dtype still gets the exact fp32 path for free.
        #
        # fp16 is the exception: a tiny row's scale can fall below fp16's subnormal range, and the
        # compute-dtype multiply then flushes the product to zero and decodes zeros (see
        # `_dequantize_fp16_rows`), so the fp16 decode runs in fp32 row chunks and casts once per chunk.
        if dtype is torch.float16:
            return _dequantize_fp16_rows(self.weight, self.weight_scale, self.convrot, self.group_size, device)
        if self._portable_bf16_rotation and device.type == "cpu" and dtype is torch.bfloat16:
            hadamard = shared_regular_hadamard(self.group_size, device, torch.float32)
            scaled = _scale_weight_in_place(copy_weight_to_device(self.weight, device).to(dtype), self.weight_scale)
            return _derotate_bf16_in_float32(scaled, hadamard)
        return _scale_and_derotate(
            copy_weight_to_device(self.weight, device).to(dtype=dtype), self.weight_scale, self.convrot, self.group_size
        )

    @property
    def int8_matmul_eligible(self) -> bool:
        """Whether the int8 kernels cover this layer at all: rotated in the group size they implement, and not
        marked full precision by the producer."""
        return self.convrot and self.group_size == KERNEL_ROTATION_GROUP_SIZE and not self.full_precision_matmul

    def _can_use_int8_matmul(self, x: torch.Tensor) -> bool:
        """Whether this forward may run on the int8 kernels; see :func:`can_use_int8_matmul` for the rest."""
        return self.int8_matmul_eligible and can_use_int8_matmul(x, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._can_use_int8_matmul(x):
            return super().forward(x)
        return int8_linear(
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            fallback=functools.partial(DequantizingLinear.forward, self),
        )

    def dequant_transient_bytes(self, compute_dtype: torch.dtype) -> int:
        """Two weight-sized tensors in the compute dtype.

        The widened weight is scaled in place, so with convrot the peak is the derotation's: its input alive
        alongside the matmul's output. The int8 codes partial loading leaves in RAM are streamed per call, and that
        copy is freed once widened, before the derotation allocates. Without convrot the peak is the widened weight
        beside the streamed codes, ``itemsize + 1`` bytes per element against this estimate's ``2 * itemsize``:
        half a weight less in bf16 or fp16, three quarters in fp32. The margin is kept rather than tracking a
        layout the published builds do not use. Verified against the real `z_image_turbo_int8_convrot` checkpoint: exact
        for most shapes, and 2 MiB under on the two that make cuBLAS take a workspace (10240x3840 and 3840x10240),
        against a 3 GiB reservation floor.

        The fp16 decode keeps the bound with a different shape: the fp16 result is one weight-sized tensor,
        and beside it the fp32 scratch is one row chunk -- at most ``out_features // 8`` rows widened and
        derotated at once, two fp32 chunk buffers together at most one weight-sized fp16 tensor, so the
        peak stays near three of these four bytes per element (less without convrot). A layer shorter
        than eight rows passes one row at a time, which is a larger fraction of the estimate and a tiny
        absolute transient; the reservation is sized by the largest layer, so the estimate holds where it
        is charged.

        This also bounds the int8 compute path, which only rotated layers take: it quantizes at most
        ``2 * out_features`` rows at a time, so its int8 activation copy plus a streamed int8 weight stay below
        these two weights (see ``int8_matmul``).
        """
        elements = self.out_features * self.in_features
        if self._portable_bf16_rotation and compute_dtype is torch.bfloat16:
            # This estimate has no device argument, so include the portable CPU path's buffers and cold matrix.
            itemsize = compute_dtype.itemsize + (2 + int(not self.weight.is_contiguous())) * torch.float32.itemsize
            return max(
                elements * itemsize + self.group_size**2 * torch.float32.itemsize,
                _hadamard_build_peak_bytes(self.group_size),
            )
        return 2 * elements * compute_dtype.itemsize

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, convrot={self.convrot}"


def _scale_and_derotate(weight: torch.Tensor, scale: torch.Tensor, convrot: bool, group_size: int) -> torch.Tensor:
    """Apply the per-row scale and undo convrot on a weight already widened to the compute dtype and device.

    ``weight`` must be a fresh tensor the caller does not keep -- a widening cast always is -- because it is
    scaled in place: that keeps the peak at the derotation's two weight-sized tensors instead of adding a third.
    """
    if not weight.is_floating_point():
        # Not a widening cast, so `weight` may be the stored codes themselves and the scaling would overwrite them.
        raise TypeError(
            f"cannot dequantize to {weight.dtype}: the layer's input must be floating point. A forward that casts "
            "its input to a quantized layer's `weight.dtype` ends up here."
        )
    _scale_weight_in_place(weight, scale)
    if not convrot:
        return weight
    hadamard = shared_regular_hadamard(group_size, weight.device, weight.dtype)
    return _derotate_weight(weight, hadamard)


def _derotate_weight(weight: torch.Tensor, hadamard: torch.Tensor) -> torch.Tensor:
    out_features, in_features = weight.shape
    group_size = hadamard.shape[0]
    return (weight.view(out_features, in_features // group_size, group_size) @ hadamard).view(out_features, in_features)


def _derotate_bf16_in_float32(weight: torch.Tensor, hadamard: torch.Tensor) -> torch.Tensor:
    with torch.autocast(device_type="cpu", enabled=False):
        return _derotate_weight(weight.float(), hadamard).to(torch.bfloat16)


def _scale_weight_in_place(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply a row scale in the weight's compute dtype, matching the runtime decode before derotation."""
    weight.mul_(copy_weight_to_device(as_column_scale(weight, scale), weight.device, dtype=weight.dtype))
    return weight


def _dequantize_fp16_rows(
    weight_q: torch.Tensor,
    weight_scale: torch.Tensor,
    convrot: bool,
    group_size: int,
    device: torch.device,
    *,
    hadamard: torch.Tensor | None = None,
) -> torch.Tensor:
    """The fp16 fallback decode: the row scale and the derotation applied in fp32 row chunks, cast once per chunk.

    The compute-dtype decode widens the codes and multiplies the scale there -- exact for the codes, and
    ~0.2% of rounding against the ~0.4-0.8% int8 floor for the scale -- but fp16 cannot carry a tiny
    row's scale: a constant row of 1e-6 has the scale 1e-6/127 ~ 7.9e-9, below fp16's smallest
    subnormal (5.96e-8), so the widened codes times that scale flush to zero and the round trip decodes
    zeros. Here the codes are widened in fp32, scaled and derotated in fp32, and each row chunk cast to
    fp16 once -- the fp32 decode's arithmetic, cast once per chunk instead of once for the weight.
    A row chunk can take another BLAS kernel
    than the whole-weight fp32 decode, so where the derotation is inexact the last bits can differ.

    Autocast is off around it: the model cache forwards under autocast, and autocast recasts the
    decode's fp32 matmuls -- CPU to bf16, CUDA to fp16 (measured: the decoded weight then differs
    from the fp32 decode's by up to 2.7e-2) -- which would answer an fp16 request with wrongly-
    rounded values. Meta devices carry no compute for autocast to recast, and ``torch.autocast``
    rejects ``device_type="meta"``, so the guard is skipped there. The codes stream from the
    weight's device a chunk at a time under partial load, as the compute-dtype path does for the
    whole weight. A per-tensor scale (scalar, ``[1]``, ``[1, 1]``) broadcasts whole and a per-row
    scale is sliced per chunk, as :func:`dequantize_convrot_weight` does. Rows pass at most
    ``out_features // 8`` at a time, capped at :data:`DEQUANTIZE_ROWS_PER_PASS`, so the two fp32
    chunk buffers stay inside the headroom :meth:`Int8ConvrotLinear.dequant_transient_bytes`
    reserves beside the result.
    """
    rows, cols = weight_q.shape
    # torch.autocast rejects device_type="meta"; everywhere else the guard applies.
    autocast_guard = (
        torch.autocast(device_type=device.type, enabled=False) if device.type != "meta" else contextlib.nullcontext()
    )
    with autocast_guard:
        result = torch.empty((rows, cols), dtype=torch.float16, device=device)
        scale = copy_weight_to_device(as_column_scale(weight_q, weight_scale), device)
        # Slice only per-row scales, as dequantize_convrot_weight does: a per-tensor scale
        # (scalar, [1], [1, 1] -- layouts check_int8_scale_layout supports) broadcasts whole, and a
        # chunked slice of it is out of range or empty from the second chunk on.
        per_row = scale.dim() == 2 and scale.shape[0] == rows
        if convrot and hadamard is None:
            hadamard = shared_regular_hadamard(group_size, device, torch.float32)
        chunk = max(1, min(rows // 8, DEQUANTIZE_ROWS_PER_PASS))
        for start in range(0, rows, chunk):
            stop = min(start + chunk, rows)
            w = copy_weight_to_device(weight_q[start:stop], device).to(torch.float32)
            w.mul_(scale[start:stop] if per_row else scale)
            if hadamard is not None:
                w = _derotate_weight(w, hadamard)
            result[start:stop].copy_(w)
    return result


class Int4ConvrotLinear(DequantizingLinear):
    """A linear layer storing Comfy's packed int4 (+convrot) weights, dequantized per forward.

    ``weight`` is the checkpoint's int8 ``[out, in/2]`` payload, two codes per byte, and ``weight_scale`` its
    per-row scale, registered as persistent buffers under those names as in :class:`Int8ConvrotLinear`, whose
    decode this shares after unpacking. ``in_features`` is the unpacked width: LoRA sidecars and the model
    cache's patch shapes are built from it. Resident, a layer costs half a byte per weight element plus its
    scale, against int8's one byte.

    The model cache wraps it as ``CustomInt4ConvrotLinear`` (see ``AUTOCAST_MODULE_TYPE_MAPPING``) for
    sidecar LoRA patches and streaming under partial load, exactly like the int8 module.
    """

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        convrot: bool,
        bias: torch.Tensor | None = None,
        group_size: int = CONVROT_GROUP_SIZE,
    ) -> None:
        super().__init__()
        if weight.dtype != torch.int8 or weight.dim() != 2:
            raise ValueError(
                f"expected a 2-D int8 tensor of packed int4 codes, got {weight.dtype} {tuple(weight.shape)}"
            )
        self.out_features = weight.shape[0]
        self.in_features = weight.shape[1] * 2
        self.convrot = convrot
        self.group_size = group_size
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale.to(torch.float32))
        if convrot:
            check_hadamard_size(group_size)
            if self.in_features % group_size != 0:
                raise ValueError(f"convrot weight in_features {self.in_features} not divisible by {group_size}")
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    def _dequantized_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        # Unpacked on the compute device: under partial load only the packed half byte per element crosses the bus.
        return _scale_and_derotate(
            unpack_int4_codes(copy_weight_to_device(self.weight, device), dtype),
            self.weight_scale,
            self.convrot,
            self.group_size,
        )

    def dequant_transient_bytes(self, compute_dtype: torch.dtype) -> int:
        """The decode's peak, counting the packed payload as streamed.

        With convrot that is the derotation's two weight-sized tensors in the compute dtype. Without it, the unpack
        is the peak: the widened weight beside the two half-width shift results it is filled from and the payload
        copy, half a byte per element, that partial loading streams to the device per call. The working memory is
        reserved before the model cache decides which layers stay in RAM, so any layer may stream; a resident one
        peaks half a byte per element lower.
        """
        elements = self.out_features * self.in_features
        if self.convrot:
            return 2 * elements * compute_dtype.itemsize
        return elements * compute_dtype.itemsize + elements + elements // 2

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, convrot={self.convrot}, int4"


def extract_int8_convrot_markers(
    sd: dict[str, Any],
    *,
    accept_int4: bool = False,
    header_layers: Mapping[str, Any] | None = None,
    allow_header_only: bool = True,
) -> dict[str, dict[str, Any]]:
    """Pop every ``int8_tensorwise`` marker -- and with ``accept_int4`` every packed int4 one -- out of ``sd``,
    keyed by the layer path it names.

    Markers for other formats are left in place, together with their weights and scales: ComfyUI's
    fp8_scaled repacks share this key layout and belong to the fp8 path. Deciding per marker rather
    than per file is also what keeps mixed-precision checkpoints correct -- one Krea-2 build leaves
    40 weights in bf16 with no marker at all, and both Qwen3-VL encoders leave over 200.

    ``accept_int4`` also claims the packed 4-bit layouts (see :func:`marker_layout`), for a loader that
    decodes them. ``header_layers`` -- the safetensors ``_quantization_metadata`` entries, in ``sd``'s key
    space -- adds layers a file names only in its header, as the Starnodes converter writes every one of
    them (see :func:`marker_from_header_entry`). A per-tensor marker wins over a header entry for the same
    layer's format and rotation. A full-precision hint from either location must be honored, even
    when the family requires per-tensor markers (``allow_header_only=False``). A header entry only
    counts where the layer's weight actually is int8.

    Use this when the loader intends to keep the weights quantized and swap in :class:`Int8ConvrotLinear`
    or :class:`Int4ConvrotLinear`, which is what every loader here does.
    """
    formats = accepted_convrot_formats(accept_int4)
    markers = {}
    marker_keys = [k for k in sd if isinstance(k, str) and k.endswith(COMFY_QUANT_SUFFIX)]
    headers = header_layers or {}
    marked = {key[: -len(COMFY_QUANT_SUFFIX)] for key in marker_keys}
    for key in marker_keys:
        marker = parse_comfy_quant_marker(sd[key])
        if marker.get("format") not in formats:
            continue
        path = key[: -len(COMFY_QUANT_SUFFIX)]
        if marker["format"] == INT8_TENSORWISE_FORMAT:
            header = headers.get(path, {})
            if isinstance(header, Mapping) and full_precision_matmul_hint(path, marker, header):
                marker["full_precision_matrix_mult"] = True
        markers[path] = marker
        del sd[key]
    if not allow_header_only:
        return markers
    for path, entry in headers.items():
        if path in marked or getattr(sd.get(f"{path}.weight"), "dtype", None) is not torch.int8:
            continue
        marker = marker_from_header_entry(path, entry, formats)
        if marker is not None:
            markers[path] = marker
    return markers


def marker_from_header_entry(path: str, entry: Any, formats: Iterable[str]) -> dict[str, Any] | None:
    """A layer's marker from its safetensors-header entry, or None where the entry declares no format in ``formats``.

    Refuses an ``int8_tensorwise`` or ``int4_tensorwise`` entry that does not say whether the layer was
    rotated. In a per-tensor marker an absent ``convrot`` means unrotated, and producers that write only the
    header state it either way. Comfy-Org's own exports, though, write header entries without the flag beside
    per-tensor markers that set it, so a header-only file of that origin would read as unrotated: a weight
    of the right shape that bears no relation to the one stored. ``convrot_w4a4`` needs no flag, being
    rotated by definition.
    """
    if not isinstance(entry, Mapping) or entry.get("format") not in set(formats):
        return None
    fmt = entry["format"]
    if fmt not in _ALWAYS_ROTATED_FORMATS and "convrot" not in entry:
        raise ValueError(
            f"'{path}' is quantized as {fmt!r} according to the safetensors header alone, and the header does not "
            "say whether the weight was rotated (no 'convrot' entry). Read the wrong way it loads cleanly and "
            "generates noise, so it is refused rather than guessed. Use another build of this model."
        )
    return dict(entry)


def int8_weights_without_a_decodable_marker(
    state_dict: Mapping[str, Any],
    markers: Mapping[str, Mapping[str, Any]],
    header_layers: Mapping[str, Any],
    formats: Iterable[str],
    *,
    discarded: Iterable[str] = (),
) -> dict[str, str | None]:
    """The int8 ``.weight`` keys a loader decoding ``formats`` would refuse, each with the format it is declared as.

    Model identification's reading of what :func:`extract_int8_convrot_markers` and
    :func:`reject_unmarked_int8_weights` decide at load, so a file is refused at install for the reason it
    would fail on later. Identification has every dtype but no tensor bytes, hence ``markers`` -- the per-tensor
    markers as :func:`read_comfy_quant_markers` reads them from the file -- and ``header_layers``, the
    ``_quantization_metadata`` entries. Pass an empty ``header_layers`` for a loader that does not read the
    header. The value is the declared format, or None where nothing declares one. Raises ``ValueError`` where
    :func:`marker_from_header_entry` would.

    All three are compared without the checkpoint prefix, as the loaders compare them after stripping it: a
    header can name its layers with or without the prefix the tensors carry. ``discarded`` names the layers the
    loader drops before it reads any marker, so their quantization is never its business either.
    """
    formats = set(formats)
    markers = strip_layer_path_prefix(markers)
    header_layers = strip_layer_path_prefix(header_layers)
    int8_weights = strip_layer_path_prefix(
        {
            key[: -len(".weight")]: key
            for key, value in state_dict.items()
            if isinstance(key, str) and key.endswith(".weight") and getattr(value, "dtype", None) is torch.int8
        }
    )
    undecodable: dict[str, str | None] = {}
    discarded = set(discarded)
    for path, key in int8_weights.items():
        if path in discarded:
            continue
        entry = markers.get(path)
        if entry is None:
            entry = header_layers.get(path)
            if marker_from_header_entry(path, entry, formats) is not None:
                continue
        elif entry.get("format") in formats:
            continue
        fmt = entry.get("format") if isinstance(entry, Mapping) else None
        undecodable[key] = fmt if isinstance(fmt, str) else None
    return undecodable


def reject_int8_layers_a_plain_fold_cannot_decode(sd: Mapping[str, Any], what: str = "This checkpoint") -> None:
    """Refuse an ``int8_tensorwise`` layer to a fold that only multiplies the scale in.

    ``int8_tensorwise`` and ComfyUI's scaled fp8 share a key layout — a ``.weight`` beside a
    ``.weight_scale`` — so a loader with no int8 branch folds one as if it were the other. The scale
    even goes down the right axis, which is what makes this quiet: the result has the weight's
    shape, its dtype and roughly its magnitude. What is missing is the inverse Hadamard rotation
    ``convrot`` applies along the input dim. Measured on a 64x256 layer, the folded weight
    correlates with the one the checkpoint encodes at **0.07**, against 0.9999 for the real decode.

    Only the rotated case is refused. With ``convrot`` off, ``codes * scale`` *is* the whole decode
    — bit-identical to :class:`Int8ConvrotLinear` with ``convrot=False``, checked — so where a fold
    actually runs, such a build folds to the right weight and must keep doing so. (It does not
    follow that it loads: the Mistral encoder keeps fp8 rather than folding on any CUDA device, and
    there an unrotated int8 weight is left untouched and dies later in ``load_state_dict``. That is
    how it behaved before this check and is not what this check is about.) An int8 weight with no
    marker is refused too: nothing says whether it was rotated, and every published build marks
    every one of its int8 weights.

    Read from the *per-tensor* marker only. The safetensors header names formats as well, but
    Comfy-Org's header entries carry neither ``convrot`` nor the group size beside per-tensor markers
    that do (see :func:`marker_from_header_entry`), so a header entry is not evidence that a layer is safe to
    fold — consulting one would let a header-named rotated build straight through. Every caller here still has the
    markers in ``sd``: the two folds run before anything pops them, and the Mistral seam checks ahead of
    ``extract_fp8_scaled_layers`` for the same reason.

    Narrower than :func:`reject_unmarked_int8_weights` in two ways, because it runs before a model
    exists: it sees only int8 weights that have a scale beside them, and it cannot skip weights the
    model will discard. A merged file bundling an int8 submodel a non-strict load would drop is
    therefore refused rather than ignored.
    """
    rotated: list[str] = []
    unmarked: list[str] = []
    foreign: dict[str, str] = {}
    for weight_key, _scale_key in iter_weight_scale_pairs(sd):
        weight = sd[weight_key]
        if getattr(weight, "dtype", None) is not torch.int8:
            continue
        path = weight_key[: -len(".weight")]
        blob = sd.get(f"{path}{COMFY_QUANT_SUFFIX}")
        marker = parse_comfy_quant_marker(blob) if blob is not None else None
        if marker and isinstance(marker.get("format"), str) and marker["format"] != INT8_TENSORWISE_FORMAT:
            foreign[path] = marker["format"]
        elif not marker or marker.get("format") != INT8_TENSORWISE_FORMAT:
            unmarked.append(path)
        elif marker.get("convrot"):
            rotated.append(path)

    if rotated:
        raise ValueError(
            f"{what} carries {len(rotated)} int8_tensorwise layer(s) quantized with convrot (e.g. "
            f"{', '.join(sorted(rotated)[:3])}), and this loader has no int8 branch. Folding the scale in "
            "without the inverse rotation produces a weight of the right shape that bears no relation to the "
            "one stored. Use the fp8 or bf16 build of this checkpoint."
        )
    if foreign:
        raise ValueError(
            f"{what} carries {len(foreign)} int8 weight(s) marked {_formats_named(foreign)} (e.g. "
            f"{', '.join(sorted(foreign)[:3])}), which this loader cannot decode. Use the fp8 or bf16 build of "
            "this checkpoint."
        )
    if unmarked:
        raise ValueError(
            f"{what} carries {len(unmarked)} int8 weight(s) with no int8_tensorwise marker (e.g. "
            f"{', '.join(sorted(unmarked)[:3])}), so nothing says whether they were rotated. Refusing rather "
            "than guessing: read unrotated, a rotated weight loads cleanly and generates noise."
        )


def check_int8_scale_layout(path: str, weight: torch.Tensor, scale: torch.Tensor) -> None:
    """Refuse a scale granularity this decode does not implement.

    Two layouts are supported, because they are the two this dequantization is correct for:
    per-output-channel (``[out, 1]`` or ``[out]``) and per-tensor (a scalar). Some repacks emit a
    blockwise grid instead - a 6144x6144 weight with a ``[48, 48]`` scale is a 128x128 block grid -
    which needs a different multiply. Left to broadcasting that either raises somewhere less
    informative or, for an unlucky shape, silently scales the wrong axis.

    What counts as per-output-channel depends on the weight's rank, and getting that wrong is the
    same silent failure by another route. On a 1-D weight only ``[N]`` is elementwise; ``[N, 1]``
    broadcasts to ``[N, N]``. Above rank 2 there is no output-channel axis this decode can name, so
    only a per-tensor scale is accepted rather than guessing which axis the producer meant.
    """
    per_channel: set[tuple[int, ...]] = set()
    if weight.dim() == 2:
        per_channel = {(weight.shape[0],), (weight.shape[0], 1)}
    elif weight.dim() == 1:
        per_channel = {(weight.shape[0],)}
    if scale.dim() == 0 or tuple(scale.shape) in {(1,), (1, 1)} or tuple(scale.shape) in per_channel:
        return
    raise ValueError(
        f"'{path}' has a {tuple(scale.shape)} scale for a {tuple(weight.shape)} weight, which is "
        "neither per-output-channel nor per-tensor. Blockwise scale grids are not implemented."
    )


def _invalid_int8_payload_message(architecture: str, path: str, detail: str) -> str:
    return f"{architecture} INT8 layer '{path}' {detail}. Download the checkpoint again or use another build."


def _require_real_int8_scale(path: str, scale: torch.Tensor, layout: ConvrotLayout, *, architecture: str) -> None:
    if not layout.packed_int4 and scale.is_complex():
        raise ValueError(
            _invalid_int8_payload_message(architecture, path, f"requires a real weight_scale, got {scale.dtype}")
        )


def _require_finite_int8_scale(scale: torch.Tensor, *, architecture: str, path: str) -> None:
    require_finite_dense_weight(
        scale,
        architecture=architecture,
        path=path,
        source="int8 weight_scale",
        dtype=scale.dtype,
        error_message=_invalid_int8_payload_message(
            architecture, path, f"has a non-finite weight_scale of dtype {scale.dtype}"
        ),
    )


def reject_unmarked_int8_weights(
    sd: dict[str, Any],
    markers: Mapping[str, Any],
    architecture: str,
    model: torch.nn.Module | None = None,
    *,
    header_layers: Mapping[str, Any] | None = None,
) -> None:
    """Refuse a checkpoint holding an int8 weight that no ``int8_tensorwise`` marker claims.

    Call this *outside* the "did we find markers" branch. An int8 weight whose marker is missing --
    or, since :func:`parse_comfy_quant_marker` is tolerant, one whose marker did not parse -- leaves
    `markers` without an entry for it, so a check living inside the int8 path would never see the
    very case it exists for. Such a weight then takes the unquantized path: cast to the compute
    dtype as raw int8 codes, unscaled and un-derotated, into a model that loads clean and generates
    noise.

    That tolerance is deliberate and this is its other half: a malformed marker is a lost hint, and
    this is what stops the loss from being silent.

    Only a ``<path>.weight`` a marker names is exempt. Slicing seven characters off every int8 key
    regardless of its suffix truncates unrelated ones: ``foo.qkv.scales`` becomes ``foo.qkv``, so a
    marker on the *weight* at ``foo.qkv`` exempted a packed sidecar the decode never places, and a
    key shorter than the suffix collapses to the empty string. An int8 tensor under any name but a
    marked ``.weight`` is a payload this decode cannot place, and saying so is the whole point.

    Pass ``model`` where the caller has already built it, and the check narrows to weights this
    model actually consumes -- the same filter :func:`reject_foreign_quantization_scales` applies,
    for the same reason. A merged single file may bundle a quantized *submodel* beside the
    transformer; a non-strict load discards those keys rather than casting them, so they cannot
    become noise and are not this loader's business. Without ``model`` every int8 key in ``sd`` is
    in scope, which is right for a caller that has not built the module tree yet.

    ``header_layers`` changes the message only: an orphan that an unclaimed marker or a header entry
    declares a format for is refused as that format -- a packed int4 layer on a loader that has not
    opted into int4 -- rather than as a weight with no marker. Pass it (empty where the container has no
    header) whenever the loader reads the header, so the refusal does not blame a header it has read.
    """
    consumed = None if model is None else {name for name, _ in model.named_modules()}
    orphans = sorted(
        k
        for k, v in sd.items()
        if v.dtype is torch.int8
        and not (isinstance(k, str) and k.endswith(".weight") and k[: -len(".weight")] in markers)
        and (consumed is None or (isinstance(k, str) and k.rsplit(".", 1)[0] in consumed))
    )
    if not orphans:
        return
    # A marker this loader did not claim is still in `sd`, and a header entry is passed in: an orphan that one of
    # them names is a format this architecture does not load -- int4, say -- not a file missing its markers.
    declared: dict[str, str] = {}
    for key in orphans:
        path = key[: -len(".weight")] if isinstance(key, str) and key.endswith(".weight") else None
        if path is None:
            continue
        blob = sd.get(f"{path}{COMFY_QUANT_SUFFIX}")
        entry = parse_comfy_quant_marker(blob) if blob is not None else (header_layers or {}).get(path)
        if isinstance(entry, Mapping) and isinstance(entry.get("format"), str):
            declared[key] = entry["format"]
    if declared:
        raise ValueError(
            f"{architecture} checkpoint has {len(declared)} int8 weight(s) marked {_formats_named(declared)}, e.g. "
            f"{sorted(declared)[:3]}, which {architecture} does not load. Use another build of this model."
        )
    # A loader that read the header has already looked there; one that did not may be refusing a build that names
    # its formats nowhere else, as int4 builds often do.
    unread_header = (
        ""
        if header_layers is not None
        else f" A build that names its quantization only in the safetensors header is not supported for {architecture}."
    )
    raise ValueError(
        f"{architecture} checkpoint has {len(orphans)} int8 weight(s) with no readable int8_tensorwise marker, "
        f"e.g. {orphans[:3]}. Loading them would produce a model that runs and generates noise.{unread_header} "
        "Use another build of this model."
    )


def _formats_named(formats_by_layer: Mapping[str, str]) -> str:
    """The distinct formats in ``formats_by_layer``, quoted, for a refusal message."""
    return ", ".join(repr(fmt) for fmt in sorted(set(formats_by_layer.values())))


def drop_unconsumed_quantization_sidecars(sd: dict[str, Any]) -> dict[str, Any]:
    """Remove quantization metadata no loader here consumes.

    - ``.comfy_quant`` markers whose format was handled elsewhere, or not at all.
    - ``.input_scale`` / ``.scale_input``: activation scales for W8A8 inference. This code
      dequantizes the weight and computes in bf16, so there is nothing to apply them to. (Both
      spellings appear in the wild; one Qwen3-VL repack ships 337 of the former.)

    `load_state_dict(strict=False)` would ignore them, but they are still cast and still counted
    against the RAM reservation - and a loader that later switches to strict would fail on them.

    Matched as whole suffixes, not substrings: a module legitimately named ``...input_scaler`` owns
    a real ``.weight``, and dropping it surfaces under Z-Image's strict load as a missing key.
    """
    return {k: v for k, v in sd.items() if not (isinstance(k, str) and k.endswith(_UNCONSUMED_SIDECAR_SUFFIXES))}


def resolve_quantized_module_paths(markers: dict[str, _T], key_map: dict[str, str]) -> dict[str, _T]:
    """Re-key per-layer entries (int8 markers, scaled-fp8 layers) from the checkpoint's names to the built model's names.

    The markers are read in the checkpoint's key space, because that is the only place where a
    marker and its weight are reliably paired: the key conversions rename `.weight` (and, by
    substring, `.weight_scale`) but leave `.comfy_quant` behind on the old name. Following the
    weight's own rename is therefore the only mapping that cannot drift from the conversion.
    """
    resolved: dict[str, _T] = {}
    for path, marker in markers.items():
        weight_key = key_map.get(f"{path}.weight", f"{path}.weight")
        resolved[weight_key[: -len(".weight")]] = marker
    return resolved


def _resolve_int8_target(model: torch.nn.Module, path: str) -> tuple[torch.nn.Module, str, torch.nn.Linear]:
    """The owner, attribute name and module a marker names, as ``setattr`` and the swap need them.

    Refuses anything an ``Int8ConvrotLinear`` cannot stand in for. Without this, a marker naming a
    module the built model lacks leaves ``get_submodule`` to raise a bare ``AttributeError`` out of
    the middle of a load, and a marker on a non-Linear (an ``nn.Embedding``, say) installs a linear
    in its place and only fails much later inside that module's forward.
    """
    parent_path, _, attribute = path.rpartition(".")
    try:
        parent = model.get_submodule(parent_path) if parent_path else model
        target = getattr(parent, attribute)
    except AttributeError:
        raise ValueError(
            f"'{path}' is marked quantized but the built model has no such module. The "
            "checkpoint is misidentified, or its keys need a conversion this loader did not apply."
        ) from None
    if not isinstance(target, torch.nn.Linear):
        raise ValueError(
            f"'{path}' is marked quantized but is a {type(target).__name__}, not an nn.Linear. "
            "Only a Linear weight can be kept in quantized storage."
        )
    return parent, attribute, target


def _can_stay_int8(path: str, weight: Any, model: torch.nn.Module | None, skip_patterns: Iterable[str] = ()) -> bool:
    """Whether a marked layer may keep its int8 storage instead of being dequantized on load.

    Single source of truth for that decision, so :func:`split_int8_convrot_layers` and
    :func:`predict_int8_cast_size` cannot drift: the loaders reserve RAM against the prediction and
    then run the split, and a layer the split widens but the prediction charged 1 byte/element for
    is a reservation that is short by exactly that layer.

    Deliberately not shared with :func:`fp8_scaled._is_fp8_matmul_weight`, which asks a similar
    question: that one admits any weight of rank >= 2 (an fp8 Conv weight is usable), keys off the
    state-dict key rather than the module path, and treats a marker naming a module the model lacks
    as "cannot stay quantized". All three differ here, so sharing it would mean two policy
    parameters used once each.

    Two filters, both of which the fp8 path applies for the same reasons:

    - Only a 2-D ``nn.Linear`` weight. Repacks that "quantize everything" ship 1-D quantized norms;
      there is no linear for those to become, and an int8 norm weight would flow into the
      activations as raw codes.
    - Never a module the model declares precision-sensitive (``skip_patterns``, i.e. diffusers'
      ``_skip_layerwise_casting_patterns`` / ``_keep_in_fp32_modules``). Z-Image's
      ``ZImageTimestepEmbedder.forward`` reads ``self.mlp[0].weight.dtype`` to pick the dtype it
      casts its activations to; on an ``Int8ConvrotLinear`` that reads ``torch.int8``, the forward
      falls through to a ``compute_dtype`` attribute these modules do not have, and the timestep
      branch silently runs in float32 and hands a float32 embedding to a bf16 model.
    """
    if getattr(weight, "dim", None) is None or weight.dim() != 2:
        return False
    if any(pattern in path for pattern in skip_patterns):
        return False
    if model is None:
        # No model to resolve against: the 2-D test above is the safe subset. A marker naming a
        # module the model lacks is not silently dropped here — `swap_in_int8_linears` names it.
        return True
    try:
        return isinstance(model.get_submodule(path), torch.nn.Linear)
    except AttributeError:
        return True


def _is_shape_only_state_dict(sd: Mapping[str, Any], model: torch.nn.Module | None) -> bool:
    """A stripped checkpoint can describe an empty model without supplying any parameter values."""
    return (
        bool(sd)
        and all(isinstance(tensor, torch.Tensor) and tensor.is_meta for tensor in sd.values())
        and (model is None or all(parameter.is_meta for parameter in model.parameters()))
    )


def _require_materialized_int8_payload(path: str, weight: torch.Tensor, scale: torch.Tensor) -> None:
    if weight.is_meta or scale.is_meta:
        raise ValueError(f"INT8 layer '{path}' needs materialized weight and weight_scale for validation.")


def split_int8_convrot_layers(
    sd: dict[str, Any],
    quantized: dict[str, dict[str, Any]],
    dtype: torch.dtype,
    *,
    model: torch.nn.Module | None = None,
    skip_patterns: Iterable[str] = (),
    dense: bool = False,
    architecture: str = "checkpoint",
) -> dict[str, dict[str, Any]]:
    """Dequantize in place the marked layers that cannot stay int8; return the ones that can.

    Mirrors :func:`split_fp8_scaled_layers`. Every layer this widens is one
    :func:`swap_in_int8_linears` must not be handed: it would either install an
    ``Int8ConvrotLinear`` where the model wants something else, or leave a precision-sensitive
    module reporting ``torch.int8`` as its weight dtype to a forward that branches on it.

    Dequantizing rather than refusing is deliberate, and is what the fp8 path does: the scale and
    rotation are both present, so the decode is unambiguous, and the affected tensors are the small
    ones (norms, timestep MLPs). Refusing would reject a checkpoint that loads correctly for the
    sake of a saving measured in megabytes.

    A wholly meta state dict may build the layout of an empty model in default storage mode.
    Its widened tensors describe the decoded shapes and dtypes.
    """
    surviving = {} if dense else _surviving_int8_layers(sd, quantized, model, skip_patterns)
    shape_only = not dense and _is_shape_only_state_dict(sd, model)
    dense_aliases: dict[str, str] = {}
    if dense:
        if model is None:
            raise ValueError(f"{architecture}: Dense int8 decoding requires the built model for validation.")
        dense_aliases = validate_dense_int8_layers(sd, quantized, model, architecture=architecture)
    paths = quantized
    for path in paths:
        marker = quantized[path]
        if path in surviving:
            if not shape_only and marker.get("format") == INT8_TENSORWISE_FORMAT:
                weight, scale = sd.get(f"{path}.weight"), sd.get(f"{path}.weight_scale")
                if weight is not None and scale is not None:
                    # A split can drop a real scale from shared INT4 state; it was still a real load at entry.
                    _require_materialized_int8_payload(path, weight, scale)
            continue
        if dense and dense_aliases[path] != path:
            sd[f"{path}.weight"] = sd[f"{dense_aliases[path]}.weight"]
            del sd[f"{path}.weight_scale"]
            continue
        weight, scale = sd[f"{path}.weight"], sd[f"{path}.weight_scale"]
        if weight.dtype != torch.int8:
            # As the int8 linears refuse it: a repack that stored the weight dense but left its marker would be
            # multiplied by a scale it no longer needs.
            raise ValueError(f"'{path}' is marked {marker.get('format')} but its weight is {weight.dtype}, not int8.")
        check_int8_scale_layout(path, weight, scale)
        layout = marker_layout(marker)
        _require_real_int8_scale(path, scale, layout, architecture=architecture)
        if (layout.convrot or layout.packed_int4) and weight.dim() != 2:
            raise ValueError(
                f"'{path}' is marked {'convrot' if layout.convrot else 'packed int4'} but its weight is "
                f"{tuple(weight.shape)}. Both are defined over a weight's input dimension, so there is nothing to "
                "undo here."
            )
        if shape_only:
            check_int8_rotation_width(path, layout, weight)
            unpacked_shape = (weight.shape[0], weight.shape[1] * 2) if layout.packed_int4 else weight.shape
            shape = torch.broadcast_shapes(unpacked_shape, as_column_scale(weight, scale).shape)
            decoded = torch.empty(shape, dtype=dtype, device=weight.device)
        else:
            if dense or not layout.packed_int4:
                _require_materialized_int8_payload(path, weight, scale)
            decoded = dequantize_convrot_weight(
                weight, scale, layout.convrot, dtype, layout.group_size, packed_int4=layout.packed_int4
            )
            if layout.packed_int4 and dense:
                require_finite_dense_weight(decoded, architecture=architecture, path=path, source="int8", dtype=dtype)
            elif not layout.packed_int4:
                mode = "in Dense storage" if dense else "when widened"
                require_finite_dense_weight(
                    decoded,
                    architecture=architecture,
                    path=path,
                    source="int8",
                    dtype=dtype,
                    error_message=_invalid_int8_payload_message(
                        architecture, path, f"does not decode to finite {dtype} weights {mode}"
                    ),
                )
                if not decoded.numel() and scale.is_floating_point():
                    _require_finite_int8_scale(scale, architecture=architecture, path=path)
        sd[f"{path}.weight"] = decoded
        del sd[f"{path}.weight_scale"]
    return surviving


def validate_dense_int8_layers(
    sd: Mapping[str, Any],
    quantized: Mapping[str, Mapping[str, Any]],
    model: torch.nn.Module,
    *,
    architecture: str = "checkpoint",
) -> dict[str, str]:
    """Check every forced int8 decode against the source layout and destination before any layer is widened."""
    groups: dict[tuple[Any, ...], list[str]] = {}
    for path, marker in quantized.items():
        weight, scale = sd.get(f"{path}.weight"), sd.get(f"{path}.weight_scale")
        if weight is None or scale is None:
            raise ValueError(
                f"'{path}' is marked {marker.get('format')} but is missing its "
                f"{'weight' if weight is None else 'weight_scale'}."
            )
        if weight.dtype is not torch.int8 or weight.dim() == 0:
            raise ValueError(f"'{path}' is marked quantized but expected an int8 weight tensor, got {weight.dtype}.")
        layout = marker_layout(marker)
        _require_real_int8_scale(path, scale, layout, architecture=architecture)
        if (layout.convrot or layout.packed_int4) and weight.dim() != 2:
            raise ValueError(
                f"'{path}' is marked {'convrot' if layout.convrot else 'packed int4'} but its weight is "
                f"{tuple(weight.shape)}. Both are defined over a weight's input dimension, so there is nothing to "
                "undo here."
            )
        check_int8_scale_layout(path, weight, scale)
        check_int8_rotation_width(path, layout, weight)
        groups.setdefault(tensor_view_key(weight), []).append(path)
        try:
            target = model.get_submodule(path)
        except AttributeError:
            raise ValueError(f"{architecture} int8 layer '{path}' names no module in the built model.") from None
        expected = getattr(target, "weight", None)
        if not isinstance(expected, torch.Tensor):
            raise ValueError(f"{architecture} int8 layer '{path}' names a module with no weight tensor.")
        shape = list(weight.shape)
        if layout.packed_int4:
            shape[-1] *= 2
        decoded_shape = tuple(shape)
        if tuple(expected.shape) != decoded_shape:
            raise ValueError(
                f"{architecture} int8 layer '{path}' decodes to {decoded_shape}, but the built module expects "
                f"{tuple(expected.shape)}. The checkpoint is misidentified."
            )
        bias = sd.get(f"{path}.bias")
        if (bias is None) != (getattr(target, "bias", None) is None):
            raise ValueError(
                f"{architecture} int8 layer '{path}' has {'no' if bias is None else 'a'} bias, but the built module "
                f"has {'one' if getattr(target, 'bias', None) is None else 'none'}. The checkpoint is "
                "misidentified."
            )
    aliases = {path: path for paths in groups.values() for path in paths}
    for paths in groups.values():
        if len(paths) < 2:
            continue
        canonical_layout = marker_layout(quantized[paths[0]])
        canonical_scale = tensor_view_key(sd[f"{paths[0]}.weight_scale"])
        if any(
            marker_layout(quantized[path]) != canonical_layout
            or tensor_view_key(sd[f"{path}.weight_scale"]) != canonical_scale
            for path in paths[1:]
        ):
            raise ValueError(
                f"{architecture} Dense cannot preserve aliased int8 weight '{paths[0]}' because its aliases have "
                "different layouts or scale storage."
            )
        for path in paths[1:]:
            aliases[path] = paths[0]
    return aliases


def predict_int8_cast_size(
    sd: Mapping[str, Any],
    dtype: torch.dtype,
    quantized: dict[str, dict[str, Any]],
    *,
    model: torch.nn.Module | None = None,
    skip_patterns: Iterable[str] = (),
    dense: bool = False,
    keep_fp8: bool = False,
) -> int:
    """Bytes the state dict will occupy once the split and :func:`cast_unquantized` have run.

    Loaders call this to size their cache reservation *before* the split so
    that the tensors the split widens are already reserved for when they appear. The installer adds
    the split's float32 decode peak separately; this function remains the final state-dict target.

    Three widths are in play and only one of them is ``dtype.itemsize``. A payload that stays int8
    occupies one byte, and charging it two asks the cache to free ~12 GB a Krea-2 build never uses.
    A pinned ``weight_scale`` stays fp32, and charging it two under-counts it by half. A payload the
    split is about to dequantize arrives at ``dtype.itemsize`` while its scale disappears into it,
    and charging that one byte is the direction that actually hurts: the reservation comes up short
    by exactly the layers the split widened. A packed int4 payload the split widens comes out with
    twice the elements it is stored with, so it is charged for those.
    """
    surviving = {} if dense else _surviving_int8_layers(sd, quantized, model, skip_patterns)
    pinned = _pinned_quantized_keys(surviving) | _retained_fp8_keys(
        sd, keep_fp8=keep_fp8 and not dense, model=model, skip_patterns=skip_patterns
    )
    widening = {path: marker for path, marker in quantized.items() if path not in surviving}
    # Elements per stored element once widened: two codes per byte for a packed int4 payload.
    dequantized_weights = {
        f"{path}.weight": 2 if marker_layout(marker).packed_int4 else 1 for path, marker in widening.items()
    }
    consumed_scales = {f"{path}.weight_scale" for path in widening}

    total = 0
    for key, tensor in sd.items():
        if key in consumed_scales:
            # Folded into its weight by the split and dropped from the dict.
            continue
        if key in pinned or (key not in dequantized_weights and not is_castable_float(tensor)):
            total += tensor.nelement() * tensor.element_size()
        else:
            total += tensor.nelement() * dequantized_weights.get(key, 1) * dtype.itemsize
    return total


def _surviving_int8_layers(
    sd: Mapping[str, Any],
    quantized: dict[str, dict[str, Any]],
    model: torch.nn.Module | None,
    skip_patterns: Iterable[str],
) -> dict[str, dict[str, Any]]:
    """The marked layers the split will leave int8. Shared so the split and the prediction of what
    it costs are the same decision, evaluated twice."""
    patterns = tuple(skip_patterns)
    surviving: dict[str, dict[str, Any]] = {}
    for path, marker in quantized.items():
        weight, scale = sd.get(f"{path}.weight"), sd.get(f"{path}.weight_scale")
        # A missing half is not this decision to make: `swap_in_int8_linears` names which one.
        if weight is None or scale is None or _can_stay_int8(path, weight, model, patterns):
            surviving[path] = marker
    return surviving


def _pinned_quantized_keys(quantized: Mapping[str, Any]) -> set[str]:
    """The state-dict keys that must reach ``load_state_dict`` exactly as stored."""
    return {key for path in quantized for key in (f"{path}.weight", f"{path}.weight_scale")}


def _retained_fp8_keys(
    sd: Mapping[str, Any],
    *,
    keep_fp8: bool,
    model: torch.nn.Module | None,
    skip_patterns: Iterable[str],
) -> set[str]:
    """Plain FP8 weights a mixed int8 cast leaves for the FP8-capable Linear path."""
    if not keep_fp8:
        return set()
    patterns = tuple(skip_patterns)
    return {
        key
        for key, tensor in sd.items()
        if isinstance(key, str)
        and key.endswith(".weight")
        and getattr(tensor, "dtype", None) in FP8_WEIGHT_DTYPES
        and can_stay_quantized(key, tensor, model, patterns)
    }


def check_int8_layer_layout(
    path: str,
    marker: Mapping[str, Any],
    weight: torch.Tensor | None,
    scale: torch.Tensor | None,
    *,
    architecture: str = "checkpoint",
) -> ConvrotLayout:
    """Refuse a marked layer the int8/int4 linears cannot be built from, and return its layout.

    Both tensors present, a 2-D weight, a scale the decode implements, a readable marker. Whether the
    rotation fits the layer's width is :func:`check_int8_rotation_width`, kept apart so the swap can report a payload
    that does not match the architecture first. This also works with meta tensors.
    """
    fmt = marker.get("format")
    if weight is None or scale is None:
        raise ValueError(
            f"'{path}' is marked {fmt} but is missing its {'weight' if weight is None else 'weight_scale'}."
        )
    if weight.dim() != 2:
        raise ValueError(
            f"'{path}' is marked {fmt} but its weight is {tuple(weight.shape)}, not 2-D. "
            "Only a Linear weight can be kept quantized; dequantize this one instead."
        )
    check_int8_scale_layout(path, weight, scale)
    layout = marker_layout(marker)
    _require_real_int8_scale(path, scale, layout, architecture=architecture)
    return layout


def check_int8_rotation_width(path: str, layout: ConvrotLayout, weight: torch.Tensor) -> None:
    """Refuse a rotation group that is not a power of 4 or does not divide the decoded input width."""
    if layout.convrot:
        try:
            check_hadamard_size(layout.group_size)
        except ValueError:
            raise ValueError(
                f"'{path}' is rotated in groups of {layout.group_size}; a rotation is undone only in groups of a "
                "power of 4 (256 in every release)."
            ) from None
        in_features = weight.shape[1] * (2 if layout.packed_int4 else 1)
        if in_features % layout.group_size != 0:
            raise ValueError(
                f"'{path}' is rotated in groups of {layout.group_size}, which do not divide its input width "
                f"{in_features}."
            )


_INT8_VALIDATION_TILE = 256
_INT8_VALIDATION_SCALE_CHUNK = 4096


def _check_packed_int8_values(
    path: str,
    weight: torch.Tensor,
    scale: torch.Tensor,
    layout: ConvrotLayout,
    dtype: torch.dtype,
    *,
    architecture: str,
    autocast_dtype: torch.dtype | None = None,
) -> bool:
    """Check scaling and report whether a retained rotation needs an actual decode."""
    if not weight.numel():
        if scale.is_floating_point():
            _require_finite_int8_scale(scale, architecture=architecture, path=path)
        return False
    compute_dtype = torch.float32 if dtype is torch.float16 else dtype
    scale = as_column_scale(weight, scale)
    # The fp16 fallback multiplies in-place in fp32, but a non-scalar float64 scale promotes the product first.
    scale_dtype = (
        torch.float64 if dtype is torch.float16 and scale.dim() and scale.dtype is torch.float64 else compute_dtype
    )
    # FP16 derotation operates on FP32 coefficients and can bring them into range before narrowing.
    # Autocast narrows the already-scaled FP32 coefficients at the matmul.
    scaled_dtype = autocast_dtype or (compute_dtype if layout.convrot else dtype)
    safe_scale = torch.finfo(scaled_dtype).max / 128
    # Each contribution has a Hadamard coefficient of magnitude 1/sqrt(group_size).
    # Bound all partial sums with headroom for rounding, including the final FP16 cast.
    rotation_limit = (
        torch.finfo(autocast_dtype or dtype).max / (2 * math.sqrt(layout.group_size)) if layout.convrot else math.inf
    )
    needs_rotation = False
    per_row = scale.numel() != 1
    rows = weight.shape[0]
    row_step = _INT8_VALIDATION_SCALE_CHUNK if per_row else max(1, rows)
    with torch.no_grad():
        for start in range(0, rows, row_step):
            stop = min(start + row_step, rows)
            scales = (scale[start:stop] if per_row else scale).to(scale_dtype)
            max_scale = scales.abs().amax().item()
            if not math.isfinite(max_scale):
                raise ValueError(
                    _invalid_int8_payload_message(
                        architecture, path, f"has a non-finite weight_scale for {dtype} decoding"
                    )
                )
            if max_scale <= safe_scale and (not layout.convrot or max_scale <= rotation_limit / 128):
                continue
            for row in range(start, stop, _INT8_VALIDATION_TILE):
                row_stop = min(row + _INT8_VALIDATION_TILE, stop)
                row_scales = scales[row - start : row_stop - start] if per_row else scales
                for column in range(0, weight.shape[1], _INT8_VALIDATION_TILE):
                    block = weight[row:row_stop, column : column + _INT8_VALIDATION_TILE]
                    lo, hi = torch.aminmax(block, dim=1, keepdim=True)
                    lo = lo.to(compute_dtype).mul_(row_scales).to(scaled_dtype)
                    hi = hi.to(compute_dtype).mul_(row_scales).to(scaled_dtype)
                    if not (torch.isfinite(lo) & torch.isfinite(hi)).all().item():
                        raise ValueError(
                            _invalid_int8_payload_message(
                                architecture, path, f"has non-finite scaled weights in {scaled_dtype}"
                            )
                        )
                    if layout.convrot and not needs_rotation:
                        needs_rotation = max(lo.abs().amax().item(), hi.abs().amax().item()) > rotation_limit
    return needs_rotation


def _check_rotated_int8_values(
    path: str,
    weight: torch.Tensor,
    scale: torch.Tensor,
    group_size: int,
    dtype: torch.dtype,
    reserve: HostMemoryReserver | None,
    *,
    architecture: str,
    autocast_dtype: torch.dtype | None = None,
) -> bool:
    """Use the CPU runtime's operand shape for a suspect rotation without caching its matrix.

    Report whether CPU runtime must share the portable Windows BF16 rotation used here. Native CPU BF16
    GEMM can fault on Windows, and its summation order can differ near overflow even where it is available.
    Accelerator GEMMs still follow their own summation order.
    """
    device = torch.device("cpu")
    float16_rows = dtype is torch.float16
    output_dtype = autocast_dtype or dtype
    windows_bf16 = output_dtype is torch.bfloat16 and sys.platform == "win32"
    rotation_dtype = torch.float32 if float16_rows or windows_bf16 else output_dtype
    elements = weight.numel()
    if float16_rows:
        chunk_rows = max(1, min(weight.shape[0] // 8, DEQUANTIZE_ROWS_PER_PASS))
        chunk_itemsize = 2 * rotation_dtype.itemsize
        if scale.dim() and scale.dtype is torch.float64:
            # The multiply holds the FP32 coefficients, their promoted FP64 copy, and the FP64 product.
            chunk_itemsize = rotation_dtype.itemsize + 2 * torch.float64.itemsize
        decode_bytes = elements * dtype.itemsize + chunk_rows * weight.shape[1] * chunk_itemsize
    else:
        decode_bytes = 2 * elements * rotation_dtype.itemsize
        if windows_bf16:
            decode_bytes += elements * output_dtype.itemsize
        if autocast_dtype is not None:
            # Scaling is still FP32. Its result is released after the cast, before the GEMM.
            decode_bytes = max(decode_bytes, elements * (dtype.itemsize + output_dtype.itemsize))
        decode_bytes += scale.numel() * dtype.itemsize
    if not weight.is_contiguous():
        decode_bytes += elements * rotation_dtype.itemsize
    transfer_bytes = (weight.nbytes if weight.device != device else 0) + (scale.nbytes if scale.device != device else 0)
    peak = max(
        _hadamard_build_peak_bytes(group_size, rotation_dtype),
        group_size**2 * rotation_dtype.itemsize
        + max(
            decode_bytes + transfer_bytes, elements * output_dtype.itemsize + finite_check_scratch_bytes(weight.shape)
        ),
    )
    if reserve is not None:
        reserve_host_room(reserve, 0, peak)
    else:
        require_host_scratch(peak, operation=f"validating INT8 layer '{path}' rotation")

    with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
        hadamard = build_regular_hadamard(group_size, rotation_dtype)
        if float16_rows:
            decoded = _dequantize_fp16_rows(weight, scale, True, group_size, device, hadamard=hadamard)
        else:
            scaled = _scale_weight_in_place(copy_weight_to_device(weight, device).to(dtype), scale).to(output_dtype)
            decoded = (
                _derotate_bf16_in_float32(scaled, hadamard) if windows_bf16 else _derotate_weight(scaled, hadamard)
            )
            del scaled
        require_finite_dense_weight(
            decoded,
            architecture=architecture,
            path=path,
            source="int8 rotated",
            dtype=output_dtype,
            error_message=_invalid_int8_payload_message(
                architecture, path, f"does not decode to finite {output_dtype} weights after rotation"
            ),
        )
    return windows_bf16 and dtype is torch.bfloat16


def swap_in_int8_linears(
    model: torch.nn.Module,
    sd: dict[str, Any],
    quantized: dict[str, dict[str, Any]],
    *,
    dtype: torch.dtype | None = None,
    reserve: HostMemoryReserver | None = None,
    architecture: str = "checkpoint",
    autocast_dtype: torch.dtype | None = None,
) -> None:
    """Replace each quantized ``nn.Linear`` with an ``Int8ConvrotLinear`` or, for a packed int4 marker, an
    ``Int4ConvrotLinear``, sized from the state dict.

    The weights stay quantized and rotated as stored; the layer dequantizes and derotates per forward.
    That keeps a 12 GB checkpoint at 12 GB resident instead of the ~24 GB a dense decode would
    produce, on every platform and without the fp8-storage opt-in (which is off by default and
    unavailable outside CUDA/XPU).

    Its persistent buffers are named ``weight``/``weight_scale`` -- the checkpoint's own spelling --
    so the ``load_state_dict`` that follows assigns the quantized tensors straight into them. That
    assignment takes the buffers' shapes from the file, not from the model, so the weight's decoded
    shape is checked against the Linear it replaces here: a payload of the wrong width -- an int4
    layer whose marker says int8, or a checkpoint of a different model size -- would otherwise load
    without a complaint and fail inside the first forward.

    Pass only what :func:`split_int8_convrot_layers` returned: every layer refused below is one that
    split would have dequantized instead. Validate retained INT8 values in the requested compute dtype
    or, for callers building directly in that dtype, the replaced Linear's dtype. A wholly meta
    state dict for an empty model is checked for layout alone.

    Supply ``autocast_dtype`` when autocast narrows FP32 matmul operands. The coefficients still
    multiply in FP32 before that cast.
    """
    shape_only = _is_shape_only_state_dict(sd, model)
    for path, marker in quantized.items():
        fmt = marker.get("format")
        weight, scale = sd.get(f"{path}.weight"), sd.get(f"{path}.weight_scale")
        layout = check_int8_layer_layout(path, marker, weight, scale, architecture=architecture)
        assert weight is not None and scale is not None
        parent, attribute, target = _resolve_int8_target(model, path)
        decoded = (weight.shape[0], weight.shape[1] * (2 if layout.packed_int4 else 1))
        if decoded != (target.out_features, target.in_features):
            raise ValueError(
                f"'{path}' is marked {fmt} with a stored {tuple(weight.shape)} weight, which decodes to "
                f"{decoded}, but the model's Linear there is ({target.out_features}, {target.in_features}). The "
                "checkpoint does not match this architecture."
            )
        bias = sd.get(f"{path}.bias")
        if (bias is None) is not (target.bias is None):
            # The replacement's buffers are whatever the checkpoint supplied, so from here on the
            # module's key set mirrors the file rather than the architecture -- and the strict
            # `load_state_dict` the loaders run afterwards can no longer tell the two apart. A
            # repack that drops all-zero biases would otherwise load, cache and render with every
            # quantized layer silently missing its offset.
            missing, extra = ("checkpoint", "model") if bias is None else ("model", "checkpoint")
            raise ValueError(
                f"'{path}' is marked {fmt} and the {extra}'s Linear has a bias, but the "
                f"{missing} has none. The checkpoint does not match this architecture."
            )
        check_int8_rotation_width(path, layout, weight)
        layer: Int4ConvrotLinear | Int8ConvrotLinear
        if layout.packed_int4:
            layer = Int4ConvrotLinear(
                weight=weight, weight_scale=scale, convrot=layout.convrot, bias=bias, group_size=layout.group_size
            )
        else:
            if not shape_only:
                _require_materialized_int8_payload(path, weight, scale)
            layer = Int8ConvrotLinear(
                weight=weight,
                weight_scale=scale,
                convrot=layout.convrot,
                bias=bias,
                group_size=layout.group_size,
                full_precision_matmul=full_precision_matmul_hint(path, marker),
            )
            compute_dtype = dtype if dtype is not None else target.weight.dtype
            matmul_cast = autocast_dtype if compute_dtype is torch.float32 else None
            if not shape_only and _check_packed_int8_values(
                path, weight, scale, layout, compute_dtype, architecture=architecture, autocast_dtype=matmul_cast
            ):
                layer._portable_bf16_rotation = _check_rotated_int8_values(
                    path,
                    weight,
                    scale,
                    layout.group_size,
                    compute_dtype,
                    reserve,
                    architecture=architecture,
                    autocast_dtype=matmul_cast,
                )
        setattr(parent, attribute, layer)


def cast_unquantized(
    sd: dict[str, Any],
    dtype: torch.dtype,
    quantized: dict[str, dict[str, Any]],
    *,
    dense: bool = False,
    keep_fp8: bool = False,
    model: torch.nn.Module | None = None,
    skip_patterns: Iterable[str] = (),
) -> None:
    """Cast the dense float tensors to the compute dtype, leaving the quantized payloads alone.

    An int8 weight cast to bf16 is no longer int8, and its float32 scale is what
    ``Int8ConvrotLinear`` multiplies by -- both have to reach ``load_state_dict`` as stored.

    Integer payloads (embedding indices, packed buffers, bool masks) are not weights and keep their
    dtype, exactly as :func:`cast_state_dict` leaves them: an index buffer installed as a float
    raises ``IndexError: tensors used as indices must be long, byte or bool`` inside the forward,
    and a bool mask cast to bf16 changes what the mask means without raising at all.
    """
    patterns = tuple(skip_patterns)
    pinned = _pinned_quantized_keys(quantized) | _retained_fp8_keys(
        sd, keep_fp8=keep_fp8 and not dense, model=model, skip_patterns=patterns
    )
    if dense:
        groups: dict[tuple[Any, ...], list[str]] = {}
        for key, tensor in sd.items():
            if isinstance(key, str) and key.endswith(".weight") and getattr(tensor, "dtype", None) in FP8_WEIGHT_DTYPES:
                groups.setdefault(tensor_view_key(tensor), []).append(key[: -len(".weight")])
        aliases = {path: paths[0] for paths in groups.values() for path in paths}
        cast_dense_aliases(sd, dtype, aliases, skip_keys=pinned)
        return
    for key in sd:
        tensor = sd[key]
        if key in pinned or not is_castable_float(tensor):
            continue
        if keep_fp8 and can_stay_quantized(key, tensor, model, patterns):
            continue
        sd[key] = tensor.to(dtype)


def install_int8_convrot_layers(
    model: torch.nn.Module,
    sd: dict[str, Any],
    quantized: dict[str, dict[str, Any]],
    dtype: torch.dtype,
    *,
    architecture: str,
    reserve: HostMemoryReserver,
    skip_patterns: Iterable[str] = (),
    extra_reserved_bytes: int = 0,
    extra_host_bytes: int = 0,
    read: Callable[[str], torch.Tensor] | None = None,
    source_tensors_mapped: bool | Collection[int] = False,
    dense: bool = False,
    keep_fp8: bool = False,
) -> dict[str, dict[str, Any]]:
    """Take a marked int8 or int4 checkpoint from state dict to installed ``Int8ConvrotLinear`` and
    ``Int4ConvrotLinear`` modules.

    Five steps whose order is the point, and which every loader that keeps int8 weights needs in
    full. Each step depends on the one before it:

    1. :func:`reject_foreign_quantization_scales` -- before anything is cast, because a scale from
       another scheme means its weight is about to be cast without one, off by ``1/weight_scale``,
       while the orphaned scale disappears into ``strict=False``. After the model exists, because
       only a weight this model consumes can be corrupted that way.
    2. ``reserve`` -- before the split, which dequantizes the layers it cannot keep. A reservation
       made afterwards lets that transient land on an unreserved cache, and a locked model cannot be
       evicted to make room for it.
    3. :func:`split_int8_convrot_layers` -- widens what cannot stay int8 and returns what can.
    4. :func:`cast_unquantized` -- the dense tensors only; the surviving payloads reach
       ``load_state_dict`` exactly as stored.
    5. :func:`swap_in_int8_linears` -- the surviving layers, never the full marker set: a marker on
       a module the split widened would install an ``Int8ConvrotLinear`` where the model wants
       something else.

    Written down once because getting it partially right is silent: Z-Image and the PiD decoder each
    skipped step 1 and loaded a mixed checkpoint's fp8 weights unscaled, with nothing in the log.

    ``reserve`` requests construction admission. ``extra_reserved_bytes`` is for a loader whose file
    also holds layers of another scheme -- Krea-2 and Z-Image add what their nvfp4 layers will cost,
    so the one reservation covers the whole load. ``read`` is for a loader that hands over the file's header as
    ``meta`` tensors: steps 1 and 2 need only keys, shapes and dtypes, so each ``meta`` entry is read through it after
    the reservation, and no payload lands on an unreserved cache. ``source_tensors_mapped`` marks file-backed source
    tensors whose pages remain retained while decoded outputs and dtype-cast dense tensors are installed. Returns the
    layers that stayed int8.
    """
    patterns = tuple(skip_patterns)
    reject_foreign_quantization_scales(sd, quantized, architecture, model)
    if dense:
        validate_dense_int8_layers(sd, quantized, model, architecture=architecture)
    reserved_bytes = predict_int8_cast_size(
        sd,
        dtype,
        quantized,
        model=model,
        skip_patterns=patterns,
        dense=dense,
        keep_fp8=keep_fp8,
    )
    reserved_bytes += extra_reserved_bytes
    source_bytes = sum(tensor.nelement() * tensor.element_size() for tensor in sd.values() if not tensor.is_meta)
    has_meta = read is not None and any(tensor.is_meta for tensor in sd.values())
    materialized_source_bytes = source_bytes
    read_peak = source_bytes
    surviving = {} if dense else _surviving_int8_layers(sd, quantized, model, patterns)
    pinned = _pinned_quantized_keys(quantized) | _retained_fp8_keys(
        sd, keep_fp8=keep_fp8 and not dense, model=model, skip_patterns=patterns
    )
    if has_meta:
        held = source_bytes
        for key, tensor in sd.items():
            if not tensor.is_meta:
                continue
            raw_bytes = tensor.nelement() * tensor.element_size()
            if key not in pinned and is_castable_float(tensor):
                target_bytes = tensor.nelement() * dtype.itemsize
                if tensor.dtype != dtype:
                    read_peak = max(read_peak, held + raw_bytes + target_bytes)
                else:
                    target_bytes = raw_bytes
                    read_peak = max(read_peak, held + raw_bytes)
            else:
                target_bytes = raw_bytes
                read_peak = max(read_peak, held + raw_bytes)
            held += target_bytes
        materialized_source_bytes = held
    dequant_delta, dequant_peak, dequant_output_bytes = _predict_int8_dequant_peak(
        sd,
        quantized,
        surviving,
        dtype,
        materialized_source_bytes,
        source_tensors_mapped=source_tensors_mapped,
        dense=dense,
    )
    cast_sd = {key: tensor for key, tensor in sd.items() if key not in pinned and is_castable_float(tensor)}
    if has_meta:
        cast_peak = 0
        mapped_cast_bytes = 0
    elif source_tensors_mapped is True:
        # Dense cast destinations remain live after the split; mapped source pages do not count as allocated RAM.
        mapped_cast_bytes = sum(
            tensor.nelement() * dtype.itemsize for tensor in cast_sd.values() if tensor.dtype != dtype
        )
        cast_peak = 0
    else:
        _, cast_peak = state_dict_cast_bytes(cast_sd, dtype, in_place=True, source_tensors_mapped=source_tensors_mapped)
        mapped_cast_bytes = 0
    del cast_sd
    int8_target_bytes = reserved_bytes - extra_reserved_bytes
    if source_tensors_mapped is True:
        # Mapped source pages remain retained while the split and cast replace their state-dict entries. Count the
        # complete decoded outputs and cast destinations, rather than crediting their source bytes as reclaimed.
        mapped_peak = max(dequant_peak, dequant_output_bytes + mapped_cast_bytes + extra_host_bytes)
        host_bytes_needed = max(0, mapped_peak, read_peak - source_bytes)
    elif isinstance(source_tensors_mapped, Collection):
        mapped_source_bytes = sum(
            tensor.nelement() * tensor.element_size()
            for tensor in sd.values()
            if isinstance(tensor, torch.Tensor) and _source_is_mapped(tensor, source_tensors_mapped)
        )
        anonymous_source_bytes = source_bytes - mapped_source_bytes
        mapped_pinned_bytes = sum(
            tensor.nelement() * tensor.element_size()
            for key, tensor in sd.items()
            if key in pinned and isinstance(tensor, torch.Tensor) and _source_is_mapped(tensor, source_tensors_mapped)
        )
        mapped_dequant_source_bytes = 0
        for path in quantized:
            if path in surviving:
                continue
            for suffix in ("weight", "weight_scale"):
                tensor = sd.get(f"{path}.{suffix}")
                if isinstance(tensor, torch.Tensor) and _source_is_mapped(tensor, source_tensors_mapped):
                    mapped_dequant_source_bytes += tensor.nelement() * tensor.element_size()
        # Mapped inputs were never charged to the anonymous baseline, so the split cannot credit their release.
        post_dequant_live_bytes = anonymous_source_bytes + dequant_delta + mapped_dequant_source_bytes
        if not has_meta:
            cast_peak += max(0, post_dequant_live_bytes)
        cast_final_delta = 0
        mapped_unchanged_cast_bytes = 0
        for key, tensor in sd.items():
            if key not in pinned and isinstance(tensor, torch.Tensor) and is_castable_float(tensor):
                target_bytes = tensor.nelement() * dtype.itemsize
                if _source_is_mapped(tensor, source_tensors_mapped):
                    if tensor.dtype != dtype:
                        cast_final_delta += target_bytes
                    else:
                        mapped_unchanged_cast_bytes += target_bytes
                else:
                    cast_final_delta += target_bytes - tensor.nelement() * tensor.element_size()
            del tensor
        post_cast_live_bytes = post_dequant_live_bytes + cast_final_delta + extra_host_bytes
        mixed_peak = max(
            dequant_peak,
            cast_peak,
            post_cast_live_bytes,
        )
        host_bytes_needed = max(
            0,
            mixed_peak - anonymous_source_bytes,
            int8_target_bytes - anonymous_source_bytes - mapped_pinned_bytes - mapped_unchanged_cast_bytes,
        )
    else:
        if not has_meta:
            cast_peak += materialized_source_bytes + dequant_delta
        host_peak = max(int8_target_bytes, dequant_peak, cast_peak)
        host_peak = max(host_peak, read_peak)
        host_bytes_needed = max(0, host_peak - source_bytes, int8_target_bytes - source_bytes + extra_host_bytes)
    host_bytes_needed += _decode_hadamard_bytes(sd, quantized, surviving)
    reserve_host_room(reserve, reserved_bytes, host_bytes_needed)
    if read is not None:
        # The reservation is each tensor at its width after the cast, so a dense tensor is cast as it arrives: reading
        # an fp32 file's dense tensors first and casting them afterwards holds twice what was reserved, in anonymous
        # memory. The marked layers' payloads stay as stored for the split to keep or decode. No local holds the payload:
        # it would keep the stored tensor alive through the next read.
        marked = pinned
        for key in [key for key, tensor in sd.items() if tensor.is_meta]:
            sd[key] = read(key)
            if sd[key].is_meta:
                raise ValueError(f"{architecture}: the reader did not materialize '{key}'.")
            if key not in marked and is_castable_float(sd[key]):
                sd[key] = sd[key].to(dtype)
    surviving = split_int8_convrot_layers(
        sd, quantized, dtype, model=model, skip_patterns=patterns, dense=dense, architecture=architecture
    )
    cast_unquantized(
        sd,
        dtype,
        surviving,
        dense=dense,
        keep_fp8=keep_fp8,
        model=model,
        skip_patterns=patterns,
    )
    swap_in_int8_linears(model, sd, surviving, dtype=dtype, reserve=reserve, architecture=architecture)
    return surviving


def _decode_hadamard_bytes(
    sd: Mapping[str, Any], quantized: Mapping[str, dict[str, Any]], surviving: Mapping[str, Any]
) -> int:
    """Host bytes for the derotation matrices the split builds, one per group size it decodes.

    Charged whether or not :func:`shared_regular_hadamard` already holds them, so an admission does not depend on
    what loaded before it. Refuses a rotation that cannot be undone, so it is not reported as a lack of memory.
    """
    sizes: set[int] = set()
    for path, marker in quantized.items():
        weight = sd.get(f"{path}.weight")
        layout = marker_layout(marker)
        if path in surviving or weight is None or not layout.convrot or weight.dim() != 2:
            continue
        check_int8_rotation_width(path, layout, weight)
        sizes.add(layout.group_size)
    return sum(_hadamard_build_peak_bytes(size) for size in sizes)


def _predict_int8_dequant_peak(
    sd: Mapping[str, Any],
    quantized: Mapping[str, dict[str, Any]],
    surviving: Mapping[str, Any],
    dtype: torch.dtype,
    materialized_source_bytes: int,
    *,
    source_tensors_mapped: bool | Collection[int] = False,
    dense: bool = False,
) -> tuple[int, int, int]:
    """Return net split growth, peak bytes and total decoded outputs, keeping decode locals out of later casts."""
    dequant_delta = 0
    dequant_peak = 0
    completed_outputs = 0
    if isinstance(source_tensors_mapped, Collection):
        mapped_source_bytes = sum(
            tensor.nelement() * tensor.element_size()
            for tensor in sd.values()
            if isinstance(tensor, torch.Tensor) and _source_is_mapped(tensor, source_tensors_mapped)
        )
        # Mapped pages are reclaimable, but every other source tensor remains live while decode allocates.
        anonymous_source_bytes = materialized_source_bytes - mapped_source_bytes
        remaining_anonymous_source_bytes = anonymous_source_bytes
    else:
        anonymous_source_bytes = 0
        remaining_anonymous_source_bytes = 0
    for path, marker in quantized.items():
        if path in surviving:
            continue
        weight = sd.get(f"{path}.weight")
        if weight is None:
            continue
        layout = marker_layout(marker)
        elements = weight.nelement() * (2 if layout.packed_int4 else 1)
        output_bytes = elements * dtype.itemsize
        old_bytes = weight.nelement() * weight.element_size()
        scale = sd.get(f"{path}.weight_scale")
        if scale is not None:
            old_bytes += scale.nelement() * scale.element_size()
            transient_peak = _dequantize_layer_peak_bytes(weight, scale, layout, dtype)
        else:
            transient_peak = output_bytes
        if dense:
            transient_peak = max(transient_peak, output_bytes + finite_check_scratch_bytes((elements,)))
        sources_mapped = source_tensors_mapped is True or (
            _source_is_mapped(weight, source_tensors_mapped)
            and (scale is None or _source_is_mapped(scale, source_tensors_mapped))
        )
        if isinstance(source_tensors_mapped, Collection):
            mapped_layer_bytes = 0
            if not sources_mapped:
                if _source_is_mapped(weight, source_tensors_mapped):
                    mapped_layer_bytes += weight.nelement() * weight.element_size()
                if isinstance(scale, torch.Tensor) and _source_is_mapped(scale, source_tensors_mapped):
                    mapped_layer_bytes += scale.nelement() * scale.element_size()
            owned_layer_bytes = 0
            if not _source_is_mapped(weight, source_tensors_mapped):
                owned_layer_bytes += weight.nelement() * weight.element_size()
            if isinstance(scale, torch.Tensor) and not _source_is_mapped(scale, source_tensors_mapped):
                owned_layer_bytes += scale.nelement() * scale.element_size()
            dequant_peak = max(
                dequant_peak,
                remaining_anonymous_source_bytes + completed_outputs + transient_peak + mapped_layer_bytes,
            )
        elif sources_mapped:
            dequant_peak = max(dequant_peak, completed_outputs + transient_peak)
        else:
            dequant_peak = max(dequant_peak, materialized_source_bytes + dequant_delta + transient_peak)
        dequant_delta += output_bytes - old_bytes
        completed_outputs += output_bytes
        if isinstance(source_tensors_mapped, Collection):
            # Decoded layers release their owned inputs before the next layer's peak.
            remaining_anonymous_source_bytes -= owned_layer_bytes
    return dequant_delta, dequant_peak, completed_outputs


def reject_foreign_quantization_scales(
    sd: Mapping[str, Any], quantized: Mapping[str, Any], architecture: str, model: torch.nn.Module
) -> None:
    """Refuse a weight scale belonging to a quantization scheme this branch does not run.

    The mirror image of :func:`reject_unmarked_int8_weights`, and the enforcement of the premise
    these loaders decide on once per file: ``int8_tensorwise`` and ComfyUI's scaled fp8 share this
    key layout, and a checkpoint carries one or the other. Inside the int8 branch the whole fp8
    pipeline is skipped, so a layer of the other scheme is cast to the compute dtype *without* its
    scale -- off by ``1/weight_scale`` -- while the orphaned scale is dropped by ``strict=False``
    and says nothing. The premise was documented and never checked.

    Checked here rather than against ``load_state_dict``'s unexpected keys, which would also reject
    the benign extras ``strict=False`` exists to tolerate. Two filters keep it to weights that are
    genuinely about to load wrong, because the failure is fatal and a false positive costs a user a
    checkpoint that worked:

    - The scale's weight must *actually* be float8. These loaders do not prefix-filter the state
      dict, so a merged single file's bundled text encoder is in ``sd`` too, and a dtype test is
      what tells a foreign quantized layer from a foreign dense one.
    - ``model`` must actually have the module. A merged file may bundle a scaled-fp8 *submodel*
      beside the int8 transformer -- an all-in-one ComfyUI export is exactly that -- and those keys
      are discarded by ``strict=False`` rather than loaded, so they cannot load unscaled and are not
      this loader's business. Only a weight this model consumes can be corrupted by the cast.

    A raw fp8 weight with no scale at all is not an orphan and needs none -- e4m3fn is a subset of
    bf16, so casting it is value-exact.

    Call with ``sd`` and ``quantized`` in the same key space as ``model``, i.e. after any key
    conversion and before the cast.
    """
    consumed = {name for name, _ in model.named_modules()}
    orphans = sorted(
        key
        for key in sd
        if isinstance(key, str)
        and key.endswith(WEIGHT_SCALE_SUFFIXES)
        and key.rsplit(".", 1)[0] not in quantized
        and key.rsplit(".", 1)[0] in consumed
        and getattr(sd.get(f"{key.rsplit('.', 1)[0]}.weight"), "dtype", None) in FP8_WEIGHT_DTYPES
    )
    if orphans:
        raise ValueError(
            f"{architecture} checkpoint has {len(orphans)} float8 weight scale(s) that no int8 or int4 "
            f"convrot marker claims, e.g. {orphans[:3]}. A file mixing convrot layers with scaled fp8 is not "
            "supported: the fp8 weights would load unscaled."
        )
