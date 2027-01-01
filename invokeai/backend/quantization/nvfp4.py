"""Comfy "nvfp4" quantized linears: packed storage decoded per forward.

``nvfp4`` is a ComfyUI-wide scheme, not one architecture's format: Comfy-Org ships it for Z-Image,
Krea-2, Qwen-Image, the FLUX.2 Mistral encoder and more, often beside scaled fp8 and plain bf16 in the
same file. It therefore lives next to ``fp8_scaled`` and ``int8_convrot`` rather than in an
architecture package.

A quantized linear ``[out, in]`` is stored as:

- ``<layer>.weight``: uint8 ``[out, in/2]``, two 4-bit E2M1 codes per byte. Element ``2j`` is the
  *upper* nibble; reading the lower one first decodes to noise.
- ``<layer>.weight_scale``: float8_e4m3fn ``[out, in/16]``, one scale per 16-element block, in NVIDIA's
  cuBLAS block-scale layout rather than row by row (see :func:`unblock_scale_grid`).
- ``<layer>.weight_scale_2``: a float32 scalar, multiplied in:
  ``W = E2M1[codes] * block_scale * weight_scale_2``.
- optionally ``<layer>.input_scale``, an activation scale for fp4 compute, and a ``.comfy_quant``
  marker. Some producers name their layers in the ``_quantization_metadata`` header instead.

These are ComfyUI's conventions, established against real checkpoints rather than a specification:
decoding every nvfp4 tensor of the Mistral FLUX.2 encoder and Z-Image Turbo builds reaches cosine 0.995
against the bf16 build in the same repository, the floor of 4-bit block quantization. Reading the scale
grid row by row instead loads without an error and reaches 0.68-0.95 -- a model that runs and follows
its conditioning slightly worse -- which is why tests pin the layout against the measured index formula
and a slice of a real checkpoint. Nothing guarantees that another producer writing the same key names
shares these conventions, so a layer is only read when a Comfy marker or header entry names it nvfp4.

One other producer's conventions are known: NVIDIA ModelOpt's, in Black Forest Labs' FLUX.3 nvfp4 build.
Same key names and the same numbers in another byte layout, named once in the safetensors metadata. A
loader that finds one (:func:`is_modelopt_nvfp4`) names its layers with
:func:`modelopt_nvfp4_header_layers` and marks the popped payloads ``modelopt_layout``; :func:`install_nvfp4_layers`
re-lays each out into ComfyUI's as it installs it (:func:`in_comfyui_layout`), after the load's reservation.

Loaders keep the layers packed: :func:`pop_nvfp4_layers` takes them out of the state dict before any fp8
handling, and :func:`install_nvfp4_layers` swaps :class:`NVFP4Linear` modules in before the load. A layer
then occupies about 0.56 bytes per weight element against bf16's 2 and dequantizes per forward.

:func:`quantize_dense_to_nvfp4` is the other end of it: an eligible dense weight encoded into exactly this
layout, following an independent reference encoder.

AWQ builds (``pre_quant_scale``) are refused: their input channels were rescaled before quantization, so a
plain decode would produce wrong weights.
"""

import functools
import math
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from invokeai.backend.model_manager.memory_capacity import nvfp4_decode_slab_elements
from invokeai.backend.quantization import nvfp4_capability, nvfp4_health
from invokeai.backend.quantization.block_scale_tiles import (
    TILE_BLOCKS,
    TILE_ROWS,
    block_scale_grid,
    check_tile_layout,
    unblock_scale_grid,
)
from invokeai.backend.quantization.dense_decode import (
    finite_check_scratch_bytes,
    require_finite_dense_weight,
    tensor_view_key,
)
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear
from invokeai.backend.quantization.fp8_scaled import (
    COMFY_QUANT_SUFFIX,
    INPUT_SCALE_SUFFIXES,
    QUANT_METADATA_KEY,
    WEIGHT_SCALE_SUFFIXES,
    iter_weight_scale_pairs,
)
from invokeai.backend.quantization.int8_convrot import full_precision_matmul_hint, parse_comfy_quant_marker
from invokeai.backend.quantization.nvfp4_matmul import nvfp4_native_linear
from invokeai.backend.quantization.nvfp4_workspace import nvfp4_bf16_reserve, nvfp4_chunk_rows
from invokeai.backend.util.calc_tensor_size import module_bytes
from invokeai.backend.util.weight_transfer import copy_weight_to_device

NVFP4_FORMAT = "nvfp4"
NVFP4_BLOCK_SIZE = 16

# Where a ModelOpt export names its scheme: once, in the safetensors metadata, as `"quantization": "nvfp4"`.
MODELOPT_QUANTIZATION_METADATA_KEY = "quantization"

WEIGHT_SCALE_2_SUFFIX = ".weight_scale_2"
PRE_QUANT_SCALE_SUFFIX = ".pre_quant_scale"

# Everything a layer carries besides its weight.
_SIDE_CHANNEL_SUFFIXES = (".weight_scale", WEIGHT_SCALE_2_SUFFIX, COMFY_QUANT_SUFFIX, *INPUT_SCALE_SUFFIXES)

_E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])
_E2M1_POSITIVE_VALUES = _E2M1_VALUES[:8].contiguous()
# Both decoded elements of every possible byte, upper nibble first: one lookup per byte.
_E2M1_PAIRS_BY_BYTE = torch.stack([_E2M1_VALUES[torch.arange(256) >> 4], _E2M1_VALUES[torch.arange(256) & 0x0F]], dim=1)
# Every float8_e4m3fn value by its bit pattern. Block scales are widened through this rather than cast, so the
# decode needs no float8 kernel, and a packed layer can hold its scales as plain bytes: MPS has no float8 tensors.
_E4M3_BY_BYTE = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).unsqueeze(1)


# The tables on each device, shared by every layer and read-only. Held per module they would be copied to the
# device on every lock and cast on every forward -- the lesson of int8_convrot's Hadamard matrix. Bounded by the
# devices and compute dtypes in use, at 512 values each.
@functools.cache
def _e2m1_pairs_on(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return _E2M1_PAIRS_BY_BYTE.to(device=device, dtype=dtype)


@functools.cache
def _e4m3_values_on(device: torch.device) -> torch.Tensor:
    return _E4M3_BY_BYTE.to(device)


@functools.cache
def _e2m1_positive_values_on(device: torch.device) -> torch.Tensor:
    return _E2M1_POSITIVE_VALUES.to(device)


def _check_layout(weight: torch.Tensor | None, weight_scale: torch.Tensor | None, weight_scale_2: torch.Tensor) -> None:
    """Refuse checkpoint tensors this decode would misread. Reads dtypes and shapes only."""
    if weight is None or weight_scale is None:
        raise ValueError(f"has a weight_scale_2 but no {'weight' if weight is None else 'weight_scale'}")
    if not isinstance(weight, torch.Tensor) or not isinstance(weight_scale, torch.Tensor):
        raise ValueError("expected a packed weight tensor and a block scale tensor")
    if weight.dtype is not torch.uint8 or weight.dim() != 2:
        raise ValueError(f"expected a packed uint8 [out, in/2] weight, got {weight.dtype} {tuple(weight.shape)}")
    if weight_scale.dtype is not torch.float8_e4m3fn or weight_scale.dim() != 2:
        raise ValueError(
            f"expected a float8_e4m3fn [out, in/16] block scale, got {weight_scale.dtype} {tuple(weight_scale.shape)}"
        )
    if (
        not isinstance(weight_scale_2, torch.Tensor)
        or weight_scale_2.dtype != torch.float32
        or weight_scale_2.numel() != 1
    ):
        raise ValueError("expected a scalar weight_scale_2 of dtype float32")
    out_features, packed_width = weight.shape
    rows, blocks = weight_scale.shape
    if not rows or not blocks or rows != out_features or packed_width * 2 != blocks * NVFP4_BLOCK_SIZE:
        raise ValueError(
            f"a {tuple(weight_scale.shape)} block scale does not describe a {tuple(weight.shape)} packed weight "
            f"({NVFP4_BLOCK_SIZE}-element blocks, two elements per byte)"
        )
    check_tile_layout(rows, blocks)


def dequantize_nvfp4_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor, weight_scale_2: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Decode one nvfp4 weight, as the checkpoint stores it, to ``[out, in]`` in ``dtype`` on the weight's device."""
    _check_layout(weight, weight_scale, weight_scale_2)
    _validate_scalar_scale(weight_scale_2, "weight_scale_2")
    _validate_block_scales(weight_scale)
    return _decode(weight, weight_scale.view(torch.uint8), weight_scale_2, dtype)


def _check_scalar_layout(scale: torch.Tensor, name: str) -> None:
    if not isinstance(scale, torch.Tensor) or not scale.is_floating_point() or scale.numel() != 1:
        raise ValueError(f"{name} must be a floating-point scalar")


def _validate_scalar_scale(scale: torch.Tensor, name: str) -> float | None:
    _check_scalar_layout(scale, name)
    if scale.device.type == "meta":
        return None
    value = scale.float().item()
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _validate_block_scales(weight_scale: torch.Tensor) -> None:
    # E4M3FN bytes 0..126 are finite unsigned scales, including zero for an all-zero block.
    if weight_scale.device.type != "meta" and weight_scale.view(torch.uint8).amax().item() > 126:
        raise ValueError("weight_scale must contain finite, nonnegative E4M3FN block scales")


def _decode_chunk_rows(n: int, k: int, slab_elements: int | None) -> int:
    if slab_elements is None:
        return min(n, TILE_ROWS)
    return min(n, max(TILE_ROWS, slab_elements // (TILE_ROWS * k) * TILE_ROWS))


def _decode(
    weight: torch.Tensor, scale_bytes: torch.Tensor, weight_scale_2: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """The decode behind :func:`dequantize_nvfp4_weight` and :class:`NVFP4Linear`, over the block scales' bytes.

    The scale grid is reordered while still one byte per entry, then widened in FP32 -- the E4M3 table
    times the FP32 global scale -- and stays FP32: the E2M1 values multiply it in FP32, and each row chunk
    is cast to ``dtype`` once, in the copy into the preallocated result. Widening the grid to ``dtype``
    before the multiply overflows at the fp16 extremes -- ``6 * fl16(448 g)`` leaves the finite range for a
    layer of 65504 -- and a whole-layer FP32 copy would double the result's footprint, so rows are decoded
    in tile-aligned chunks bounded by the memory-capacity policy (see :meth:`NVFP4Linear.dequant_transient_bytes`).
    """
    device = weight.device
    out_features, blocks = scale_bytes.shape
    grid = F.embedding(
        unblock_scale_grid(copy_weight_to_device(scale_bytes, device)).to(torch.int32), _e4m3_values_on(device)
    )
    grid = grid.mul_(copy_weight_to_device(weight_scale_2, device, dtype=torch.float32).reshape(()))
    values = torch.empty(out_features, blocks * NVFP4_BLOCK_SIZE, dtype=dtype, device=device)
    pairs = _e2m1_pairs_on(device, torch.float32)
    chunk_rows = _decode_chunk_rows(out_features, blocks * NVFP4_BLOCK_SIZE, nvfp4_decode_slab_elements(device))
    for start in range(0, out_features, chunk_rows):
        stop = min(start + chunk_rows, out_features)
        chunk = F.embedding(weight[start:stop].to(torch.int32), pairs)
        chunk = chunk.view(stop - start, blocks, NVFP4_BLOCK_SIZE).mul_(grid[start:stop])
        values[start:stop].view(stop - start, blocks, NVFP4_BLOCK_SIZE).copy_(chunk)
        del chunk
    return values


def _decode_transient_bytes(n: int, k: int, dtype: torch.dtype, device: torch.device | None = None) -> int:
    # Dense result, FP32 block grid and the largest chunk's int32 pair indices plus FP32 values.
    chunk_rows = _decode_chunk_rows(n, k, nvfp4_decode_slab_elements(device))
    return n * k * dtype.itemsize + n * k // NVFP4_BLOCK_SIZE * 4 + chunk_rows * k * (2 + 4)


class NVFP4Linear(DequantizingLinear):
    """A linear layer storing Comfy nvfp4 weights, dequantized per forward unless ``nvfp4_compute`` runs it natively.

    Built from the checkpoint's tensors and registered as persistent buffers under their names, so
    ``load_state_dict`` assigns them as stored. The block scales keep their tiled layout but are held as their
    bytes: MPS cannot hold a float8 tensor, and the decode reads them through a table either way. Resident, a
    layer costs about 0.56 bytes per weight element against bf16's 2.

    The model cache wraps this module as ``CustomNVFP4Linear`` (see ``AUTOCAST_MODULE_TYPE_MAPPING``) for
    sidecar LoRA patches, and a partial load that leaves its buffers on the CPU streams them per forward.
    """

    # FP8 Storage may cast the layers the build ships in full precision. On an RTX 4090 that barely moved the step-0
    # transformer output against bf16 (Krea-2 Turbo 8.4% -> 8.9%, Z-Image Turbo 31.6% -> 31.8%) and did not change the
    # image PSNR, and it saves 4-16% of the model.
    leaves_dense_layers_to_fp8_storage = True

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        weight_scale_2: torch.Tensor,
        bias: torch.Tensor | None = None,
        input_scale: torch.Tensor | None = None,
        full_precision_matmul: bool = False,
    ) -> None:
        super().__init__()
        _check_layout(weight, weight_scale, weight_scale_2)
        _validate_scalar_scale(weight_scale_2, "weight_scale_2")
        _validate_block_scales(weight_scale)
        if not isinstance(full_precision_matmul, bool):
            raise ValueError("full_precision_matrix_mult must be a boolean")
        self.out_features = weight.shape[0]
        self.in_features = weight.shape[1] * 2
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale.view(torch.uint8))
        self.register_buffer("weight_scale_2", weight_scale_2)
        if bias is not None:
            if not isinstance(bias, torch.Tensor) or bias.shape != (self.out_features,) or not bias.is_floating_point():
                raise ValueError(f"expected a floating-point nvfp4 bias of shape ({self.out_features},)")
            # CPU isfinite does not support every float8 format.
            checked_bias = bias.float() if bias.element_size() == 1 else bias
            if not bias.is_meta and not torch.isfinite(checked_bias).all().item():
                raise ValueError("nvfp4 bias must be finite")
            self.register_buffer("bias", bias)
        else:
            self.bias = None
        if input_scale is not None:
            _validate_scalar_scale(input_scale, "input_scale")
            self.register_buffer(
                "input_scale", input_scale.to(device=weight.device, dtype=torch.float32), persistent=False
            )
        self.full_precision_matmul = full_precision_matmul
        # Only known producers reach installation. ModelOpt has already been converted to canonical tiles.
        self.native_ineligibility_reason: str | None = None
        if full_precision_matmul:
            self.native_ineligibility_reason = "static_hint"
        elif (
            not weight.is_contiguous()
            or not weight_scale.is_contiguous()
            or (bias is not None and not bias.is_contiguous())
        ):
            self.native_ineligibility_reason = "static_layout"
        elif not nvfp4_chunk_rows(self.out_features, self.in_features):
            self.native_ineligibility_reason = "workspace"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Honor the install-time decision before consulting live device and input eligibility."""
        if self.native_ineligibility_reason is not None:
            nvfp4_health.matmul_health.count_fallback(self.native_ineligibility_reason)
            return super().forward(x)
        return nvfp4_native_linear(
            x,
            self.weight,
            self.weight_scale,
            self.weight_scale_2,
            self.bias,
            fallback=functools.partial(DequantizingLinear.forward, self),
            input_scale=getattr(self, "input_scale", None),
            module=self,
        )

    def _dequantized_weight(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return _decode(copy_weight_to_device(self.weight, device), self.weight_scale, self.weight_scale_2, dtype)

    def dequant_transient_bytes(self, compute_dtype: torch.dtype) -> int:
        """Decode-only scratch; CPU-stored weights reserve for the unknown forward target."""
        # A CPU-stored module may stream to either CUDA memory class, so reserve the larger one.
        device = None if self.weight.device.type == "cpu" else self.weight.device
        return _decode_transient_bytes(self.out_features, self.in_features, compute_dtype, device)

    def forward_transient_bytes(self, compute_dtype: torch.dtype, *, include_streamed_weights: bool) -> int:
        """Reserve the larger of the two mutually exclusive attempts before selecting resident weights."""
        n, k = self.out_features, self.in_features
        scratch = self.dequant_transient_bytes(compute_dtype)
        if compute_dtype is torch.bfloat16:
            # The live compute switch can change after reservation.
            scratch = max(scratch, nvfp4_bf16_reserve(n, k, native=self.native_ineligibility_reason is None))
        return scratch + (module_bytes(self) if include_streamed_weights else 0)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, nvfp4"


# Canonical dispatch methods for consumers that must detect later wrappers or patches.
NVFP4_LINEAR_FORWARD = NVFP4Linear.forward
NVFP4_LINEAR_CALL = NVFP4Linear.__call__


@dataclass(frozen=True)
class NVFP4Payload:
    """One layer's packed tensors, as the checkpoint stores them.

    ``modelopt_layout`` says they are still in NVIDIA ModelOpt's layout (lower nibble first, row-major block-scale
    grid) rather than ComfyUI's, which this module decodes; :func:`install_nvfp4_layers` re-lays such a payload out as
    it installs it (:func:`in_comfyui_layout`).

    ``input_scale`` is a calibrated FP32 activation scale, or None for dynamic scaling.
    ``full_precision_matmul`` requires decoded compute when either producer declaration says so.
    Both belong to the layer and follow each part through splitting and layout conversion.
    """

    weight: torch.Tensor
    weight_scale: torch.Tensor
    weight_scale_2: torch.Tensor
    modelopt_layout: bool = False
    input_scale: torch.Tensor | None = None
    full_precision_matmul: bool = False

    @property
    def out_features(self) -> int:
        return self.weight.shape[0]

    @property
    def in_features(self) -> int:
        return self.weight.shape[1] * 2

    def nbytes(self) -> int:
        scales = (self.weight, self.weight_scale, self.weight_scale_2)
        if self.input_scale is not None:
            scales = (*scales, self.input_scale)
        return sum(t.nelement() * t.element_size() for t in scales)


def _nearest_level_index(values: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """The index of the level nearest each value, ties to the even index -- the reference encoder's ``nearest``.

    ``levels`` ascend; values outside them land on the nearest end level.
    """
    hi = torch.searchsorted(levels, values.reshape(-1)).clip(1, levels.numel() - 1).reshape(values.shape)
    a, b = values - levels[hi - 1], levels[hi] - values
    use_lo = (a < b) | ((a == b) & (hi % 2 == 1))
    return (hi - use_lo.to(hi.dtype)).to(torch.uint8)


def _nvfp4_global_scale(peak: torch.Tensor, e4: torch.Tensor) -> torch.Tensor:
    # A Python divisor is lowered to reciprocal multiplication on CUDA, which can change FP32 ties.
    return torch.clamp(peak / (6.0 * e4[-1]), min=torch.finfo(torch.float32).tiny)


def quantize_dense_to_nvfp4(
    weight: torch.Tensor,
    name: str,
    *,
    row_chunk: int = TILE_ROWS,
    check_cancelled: Callable[[], None] | None = None,
    report_progress: Callable[[float], None] | None = None,
) -> NVFP4Payload:
    """Encode one eligible dense linear weight ``W[N, K]`` into the packed payload this module stores.

    The result is ComfyUI's layout -- the upper nibble first, the block-scale grid in cuBLAS tiles
    (:func:`block_scale_grid`), one FP32 global scale -- and the numbers match an independent reference encoder
    (``encode_nv``), byte for byte: IEEE FP32 throughout,
    autocast off, with correctly rounded division. The global scale is the one maximum over the whole layer,
    ``g = max(amax / 2688, FP32 tiny)``; each 16-element block rounds ``peak / (6 g)`` to E4M3FN clamped to
    bytes 1..126, normalizes by ``g`` times that scale, clamps to ±6, and rounds to nearest-even E2M1 with the
    sign in bit 3. FP32 matters at the exact tie: the second value in ``[1, 0.125]`` normalizes to 0.75,
    which nearest-even resolves upward; FP64 division lands below the tie instead.

    Rows are converted in chunks of ``row_chunk`` rows so a whole layer never has an FP32 copy at once, and no
    byte of the payload depends on that chunk size. ``N`` must be a positive multiple of 128 and ``K`` a
    positive multiple of 64 -- the scale tiles divide no other shape, and such a layer is refused rather than
    padded. A non-finite source is refused too, naming ``name``.
    """
    if weight.dim() != 2:
        raise ValueError(f"nvfp4 layer '{name}': expected a 2-D [out, in] weight, got {tuple(weight.shape)}.")
    rows, cols = weight.shape
    if rows % TILE_ROWS or cols % (TILE_BLOCKS * NVFP4_BLOCK_SIZE) or not rows or not cols:
        raise ValueError(
            f"nvfp4 layer '{name}': a {rows}x{cols} weight cannot be packed -- rows must be a positive multiple "
            f"of {TILE_ROWS} and columns a positive multiple of {TILE_BLOCKS * NVFP4_BLOCK_SIZE} so the scale "
            "tiles divide it. Leave such a layer dense; nothing here pads."
        )
    if row_chunk < 1:
        raise ValueError(f"nvfp4 layer '{name}': row_chunk must be at least 1, got {row_chunk}.")

    with torch.no_grad(), torch.autocast(device_type=weight.device.type, enabled=False):
        device = weight.device
        e4 = _e4m3_values_on(device).flatten()[:127]  # The positive finite E4M3FN values by byte; byte 127 is NaN.
        e2 = _e2m1_positive_values_on(device)
        amax = torch.zeros((), dtype=torch.float32, device=device)
        chunks = math.ceil(rows / row_chunk)
        for index, start in enumerate(range(0, rows, row_chunk)):
            check_cancelled and check_cancelled()
            amax = torch.maximum(amax, weight[start : start + row_chunk].float().abs().amax())
            report_progress and report_progress(0.5 * (index + 1) / chunks)
        # A NaN or an infinite source weight reaches here as a non-finite maximum; refuse it by name.
        if not torch.isfinite(amax):
            raise ValueError(f"nvfp4 layer '{name}': has non-finite weights; refusing to quantize them.")
        g = _nvfp4_global_scale(amax, e4)
        codes = torch.empty(rows, cols, dtype=torch.uint8, device=device)
        scale_bytes = torch.empty(rows, cols // NVFP4_BLOCK_SIZE, dtype=torch.uint8, device=device)
        for index, start in enumerate(range(0, rows, row_chunk)):
            check_cancelled and check_cancelled()
            part = weight[start : start + row_chunk].float()
            part = part.reshape(part.shape[0], -1, NVFP4_BLOCK_SIZE)
            peak = part.abs().amax(-1)
            scale_code = _nearest_level_index(peak / (6.0 * g), e4).clip(1, 126)
            effective = g * e4[scale_code.long()].unsqueeze(-1)
            norm = torch.clamp(part / effective, -6.0, 6.0)
            code = _nearest_level_index(norm.abs(), e2) | (torch.signbit(norm).to(torch.uint8) << 3)
            codes[start : start + part.shape[0]] = code.reshape(part.shape[0], -1)
            scale_bytes[start : start + part.shape[0]] = scale_code
            report_progress and report_progress(0.5 + 0.5 * (index + 1) / chunks)
        packed = (codes[:, ::2] << 4) | codes[:, 1::2]
    return NVFP4Payload(
        weight=packed,
        weight_scale=block_scale_grid(scale_bytes).view(torch.float8_e4m3fn),
        weight_scale_2=g,
    )


def find_nvfp4_layers(
    sd: Mapping[str, Any],
    header_layers: Mapping[str, Any] | None,
    *,
    markers: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[str]:
    """Every nvfp4 layer in ``sd``, after refusing what this module would read wrong. Mutates nothing.

    Detection is structural -- a ``weight_scale_2`` beside the weight -- and decided per layer, never per
    file. Refused, naming the layers: AWQ layers; markers that contradict their tensors; packed weights
    with a ``weight_scale`` but no ``weight_scale_2``; malformed layers, a grid that is not whole scale tiles among them; and layers that neither a
    ``.comfy_quant`` marker nor a ``_quantization_metadata`` entry (``header_layers``, in ``sd``'s key
    space) names as nvfp4.

    Reads dtypes and shapes only, so identification can run it over meta tensors and refuse at install time
    what a load would refuse. A meta marker has no bytes to parse, so there pass the markers as ``markers``,
    keyed by layer path as ``read_comfy_quant_markers`` reads them; each ``.comfy_quant`` key in ``sd`` then
    takes its entry from there instead of from its tensor, and a marker of a layer not in ``sd`` is ignored.
    """
    return list(_nvfp4_layer_hints(sd, header_layers, markers))


def _nvfp4_layer_hints(
    sd: Mapping[str, Any],
    header_layers: Mapping[str, Any] | None,
    markers: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, bool]:
    """Identify the packed layers and read their full-precision hints together, before removing markers."""
    layers = sorted(
        k[: -len(WEIGHT_SCALE_2_SUFFIX)] for k in sd if isinstance(k, str) and k.endswith(WEIGHT_SCALE_2_SUFFIX)
    )
    claimed = set(layers)

    awq = [path for path in layers if f"{path}{PRE_QUANT_SCALE_SUFFIX}" in sd]
    if awq:
        raise ValueError(
            f"Checkpoint has {len(awq)} nvfp4 layer(s) with an AWQ pre_quant_scale, e.g. {awq[:3]}. AWQ rescales "
            "input channels before quantization and is not supported; decoding these as plain nvfp4 would load "
            "wrong weights."
        )

    marked: dict[str, Mapping[str, Any]] = {}
    for key in sd:
        if not isinstance(key, str) or not key.endswith(COMFY_QUANT_SUFFIX):
            continue
        path = key[: -len(COMFY_QUANT_SUFFIX)]
        try:
            marker = (
                parse_comfy_quant_marker(sd[key], strict=path in claimed) if markers is None else markers.get(path, {})
            )
        except ValueError as e:
            raise ValueError(f"nvfp4 layer '{path}': {e}") from None
        if path in claimed:
            marked[path] = marker
        elif marker.get("format") == NVFP4_FORMAT:
            raise ValueError(f"nvfp4 layer '{path}' has no weight_scale_2, so it cannot be decoded.")

    half = sorted(
        weight_key
        for weight_key, _ in iter_weight_scale_pairs(sd)
        if weight_key[: -len(".weight")] not in claimed and getattr(sd[weight_key], "dtype", None) is torch.uint8
    )
    if half:
        raise ValueError(
            f"Checkpoint has {len(half)} packed uint8 weight(s) with a weight_scale but no weight_scale_2, "
            f"e.g. {half[:3]}. They look like nvfp4 missing its global scale; loading them would produce a "
            "model that runs and generates noise."
        )

    headers = header_layers or {}
    hints = {}
    unnamed = []
    for path in layers:
        try:
            _check_layout(
                sd.get(f"{path}.weight"), sd.get(f"{path}.weight_scale"), sd[f"{path}{WEIGHT_SCALE_2_SUFFIX}"]
            )
            for suffix in INPUT_SCALE_SUFFIXES:
                if f"{path}{suffix}" in sd:
                    _check_scalar_layout(sd[f"{path}{suffix}"], suffix[1:])
            marker, header = marked.get(path, {}), headers.get(path, {})
            if not isinstance(header, Mapping):
                raise ValueError("invalid quantization header entry")
            for entry in (marker, header):
                if "format" in entry and entry["format"] != NVFP4_FORMAT:
                    raise ValueError(f"marked {entry['format']!r}, which contradicts its tensors")
            if "format" not in marker and "format" not in header:
                unnamed.append(path)
        except ValueError as e:
            raise ValueError(f"nvfp4 layer '{path}': {e}") from None
        hints[path] = full_precision_matmul_hint(path, marker, header)

    if unnamed:
        raise ValueError(
            f"Checkpoint has {len(unnamed)} layer(s) laid out like nvfp4 that no ComfyUI `comfy_quant` marker or "
            f"`_quantization_metadata` entry names, e.g. {unnamed[:3]}. Only ComfyUI's conventions for this layout "
            "are known here; reading another producer's file by them could load a model that runs and generates "
            "wrong images. Use a ComfyUI nvfp4 build or the unquantized model. If this file does name its layers, "
            "look for a warning that its safetensors header could not be read."
        )
    return hints


def reject_unsupported_nvfp4_layers(
    sd: Mapping[str, Any], header_layers: Mapping[str, Any], what: str, *, consumed_by: torch.nn.Module | None = None
) -> None:
    """Refuse packed nvfp4 weights before a loader that cannot decode them strips their scales.

    A packed layer without a global scale whose marker or header entry declares another format is refused under that
    format's name.
    """
    packed: dict[str, str] = {}
    for key, weight in sd.items():
        if not isinstance(key, str) or not key.endswith(".weight") or getattr(weight, "dtype", None) is not torch.uint8:
            continue
        # A stale scale or format hint beside a dense weight is not a packed payload.
        path = key.removesuffix(".weight")
        marker = sd.get(f"{path}{COMFY_QUANT_SUFFIX}")
        entries = (parse_comfy_quant_marker(marker) if marker is not None else None, header_layers.get(path))
        declared = [e["format"] for e in entries if isinstance(e, Mapping) and isinstance(e.get("format"), str)]
        # A global scale is nvfp4's own; a block scale alone may belong to another packed format.
        if NVFP4_FORMAT in declared or f"{path}{WEIGHT_SCALE_2_SUFFIX}" in sd:
            packed[path] = NVFP4_FORMAT
        elif any(f"{path}{suffix}" in sd for suffix in WEIGHT_SCALE_SUFFIXES):
            packed[path] = declared[0] if declared else NVFP4_FORMAT
    if packed and consumed_by is not None:
        consumed = {name for name, _ in consumed_by.named_modules()}
        packed = {path: fmt for path, fmt in packed.items() if path in consumed}
    if packed:
        formats = ", ".join(sorted(set(packed.values())))
        raise ValueError(
            f"{what} checkpoint carries {len(packed)} {formats} layer(s) (e.g. {', '.join(sorted(packed)[:3])}) "
            f"and this loader does not support {formats}. Use a supported build of this checkpoint."
        )


def reject_nvfp4_layers_a_plain_fold_cannot_decode(sd: Mapping[str, Any], what: str = "This checkpoint") -> None:
    """Refuse an nvfp4 layer to a fold that only multiplies a scale into a weight.

    **Wan** (`wan.py:511`) is the seam this exists for: it reads scaled fp8 and never calls
    :func:`pop_nvfp4_layers`.

    The fold has no dtype gate, by design, so it takes the layer: the block-scale grid carries one
    entry per 16 logical elements and the weight packs two 4-bit codes per byte, so eight packed
    columns fall to each grid entry and the shapes line up by accident. What comes out is the packed
    bytes multiplied by the grid, at the compute dtype and half the logical width, reported in the
    log as a dequantized weight.

    Half the width is usually caught at ``load_state_dict`` — but not always, and that is the reason
    to refuse rather than rely on it. Wan infers ``text_dim`` from ``shape[1]`` of
    ``condition_embedder.text_embedder.linear_1`` (`wan.py:356`), which is the dimension the fold
    halves: with that layer packed, the *architecture* is built to match the mangled weight and
    nothing mismatches. The load then fails on the leftover ``weight_scale_2`` with a message about
    Wan variants with extra conditioning branches — a diagnosis pointing somewhere else entirely.

    Detection is the union of two structural tests: a ``weight_scale_2`` beside the weight, which is
    what the decode keys on, and a packed ``uint8`` weight carrying a block scale without one, which
    is the half-state :func:`find_nvfp4_layers` refuses by name. Keying on the first alone would
    miss the second, and the fold takes it just as readily.

    Narrower than the decode in one way worth knowing: at the Wan seam a bundled nvfp4 text encoder
    in an all-in-one file is removed by ``_drop_benign_extra_keys`` before the fold, so it is dropped
    rather than refused.
    """
    named = {
        key[: -len(WEIGHT_SCALE_2_SUFFIX)]
        for key in sd
        if isinstance(key, str)
        and key.endswith(WEIGHT_SCALE_2_SUFFIX)
        and f"{key[: -len(WEIGHT_SCALE_2_SUFFIX)]}.weight" in sd
    }
    # A packed weight with a block scale and no global one is the half-state `find_nvfp4_layers`
    # refuses by name. Keying on `weight_scale_2` alone would miss it, and the fold takes it just as
    # readily -- so the detection here is the union, not the narrower test.
    half = {
        weight_key[: -len(".weight")]
        for weight_key, _scale_key in iter_weight_scale_pairs(sd)
        if getattr(sd.get(weight_key), "dtype", None) is torch.uint8
    }
    packed = sorted(named | half)
    if packed:
        raise ValueError(
            f"{what} carries {len(packed)} nvfp4 layer(s) (e.g. {', '.join(packed[:3])}) and this loader does "
            "not support nvfp4. Their weights are two 4-bit codes per byte, so folding a scale into them "
            "produces a tensor of half the width the model needs. Use the fp8 or bf16 build of this checkpoint."
        )


def is_modelopt_nvfp4(metadata: Mapping[str, Any] | None, keys: Iterable[Any]) -> bool:
    """Whether a checkpoint is an NVIDIA ModelOpt nvfp4 export, whose layers :func:`in_comfyui_layout` re-lays out.

    Strictly: the metadata says ``"quantization": "nvfp4"``, and the file carries nothing of ComfyUI's way of
    naming its layers, neither a ``_quantization_metadata`` entry nor a ``.comfy_quant`` marker. A ComfyUI file is
    therefore never re-laid out, and a file mixing the two is held to ComfyUI's rule, which refuses every layer it
    does not name. ``keys`` are the checkpoint's tensor names.
    """
    if not metadata or metadata.get(MODELOPT_QUANTIZATION_METADATA_KEY) != NVFP4_FORMAT:
        return False
    if metadata.get(QUANT_METADATA_KEY):
        return False
    return not any(isinstance(key, str) and key.endswith(COMFY_QUANT_SUFFIX) for key in keys)


def modelopt_nvfp4_header_layers(metadata: Mapping[str, Any] | None, keys: Collection[Any]) -> dict[str, Any]:
    """The layers a ModelOpt export's metadata names, as ComfyUI's ``_quantization_metadata`` names them: every
    ``weight_scale_2`` layer, nvfp4. Empty for any other file (:func:`is_modelopt_nvfp4`). ``keys`` are the
    checkpoint's tensor names, in the key space the entries are wanted in."""
    if not is_modelopt_nvfp4(metadata, keys):
        return {}
    return {
        key[: -len(WEIGHT_SCALE_2_SUFFIX)]: {"format": NVFP4_FORMAT}
        for key in keys
        if isinstance(key, str) and key.endswith(WEIGHT_SCALE_2_SUFFIX)
    }


def in_comfyui_layout(payload: NVFP4Payload) -> NVFP4Payload:
    """``payload`` laid out the way ComfyUI stores it: itself when it already is, else a re-laid-out copy.

    ModelOpt packs element ``2j`` into the *lower* nibble and stores the block-scale grid row-major, where this
    module decodes ComfyUI's layout: upper nibble first, grid in cuBLAS tiles. The numbers are the same: Black Forest
    Labs' FLUX.3 ``variants/nvfp4`` file, re-laid out this way, is byte for byte Comfy-Org's nvfp4 file of the same
    model, global and input scales included.

    What a loader does to a payload before -- the checks, a split into row ranges, a swap of halves -- cuts whole
    128-row bands, which leaves either grid layout whole, so a payload can carry the flag through its key conversion.
    The copy is what the reservation counts for the packed layer, so :func:`install_nvfp4_layers` makes it there,
    after the reservation and one layer at a time.
    """
    if not payload.modelopt_layout:
        return payload
    return NVFP4Payload(
        weight=(payload.weight << 4) | (payload.weight >> 4),
        weight_scale=block_scale_grid(payload.weight_scale.view(torch.uint8)).view(payload.weight_scale.dtype),
        weight_scale_2=payload.weight_scale_2,
        # The activation scale and the flag are the layer's, not its bytes': shared, not copied.
        input_scale=payload.input_scale,
        full_precision_matmul=payload.full_precision_matmul,
    )


def _captured_input_scale(sd: Mapping[str, Any], path: str) -> torch.Tensor | None:
    """Keep either producer spelling, provided both give the same activation multiplier."""
    scale, value = None, None
    for suffix in INPUT_SCALE_SUFFIXES:
        key = f"{path}{suffix}"
        if key not in sd:
            continue
        previous = value
        scale = sd[key]
        value = _validate_scalar_scale(scale, suffix[1:])
        if previous is not None and value != previous:
            raise ValueError("conflicting input_scale and scale_input")
    # The supported exports use 1.0 as the uncalibrated placeholder.
    return None if scale is None or value == 1.0 else scale.float().reshape(())


def pop_nvfp4_layers(sd: dict[str, Any], header_layers: Mapping[str, Any] | None = None) -> dict[str, NVFP4Payload]:
    """Validate all NVFP4 metadata before removing any tensors from the checkpoint.

    Capture both activation-scale spellings and the full-precision hints before the FP8 and INT8
    passes consume their own scales and markers. A fused projection shares its hints across parts.
    """
    payloads: dict[str, NVFP4Payload] = {}
    for path, full_precision in _nvfp4_layer_hints(sd, header_layers).items():
        try:
            weight_scale = sd[f"{path}.weight_scale"]
            weight_scale_2 = sd[f"{path}{WEIGHT_SCALE_2_SUFFIX}"]
            _validate_scalar_scale(weight_scale_2, "weight_scale_2")
            _validate_block_scales(weight_scale)
            input_scale = _captured_input_scale(sd, path)
        except ValueError as e:
            raise ValueError(f"nvfp4 layer '{path}': {e}") from None
        payloads[path] = NVFP4Payload(
            weight=sd[f"{path}.weight"],
            weight_scale=weight_scale,
            weight_scale_2=weight_scale_2,
            input_scale=input_scale,
            full_precision_matmul=full_precision,
        )
    for path in payloads:
        del sd[f"{path}.weight"]
        for suffix in _SIDE_CHANNEL_SUFFIXES:
            sd.pop(f"{path}{suffix}", None)
    return payloads


def split_nvfp4_rows(path: str, payload: NVFP4Payload, parts: int) -> list[NVFP4Payload]:
    """Split a fused projection's packed tensors into ``parts`` equal row ranges, in order -- a QKV into Q, K, V.

    The block scales split by rows too, but only on whole tile rows (see :func:`unblock_scale_grid`): a part
    made of whole tile rows is a valid grid of its own, while any other cut hands one part another's scales.
    That is refused rather than guessed. The global scale belongs to every part, and so do the layer's
    activation scale and full-precision flag -- all three describe the whole fused layer.
    """
    rows = payload.out_features
    if rows % parts or (rows // parts) % TILE_ROWS:
        raise ValueError(
            f"nvfp4 layer '{path}': its {rows} rows do not split into {parts} parts of whole {TILE_ROWS}-row "
            "scale tiles."
        )
    step = rows // parts
    return [
        NVFP4Payload(
            payload.weight[start : start + step],
            payload.weight_scale[start : start + step],
            payload.weight_scale_2,
            payload.modelopt_layout,
            payload.input_scale,
            payload.full_precision_matmul,
        )
        for start in range(0, rows, step)
    ]


def predict_nvfp4_install_size(
    model: torch.nn.Module,
    payloads: Mapping[str, NVFP4Payload],
    dtype: torch.dtype,
    skip_patterns: Iterable[str] = (),
    *,
    dense: bool = False,
) -> int:
    """Bytes the payloads occupy once :func:`install_nvfp4_layers` has run over them with the same arguments.

    The packed tensors for layers that stay packed, the compute dtype for the ones it decodes. Loaders add
    this to the reservation they make for the rest of the state dict, which no longer holds these layers.
    """
    patterns = tuple(skip_patterns)
    if dense:
        _validate_nvfp4_payload_layouts(model, payloads, patterns)
    return sum(
        payload.nbytes()
        if _stays_packed(model, path, payload, patterns) and not dense
        else payload.out_features * payload.in_features * dtype.itemsize
        for path, payload in payloads.items()
    )


def predict_nvfp4_install_host_size(
    model: torch.nn.Module,
    payloads: Mapping[str, NVFP4Payload],
    dtype: torch.dtype,
    skip_patterns: Iterable[str] = (),
    *,
    dense: bool = False,
) -> int:
    """Peak extra host bytes for per-layer relayouts and decodes during install."""
    patterns = tuple(skip_patterns)
    if dense:
        _validate_nvfp4_payload_layouts(model, payloads, patterns)
    completed_outputs = 0
    peak = 0
    for path, payload in payloads.items():
        relayout_bytes = 0
        if payload.modelopt_layout:
            weight_bytes = payload.weight.nbytes
            relayout_bytes = weight_bytes + payload.weight_scale.nbytes
            peak = max(peak, completed_outputs + max(3 * weight_bytes, relayout_bytes))
        if _stays_packed(model, path, payload, patterns) and not dense:
            completed_outputs += relayout_bytes
            continue
        output_bytes = payload.out_features * payload.in_features * dtype.itemsize
        transient_bytes = _decode_transient_bytes(payload.out_features, payload.in_features, dtype, torch.device("cpu"))
        peak = max(peak, completed_outputs + relayout_bytes + transient_bytes)
        if dense:
            peak = max(
                peak,
                completed_outputs
                + relayout_bytes
                + output_bytes
                + finite_check_scratch_bytes((payload.out_features, payload.in_features)),
            )
        completed_outputs += output_bytes
    return peak


def install_nvfp4_layers(
    model: torch.nn.Module,
    sd: dict[str, Any],
    payloads: Mapping[str, NVFP4Payload],
    dtype: torch.dtype,
    skip_patterns: Iterable[str] = (),
    *,
    dense: bool = False,
    architecture: str = "checkpoint",
) -> int:
    """Put the nvfp4 layers into the built model and ``sd``; return how many stay packed.

    A layer stays packed as an :class:`NVFP4Linear` where the model has an ``nn.Linear`` outside its
    precision-sensitive modules (``skip_patterns``). Anything else gets its weight decoded to ``dtype``:
    Z-Image's timestep embedder reads its own weight's dtype to pick the dtype of its activations, and a
    packed module there would hand it ``torch.uint8``.

    Call it after the state dict's casts and right before a strict ``load_state_dict(sd, assign=True)``,
    with ``sd`` and ``payloads`` in the model's key space. A packed layer's ``bias`` is taken from ``sd``. A payload
    still in ModelOpt's layout is re-laid out here, as its layer is installed (:func:`in_comfyui_layout`).
    """
    patterns = tuple(skip_patterns)
    dense_aliases: dict[str, str] = {}
    if dense:
        dense_aliases = validate_dense_nvfp4_layers(model, sd, payloads, patterns, architecture=architecture)
    packed = 0
    paths = payloads
    for path in paths:
        stored = payloads[path]
        if dense and dense_aliases[path] != path:
            sd[f"{path}.weight"] = sd[f"{dense_aliases[path]}.weight"]
            continue
        payload = in_comfyui_layout(stored)
        stays_packed = _stays_packed(model, path, payload, patterns)
        if dense or not stays_packed:
            # The decoded layer is an ordinary Linear: no fp4 compute to scale activations for and no packed
            # compute to skip, so the captured activation scale and full-precision flag go with the dropped
            # payload. Nothing is refused -- the data simply has no consumer here.
            decoded = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, dtype)
            if dense:
                require_finite_dense_weight(decoded, architecture=architecture, path=path, source="nvfp4", dtype=dtype)
            sd[f"{path}.weight"] = decoded
            del payload
            continue
        module = NVFP4Linear(
            payload.weight,
            payload.weight_scale,
            payload.weight_scale_2,
            bias=sd.get(f"{path}.bias"),
            input_scale=payload.input_scale,
            full_precision_matmul=payload.full_precision_matmul,
        )
        # The strict load that follows checks keys against the new module, not the model's Linear, so a bias one of
        # them has and the other lacks would pass it unnoticed.
        if (module.bias is None) != (model.get_submodule(path).bias is None):
            raise ValueError(
                f"nvfp4 layer '{path}' has {'no' if module.bias is None else 'a'} bias, but the built model's Linear "
                f"there has {'one' if module.bias is None else 'none'}. The checkpoint is misidentified."
            )
        parent_path, _, attribute = path.rpartition(".")
        setattr(model.get_submodule(parent_path) if parent_path else model, attribute, module)
        # The strict load assigns every buffer from `sd`, so it has to find them as the module holds them.
        sd.update(module.state_dict(prefix=f"{path}."))
        packed += 1
    if packed:
        nvfp4_capability.begin_nvfp4_load()
    return packed


def validate_dense_nvfp4_layers(
    model: torch.nn.Module,
    sd: Mapping[str, Any],
    payloads: Mapping[str, NVFP4Payload],
    skip_patterns: Iterable[str] = (),
    *,
    architecture: str = "checkpoint",
) -> dict[str, str]:
    """Validate every explicit dense decode against its payload and destination before allocation."""
    patterns = tuple(skip_patterns)
    try:
        _validate_nvfp4_payload_layouts(model, payloads, patterns)
    except ValueError as e:
        raise ValueError(f"{architecture}: {e}") from None
    groups: dict[tuple[Any, ...], list[str]] = {}
    for path, payload in payloads.items():
        groups.setdefault(tensor_view_key(payload.weight), []).append(path)
    aliases = {path: path for paths in groups.values() for path in paths}
    for paths in groups.values():
        if len(paths) < 2:
            continue
        first = payloads[paths[0]]
        scale_key = tensor_view_key(first.weight_scale)
        global_scale_key = tensor_view_key(first.weight_scale_2)
        if any(
            payloads[path].modelopt_layout != first.modelopt_layout
            or tensor_view_key(payloads[path].weight_scale) != scale_key
            or tensor_view_key(payloads[path].weight_scale_2) != global_scale_key
            for path in paths[1:]
        ):
            raise ValueError(
                f"{architecture} Dense cannot preserve aliased nvfp4 weight '{paths[0]}' because its aliases have "
                "different layouts or scale storage."
            )
        for path in paths[1:]:
            aliases[path] = paths[0]
    for path in payloads:
        target = model.get_submodule(path)
        target_bias = getattr(target, "bias", None)
        if hasattr(target, "bias") and (target_bias is None) != (sd.get(f"{path}.bias") is None):
            raise ValueError(
                f"{architecture} nvfp4 layer '{path}' has {'no' if sd.get(f'{path}.bias') is None else 'a'} bias, but the "
                f"built module has {'one' if target_bias is None else 'none'}. The checkpoint "
                "is misidentified."
            )
    return aliases


def _validate_nvfp4_payload_layouts(
    model: torch.nn.Module, payloads: Mapping[str, NVFP4Payload], patterns: tuple[str, ...]
) -> None:
    for path, payload in payloads.items():
        _stays_packed(model, path, payload, patterns)
        _check_layout(payload.weight, payload.weight_scale, payload.weight_scale_2)
        _validate_scalar_scale(payload.weight_scale_2, "weight_scale_2")
        target_weight = getattr(model.get_submodule(path), "weight", None)
        if target_weight is not None and tuple(target_weight.shape) != (payload.out_features, payload.in_features):
            raise ValueError(
                f"nvfp4 layer '{path}' decodes to {(payload.out_features, payload.in_features)}, but the built "
                f"module expects {tuple(target_weight.shape)}. The checkpoint is misidentified."
            )


def _stays_packed(model: torch.nn.Module, path: str, payload: NVFP4Payload, skip_patterns: tuple[str, ...]) -> bool:
    """Whether a layer stays packed: the one decision the install and its size prediction share."""
    try:
        module = model.get_submodule(path)
    except AttributeError:
        raise ValueError(
            f"nvfp4 layer '{path}' names no module in the built model. The checkpoint is misidentified, or its "
            "keys need a conversion this loader did not apply."
        ) from None
    if not isinstance(module, torch.nn.Linear) or any(pattern in path for pattern in skip_patterns):
        return False
    # The strict load checks a decoded weight's shape against its parameter, but assigns packed buffers into a new
    # module unchecked, so a mismatch would only surface inside the forward.
    if (module.out_features, module.in_features) != (payload.out_features, payload.in_features):
        raise ValueError(
            f"nvfp4 layer '{path}' holds a {payload.out_features}x{payload.in_features} weight, but the built model's "
            f"Linear there is {module.out_features}x{module.in_features}. The checkpoint is misidentified."
        )
    return True
