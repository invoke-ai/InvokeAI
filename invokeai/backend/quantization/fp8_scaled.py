"""Shared handling for ComfyUI-style "scaled fp8" checkpoints.

These checkpoints store each quantized Linear as:

    <path>.weight         float8_e4m3fn
    <path>.weight_scale   float32   (usually a scalar; per-output-channel also occurs)
    <path>.input_scale    float32   (optional; a calibrated *static* activation scale)

so that ``w_real ≈ weight.to(float) * weight_scale``. Some producers use ``.scale_weight`` instead
of ``.weight_scale``. A ``_quantization_metadata`` entry in the safetensors header may additionally
mark individual layers with ``full_precision_matrix_mult``, meaning the producer determined that
this layer must not be multiplied in fp8.

Historically InvokeAI dequantized these to bf16 at load time (three near-identical implementations
in the FLUX.2, Z-Image and Qwen-Image loaders). That throws away both the VRAM saving and the
ability to run the matmul on the fp8 tensor cores. This module keeps the quantization intact so
that :class:`CustomLinear` can decide per forward what to do with it.
"""

from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping

import torch

from invokeai.backend.model_manager.memory_capacity import (
    fp8_activation_chunk_elements,
    generated_fp8_decode_slab_elements,
)
from invokeai.backend.quantization.block_scale_tiles import check_tile_layout, unblock_scale_grid
from invokeai.backend.util.ram import HostMemoryReserver, reserve_host_room

FP8_DTYPE = torch.float8_e4m3fn

# Every float8 dtype a checkpoint may store weights in. Scale *recovery* must cover all of them:
# only `float8_e4m3fn` can stay quantized (see `can_stay_quantized`), but an `e5m2` weight still
# needs its `weight_scale` folded in on the way to bf16. Gating extraction on e4m3fn alone dropped
# the scale key and then cast the weight unscaled — off by `1/weight_scale`, silently.
FP8_WEIGHT_DTYPES = (torch.float8_e4m3fn, torch.float8_e5m2)

WEIGHT_SCALE_SUFFIXES = (".weight_scale", ".scale_weight")
# Both spellings occur, exactly as for the weight scale. ComfyUI normalizes `.scale_input` to
# `.input_scale` on load (comfy/utils.py, convert_old_quants); reading only one of them means a
# calibrated activation scale is silently discarded and every forward pays the amax reduction.
INPUT_SCALE_SUFFIXES = (".input_scale", ".scale_input")

QUANT_METADATA_KEY = "_quantization_metadata"

# InvokeAI's saved copies mark generated scaled-fp8 layers in the existing per-layer metadata. The marker is separate
# from producer precision hints because generated weights always use dynamic activation scaling and the FP32 decoder.
INVOKEAI_GENERATED_FP8_HINT = "invokeai_generated"

# Per-layer marker tensor written by ComfyUI exports that do not use the header entry above.
COMFY_QUANT_SUFFIX = ".comfy_quant"

# Standalone marker keys some producers emit alongside the tensors. They carry no per-layer data.
STRAY_METADATA_KEYS = ("scaled_fp8",)

# OCP Microscaling. The weights are ordinary fp8; what differs is the scale, which is one E8M0
# exponent per block of 32 elements, laid out in cuBLAS tiles. Producers name it in the marker.
MXFP8_FORMAT = "mxfp8"
# MX is 32 by definition, and both published builds say so. The width is still read off the shapes
# and checked against this -- Krea-2's build declares no `block_size` at all, so for that file the
# inferred width is the only number there is, and a grid implying another width is a producer this
# decode has not seen rather than something to guess at.
MXFP8_BLOCK_SIZE = 32
# E8M0 is a bare biased exponent; 0xFF is reserved as NaN.
_E8M0_BIAS = 127
_E8M0_NAN = 0xFF


@dataclass
class Fp8ScaledLayer:
    """The quantization parameters recovered for a single Linear."""

    weight_scale: torch.Tensor
    """Scalar, or shape ``(out_features,)`` for per-output-channel quantization."""

    input_scale: torch.Tensor | None = None
    """Calibrated static activation scale, if the checkpoint ships one."""

    full_precision_matmul: bool = False
    """The producer marked this layer as unsafe for an fp8 matmul; only dequantized use is allowed."""

    def __post_init__(self) -> None:
        self.input_scale = _usable_input_scale(self.input_scale)

    def is_per_tensor(self) -> bool:
        return self.weight_scale.numel() == 1


def read_safetensors_metadata(path: Path, logger: Logger | None = None) -> dict[str, str] | None:
    """Read the safetensors header metadata, or None if it cannot be read.

    Only used for per-layer quantization hints, so an unreadable header must not fail the model load
    by itself. It is warned about rather than swallowed: without the hints, layers the quantizer marked
    as unsafe would silently be multiplied in fp8, and nvfp4 layers that only the header names are
    refused as unnamed.
    """
    try:
        from invokeai.backend.model_manager.model_on_disk import read_safetensors_index

        # The payload may already be mapped. A second safetensors open can charge it to Windows commit again.
        _, metadata = read_safetensors_index(path)
        return metadata
    except Exception as e:
        if logger is not None:
            logger.warning(
                f"Could not read safetensors metadata from {path.name} ({e}); per-layer quantization hints unavailable."
            )
        return None


def _backend_for(header: Mapping[str, Any]) -> Literal["pread", "mmap"]:
    weights = (".weight", TORCHAO_QDATA_SUFFIX)
    return "pread" if any(k.endswith(weights) and v["dtype"].startswith("F8_") for k, v in header.items()) else "mmap"


def safetensors_backend(path: Path | str) -> Literal["pread", "mmap"]:
    """The ``backend`` to read ``path``'s tensors with, so that widening its float8 weights releases the file.

    The default mmap backend maps the whole file and every tensor is a slice of that mapping. A loader that
    widens float8 weights to bf16 replaces the float8 sources, but tensors already in the target dtype (norms,
    biases) stay views because ``.to`` is a no-op for them, and those few views pin the entire file for the
    model's lifetime, uncounted by the RAM cache. A float8 weight is the trigger because that is what gets
    widened while its neighbours stay views: ``.weight``, or torchao's ``._weight_qdata``. A load that keeps its fp8
    codes is read this way all the same: the codes and the dense layers the cast leaves alone would otherwise pin the
    file just as well. With ``pread`` every tensor owns its storage.

    Only those float8 weights trigger it. A file without one keeps the lazy mmap load, and so keeps pinning its file
    through whatever dtype-matching tensors a loader leaves as views: that covers the empty ``scaled_fp8`` marker, a
    file whose only float8 tensors are nvfp4 block scales (``.weight_scale``), and the modelopt nvfp4 FLUX.3 builds,
    whose bf16 tensors stay views of the file (their packed layers are re-laid out at install, see
    ``nvfp4.in_comfyui_layout``).
    """
    from invokeai.backend.model_manager.model_on_disk import read_safetensors_header

    header = read_safetensors_header(Path(path))
    return _backend_for(header)


def load_safetensors_checkpoint(
    path: Path | str,
    *,
    select: Callable[[dict[str, str]], Mapping[str, str]] | None = None,
    owned: bool = False,
    component: bool = False,
    mapped_storage_ids: set[int] | None = None,
    metadata_out: dict[str, str] | None = None,
) -> dict[str, torch.Tensor]:
    """Load a single-file checkpoint with the backend :func:`safetensors_backend` picks for it.

    ``select`` names what is worth reading, from the header alone: it is called with ``{key: key}`` for every tensor
    in the file and returns the part to read (a loader passes its own key rename and drop functions, which only look
    at names; the values of what comes back name the file's keys). A tensor it leaves out is never read, which is what
    a bundled VAE or vision tower costs under ``pread``: with mmap an unused tensor was never paged in. The result is
    keyed by the file's own names, whatever ``select`` renamed.

    ``owned`` reads with ``pread`` whatever the file stores, for a caller whose tensors stay views of the file even
    though it holds no float8 weight: a bf16 tower, whose cast to bf16 returns the tensor itself. ``component`` is
    for a separately cached selection: a partial dense selection uses ``pread`` so it cannot pin unrelated shard
    tensors, while a selection covering the full shard keeps ``mmap``. FP8 files use the backend selected for their
    quantized weights in either mode. ``mapped_storage_ids`` reports only mapped tensors read by this call.
    ``metadata_out`` collects the file's header metadata without reopening the checkpoint.

    The loader base class requests admission for the checkpoint read before ``_load_model`` runs.
    """
    from safetensors import safe_open

    from invokeai.backend.model_manager.model_on_disk import read_safetensors_header

    header = read_safetensors_header(Path(path))
    names = {key: key for key in header}
    if select is not None:
        names = {key: key for key in select(names).values()}
    absent = [key for key in names if key not in header]
    if absent:
        raise ValueError(f"{Path(path).name} has no tensor '{absent[0]}'.")
    backend = "pread" if owned else _backend_for(header)
    if component and backend == "mmap" and len(names) != len(header):
        backend = "pread"
    with safe_open(str(path), framework="pt", device="cpu", backend=backend) as f:
        if metadata_out is not None:
            metadata_out.update(f.metadata() or {})
        tensors = {key: f.get_tensor(key) for key in names}
    if mapped_storage_ids is not None and backend == "mmap":
        mapped_storage_ids.update(tensor.untyped_storage().data_ptr() for tensor in tensors.values())
    return tensors


def parse_quantization_metadata(metadata: Mapping[str, Any] | None) -> dict[str, dict[str, Any]]:
    """Parse the safetensors ``_quantization_metadata`` header entry into a per-layer mapping.

    Returns an empty dict when the entry is absent or unparseable - the scales themselves are the
    source of truth, the metadata only adds per-layer hints.
    """
    if not metadata:
        return {}
    raw = metadata.get(QUANT_METADATA_KEY)
    if not raw:
        return {}
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        import json

        try:
            raw = json.loads(raw)
        except ValueError:
            return {}
    if not isinstance(raw, dict):
        return {}
    layers = raw.get("layers")
    return layers if isinstance(layers, dict) else {}


def merge_layer_quantization_hints(
    path: str, existing: Mapping[str, Any], incoming: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge complementary aliases while preserving safety vetoes and refusing conflicting declarations."""
    merged = dict(existing)
    if "full_precision_matrix_mult" in merged and not isinstance(merged["full_precision_matrix_mult"], bool):
        raise ValueError(f"Layer '{path}': full_precision_matrix_mult must be a boolean")
    for key, value in incoming.items():
        if key == "full_precision_matrix_mult":
            previous = merged.get(key, False)
            if not isinstance(value, bool):
                raise ValueError(f"Layer '{path}': full_precision_matrix_mult must be a boolean")
            merged[key] = previous or value
            continue
        if key in merged and (type(merged[key]) is not type(value) or merged[key] != value):
            declaration = "formats" if key == "format" else f"{key} declarations"
            raise ValueError(
                f"ambiguous normalized quantization metadata paths: layer '{path}' has conflicting {declaration} "
                f"{merged[key]!r} and {value!r}"
            )
        merged[key] = value
    return merged


def extract_comfy_quant_hints(sd: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Decode per-layer ``<path>.comfy_quant`` markers into the same mapping
    :func:`parse_quantization_metadata` produces, popping them out of ``sd``.

    ComfyUI writes the per-layer quantization flags in one of two places. Newer exports use the
    safetensors *header* (``_quantization_metadata``); others store one uint8 JSON blob per
    quantized layer as an ordinary tensor, e.g.::

        model.layers.0.mlp.down_proj.comfy_quant
            -> {"format": "float8_e4m3fn", "full_precision_matrix_mult": false}

    Both forms carry ``full_precision_matrix_mult`` - the producer's instruction that a layer must
    not be multiplied in fp8. A loader that reads only the header therefore *silently ignores that
    instruction* on a checkpoint using the per-tensor form, and runs an fp8 matmul the producer
    measured as unsafe. Checkpoints using the per-tensor form and marking layers this way exist in
    the wild, so both forms must be read.

    Malformed blobs are skipped rather than raised on: the marker is an optimization hint, and the
    scales themselves remain the source of truth.
    """
    import json

    hints: dict[str, dict[str, Any]] = {}
    for key in list(sd.keys()):
        if not isinstance(key, str) or not key.endswith(COMFY_QUANT_SUFFIX):
            continue
        raw = sd.pop(key)
        path = key[: -len(COMFY_QUANT_SUFFIX)]
        try:
            # A uint8 tensor holding UTF-8 JSON, sometimes NUL-padded to a fixed width.
            blob = bytes(raw.flatten().tolist()).decode("utf-8", errors="replace").rstrip("\x00")
            parsed = json.loads(blob)
        except Exception:
            continue
        if isinstance(parsed, dict):
            hints[path] = parsed
    return hints


# Key prefixes redistributors wrap a transformer in. Loaders strip these off the state dict before
# anything else, so `_quantization_metadata` — which is read from the file and still carries them —
# has to be stripped the same way.
#
# Deliberately a superset of what any single loader strips, and deliberately not bound to the prefix
# a loader detected: see `model_manager/checkpoint_prefix.py`, which records why the forgiving rule
# is the one kept. Binding the two is the obvious-looking change, and it loses a hint that matches
# today.
TRANSFORMER_KEY_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "net.")


def strip_layer_path_prefix(
    layer_hints: Mapping[str, Any],
    prefixes: Iterable[str] = TRANSFORMER_KEY_PREFIXES,
) -> dict[str, Any]:
    """Re-key ``layer_hints`` as if the checkpoint prefix had been stripped from their names.

    ``_quantization_metadata`` lives in the safetensors header, so its layer names are in the
    file's own scheme — ``model.diffusion_model.blocks.0.attn.wq`` — while the state dict has had
    that prefix removed before the scales are extracted. A hint whose name still carries the prefix
    matches no layer, so ``full_precision_matrix_mult`` is silently ignored and the producer's
    "do not multiply this one in fp8" instruction is disregarded: exactly the failure the hint
    plumbing exists to prevent.

    Names that carry none of ``prefixes`` are passed through unchanged. Dropping them instead — as
    running the names through a strip function that filters by prefix would — turns a
    partially-prefixed header into a silently truncated one, and can abort the load.
    """
    out: dict[str, Any] = {}
    for name, hints in layer_hints.items():
        if isinstance(name, str):
            for prefix in prefixes:
                if name.startswith(prefix):
                    name = name[len(prefix) :]
                    break
        if name not in out:
            out[name] = hints
        elif isinstance(out[name], Mapping) and isinstance(hints, Mapping):
            out[name] = merge_layer_quantization_hints(name, out[name], hints)
        elif out[name] != hints:
            raise ValueError("ambiguous normalized quantization metadata paths")
    return out


# Every per-layer side-channel suffix that belongs to a module rather than being a tensor of its
# own. Used by the detach/reattach pair below.
LAYER_SIDECHANNEL_SUFFIXES = WEIGHT_SCALE_SUFFIXES + INPUT_SCALE_SUFFIXES + (COMFY_QUANT_SUFFIX,)


def detach_layer_sidechannel(sd: dict[str, Any]) -> dict[str, list[tuple[str, Any]]]:
    """Pop every per-layer quantization side-channel entry, keyed by the module path it belongs to.

    For loaders that rename checkpoint keys. Key converters are written against ``.weight`` — they
    match it as a substring, or test whole keys for equality — so a sibling ``.scale_weight`` or
    ``.input_scale`` is *not* carried along, and neither is any scale on a key the converter renames
    by equality. The scale is then orphaned under its old path while its weight moves, and
    :func:`extract_fp8_scaled_layers` drops it because no fp8 weight sits at the old path any more.
    The weight stays quantized with no scale attached and is off by ``1/weight_scale``, in silence:
    the layer never enters ``fp8_layers``, so :func:`warn_on_unattached_scales` cannot see it either.

    Take the side channel out of the way, convert, then :func:`reattach_layer_sidechannel`.
    """
    detached: dict[str, list[tuple[str, Any]]] = {}
    for key in list(sd.keys()):
        if not isinstance(key, str):
            continue
        for suffix in LAYER_SIDECHANNEL_SUFFIXES:
            if key.endswith(suffix):
                detached.setdefault(key[: -len(suffix)], []).append((suffix, sd.pop(key)))
                break
    return detached


def reattach_layer_sidechannel(
    sd: dict[str, Any],
    detached: Mapping[str, list[tuple[str, Any]]],
    path_map: Mapping[str, str],
) -> list[str]:
    """Put detached side-channel entries back under their renamed module paths.

    Returns the module paths that could not be placed. A path with no entry in ``path_map`` had no
    destination in the converted state dict — usually because the converter drops that module
    outright — so its scale is dropped with it. Returning them rather than swallowing them lets the
    caller say so: a *silently* dropped scale is exactly the failure this pair exists to prevent.

    A destination counts as present when *any* tensor sits under it, not specifically a
    ``<path>.weight``. Requiring that name assumes every quantizable module stores its parameter as
    ``weight``, which is not true of the norms: a producer that quantizes them (the
    "quantizes everything" class documented in :func:`can_stay_quantized`) writes ``<path>.scale``,
    and the guard would reject the destination for the wrong reason and drop a scale it could have
    placed.
    """
    present_modules = {key.rsplit(".", 1)[0] for key in sd if isinstance(key, str) and "." in key}
    orphaned: list[str] = []
    for path, entries in detached.items():
        destination = path_map.get(path, path)
        if destination not in present_modules:
            orphaned.append(path)
            continue
        for suffix, value in entries:
            sd[f"{destination}{suffix}"] = value
    return orphaned


def iter_weight_scale_pairs(sd: Mapping[str, Any]) -> Iterable[tuple[str, str]]:
    """Yield ``(weight_key, scale_key)`` for every weight scale in ``sd``, in either spelling.

    For loaders that fold the scale into the weight themselves instead of going through
    :func:`extract_fp8_scaled_layers`. Matching only ``.weight_scale`` is the failure that keeps
    recurring: a ``.scale_weight`` checkpoint then either loses its scales silently (if the loader
    strips both spellings afterwards, leaving the weight off by ``1/weight_scale``) or trips
    ``load_state_dict(..., strict=True)`` on the leftover key. Pairs whose ``.weight`` is absent are
    skipped, so a stray scale cannot invent one.
    """
    for key in list(sd.keys()):
        if not isinstance(key, str):
            continue
        for suffix in WEIGHT_SCALE_SUFFIXES:
            if key.endswith(suffix):
                weight_key = f"{key[: -len(suffix)]}.weight"
                if weight_key in sd:
                    yield weight_key, key
                break


# Per-layer quantization side-channel entries that sit next to a fused `qkv.weight` and therefore
# have to be carried through a split of it. The scale spellings are the ones this module accepts;
# the marker is a JSON blob describing the layer, identical for all three parts of the split.
QKV_SPLIT_SIDECHANNEL_SUFFIXES = ("weight_scale", "scale_weight", "input_scale", "scale_input", "comfy_quant")


def split_qkv_sidechannel(key: str, value: Any) -> tuple[Any, Any, Any]:
    """Split a fused-QKV scale/marker into the parts belonging to Q, K and V.

    A per-tensor scale (and any marker blob) describes the whole fused tensor, so each third
    inherits it unchanged. A per-output-channel scale has one entry per row and is split exactly
    like the weight.

    Getting this wrong is silent: a scale left on the fused path is keyed on a module the split
    model does not have, so `attach_fp8_scales` finds nothing and the three weights stay quantized
    but *unscaled* -- off by 1/weight_scale, with no error anywhere.
    """
    tensor = torch.as_tensor(value) if hasattr(value, "shape") else value
    if not hasattr(tensor, "shape") or tensor.dim() == 0 or tensor.shape[0] == 1:
        return (tensor, tensor, tensor)
    if tensor.numel() == 1 or key.endswith(("comfy_quant", "input_scale", "scale_input")):
        # A marker blob is a 1-D byte string, not a per-channel vector -- never split it.
        return (tensor, tensor, tensor)
    if tensor.shape[0] % 3 != 0:
        raise ValueError(
            f"Cannot split fused QKV quantization data '{key}': first dimension ({tensor.shape[0]}) is "
            "neither 1 nor divisible by 3, so it matches neither a per-tensor nor a per-channel scale."
        )
    third = tensor.shape[0] // 3
    return (tensor[:third], tensor[third : 2 * third], tensor[2 * third :])


def is_scale_metadata_key(key: Any) -> bool:
    """Whether ``key`` is fp8 scale/quantization metadata rather than a model tensor.

    Covers both spellings of the weight and input scales plus the marker keys producers emit, so
    callers strip exactly what they were able to interpret.
    """
    if not isinstance(key, str):
        return False
    return (
        key.endswith(WEIGHT_SCALE_SUFFIXES)
        or key.endswith(INPUT_SCALE_SUFFIXES)
        or COMFY_QUANT_SUFFIX.strip(".") in key
        or key in STRAY_METADATA_KEYS
    )


def reject_quantized_side_channel(sd: Mapping[str, Any], what: str) -> None:
    """Refuse a checkpoint carrying a quantization side channel to a loader that handles none.

    Several loaders read a state dict and hand it straight to the model. Where they load
    non-strictly — the VAEs and the Z-Image ControlNet — a quantized file does not fail: it *loads*,
    with the ``weight_scale`` dropped as an unexpected key. The worst shape builds its module under
    ``init_empty_weights`` and calls ``load_state_dict(assign=True, strict=False)``, so the fp8
    codes become the parameters with no cast to widen them; every weight is then off by
    ``1/weight_scale`` — orders of magnitude — and the only trace is a DEBUG line.

    Two callers load strictly (ERNIE-Image, the Anima LLLite adapter) and so already raise on the
    orphaned key. There this buys a message that names the cause instead of a list of unexpected
    tensors, and for ERNIE it refuses before a multi-gigabyte state dict has been reserved for and
    cast.

    Refusing is the honest outcome while no such build exists: the alternative is not "it works
    slightly worse", it is a model that generates noise with nothing to point at. Supporting a
    scheme here is a separate piece of work, and this error is what would announce that it is needed.

    Scoped to the *side channel*. A raw fp8 checkpoint with no scale is out of scope because it
    cannot fail quietly: a loader that casts handles e4m3 exactly, and one that does not — the
    Z-Image ControlNet casts nowhere — installs fp8 parameters that raise at the first ``F.linear``
    on the dtype mismatch against the activations ("expected m1 and m2 to have the same dtype").
    """
    carried = sorted(key for key in sd if is_scale_metadata_key(key))
    if carried:
        # Keyed on the side channel rather than on the weights' dtype, so the wording says what was
        # actually seen: a dense weight beside a stray scale key trips this too, and telling a user
        # their checkpoint "is quantized" when it merely carries the key would send them looking for
        # a build that does not exist.
        raise ValueError(
            f"{what} carries a quantization side channel ({len(carried)} key(s), e.g. "
            f"{', '.join(carried[:3])}) and this loader does not support quantized checkpoints: its weights "
            "would be loaded without their scales applied. Use an unquantized build of this model."
        )


def _strip_scale_suffix(key: str) -> tuple[str, bool] | None:
    """Return ``(module path, is_input_scale)``, or None if ``key`` is not a scale key."""
    for suffix in WEIGHT_SCALE_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], False
    for suffix in INPUT_SCALE_SUFFIXES:
        if key.endswith(suffix):
            return key[: -len(suffix)], True
    return None


def _usable_input_scale(scale: torch.Tensor | None) -> torch.Tensor | None:
    """A calibrated static activation scale, or None to fall back to per-forward ``amax`` scaling.

    An ``input_scale`` of exactly 1.0 is a placeholder: the producer wrote the field without
    calibrating it. Taking it at face value replaces the dynamic scale with *no scaling at all*, so
    every activation above the fp8 maximum saturates — far worse than the dynamic path it
    suppresses. ComfyUI drops the key in exactly this case (comfy/utils.py, convert_old_quants).

    Non-finite and non-positive scales are rejected for the same reason: they cannot be a valid
    divisor, and using one would produce inf/NaN activations instead of a slightly worse image.

    A multi-element ``input_scale`` is dropped rather than raising. ``scaled_mm_linear`` scales the
    activations by a single value, so there is nothing to do with a per-channel or per-block
    activation scale, and the dynamic per-forward ``amax`` path is a correct fallback. Reshaping it
    to a scalar unconditionally turned such a checkpoint into a `RuntimeError: shape '[]' is invalid
    for input of size N` at load time -- the one malformed side-channel in this module that neither
    skipped nor explained itself.
    """
    if scale is None or scale.numel() != 1:
        return None
    scale = scale.float().reshape(())
    if not torch.isfinite(scale) or scale <= 0 or scale.item() == 1.0:
        return None
    return scale


# safetensors has no E8M0 dtype, so producers write the exponents as `uint8`; torch grew
# `float8_e8m0fnu` later and another producer may use it, so both spellings are accepted. Neither
# says anything on its own -- a `uint8` tensor beside an fp8 weight could be any producer's idea --
# which is why `decode_mx_block_scales` requires the layer to be *named* mxfp8 as well.
_MX_SCALE_DTYPES = tuple(dtype for dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)) if dtype is not None)


# The same two spellings as `_MX_SCALE_DTYPES`, as safetensors header names.
_MX_SCALE_HEADER_DTYPES = frozenset({"U8", "F8_E8M0"})
_FP8_HEADER_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})


def header_is_mxfp8(header: Mapping[str, Any]) -> bool:
    """Whether every fp8 weight in a safetensors header (``read_safetensors_header``) carries an MX scale grid.

    An MX layer is an fp8 ``<layer>.weight`` beside an exponent-grid weight scale (``.weight_scale`` or
    ``.scale_weight``): a 2-D ``uint8`` (or E8M0) tensor with one row per weight row and one entry per
    :data:`MXFP8_BLOCK_SIZE` columns, the shape :func:`decode_mx_block_scales` requires. The ``comfy_quant`` marker that
    names the format is tensor data, which a header read cannot see. A producer that writes this layout without naming
    it does not load at all, so the layout is enough to go on here.

    A file that also holds an fp8 weight with a per-tensor or per-row scale, or none, is not MXFP8 in this sense: the
    loaders keep such a layer packed with its scale, which makes the model hold fp8 weights and skips the layerwise
    cast, so the MX layers are never re-encoded either. False when the header has no fp8 weight.
    """
    scales = dict(iter_weight_scale_pairs(header))
    fp8_weights = [
        key
        for key, info in header.items()
        if key.endswith(".weight") and isinstance(info, dict) and info.get("dtype") in _FP8_HEADER_DTYPES
    ]
    return bool(fp8_weights) and all(_has_mx_scale_grid(header, key, scales.get(key)) for key in fp8_weights)


def _has_mx_scale_grid(header: Mapping[str, Any], weight_key: str, scale_key: str | None) -> bool:
    scale = header.get(scale_key) if scale_key is not None else None
    if not isinstance(scale, dict) or scale.get("dtype") not in _MX_SCALE_HEADER_DTYPES:
        return False
    weight_shape, scale_shape = header[weight_key].get("shape"), scale.get("shape")
    return (
        isinstance(weight_shape, list)
        and isinstance(scale_shape, list)
        and len(weight_shape) == len(scale_shape) == 2
        and scale_shape[0] == weight_shape[0]
        and scale_shape[1] * MXFP8_BLOCK_SIZE == weight_shape[1]
    )


def unparsed_fp8_scale_keys(sd: Mapping[str, Any]) -> list[str]:
    """The scale keys beside an fp8 weight in a spelling this module does not parse, such as ``.weight_scale_inv``.

    Read off the key names beside each ``<module>.weight``, so it is only right in the namespace the scale was
    written in: a loader that renames keys has to ask before renaming, or a scale its converter does not carry is
    left behind under the old name, sits beside no weight any more, and its weight loads unscaled.
    """
    return sorted(
        key
        for key in sd
        if isinstance(key, str)
        and "scale" in key.rsplit(".", 1)[-1]
        and not key.endswith(WEIGHT_SCALE_SUFFIXES + INPUT_SCALE_SUFFIXES)
        and getattr(sd.get(f"{key.rsplit('.', 1)[0]}.weight"), "dtype", None) in FP8_WEIGHT_DTYPES
    )


def _reject_unparsed_scales(sd: Mapping[str, Any]) -> None:
    """Refuse a scale spelling this module does not parse when it sits beside an fp8 weight.

    Loaders ignore unexpected keys (logged at DEBUG), so a leftover ``.weight_scale_inv``-style
    key would otherwise let its weight load unscaled and generate noise instead of failing here.
    """
    unparsed = unparsed_fp8_scale_keys(sd)
    if unparsed:
        raise NotImplementedError(
            f"Unsupported fp8 scale layout: {unparsed[:8]}{' ...' if len(unparsed) > 8 else ''}. InvokeAI reads "
            f"{WEIGHT_SCALE_SUFFIXES + INPUT_SCALE_SUFFIXES}; use the scaled-fp8 or bf16 build of this checkpoint."
        )


def mx_scale_layout_problem(weight: Any, scale: Any, hints: Mapping[str, Any]) -> str | None:
    """Why an MXFP8 exponent grid cannot describe ``weight``, or None when it can. Reads shapes only.

    The layout half of :func:`decode_mx_block_scales`, which raises it, so a header's ``meta`` tensors answer what the
    decode would refuse.
    """
    if scale.dim() != 2 or scale.shape[0] != weight.shape[0] or weight.dim() != 2 or 0 in scale.shape:
        return (
            f"an MXFP8 scale must be a 2-D [rows, blocks] grid matching the weight's rows; got "
            f"{tuple(scale.shape)} for a {tuple(weight.shape)} weight."
        )
    block_size, remainder = divmod(weight.shape[1], scale.shape[1])
    declared = hints.get("block_size", MXFP8_BLOCK_SIZE)
    if remainder or declared != block_size:
        return f"a {tuple(scale.shape)} grid does not describe a {tuple(weight.shape)} weight in blocks of {declared}."
    return None


def float_scale_layout_problem(weight: Any, scale: Any) -> str | None:
    """Why a float ``weight_scale`` cannot be applied to ``weight`` (:func:`expand_weight_scale`, :func:`_fold_scale`),
    or None when it can. Reads shapes only.

    Per-tensor, per-output-channel and block-wise scales are the layouts that apply; a block-wise one must tile the
    weight along every axis it spans.
    """
    if scale.numel() == 1:
        return None
    rows = weight.shape[0] if weight.dim() else 1
    if scale.dim() <= 1:
        if scale.numel() != rows:
            return (
                f"fp8 weight_scale has {scale.numel()} entries but the weight has {rows} output channels; the scale "
                "is neither per-tensor nor per-output-channel and cannot be applied. The checkpoint's quantization "
                "metadata appears to be malformed."
            )
        return None
    if (
        scale.dim() > weight.dim()
        or 0 in scale.shape
        or any(weight.shape[dim] % scale.shape[dim] for dim in range(scale.dim()))
    ):
        return (
            f"a {tuple(scale.shape)} block-wise weight_scale does not tile its {tuple(weight.shape)} weight; the "
            "checkpoint's quantization metadata appears to be malformed."
        )
    return None


def decode_mx_block_scales(
    path: str, weight: torch.Tensor, scale: torch.Tensor, hints: Mapping[str, Any]
) -> torch.Tensor:
    """Turn an MXFP8 exponent grid into an ordinary block-wise float scale.

    Two things have to happen and both are silent when skipped. The grid is stored in cuBLAS tiles,
    so read row by row it pairs blocks with the wrong rows -- that is what made an earlier attempt
    at this decode reach a correlation of 0.60 against a reference build and generate noise. And the
    bytes are E8M0 exponents, so the value is ``2**(v - 127)``, not the byte.

    The layer must also *say* it is mxfp8, in a per-tensor ``comfy_quant`` marker or the
    ``_quantization_metadata`` header -- both published builds do, one each way. A ``uint8`` tensor
    beside an fp8 weight is otherwise just an unknown producer's convention, and guessing at it is
    how this class of defect happens. The block width comes from the shapes rather than from the
    marker, which only cross-checks it: Comfy-Org's Krea-2 build omits ``block_size`` entirely.

    Returns the row-major ``[rows, blocks]`` grid, which ``expand_weight_scale`` widens like any
    other block-wise scale. Block-wise scales never reach ``_scaled_mm`` (see
    :func:`is_matmul_usable_scale`), so an MXFP8 layer is always folded -- which is also what the
    hardware requires: block-scaled ``_scaled_mm`` needs Blackwell and torch >= 2.8.
    """
    if hints.get("format") != MXFP8_FORMAT:
        raise NotImplementedError(
            f"'{path}' has a {scale.dtype} weight_scale beside an fp8 weight, which looks like an MXFP8 "
            "(OCP Microscaling) exponent grid, but no `comfy_quant` marker or `_quantization_metadata` entry "
            f"names it '{MXFP8_FORMAT}'. Its layout is therefore unknown, and reading it as one would load "
            "cleanly and generate noise. Use the scaled-fp8 or bf16 build of this checkpoint."
        )
    problem = mx_scale_layout_problem(weight, scale, hints)
    if problem is not None:
        raise ValueError(f"'{path}': {problem}")

    exponents = unblock_scale_grid(scale.view(torch.uint8)).to(torch.int32)
    if bool((exponents == _E8M0_NAN).any()):
        # Reserved in OCP E8M0. Decoding it as an exponent would give 2**128; propagating NaN would
        # poison the layer just as quietly. Neither published build contains one.
        raise ValueError(f"'{path}': its MXFP8 scale grid contains the reserved E8M0 value 0x{_E8M0_NAN:02X} (NaN).")
    return torch.exp2((exponents - _E8M0_BIAS).to(torch.float32))


def fp8_scale_extraction_host_bytes(sd: Mapping[str, Any], layer_hints: Mapping[str, Any]) -> int:
    """Extra bytes for float32 weight/input scales held by extraction and the largest MX decode transient."""
    decoded_bytes = 0
    largest_grid_bytes = 0
    # Extraction keeps the last spelling of a weight scale for each layer.
    for weight_key, scale_key in dict(iter_weight_scale_pairs(sd)).items():
        weight = sd[weight_key]
        if getattr(weight, "dtype", None) not in FP8_WEIGHT_DTYPES:
            continue
        scale = sd[scale_key]
        path = weight_key.removesuffix(".weight")
        if any(
            isinstance(input_scale := sd.get(path + suffix), torch.Tensor)
            and input_scale.numel() == 1
            and input_scale.dtype != torch.float32
            for suffix in INPUT_SCALE_SUFFIXES
        ):
            decoded_bytes += torch.float32.itemsize
        if scale.dtype not in _MX_SCALE_DTYPES:
            if scale.dtype != torch.float32:
                decoded_bytes += scale.numel() * torch.float32.itemsize
            continue
        hints = layer_hints.get(path, {})
        if (
            not isinstance(hints, Mapping)
            or hints.get("format") != MXFP8_FORMAT
            or scale.dim() != 2
            or weight.dim() != 2
            or scale.shape[0] != weight.shape[0]
        ):
            continue
        blocks = scale.shape[1]
        if blocks == 0:
            continue
        block_size, remainder = divmod(weight.shape[1], blocks)
        if remainder or hints.get("block_size", MXFP8_BLOCK_SIZE) != block_size:
            continue
        try:
            check_tile_layout(*scale.shape)
        except ValueError:
            # Extraction will report the decoder's established layout error before any allocation.
            continue
        grid_bytes = scale.nelement()
        decoded_bytes += grid_bytes * torch.float32.itemsize
        largest_grid_bytes = max(largest_grid_bytes, grid_bytes)
    # decode_mx_block_scales materializes the unblocked uint8 view, int32 exponents, subtraction result, and
    # float32 cast for the largest grid while decoded grids from prior layers remain live.
    return decoded_bytes + largest_grid_bytes * (
        torch.uint8.itemsize + 2 * torch.int32.itemsize + torch.float32.itemsize
    )


def admit_fp8_scale_extraction(
    sd: Mapping[str, Any], layer_hints: Mapping[str, Any], reserve: HostMemoryReserver | None
) -> None:
    """Reserve peak host memory before extraction normalizes scales or decodes an MXFP8 grid."""
    if reserve is None:
        return
    host_bytes_needed = fp8_scale_extraction_host_bytes(sd, layer_hints)
    if host_bytes_needed:
        reserve_host_room(reserve, 0, host_bytes_needed)


def _normalize_weight_scale(scale: torch.Tensor) -> torch.Tensor:
    """Canonical float32 form of a weight scale, preserving its layout.

    Per-tensor scales become 0-d and per-output-channel scales 1-D, so downstream code can branch on
    ``numel()``. A scale with more than one dimension is *block-wise* — one entry per block of
    weight elements — and is returned with its shape intact: flattening it destroys the block
    geometry that :func:`expand_weight_scale` needs to line it back up with the weight.
    """
    scale = scale.float()
    if scale.numel() == 1:
        return scale.reshape(())
    if scale.dim() > 1:
        return scale
    return scale.flatten()


TORCHAO_QDATA_SUFFIX = "._weight_qdata"
TORCHAO_SCALE_SUFFIX = "._weight_scale"


def find_torchao_fp8_problem(sd: Mapping[Any, Any]) -> str | None:
    """Why ``sd`` holds torchao layers that cannot be translated, or None if it holds none or all are fine.

    torchao's serialized ``Float8Tensor`` (unsloth's FP8 builds) stores each quantized Linear as
    ``<layer>._weight_qdata`` (``float8_e4m3fn``, ``[out, in]``) plus ``<layer>._weight_scale`` (float32, one
    per output row) in place of ``<layer>.weight``. Only that layout is accepted; per-tensor and block-wise
    scales, int8 payloads (which add a ``_weight_zero_point``) and half-present pairs are named and refused
    rather than guessed at. Reads only key names, dtypes and shapes, so it also works on meta tensors.
    """
    keys = {key for key in sd if isinstance(key, str)}
    # Any other `<layer>._weight_<name>` (a zero point, `_weight_act_pre_scale`, ...) is state this decode does
    # not apply, and a loader that ignores extras would then compute the layer wrongly without saying so.
    extras = {
        layer: name
        for layer, sep, name in (key.rpartition("._weight_") for key in keys)
        if sep and name not in ("qdata", "scale")
    }
    for key in sorted(keys):
        if key.endswith(TORCHAO_SCALE_SUFFIX):
            layer = key[: -len(TORCHAO_SCALE_SUFFIX)]
            if layer + TORCHAO_QDATA_SUFFIX not in keys:
                return f"'{layer}' has a torchao scale but no quantized weight"
            continue
        if not key.endswith(TORCHAO_QDATA_SUFFIX):
            continue
        layer = key[: -len(TORCHAO_QDATA_SUFFIX)]
        qdata = sd[key]
        if layer in extras:
            if extras[layer] == "zero_point":
                return f"'{layer}' carries a zero point (an integer torchao quantization)"
            return f"'{layer}' carries torchao tensor '_weight_{extras[layer]}', which is not supported"
        if qdata.dtype != FP8_DTYPE:
            return f"'{layer}' is stored as {qdata.dtype}, not float8_e4m3fn"
        if qdata.dim() != 2:
            return f"'{layer}' has a {qdata.dim()}-D quantized weight, expected 2-D"
        if f"{layer}.weight" in keys:
            return f"'{layer}' has both a quantized and a plain weight"
        scale = sd.get(layer + TORCHAO_SCALE_SUFFIX)
        if scale is None:
            return f"'{layer}' has a quantized weight but no torchao scale"
        out = qdata.shape[0]
        if scale.dtype != torch.float32:
            return f"'{layer}' has a {scale.dtype} scale, expected float32"
        if tuple(scale.shape) not in ((out, 1), (out,)):
            return (
                f"'{layer}' has a scale of shape {tuple(scale.shape)}; only one scale per output row "
                f"({out} rows) is supported, not per-tensor or block-wise scales"
            )
    return None


def translate_torchao_fp8_layers(sd: dict[Any, Any]) -> int:
    """Rename torchao fp8 layers in place to the ComfyUI scaled-fp8 form; return how many there were.

    ``<layer>._weight_qdata`` becomes ``<layer>.weight`` and ``<layer>._weight_scale`` becomes
    ``<layer>.weight_scale``, so the rest of the scaled-fp8 pipeline applies. Tensors are renamed,
    never copied.

    The scale is per output row. A loader that renames keys after translating must carry the scale along
    (:func:`detach_layer_sidechannel` / :func:`reattach_layer_sidechannel`), and anything that permutes a
    weight's rows must permute the scale the same way. A state dict without torchao keys is left alone (returns 0).

    Raises ``ValueError`` for a layout :func:`find_torchao_fp8_problem` names.
    """
    problem = find_torchao_fp8_problem(sd)
    if problem is not None:
        raise ValueError(f"Unsupported torchao fp8 checkpoint: {problem}.")
    layers = [
        key[: -len(TORCHAO_QDATA_SUFFIX)] for key in sd if isinstance(key, str) and key.endswith(TORCHAO_QDATA_SUFFIX)
    ]
    for layer in layers:
        sd[f"{layer}.weight"] = sd.pop(layer + TORCHAO_QDATA_SUFFIX)
        # torchao writes the per-row scale as `[out, 1]`. `_normalize_weight_scale` keeps a 2-D scale as
        # block-wise, which `is_matmul_usable_scale` rejects, and the split would then silently fold the
        # layer to bf16. Flat `[out]` is the per-output-channel form.
        sd[f"{layer}.weight_scale"] = sd.pop(layer + TORCHAO_SCALE_SUFFIX).reshape(-1)
    return len(layers)


def reject_undecoded_mx_scale(path: str, scale: Any) -> None:
    """Refuse an MX exponent grid to anything that is about to multiply it as a number.

    Only ``extract_fp8_scaled_layers`` decodes these (see :func:`decode_mx_block_scales`); several
    loaders instead fold ``weight_scale`` into the weight directly, and there the bytes would be
    used as linear multipliers -- values around 120-135 rather than ``2**(v-127)``, and paired with
    the wrong rows besides. That loads cleanly and generates noise, which is the failure this whole
    decode exists to prevent, arriving through the door it does not cover.
    """
    if getattr(scale, "dtype", None) in _MX_SCALE_DTYPES:
        raise NotImplementedError(
            f"'{path}' carries an MXFP8 (OCP Microscaling) exponent grid, and this loader folds weight scales "
            "without decoding them. Its weights would be scaled by the raw exponent bytes and generate noise. "
            "Use the scaled-fp8 or bf16 build of this checkpoint."
        )


def expand_weight_scale(weight: torch.Tensor, scale: torch.Tensor, path: str | None = None) -> torch.Tensor:
    """Broadcast ``scale`` to line up with ``weight`` for an elementwise multiply.

    Handles the three layouts producers emit:

    - per-tensor (0-d / single element) — flattened to 0-d, broadcasting handles it;
    - per-output-channel (one entry per row) — reshaped to ``(rows, 1, ...)``;
    - block-wise (one entry per block along one or more dims) — each axis is
      ``repeat_interleave``d by that axis' block size.

    Without the block-wise case a 2-D scale reaches the multiply as-is and raises a shape error, so
    a checkpoint using that layout fails to load outright. That is the layout ComfyUI's own
    dequantizer expands, and the FLUX.2 loader used to expand before this module centralized the
    logic.

    ``path`` is the layer the scale belongs to, and only appears in the error. On a checkpoint with
    a thousand Linears, "which one" is the whole of the diagnosis.
    """
    reject_undecoded_mx_scale(path or "<weight_scale>", scale)
    if scale.numel() == 1:
        # Flattened rather than returned as-is: a `(1, 1, 1)` scale on an `(out, in)` weight would
        # otherwise broadcast back-aligned into a `(1, out, in)` product.
        return scale.reshape(())
    if scale.dim() <= 1:
        problem = float_scale_layout_problem(weight, scale)
        if problem is not None:
            # A 1-D scale is per-output-channel by definition, so any other length means the file
            # does not describe this weight — most likely a block-wise scale flattened by the
            # producer, whose block structure is not recoverable from the tensor alone. Say so:
            # left to broadcast, torch raises "The size of tensor a (16) must match the size of
            # tensor b (7)" from inside the multiply — the weight's *last* axis against the scale,
            # naming neither the layer nor the axis the scale was supposed to describe.
            raise ValueError(f"{f'{path}: ' if path else ''}{problem}")
        return scale.reshape(-1, *([1] * (weight.dim() - 1)))
    for dim in range(weight.dim()):
        if dim < scale.dim() and scale.shape[dim] != weight.shape[dim]:
            block = weight.shape[dim] // scale.shape[dim]
            if block > 1:
                scale = scale.repeat_interleave(block, dim=dim)
    return scale


def is_matmul_usable_scale(weight: Any, scale: torch.Tensor) -> bool:
    """Whether ``scaled_mm_linear`` can apply ``scale`` without materializing the weight.

    It handles exactly two layouts: a per-tensor scalar, which goes into the ``_scaled_mm`` call,
    and a per-output-channel vector, which is applied to the *result* (scaling weight row ``j``
    scales output column ``j``). A block-wise scale is separable in neither sense, so such a layer
    has to be dequantized up front instead of failing mid-generation inside the kernel.
    """
    if scale.numel() == 1:
        return True
    rows = getattr(weight, "shape", (None,))[0]
    return scale.dim() == 1 and scale.numel() == rows


def extract_fp8_scaled_layers(
    sd: dict[str, Any],
    metadata: Mapping[str, Any] | None = None,
    layer_hints: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Fp8ScaledLayer]:
    """Pop the quantization side-channel out of ``sd`` and return it keyed by module path.

    ``sd`` is modified in place: scale and marker keys are removed so the remaining state dict
    loads cleanly into a model that knows nothing about fp8. The ``.weight`` tensors are left as
    float8 - the caller decides whether to keep or dequantize them.

    Only layers whose ``.weight`` is actually float8 are reported; a stray scale without a matching
    fp8 weight is dropped rather than silently mis-scaling a bf16 weight.

    ``layer_hints`` overrides the parsed metadata. Loaders that rename checkpoint keys (native →
    diffusers) must pass hints keyed by the *renamed* paths, otherwise the per-layer flags -
    including ``full_precision_matrix_mult`` - silently match nothing.
    """
    layer_meta = dict(layer_hints) if layer_hints is not None else parse_quantization_metadata(metadata)

    weight_scales: dict[str, torch.Tensor] = {}
    input_scales: dict[str, torch.Tensor] = {}
    for key in list(sd.keys()):
        if not isinstance(key, str):
            continue
        parsed = _strip_scale_suffix(key)
        if parsed is None:
            continue
        path, is_input_scale = parsed
        if is_input_scale:
            input_scales[path] = sd.pop(key)
        else:
            weight_scales[path] = sd.pop(key)

    for key in list(sd.keys()):
        if isinstance(key, str) and (key in STRAY_METADATA_KEYS or "comfy_quant" in key):
            del sd[key]
    _reject_unparsed_scales(sd)

    layers: dict[str, Fp8ScaledLayer] = {}
    for path, scale in weight_scales.items():
        weight = sd.get(f"{path}.weight")
        if weight is None or getattr(weight, "dtype", None) not in FP8_WEIGHT_DTYPES:
            # A scale without an fp8 weight means the weight was already dequantized (or the key
            # naming does not line up). Applying the scale later would corrupt it, so drop it.
            continue
        hints = layer_meta.get(path, {})
        if getattr(scale, "dtype", None) in _MX_SCALE_DTYPES:
            scale = decode_mx_block_scales(path, weight, scale, hints)
        layers[path] = Fp8ScaledLayer(
            weight_scale=_normalize_weight_scale(scale),
            input_scale=input_scales.get(path),
            full_precision_matmul=bool(hints.get("full_precision_matrix_mult", False)),
        )
    return layers


def dequantize_fp8_scaled(
    sd: dict[str, Any],
    layers: Mapping[str, Fp8ScaledLayer],
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Fold the scales back into the weights, producing a plain ``dtype`` state dict.

    This is the legacy behavior, kept as the fallback for models/devices that cannot use the fp8
    path. The multiply runs in float32 for precision but the result is stored as ``dtype``
    immediately, so a cold load never holds the whole model in float32.
    """
    for path, layer in layers.items():
        key = f"{path}.weight"
        weight = sd.get(key)
        if weight is None:
            continue
        sd[key] = _fold_scale(weight, layer.weight_scale, dtype, path)
    return sd


# The most elements a fold widens to float32 at once. The multiply holds two float32 copies of what it works
# on, so folding a tensor whole peaks at 10 bytes per element in RAM: 5.8 GiB for the 151936x4096 token
# table of Comfy's nvfp4 Qwen3-VL 8B, against a 1.2 GiB result and a reservation sized for that result.
_FOLD_SLAB_ELEMENTS = 1 << 24


def _fold_scale(
    weight: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype,
    path: str,
    *,
    slab_elements: int | None = None,
) -> torch.Tensor:
    """``(weight.float() * expand_weight_scale(weight, scale)).to(dtype)``, element for element, a slab of rows
    at a time.

    ``scale`` is the compact one :func:`extract_fp8_scaled_layers` keeps, and it is expanded a slab at a time as
    well: a block-wise or MXFP8 scale widened whole is itself a float32 copy of the weight, 2.3 GiB for that
    token table, before the first slab is folded. So beyond the result, nothing the size of the weight is ever
    held in float32, whatever the layout. Each slab rounds exactly as the whole would, since every element is
    computed alone.
    """
    rows = weight.shape[0] if weight.dim() else 1
    block_wise = scale.numel() > 1 and scale.dim() > 1
    if block_wise and rows % scale.shape[0]:
        # Expanded, such a scale never lines up with the rows; the multiply would refuse it without naming the layer.
        raise ValueError(
            f"{path}: a {tuple(scale.shape)} block-wise weight_scale does not tile the {rows} rows of its "
            f"{tuple(weight.shape)} weight; the checkpoint's quantization metadata appears to be malformed."
        )
    slab_elements = _FOLD_SLAB_ELEMENTS if slab_elements is None else slab_elements
    if weight.numel() <= slab_elements:
        return (weight.float() * expand_weight_scale(weight, scale, path)).to(dtype)
    step = max(1, slab_elements // (weight.numel() // rows))
    # A scalar or one entry per row: expanding it is a view, sliced per slab below.
    expanded = None if block_wise else expand_weight_scale(weight, scale, path)
    rows_per_scale_row = rows // scale.shape[0] if block_wise else 1
    out = torch.empty(weight.shape, dtype=dtype, device=weight.device)
    for start in range(0, rows, step):
        slab = slice(start, start + step)
        if expanded is None:
            # The scale rows this slab's rows read, one per weight row, widened along the other axes.
            index = torch.arange(start, min(start + step, rows), device=scale.device) // rows_per_scale_row
            slab_scale = expand_weight_scale(weight[slab], scale.index_select(0, index), path)
        else:
            slab_scale = expanded[slab] if expanded.dim() else expanded
        out[slab] = weight[slab].float() * slab_scale
    return out


def fold_transient_bytes(weight: Any, scale: Any, *, slab_elements: int | None = None) -> int:
    """The most :func:`dequantize_fp8_scaled` holds beside its result while folding ``scale`` into ``weight``.

    That is the float32 copy of the weight and the product, each over the whole weight or one slab of rows
    (`_fold_scale`), plus, for a block-wise scale, its widened copy over the same rows and, in slabs, the row index
    that picks each slab's scale rows. Exact in slabs; folded whole it is over by the result, which does not exist yet
    while the multiply holds its copies. Reads shapes only, so a loader can reserve for it from a header's ``meta``
    tensors before anything is read. ``scale`` is in the layout the fold receives, so a stored MXFP8 grid stands for
    its decoded one. The result, the stored weight and the scale itself are the caller's to count.
    """
    numel = weight.numel()
    rows = weight.shape[0] if weight.dim() else 1
    block_wise = scale.numel() > 1 and scale.dim() > 1
    index_bytes = 0
    max_slab_elements = _FOLD_SLAB_ELEMENTS if slab_elements is None else slab_elements
    if numel > max_slab_elements:
        columns = numel // rows
        slab_rows = min(rows, max(1, max_slab_elements // columns))
        numel = slab_rows * columns
        if block_wise:
            index_bytes = slab_rows * torch.int64.itemsize
    return numel * torch.float32.itemsize * (3 if block_wise else 2) + index_bytes


def attach_fp8_scales(
    model: torch.nn.Module,
    layers: Mapping[str, Fp8ScaledLayer],
    module_paths: Iterable[str] | None = None,
) -> int:
    """Register the recovered scales as buffers on the matching modules.

    ``CustomLinear`` looks for ``weight_scale`` / ``input_scale`` buffers and a
    ``_fp8_full_precision_matmul`` flag. The buffers are non-persistent: they must never end up in
    ``state_dict()`` output, or a re-save would produce a checkpoint that gets scaled twice.

    The producer's ``full_precision_matrix_mult`` markers are applied here rather than dropped at
    parse time, so the recovered metadata stays inspectable, and are suppressed when the user has
    turned the hints off (see :func:`full_precision_hints_respected`).

    Returns the number of modules that were annotated. A caller that expects *every* recovered
    layer to be annotated should check that count with :func:`warn_on_unattached_scales`.
    """
    wanted = set(module_paths) if module_paths is not None else None
    respect_hints = full_precision_hints_respected()
    count = 0
    for path, layer in layers.items():
        if wanted is not None and path not in wanted:
            continue
        try:
            module = model.get_submodule(path) if path else model
        except AttributeError:
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.dtype != FP8_DTYPE:
            continue
        module.register_buffer("weight_scale", layer.weight_scale.to(weight.device), persistent=False)
        if layer.input_scale is not None:
            module.register_buffer(
                "input_scale", layer.input_scale.to(device=weight.device, dtype=torch.float32), persistent=False
            )
            module._fp8_input_scale_validated = True
        module._fp8_full_precision_matmul = layer.full_precision_matmul and respect_hints
        count += 1
    return count


def warn_on_unattached_scales(logger: Logger, what: str, attached: int, layers: Mapping[str, Any]) -> None:
    """Complain when :func:`attach_fp8_scales` annotated fewer modules than there were layers.

    Every recovered layer should reach a module: :func:`split_fp8_scaled_layers` has already folded
    the ones that cannot stay quantized. A shortfall therefore means a scale went nowhere, and a
    weight is now off by ``1/weight_scale`` — visually a broken or washed-out generation, with
    nothing in the log to point at it. Loaders otherwise report ``attached`` as if it were the whole
    story, which reads as success.
    """
    missing = len(layers) - attached
    if missing > 0:
        logger.warning(
            f"{what}: {missing} of {len(layers)} scaled fp8 layer(s) did not receive their weight_scale. "
            "Those weights are quantized but unscaled, which will degrade output. This is a bug — "
            "please report the checkpoint."
        )


# ----------------------------------------------------------------------------------- runtime path

FP8_MAX = torch.finfo(FP8_DTYPE).max

# torch._scaled_mm requires every GEMM dimension to be a multiple of 16.
_MM_ALIGNMENT = 16

_fp8_mm_supported: dict[int, bool] = {}

# Devices whose probe could not be *carried out* (see `_probe_fp8_matmul`). Deliberately apart from
# the result cache above, because the two are read by callers with opposite needs. A load can afford
# to re-probe and must, or one transient OOM would disable fp8 for the rest of the process; a
# forward cannot, because `CustomLinear._can_use_fp8_matmul` asks once per quantized Linear per step
# and an unrecorded inconclusive answer means probing all of them, every step, forever. So the
# answer is recorded for the forward path and `should_keep_fp8_weights` drops it, which keeps the
# retry on the load where it belongs.
_fp8_mm_inconclusive: set[int] = set()

# fp8 compute quantizes the *activations* as well, so it changes numerics: an existing install would
# start producing different images at the same seed. It is therefore a global, default-off setting
# (`fp8_compute` in invokeai.yaml).
#
# It does not select Weight Storage. Loaders with the Weight Storage selector retain published scaled fp8 by the
# model's storage choice (Default keeps it, Dense decodes it), whatever this flag says, and the flag only decides
# whether those retained layers may run on the fp8 matmul. Loaders without the selector still tie retention to
# the flag through `should_keep_fp8_weights`: kept quantized without the fp8 matmul, a layer would halve VRAM but
# generate *slower* (the dequantize round trip costs more than it saves).
_fp8_matmul_override: bool | None = None


def set_fp8_matmul_enabled(enabled: bool | None) -> None:
    """Override the configured setting process-wide. Pass ``None`` to revert to the config value."""
    global _fp8_matmul_override
    _fp8_matmul_override = enabled


def is_fp8_matmul_enabled() -> bool:
    if _fp8_matmul_override is not None:
        return _fp8_matmul_override
    try:
        from invokeai.app.services.config.config_default import get_config

        return bool(get_config().fp8_compute)
    except Exception:
        # Backend code may run outside a configured app (scripts, tests). Default to the safe path.
        return False


_full_precision_hints_override: bool | None = None


def set_full_precision_hints_respected(respected: bool | None) -> None:
    """Override the configured setting process-wide. Pass ``None`` to revert to the config value."""
    global _full_precision_hints_override
    _full_precision_hints_override = respected


def full_precision_hints_respected() -> bool:
    """Whether ``full_precision_matrix_mult`` markers are obeyed.

    Honoring a marker means that layer dequantizes on every forward instead of using the fp8 tensor
    cores, and that is not cheap: on a checkpoint that marks the attention output, gate and FFN-down
    projections (a common choice) the marked layers can be ~40% of the quantized weights, and
    measurably erase most of the fp8_compute speedup. Whether that trade is worth it depends on how
    much the producer's flags actually buy in a given checkpoint, so it is a user-facing setting
    rather than a hard-coded policy.
    """
    if _full_precision_hints_override is not None:
        return _full_precision_hints_override
    try:
        from invokeai.app.services.config.config_default import get_config

        return bool(get_config().fp8_compute_full_precision_hints)
    except Exception:
        # Backend code may run outside a configured app (scripts, tests). Default to obeying them.
        return True


# Wordings torch uses when `_scaled_mm` is genuinely unavailable on the hardware, as opposed to
# having failed under load. Kept narrow on purpose: anything not matched here is treated as
# transient and re-probed, which is the safe direction (see `_probe_fp8_matmul`).
_UNSUPPORTED_MM_MARKERS = ("compute capability", "not supported", "no kernel image", "not implemented")


def _is_definitive_unsupported_error(exc: BaseException) -> bool:
    """Whether ``exc`` says the device cannot do fp8 matmul at all, rather than not right now."""
    message = str(exc).lower()
    return any(marker in message for marker in _UNSUPPORTED_MM_MARKERS)


def _probe_fp8_matmul(index: int) -> bool | None:
    """Run one minimal ``_scaled_mm`` on device ``index`` and report whether it worked.

    Asking the device is the only reliable test. ``get_device_capability`` reports the *gfx arch*
    on ROCm, not an SM version, so an RDNA3 card (gfx1100) answers ``(11, 0)`` and sails past a
    ``>= (8, 9)`` check — then every forward raises ``torch._scaled_mm is only supported on CUDA
    devices with compute capability >= 9.0 or 8.9, or ROCm MI300+``. The whole point of the
    capability gate is to *fall back* rather than raise mid-generation, so it must not itself be a
    guess. The probe is one 16x16 matmul, run once per device and cached.

    Returns ``None`` when the probe could not be *carried out* rather than having established that
    the operation is unsupported. The probe runs during a model load, i.e. under real VRAM pressure
    and alongside whatever else the driver is doing, and caching a momentary failure as "this GPU
    cannot do fp8" would disable the fp8 matmul for the rest of the process. Same reasoning as
    `_device_supports_fp8_storage`, which also refuses to cache a transient failure.

    A ``RuntimeError`` is therefore treated as inconclusive *unless* it names the support
    constraint. Listing the transient wordings instead would be the wrong way round: an OOM and a
    cuBLAS workspace failure are only two of the ways a loaded machine can fail this call, and every
    wording not on such a list would be cached as permanent. The definitive answer has one stable
    shape — torch says the op needs a given compute capability — so match that and treat the open
    set as inconclusive.

    An inconclusive answer costs one 16x16 matmul on the next load; a wrongly cached one costs the
    fp8 path for the lifetime of the process.
    """
    try:
        device = torch.device("cuda", index)
        # Column-major right operand, i.e. exactly the layout `scaled_mm_linear` feeds it.
        lhs = torch.zeros((_MM_ALIGNMENT, _MM_ALIGNMENT), device=device, dtype=FP8_DTYPE)
        rhs = torch.zeros((_MM_ALIGNMENT, _MM_ALIGNMENT), device=device, dtype=FP8_DTYPE).t()
        scale = torch.ones((1, 1), device=device, dtype=torch.float32)
        torch._scaled_mm(lhs, rhs, scale, scale, out_dtype=torch.bfloat16)
    except torch.OutOfMemoryError:
        return None
    except RuntimeError as e:
        return False if _is_definitive_unsupported_error(e) else None
    except Exception:
        # Not a RuntimeError: a missing op or a rejected dtype, i.e. structural rather than
        # situational. Those do not become true on a less busy machine.
        return False
    return True


def device_supports_fp8_matmul(device: torch.device) -> bool:
    """Whether ``torch._scaled_mm`` can run on this device (Ada/SM 8.9 and newer, or MI300+)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    cached = _fp8_mm_supported.get(index)
    if cached is not None:
        return cached
    if index in _fp8_mm_inconclusive:
        # A probe already failed to answer for this device and nothing has started a new load since.
        # Re-running it here would run it on every quantized Linear of every step.
        return False
    # The capability check is only a cheap pre-filter that spares older CUDA cards the probe;
    # it is deliberately not trusted on its own (see `_probe_fp8_matmul`).
    if not (torch.version.hip is not None or torch.cuda.get_device_capability(index) >= (8, 9)):
        _fp8_mm_supported[index] = False
        return False
    probed = _probe_fp8_matmul(index)
    if probed is None:
        # Inconclusive: answer conservatively, and record *that* rather than the verdict, so the next
        # load re-probes while the forwards in between stay cheap.
        _fp8_mm_inconclusive.add(index)
        return False
    _fp8_mm_supported[index] = probed
    return probed


def forget_inconclusive_fp8_matmul_probe(device: torch.device) -> None:
    """Let the next support check re-probe a device whose probe could not be carried out.

    Called at the head of a load. A probe that failed for want of VRAM, or during a driver hiccup,
    must not outlive the load it happened on -- but it also must not be retried from the forward
    path. This is the boundary between the two.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return
    index = device.index if device.index is not None else torch.cuda.current_device()
    _fp8_mm_inconclusive.discard(index)


def reset_fp8_matmul_support_cache() -> None:
    """Forget the probed per-device support. For tests; the answer cannot change at runtime."""
    _fp8_mm_supported.clear()
    _fp8_mm_inconclusive.clear()


def should_keep_fp8_weights(device: torch.device) -> bool:
    """Whether fp8 weights in a checkpoint should survive the load instead of being dequantized.

    Only true when the fp8 matmul is both enabled and usable, because keeping weights quantized
    without it is the worst of both worlds: the same VRAM as fp8 but a dequantize round trip on
    every forward (measured slower than plain bf16).

    This is the load path's only way in, so it is where an inconclusive probe is given another go.
    """
    if not is_fp8_matmul_enabled():
        return False
    forget_inconclusive_fp8_matmul_probe(device)
    return device_supports_fp8_matmul(device)


def _is_fp8_matmul_weight(key: str, tensor: Any, model: torch.nn.Module | None) -> bool:
    """Whether this state-dict entry is a weight `scaled_mm_linear` can actually consume.

    Only the ``.weight`` of an ``nn.Linear`` qualifies. This matters because checkpoints exist that
    quantize *everything* — biases, norm weights, even learned pad tokens. Keeping those in fp8 does
    not save anything worth having and actively breaks inference: an fp8 norm or pad token flows
    into the activations, and the next Linear then receives an fp8 *input*, which dies in
    ``x.abs()`` with ``"abs_cuda" not implemented for 'Float8_e4m3fn'``. Observed on a Z-Image
    checkpoint where 243 of 453 fp8 tensors were 1-D.
    """
    if not key.endswith(".weight") or getattr(tensor, "dim", None) is None or tensor.dim() < 2:
        return False
    if model is None:
        # No model to resolve against: the 2-D + `.weight` shape test above is the safe subset.
        return True
    try:
        module = model.get_submodule(key[: -len(".weight")])
    except AttributeError:
        return False
    return isinstance(module, torch.nn.Linear)


def can_stay_quantized(
    key: str,
    tensor: Any,
    model: torch.nn.Module | None,
    skip_patterns: Iterable[str] = (),
) -> bool:
    """Whether this state-dict entry may be left in fp8 by :func:`cast_state_dict`.

    Single source of truth for that decision: the loaders reserve RAM against it
    (:func:`predict_cast_state_dict_size`) and decide which scaled layers survive with it
    (:func:`split_fp8_scaled_layers`), so the three must never drift apart.

    Only ``float8_e4m3fn`` qualifies. ``float8_e5m2`` is always cast because
    :func:`scaled_mm_linear` cannot use it as the weight operand on Ada, so keeping it quantized
    would buy VRAM at the cost of a per-forward dequantize.

    ``skip_patterns`` are substrings of the state-dict key whose weights must be dequantized even
    when the rest stays fp8. Pass the model's ``_skip_layerwise_casting_patterns``: diffusers uses
    it to mark precision-sensitive modules, and some of them *read their own weight's dtype and cast
    their activations to it*. Z-Image's ``TimestepEmbedder.forward`` does exactly that
    (``t_freq.to(self.mlp[0].weight.dtype)``), so leaving its weight in fp8 hands the next Linear an
    fp8 activation and the forward dies in ``x.abs()`` with
    ``"abs_cuda" not implemented for 'Float8_e4m3fn'``.
    """
    return (
        getattr(tensor, "dtype", None) is FP8_DTYPE
        and _is_fp8_matmul_weight(key, tensor, model)
        and not any(pattern in key for pattern in skip_patterns)
    )


def scaled_layer_for(key: Any, scaled_layers: Mapping[str, "Fp8ScaledLayer"] | None) -> "Fp8ScaledLayer | None":
    """The recovered scale for the module whose ``.weight`` this key is, if there is one."""
    if not scaled_layers or not isinstance(key, str) or not key.endswith(".weight"):
        return None
    return scaled_layers.get(key[: -len(".weight")])


def survives_split_and_cast(
    key: str,
    tensor: Any,
    model: torch.nn.Module | None,
    skip_patterns: Iterable[str] = (),
    layer: "Fp8ScaledLayer | None" = None,
) -> bool:
    """Whether this entry is *still* fp8 after both :func:`split_fp8_scaled_layers` and
    :func:`cast_state_dict` have run over it.

    :func:`can_stay_quantized` answers only for the cast. The split applies one filter more — a
    scale layout :func:`scaled_mm_linear` cannot use — so a block-wise-scaled 2-D Linear weight
    passes ``can_stay_quantized`` and is nonetheless widened to ``dtype``. Predicting RAM with the
    weaker predicate therefore charges 1 byte/element for a tensor that ends up at 2, and the loaders
    reserve half of what they need. This is the predicate both the split and the prediction use, so
    the two cannot drift.

    ``layer`` is None for a raw fp8 weight (no ``weight_scale`` at all); there is no layout to
    reject, and the tensor-core path takes it with unit scaling.
    """
    if not can_stay_quantized(key, tensor, model, skip_patterns):
        return False
    return layer is None or is_matmul_usable_scale(tensor, layer.weight_scale)


def is_castable_float(tensor: Any) -> bool:
    """Whether ``tensor`` is a floating-point payload that may be cast to the compute dtype.

    Public because the int8 path's own cast (``int8_convrot.cast_unquantized``) owes the state dict
    the same guarantee and must not carry a second copy of this predicate: the two casts differ in
    which *quantized* payloads they pin, never in what counts as a float.
    """
    is_floating_point = getattr(tensor, "is_floating_point", None)
    if not callable(is_floating_point):
        return False
    try:
        return bool(is_floating_point())
    except Exception:
        return False


def cast_state_dict(
    sd: dict[str, Any],
    dtype: torch.dtype,
    *,
    keep_fp8: bool,
    model: torch.nn.Module | None = None,
    skip_patterns: Iterable[str] = (),
) -> int:
    """Cast every tensor in ``sd`` to ``dtype`` in place, optionally leaving fp8 weights quantized.

    Loaders historically cast the whole state dict unconditionally, which silently dequantizes a
    checkpoint that ships raw fp8 weights (fp8 tensors with no ``weight_scale`` alongside them) —
    the VRAM saving and the tensor cores are both thrown away before the model is ever built.

    A *scaled* fp8 weight must never reach this function still carrying an unapplied scale: the
    plain ``tensor.to(dtype)`` below drops the scale silently, leaving the weight off by
    ``1/weight_scale``. Run :func:`split_fp8_scaled_layers` first — it folds the scale into exactly
    those layers this function would cast.

    Returns the number of tensors left in fp8.
    """
    patterns = tuple(skip_patterns)
    kept = 0
    for key in sd:
        tensor = sd[key]
        if keep_fp8 and can_stay_quantized(key, tensor, model, patterns):
            kept += 1
            continue
        if not is_castable_float(tensor):
            # Integer payloads (embedding indices, packed buffers) are not weights and must keep
            # their dtype. Loaders used to guard this themselves; centralizing it here means a
            # loader that switches to `cast_state_dict` does not silently lose the guard.
            continue
        sd[key] = tensor.to(dtype)
    return kept


def predict_cast_state_dict_size(
    sd: Mapping[str, Any],
    dtype: torch.dtype,
    *,
    keep_fp8: bool,
    model: torch.nn.Module | None = None,
    skip_patterns: Iterable[str] = (),
    scaled_layers: Mapping[str, Fp8ScaledLayer] | None = None,
) -> int:
    """Bytes the state dict will occupy once the split and :func:`cast_state_dict` have run over it.

    Loaders call this to size their cache reservation. Charging 1 byte/element for every
    fp8 tensor is wrong in the direction that hurts: only 2-D ``nn.Linear`` weights outside the skip
    patterns stay quantized, and everything else — biases, norms, learned pad tokens, the
    deliberately-dequantized precision-sensitive Linears — lands at ``dtype.itemsize``. On a
    checkpoint that quantized all 453 of its tensors that under-count is most of the difference.

    ``scaled_layers`` is the mapping the caller is about to hand :func:`split_fp8_scaled_layers`.
    Pass it: the reservation is made *before* the split (so the split's own fp32 transient lands on
    a reserved cache), and the split widens every layer whose scale layout ``scaled_mm`` cannot
    apply. Without the mapping those layers are predicted at 1 byte/element and arrive at 2 — on a
    block-wise-scaled checkpoint that is the entire quantized-Linear set.
    """
    patterns = tuple(skip_patterns)
    total = 0
    for key, tensor in sd.items():
        stays = keep_fp8 and survives_split_and_cast(key, tensor, model, patterns, scaled_layer_for(key, scaled_layers))
        if stays or not is_castable_float(tensor):
            total += tensor.nelement() * tensor.element_size()
        else:
            total += tensor.nelement() * dtype.itemsize
    return total


def split_fp8_scaled_layers(
    sd: dict[str, Any],
    layers: Mapping[str, Fp8ScaledLayer],
    dtype: torch.dtype,
    *,
    model: torch.nn.Module | None = None,
    skip_patterns: Iterable[str] = (),
) -> dict[str, Fp8ScaledLayer]:
    """Dequantize the scaled layers that cannot stay quantized; return the ones that can.

    Every filter that keeps a weight *out* of fp8 — a skip pattern, a weight that is not a 2-D
    ``nn.Linear.weight`` — is a filter that would otherwise let :func:`cast_state_dict` do a plain
    ``.to(dtype)`` on a scaled weight, i.e. drop its ``weight_scale`` and leave the weight off by
    ``1/weight_scale``. :func:`attach_fp8_scales` cannot repair that afterwards: it skips any module
    whose weight is no longer fp8, so the scale is lost for good. Krea-2 hits this on ordinary
    ComfyUI exports, where ``time_embed.linear_1/linear_2`` are quantized like any other Linear and
    match the model's ``time_embed`` skip pattern.

    So the filters are applied here instead, *before* the cast, and the affected layers go through
    :func:`dequantize_fp8_scaled`, which applies the scale properly. They are then dropped from the
    returned mapping — they are no longer fp8, so there is nothing left to attach.

    A scale layout :func:`scaled_mm_linear` cannot apply — block-wise, or a vector that does not
    match the weight's row count — is dequantized here too. Left quantized it would fail inside the
    kernel mid-generation instead. That filter lives here rather than in :func:`can_stay_quantized`
    because it needs the recovered scale, which the cast never sees. The RAM prediction runs
    *before* this function, so it has to account for the same widening — it does, via the shared
    :func:`survives_split_and_cast`, provided the caller passes it ``scaled_layers``.

    ``float8_e5m2`` layers land here by way of :func:`can_stay_quantized`, which admits only
    ``float8_e4m3fn`` — they are dequantized *with* their scale applied rather than losing it.
    """
    patterns = tuple(skip_patterns)
    usable: dict[str, Fp8ScaledLayer] = {}
    unusable: dict[str, Fp8ScaledLayer] = {}
    for path, layer in layers.items():
        key = f"{path}.weight"
        tensor = sd.get(key)
        if tensor is not None and survives_split_and_cast(key, tensor, model, patterns, layer):
            usable[path] = layer
        else:
            unusable[path] = layer
    if unusable:
        dequantize_fp8_scaled(sd, unusable, dtype)
    return usable


def count_fp8_weights(model: torch.nn.Module) -> int:
    """Number of parameters already stored as ``float8_e4m3fn``.

    Used to tell a checkpoint that arrived quantized apart from one this loader is about to
    quantize itself — the two must not both happen (see `ModelLoader._apply_fp8_layerwise_casting`).
    """
    return sum(1 for p in model.parameters() if p.dtype is FP8_DTYPE)


def dequantize_weight(weight: torch.Tensor, weight_scale: torch.Tensor | None, dtype: torch.dtype) -> torch.Tensor:
    """Cast an fp8 weight up to ``dtype``, applying its scale if it has one.

    Used by the fallback path. Casting *without* the scale - which is what a plain ``.to(dtype)``
    does - silently produces a wrongly-scaled weight, so every dequantization of a scaled fp8
    weight must go through here.
    """
    out = weight.to(dtype)
    if weight_scale is None:
        return out
    # Refuse an MX grid here, before the cast. `expand_weight_scale` makes the same check, but it
    # keys on the scale's dtype, and casting to the compute dtype is exactly what erases that
    # evidence — so the guard below would be unreachable on this path and an undecoded exponent
    # byte would be multiplied in as a linear factor (~127x, and paired with the wrong rows).
    reject_undecoded_mx_scale("<weight_scale>", weight_scale)
    scale = weight_scale.to(device=out.device, dtype=dtype)
    return out * expand_weight_scale(out, scale)


def dequantize_generated_fp8_weight(
    weight: torch.Tensor, weight_scale: torch.Tensor | None, dtype: torch.dtype
) -> torch.Tensor:
    """Decode loader-generated tensorwise FP8 in bounded FP32 slabs with one final cast."""
    if weight.dtype is not FP8_DTYPE:
        raise ValueError("A generated scaled fp8 weight must remain in float8_e4m3fn storage.")
    if weight_scale is None or weight_scale.dtype is not torch.float32 or weight_scale.numel() != 1:
        raise ValueError("A generated scaled fp8 weight requires its FP32 scalar weight_scale buffer.")
    return _fold_scale(
        weight,
        weight_scale.to(device=weight.device),
        dtype,
        "<generated fp8>",
        slab_elements=generated_fp8_decode_slab_elements(weight.device),
    )


def _fp8_activation_codes(
    input: torch.Tensor, input_scale: torch.Tensor | None, *, input_scale_validated: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize activations in float32 using bounded chunks, then convert only clamped values to fp8."""
    with torch.autocast(device_type=input.device.type, enabled=False):
        rows, columns = input.shape
        chunk_elements = fp8_activation_chunk_elements(input.device)
        chunk_columns = min(columns, chunk_elements)
        chunk_rows = max(1, chunk_elements // chunk_columns)

        def slices():
            for row_start in range(0, rows, chunk_rows):
                row_end = min(row_start + chunk_rows, rows)
                for column_start in range(0, columns, chunk_columns):
                    column_end = min(column_start + chunk_columns, columns)
                    yield slice(row_start, row_end), slice(column_start, column_end)

        codes = torch.empty(input.shape, device=input.device, dtype=FP8_DTYPE)
        if input_scale is None:
            peak = torch.zeros((), device=input.device, dtype=torch.float32)
            for row_slice, column_slice in slices():
                chunk = input[row_slice, column_slice].float()
                peak = torch.maximum(peak, chunk.abs().amax())
            scale = peak.clamp(min=1e-12).div(FP8_MAX).reshape(1, 1)
        else:
            if input_scale.numel() != 1:
                raise ValueError("A calibrated fp8 activation scale must be a scalar.")
            if not input_scale_validated:
                cpu_scale = input_scale.detach().float().cpu()
                if not torch.isfinite(cpu_scale).all() or cpu_scale.item() <= 0:
                    raise ValueError("A calibrated fp8 activation scale must be positive and finite.")
            scale = input_scale.to(device=input.device, dtype=torch.float32).reshape(1, 1)
        for row_slice, column_slice in slices():
            chunk = input[row_slice, column_slice].float()
            codes[row_slice, column_slice] = (chunk / scale).clamp(-FP8_MAX, FP8_MAX).to(FP8_DTYPE)
    return codes, scale


def scaled_mm_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
    bias: torch.Tensor | None = None,
    input_scale: torch.Tensor | None = None,
    *,
    input_scale_validated: bool = False,
) -> torch.Tensor:
    """``F.linear`` executed on the fp8 tensor cores via ``torch._scaled_mm``.

    ``weight`` stays float8 and is never materialized in a wider dtype - that is where both the
    VRAM and the speed come from.

    Scaling notes:
    - The activation scale is per-tensor. Ada rejects per-row activation scaling outright, and
      a static ``input_scale`` from the checkpoint is used when available (calibrated, and it saves
      the per-forward ``amax`` reduction).
    - A per-output-channel weight scale cannot be handed to ``_scaled_mm`` on Ada either, but it is
      separable: scaling row ``j`` of the weight scales output column ``j``, so it is applied to the
      result instead. Per-tensor scales go straight into the kernel.
    """
    orig_shape = input.shape
    x = input.reshape(-1, orig_shape[-1])

    # The transpose must be produced here rather than cached: a stored transposed view stops being a
    # view the moment the tensor is moved between devices (which partial loading does constantly),
    # silently doubling the weight memory.
    weight_t = weight.t()

    pad = (-x.shape[0]) % _MM_ALIGNMENT
    if pad:
        x = torch.nn.functional.pad(x, (0, 0, 0, pad))

    x_fp8, x_scale = _fp8_activation_codes(x, input_scale, input_scale_validated=input_scale_validated)

    per_tensor = weight_scale is not None and weight_scale.numel() == 1
    if per_tensor:
        w_scale = weight_scale.to(device=x.device, dtype=torch.float32).reshape(1, 1)
    else:
        w_scale = torch.ones(1, 1, device=x.device, dtype=torch.float32)

    out = torch._scaled_mm(x_fp8.contiguous(), weight_t, x_scale, w_scale, out_dtype=input.dtype)

    if pad:
        out = out[: x.shape[0] - pad]
    if weight_scale is not None and not per_tensor:
        out = out * weight_scale.to(device=out.device, dtype=out.dtype).reshape(1, -1)

    out = out.reshape(*orig_shape[:-1], weight.shape[0])
    if bias is not None:
        out = out + bias.to(dtype=out.dtype)
    return out
