"""What identification and the loaders agree on about Kandinsky ImageSR transformer configs and files.

The quantized single files (GGUF, INT8 ConvRot) hold the transformer only, under the state-dict names of the
Diffusers folder, and carry its `config.json` as JSON under `TRANSFORMER_CONFIG_KEY`: in the GGUF fields, beside
`general.architecture == GGUF_ARCHITECTURE`, and in the safetensors metadata. That config is the only source of the
model's shape, so both sides build the transformer from it and hold the file to that model's state dict.

The FP8 single file is another layout, the one of the ComfyUI-Kandinsky-Image-SR-2-0 nodes' file: it carries its
config under `TABLE_LAYOUT_CONFIG_KEY` and holds each block's modulation as one table of all nine (shift, scale, gate) rows per timestep, with the output
modulation baked as well. `transformer_config_from_table_layout` and `translate_table_layout` turn it into the
transformer's own config and tensor names.

A config is checked in full before anything is built from it, so that one which would only fail inside the forward,
or one that would take long to build (a few bytes can declare a million blocks), is refused with its reason.
"""

import inspect
import json
import re
from collections.abc import Iterable, Mapping
from numbers import Real
from typing import Any

import accelerate
import torch

from invokeai.backend.kandinsky_image_sr.sampling import LATENT_CHANNELS, LATENT_SIZE
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.quantization.int8_convrot import (
    ConvrotLayout,
    check_int8_layer_layout,
    check_int8_rotation_width,
    check_int8_scale_layout,
    marker_layout,
)

GGUF_ARCHITECTURE = "kandinsky-imagesr"
TRANSFORMER_CONFIG_KEY = f"{GGUF_ARCHITECTURE}.transformer_config"
TABLE_LAYOUT_CONFIG_KEY = "kandinsky_image_sr_config"
TABLE_LAYOUT_QUANTIZATION = "float8_e4m3fn"

_CONFIG_FIELDS = frozenset(inspect.signature(KandinskyImageSRBakedTransformer3DModel.__init__).parameters) - {"self"}
_POSITIVE_INT_FIELDS = (
    "in_visual_dim",
    "out_visual_dim",
    "time_dim",
    "model_dim",
    "ff_dim",
    "num_visual_blocks",
    "baked_latent_size",
)
# `Kandinsky5RoPE3D` tabulates this many positions per axis.
_ROPE_POSITIONS = 128
_BLOCK_KEY = re.compile(r"visual_transformer_blocks\.(\d+)\.")
_TABLE_LAYOUT_MODULATION = re.compile(r"(visual_transformer_blocks\.\d+)\.visual_modulation\.table")
# The output modulation is baked only by the table layout, which says so itself: no `config.json` or embedded config
# may, as `from_pretrained` would then load a model with an empty output table without failing.
_FILE_CONFIG_FIELDS = _CONFIG_FIELDS - {"baked_out_modulation"}


def transformer_config(raw: Mapping[str, Any], *, baked_out_modulation: bool = False) -> dict[str, Any]:
    """A transformer config (a `config.json`, or the JSON a quantized file embeds) as constructor arguments.

    Every field but `baked_out_modulation` has to be present: the constructor's defaults are the reference's, which
    describe a model no release ships, so a missing field would build the wrong one rather than fail. That one is not
    a field of the file's config (it is unknown there) but the caller's say, true only for the table layout. Diffusers'
    `_`-prefixed bookkeeping is dropped, except `_use_default_values`, which is refused: diffusers would build the
    fields it names from defaults.

    Raises:
        ValueError: A field is missing or unknown, a value has the wrong type or shape, or the values describe a model
            the baked forward cannot run.
    """
    if raw.get("_use_default_values"):
        # diffusers builds the fields it names from the constructor's defaults, whatever the file says.
        raise ValueError(f"_use_default_values names {raw['_use_default_values']}, which diffusers would not read")
    config = {key: value for key, value in raw.items() if not key.startswith("_")}
    quantization = config.get("quantization_config")
    if quantization is not None:
        method = quantization.get("quant_method") if isinstance(quantization, Mapping) else None
        raise ValueError(
            f"the transformer is quantized with diffusers' {method or 'unknown'} quantization, which is not supported. "
            "Install the bf16 folder, the GGUF or the INT8 ConvRot build instead."
        )
    missing = sorted(_FILE_CONFIG_FIELDS - config.keys())
    unknown = sorted(config.keys() - _FILE_CONFIG_FIELDS)
    if missing or unknown:
        raise ValueError(f"not a Kandinsky ImageSR transformer config (missing {missing}, unknown {unknown})")
    config["baked_out_modulation"] = baked_out_modulation

    for name in _POSITIVE_INT_FIELDS:
        _positive_int(config[name], name)
    _, patch_h, patch_w = _positive_ints(config["patch_size"], "patch_size", 3)
    if config["patch_size"][0] != 1:
        raise ValueError(f"patch_size {config['patch_size']} does not patch a single frame")
    axes_dims = _positive_ints(config["axes_dims"], "axes_dims", 3)
    if any(dim % 2 for dim in axes_dims):
        raise ValueError(f"axes_dims {axes_dims} must be even, one RoPE pair per two channels")
    if config["model_dim"] % sum(axes_dims):
        raise ValueError(f"model_dim {config['model_dim']} is not a whole number of {sum(axes_dims)}-wide heads")
    if config["in_visual_dim"] != config["out_visual_dim"]:
        raise ValueError("in_visual_dim and out_visual_dim differ; the prediction corrects the latent it was given")
    if config["in_visual_dim"] != LATENT_CHANNELS:
        raise ValueError(f"in_visual_dim {config['in_visual_dim']} is not the FLUX.1 VAE's {LATENT_CHANNELS} channels")
    latent = config["baked_latent_size"]
    if latent != LATENT_SIZE:
        raise ValueError(f"baked_latent_size {latent} is not the {LATENT_SIZE} of a tile's FLUX.1 latent")
    if latent % patch_h or latent % patch_w or max(latent // patch_h, latent // patch_w) > _ROPE_POSITIONS:
        raise ValueError(f"a {latent}x{latent} latent does not divide into at most {_ROPE_POSITIONS} patches per side")
    timesteps = config["baked_timesteps"]
    if (
        not isinstance(timesteps, list)
        or not timesteps
        or not all(isinstance(t, Real) and not isinstance(t, bool) and 0 < t < 1 for t in timesteps)
    ):
        raise ValueError("baked_timesteps must be a non-empty list of flow timesteps in (0, 1)")
    if config["baked_visual_modulation"] is not True:
        raise ValueError("the transformer is not baked (baked_visual_modulation is not true); only baked releases load")
    if config["visual_cond"] is not False:
        raise ValueError("visual_cond must be false")
    if config["attention_type"] != "regular":
        raise ValueError(f"attention_type {config['attention_type']!r} is not supported, only 'regular'")
    return config


def transformer_config_from_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The transformer config a quantized single file embeds under `TRANSFORMER_CONFIG_KEY`.

    Raises:
        ValueError: The file embeds none, or not a valid one.
    """
    return transformer_config(_embedded_json(metadata, TRANSFORMER_CONFIG_KEY))


def is_table_layout(metadata: Mapping[str, Any]) -> bool:
    """Whether a safetensors file's metadata says it is in the table layout (`TABLE_LAYOUT_CONFIG_KEY`)."""
    return TABLE_LAYOUT_CONFIG_KEY in metadata


def transformer_config_from_table_layout(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The transformer config of a table-layout file, from the JSON it embeds under `TABLE_LAYOUT_CONFIG_KEY`.

    The layout names its baking `baked_modulation` and its quantization `weight_quantization`; the transformer reads
    both as baked block and output modulation, and takes the quantization from the tensors.

    Raises:
        ValueError: The file embeds none, or not a valid one; it is not baked (a build that computes its modulation at
            run time, such as the bf16 sibling of the FP8 file); or it is quantized other than as float8_e4m3fn.
    """
    raw = _embedded_json(metadata, TABLE_LAYOUT_CONFIG_KEY)
    if raw.get("baked_modulation") is not True:
        raise ValueError(
            "this build computes its modulation at run time (baked_modulation is not true), which InvokeAI cannot "
            "run. Install the FP8 file with baked modulation (kandinsky_image_sr_2.0_fp8.safetensors), the "
            "kandinskylab/Kandinsky-ImageSR-2.0 folder, or its GGUF or INT8 ConvRot build instead."
        )
    quantization = raw.get("weight_quantization", TABLE_LAYOUT_QUANTIZATION)
    if quantization != TABLE_LAYOUT_QUANTIZATION:
        raise ValueError(f"weight_quantization {quantization!r} is not supported, only {TABLE_LAYOUT_QUANTIZATION!r}")
    config = {key: value for key, value in raw.items() if key not in ("baked_modulation", "weight_quantization")}
    config["baked_visual_modulation"] = True
    return transformer_config(config, baked_out_modulation=True)


def translate_table_layout(state_dict: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """The tensors of a table-layout file under the transformer's names, as a new dict of the same tensors.

    Each block's `visual_modulation.table` holds, per timestep, the self-attention, cross-attention and feed-forward
    (shift, scale, gate) rows in that order. The transformer's `visual_modulation_table` keeps the first and the last
    third: its cross-attention is the baked `xattn_bias_table`. Works on the meta tensors identification reads from the
    header as on real ones.

    Raises:
        ValueError: A table is not three `model_dim`-wide thirds per timestep, or a block holds both names.
    """
    width = 9 * config["model_dim"]
    translated: dict[str, Any] = {}
    for key, tensor in state_dict.items():
        match = _TABLE_LAYOUT_MODULATION.fullmatch(key) if isinstance(key, str) else None
        if match is None:
            translated[key] = tensor
            continue
        if tensor.dim() != 2 or tensor.shape[-1] != width:
            raise ValueError(f"{key!r} is {tuple(tensor.shape)}, not one {width}-wide row (9 x model_dim) per timestep")
        self_attention, _, feed_forward = tensor.chunk(3, dim=-1)
        translated[f"{match.group(1)}.visual_modulation_table"] = torch.cat((self_attention, feed_forward), dim=-1)
    if len(translated) != len(state_dict):
        raise ValueError("a block holds its modulation under both the table layout's name and the transformer's")
    return translated


def _embedded_json(metadata: Mapping[str, Any], key: str) -> dict[str, Any]:
    raw = metadata.get(key)
    if not isinstance(raw, str):
        raise ValueError(f"the file carries no {key} entry")
    try:
        parsed = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"its {key} entry is not JSON ({e})") from None
    if not isinstance(parsed, dict):
        raise ValueError(f"its {key} entry is not a JSON object")
    return parsed


def check_marked_layer(
    path: str, marker: Mapping[str, Any], weight: torch.Tensor, scale: torch.Tensor
) -> ConvrotLayout:
    """Refuse a marked layer the loader cannot decode, by the rules it decodes by: int8 codes, and for a 2-D weight a
    scale and a rotation that fit it. A weight of another rank is not a Linear, so the loader dequantizes it instead of
    installing a linear: only a per-tensor or per-channel scale, and no rotation or int4 packing, fit that.

    Only shapes and dtypes are read, so identification can ask it of header tensors.

    Raises:
        ValueError: The layer cannot be decoded.
    """
    if weight.dtype is not torch.int8:
        # A repack that stored the weight dense but left its marker would be multiplied by a scale it no longer needs.
        raise ValueError(f"'{path}' is marked {marker.get('format')} but its weight is {weight.dtype}, not int8.")
    if weight.dim() == 2:
        layout = check_int8_layer_layout(path, marker, weight, scale)
        check_int8_rotation_width(path, layout, weight)
        return layout
    check_int8_scale_layout(path, weight, scale)
    layout = marker_layout(marker)
    if layout.convrot or layout.packed_int4:
        raise ValueError(
            f"'{path}' is marked {'convrot' if layout.convrot else 'packed int4'} but its weight is "
            f"{tuple(weight.shape)}, not 2-D."
        )
    return layout


def keeps_float32(state_dict_key: str) -> bool:
    """Whether the weight or table under `state_dict_key` is held in float32, by diffusers' `_keep_in_fp32_modules`
    rule: a module path component names one of the class's entries."""
    keep = KandinskyImageSRBakedTransformer3DModel._keep_in_fp32_modules
    return any(part in keep for part in state_dict_key.split("."))


def expected_state_dict_shapes(config: Mapping[str, Any], file_keys: Iterable[Any]) -> dict[str, tuple[int, ...]]:
    """The state-dict keys and shapes of the transformer `config` (from `transformer_config`) describes, built on the
    meta device once the file's tensor names (`file_keys`) hold as many blocks as it declares.

    Raises:
        ValueError: The file holds another number of blocks, or no transformer can be built from the config.
    """
    raise_for_block_count(config, file_keys)
    try:
        with torch.device("meta"):
            model = KandinskyImageSRBakedTransformer3DModel.from_config(dict(config))
    except Exception as e:
        # A width no tensor can have raises torch's own `RuntimeError` or `TypeError`. Only the first line: torch can
        # append a C++ stack trace.
        reason = str(e).partition("\n")[0]
        raise ValueError(f"its config does not build the transformer ({reason})") from None
    return {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}


def build_empty_transformer(
    config: Mapping[str, Any], file_keys: Iterable[Any]
) -> KandinskyImageSRBakedTransformer3DModel:
    """The transformer `config` (from `transformer_config`) describes, with its weights on the meta device for
    `load_state_dict(assign=True)`, once the file's tensor names (`file_keys`) hold as many blocks as it declares.

    Buffers are built for real: the RoPE frequencies are non-persistent and exist nowhere but here.

    Raises:
        ValueError: The file holds another number of blocks.
    """
    raise_for_block_count(config, file_keys)
    with accelerate.init_empty_weights(include_buffers=False):
        return KandinskyImageSRBakedTransformer3DModel.from_config(dict(config))


def raise_for_block_count(config: Mapping[str, Any], file_keys: Iterable[Any]) -> None:
    """Refuse a config whose block count the file does not hold, before a model of that many blocks is built.

    Raises:
        ValueError: The tensor names (`file_keys`) hold other blocks than 0 .. `num_visual_blocks` - 1.
    """
    indices = {int(match.group(1)) for key in file_keys if isinstance(key, str) and (match := _BLOCK_KEY.match(key))}
    declared = config["num_visual_blocks"]
    # Distinct non-negative indices, as many as declared and the largest one less: exactly 0 .. declared - 1.
    if len(indices) != declared or max(indices, default=-1) != declared - 1:
        raise ValueError(f"its config declares {declared} blocks, but the file holds {len(indices)}")


def _positive_int(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _positive_ints(value: Any, name: str, length: int) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must hold {length} integers, got {value!r}")
    return tuple(_positive_int(item, name) for item in value)
