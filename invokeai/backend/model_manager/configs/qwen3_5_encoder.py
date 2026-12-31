"""Identification of Qwen3.5 text encoders (single-file safetensors and GGUF).

Qwen3.5 is a family of its own -- Gated DeltaNet linear attention interleaved with gated full
attention -- so it cannot share `ModelType.Qwen3Encoder` even where widths coincide: the Qwen3.5 4B
and the Qwen3 4B are both 2560 wide, the Qwen3.5 9B and the Qwen3 8B both 4096. `linear_attn` keys
are what tell them apart, and the Qwen3 and Qwen3-VL configs reject them for the same reason this
one requires them.
"""

from collections.abc import Container
from pathlib import Path
from typing import Any, Literal, Optional, Self

import torch
from pydantic import Field

from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Config_Base, ModelRole
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    raise_for_override_fields,
    raise_if_not_file,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, read_safetensors_header
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, Qwen35VariantType
from invokeai.backend.quantization.fp8_scaled import (
    FP8_WEIGHT_DTYPES,
    WEIGHT_SCALE_SUFFIXES,
    is_scale_metadata_key,
    parse_quantization_metadata,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.gguf.loaders import gguf_tensor_bytes
from invokeai.backend.quantization.int8_convrot import INT8_TENSORWISE_FORMAT, read_comfy_quant_markers
from invokeai.backend.quantization.nvfp4 import WEIGHT_SCALE_2_SUFFIX, find_nvfp4_layers
from invokeai.backend.qwen3_5.qwen3_5_vl import QWEN3_5_VL_LANGUAGE_MODEL_PREFIX, QWEN3_5_VL_VARIANTS

#: Where a Qwen3.5 language model's `layers.` and `embed_tokens.` sit: bare (ComfyUI text-encoder
#: exports, Anima-3.8B's `qwen35_4b.safetensors`), under a causal LM's `model.`, under the
#: multimodal checkpoint's `model.language_model.`, or under the `language_model.` of a transformers
#: `Qwen3_5Model` save (MOSS-Image's `text_encoder/` and its ComfyUI export, beside a `visual.*` tower).
QWEN3_5_KEY_PREFIXES = ("", "model.", "model.language_model.", "language_model.")

_QWEN3_5_HIDDEN_SIZES = {2560: Qwen35VariantType.Qwen35_4B, 4096: Qwen35VariantType.Qwen35_9B}

_QWEN3_5_4B_LAST_LAYER = 31

#: The variants read after the final norm (MOSS-Image's 9B), so a checkpoint of one must be whole:
#: every decoder layer and the norm. Not the 4B: Anima-3.8B's file ships its last layer without the
#: MLP and a projection head where the final norm would be.
QWEN3_5_FINAL_NORM_VARIANTS = frozenset({Qwen35VariantType.Qwen35_9B})

#: The first block of a `Qwen3_5ForConditionalGeneration` vision tower, under transformers' names.
_QWEN3_5_VISION_TOWER_KEY = "model.visual.blocks.0.attn.qkv.weight"

# ComfyUI's w4a8 build of the FLUX.3 prompt upsampler (`asym_w4a8_int8`): packed 4-bit codes beside a codebook and
# per-channel and per-group scales, which no loader here decodes.
_W4A8_SUFFIXES = (".weight_codebook", ".weight_s_channel", ".weight_s_rel")

# mxfp8's per-block scale: one E8M0 exponent per 32 weights, stored as bytes or as the float8 exponent type.
_MXFP8_SCALE_DTYPES = tuple(
    dtype for dtype in (torch.uint8, getattr(torch, "float8_e8m0fnu", None)) if dtype is not None
)


def has_qwen3_5_linear_attention(state_dict: dict[str | int, Any]) -> bool:
    """True if the state dict holds Gated DeltaNet (`linear_attn`) layers -- Qwen3.5, never Qwen3."""
    return any(isinstance(key, str) and ".linear_attn." in key for key in state_dict)


def qwen3_5_key_prefix(keys: Container[str | int]) -> Optional[str]:
    """The prefix the language model's keys live under, or None if this is not a Qwen3.5 model.

    Takes a state dict or just its keys. Layer 0 is a linear-attention layer in every Qwen3.5 size
    (full attention is every fourth).
    """
    for prefix in QWEN3_5_KEY_PREFIXES:
        if f"{prefix}layers.0.linear_attn.in_proj_qkv.weight" in keys and f"{prefix}embed_tokens.weight" in keys:
            return prefix
    return None


def get_qwen3_5_variant(state_dict: dict[str | int, Any], prefix: str) -> Optional[Qwen35VariantType]:
    embed = state_dict.get(f"{prefix}embed_tokens.weight")
    shape = getattr(embed, "shape", None)
    if shape is None or len(shape) != 2:
        return None
    return _QWEN3_5_HIDDEN_SIZES.get(int(shape[1]))


def is_stock_qwen3_5_4b(path: Path) -> bool:
    """Whether this 4B encoder file is the stock model and not the fine-tune Anima-3.8B was trained with.

    Read from the tensor names alone. The two have the same shape, but layers 30 and 31 of Anima-3.8B's encoder are
    fine-tuned, and layer 31 ships without its MLP. A build quantized from that file lacks the MLP too.
    """
    if path.suffix.lower() == ".gguf":
        return any(name.startswith(f"blk.{_QWEN3_5_4B_LAST_LAYER}.ffn_") for name in gguf_tensor_bytes(path))
    header = read_safetensors_header(path)
    prefix = qwen3_5_key_prefix(header) or ""
    return any(name.startswith(f"{prefix}layers.{_QWEN3_5_4B_LAST_LAYER}.mlp.") for name in header)


def is_qwen3_5_vision_language_lm(state_dict: dict[str | int, Any]) -> bool:
    """Whether this is a whole `Qwen3_5ForConditionalGeneration` that loads as a Text LLM.

    Language model, vision tower and LM head under transformers' names, at a size with a vendored config: the
    FLUX.3 prompt upsampler's single files. Comfy-Org's MOSS-Image encoders carry the same tensors (tower, `lm_head`,
    `mtp.*`), so such a file serves both roles. Anything else stays the encoder config's, LM head or not: a 4B with
    its tower, or a text-only export.
    """
    return (
        qwen3_5_key_prefix(state_dict) == QWEN3_5_VL_LANGUAGE_MODEL_PREFIX
        and "lm_head.weight" in state_dict
        and _QWEN3_5_VISION_TOWER_KEY in state_dict
        and get_qwen3_5_variant(state_dict, QWEN3_5_VL_LANGUAGE_MODEL_PREFIX) in QWEN3_5_VL_VARIANTS
    )


def is_text_llm_qwen3_5_file(path: Path, state_dict: dict[str | int, Any]) -> bool:
    """Whether this file is one `TextLLM_Checkpoint_Config` identifies. It still refuses some quantizations.

    One predicate for both configs, so the Text LLM and encoder identifications cannot drift apart.
    """
    return path.suffix.lower() == ".safetensors" and is_qwen3_5_vision_language_lm(state_dict)


def _serves_as_text_llm(mod: ModelOnDisk, state_dict: dict[str | int, Any]) -> bool:
    """Whether `TextLLM_Checkpoint_Config` accepts this file: a whole model in a quantization that loader decodes."""
    if not is_text_llm_qwen3_5_file(mod.path, state_dict):
        return False
    try:
        raise_for_unsupported_qwen3_5_quantization(mod, state_dict)
    except InvalidMatchError:
        return False
    return True


def _lacking(state_dict: dict[str | int, Any], layers: str, norm: str, variant: Qwen35VariantType) -> list[str]:
    """What a whole checkpoint of this variant would hold and this one does not: decoder layers, the final norm.

    `layers` is the prefix of the layer keys. The norm counts for a variant read after it.
    """
    # Imported here: transformers' qwen3_5 modeling module costs ~0.25 s, which only a file of such a variant pays.
    from invokeai.backend.qwen3_5.qwen3_5_encoder import qwen3_5_text_config

    num_layers = qwen3_5_text_config(variant).num_hidden_layers
    present = {
        key[len(layers) :].split(".", 1)[0] for key in state_dict if isinstance(key, str) and key.startswith(layers)
    }
    missing = [index for index in range(num_layers) if str(index) not in present]
    lacks = [f"{len(missing)} of its {num_layers} decoder layers (first missing: {missing[0]})"] if missing else []
    if variant in QWEN3_5_FINAL_NORM_VARIANTS and norm not in state_dict:
        lacks.append(f"the final norm '{norm}'")
    return lacks


def _raise_if_not_whole(state_dict: dict[str | int, Any], prefix: str, variant: Qwen35VariantType) -> None:
    """Refuse a checkpoint that lacks decoder layers or the final norm of a variant read after that norm.

    The first shard of a sharded export is the one that looks like an encoder on its own: it holds the
    embedding and layer 0, and nothing after the layers it ends at. Installed as a single file, it would
    fail only at its first load. `InvalidMatchError` rather than `NotAMatchError`, so it is refused with
    this reason instead of registering as an unknown model.
    """
    lacks = _lacking(state_dict, f"{prefix}layers.", f"{prefix}norm.weight", variant)
    if not lacks:
        return
    raise InvalidMatchError(
        f"this looks like one shard of a sharded Qwen3.5 encoder export: it lacks {' and '.join(lacks)}. "
        "Install the whole model folder, or a merged single-file export."
    )


def raise_for_unsupported_qwen3_5_quantization(
    mod: ModelOnDisk, state_dict: dict[str | int, Any], *, decodes_float8: bool = False
) -> None:
    """Refuse every quantized Qwen3.5 build the calling config's loader cannot decode.

    Both loaders decode ComfyUI's int8_tensorwise. With `decodes_float8`, the encoder's, scaled fp8, mxfp8 and nvfp4
    pass too; the Text LLM loader decodes none of them.

    `InvalidMatchError`: the file is this model, so the installer shows the reason instead of registering a model
    nothing loads. Anima-3.8B's raw fp8 projections carry no scale and pass on purpose: the encoder loader casts them
    exactly. An int8 layer counts when its weight is int8 and its marker -- read from the file, since
    identification sees dtypes and shapes but no bytes -- says int8_tensorwise; any other scale or marker is a scheme
    the loader refuses.
    """
    keys = [key for key in state_dict if isinstance(key, str)]
    int8_layers = {
        key.removesuffix(".weight")
        for key in keys
        if key.endswith(".weight") and getattr(state_dict[key], "dtype", None) is torch.int8
    }
    decoded = int8_layers | (_float8_layers(state_dict, keys, int8_layers) if decodes_float8 else set())
    scheme = _foreign_quantization(state_dict, keys, decoded)
    if scheme is None and int8_layers:
        markers = read_comfy_quant_markers(mod.path)
        unmarked = sorted(
            layer for layer in int8_layers if markers.get(layer, {}).get("format") != INT8_TENSORWISE_FORMAT
        )
        if unmarked:
            scheme = f"int8 without an {INT8_TENSORWISE_FORMAT} marker (e.g. '{unmarked[0]}')"
    if scheme is not None:
        raise InvalidMatchError(
            f"{mod.path.name} is quantized as {scheme}, which InvokeAI cannot load for this model. "
            "Install the bf16 or int8_convrot build instead."
        )


def _float8_layers(state_dict: dict[str | int, Any], keys: list[str], int8_layers: set[str]) -> set[str]:
    """The nvfp4 layers, and the fp8 ones unless the file is an int8 build, whose load recovers no fp8 scale."""
    layers = {key.removesuffix(WEIGHT_SCALE_2_SUFFIX) for key in keys if key.endswith(WEIGHT_SCALE_2_SUFFIX)}
    if not int8_layers:
        layers |= {
            key.removesuffix(".weight")
            for key in keys
            if key.endswith(".weight") and getattr(state_dict[key], "dtype", None) in FP8_WEIGHT_DTYPES
        }
    return layers


def _raise_for_undecodable_nvfp4_layers(mod: ModelOnDisk, state_dict: dict[str | int, Any]) -> None:
    """Refuse at install time an nvfp4 layer the loader would refuse at the first generation.

    The loader's own check. Identification holds meta tensors, whose markers have no bytes to parse, so those are
    read from the file and passed beside the header: either one naming a layer nvfp4 is enough, as at load.
    """
    if not any(isinstance(key, str) and key.endswith(WEIGHT_SCALE_2_SUFFIX) for key in state_dict):
        return
    try:
        find_nvfp4_layers(
            state_dict,
            header_layers=parse_quantization_metadata(mod.metadata()),
            markers=read_comfy_quant_markers(mod.path),
        )
    except ValueError as e:
        raise InvalidMatchError(f"this Qwen3.5 encoder cannot be loaded: {e}") from e


def _foreign_quantization(state_dict: dict[str | int, Any], keys: list[str], decoded: set[str]) -> str | None:
    """Name a quantization side channel that belongs to none of the `decoded` layers, or None if there is none."""
    if any(key.endswith(_W4A8_SUFFIXES) for key in keys):
        return "ComfyUI's w4a8 (asym_w4a8_int8)"
    if any(
        key.endswith(WEIGHT_SCALE_2_SUFFIX) and key.removesuffix(WEIGHT_SCALE_2_SUFFIX) not in decoded for key in keys
    ):
        return "nvfp4"
    # Scales first: beside its weight a scale names the scheme, where a layer's marker only shows that there is one.
    for key in sorted(keys, key=lambda key: not key.endswith(WEIGHT_SCALE_SUFFIXES)):
        layer = key.rsplit(".", 1)[0]
        if not is_scale_metadata_key(key) or layer in decoded:
            continue
        if key.endswith(WEIGHT_SCALE_SUFFIXES) and getattr(state_dict.get(f"{layer}.weight"), "dtype", None) in (
            FP8_WEIGHT_DTYPES
        ):
            return "mxfp8" if getattr(state_dict[key], "dtype", None) in _MXFP8_SCALE_DTYPES else "scaled fp8"
        return "scaled fp8" if key == "scaled_fp8" else f"an unsupported scheme (it carries '{key}')"
    return None


class Qwen35Encoder_Checkpoint_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for single-file Qwen3.5 text encoders (safetensors)."""

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen35Encoder] = Field(default=ModelType.Qwen35Encoder)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    variant: Qwen35VariantType = Field(description="Qwen3.5 model size variant")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        state_dict = mod.load_state_dict()
        prefix = qwen3_5_key_prefix(state_dict)
        if prefix is None:
            raise NotAMatchError("state dict does not look like a Qwen3.5 language model (no linear_attn layer 0)")
        # A whole vision-language model is a Text LLM that also serves as this encoder. Only an explicit type files
        # it here, with the Text LLM role. A quantization that only the encoder loader decodes leaves nothing but
        # the encoder to file it as.
        serves_as_text_llm = _serves_as_text_llm(mod, state_dict)
        whole_model = is_qwen3_5_vision_language_lm(state_dict)
        encoder_only = is_text_llm_qwen3_5_file(mod.path, state_dict) and not serves_as_text_llm
        if whole_model and not encoder_only and override_fields.get("type") != ModelType.Qwen35Encoder:
            raise NotAMatchError(
                "state dict is a whole Qwen3.5 vision-language model with an LM head: a TextLLM, which also serves "
                "as a Qwen3.5 encoder"
            )
        if any(isinstance(v, GGMLTensor) for v in state_dict.values()):
            raise NotAMatchError("state dict looks like GGUF quantized")
        # Only what the loader reads: a vision tower, an LM head or an MTP head cannot get the file refused.
        loaded = {
            key: value
            for key, value in state_dict.items()
            if isinstance(key, str) and key.startswith((f"{prefix}layers.", f"{prefix}embed_tokens."))
        }
        raise_for_unsupported_qwen3_5_quantization(mod, loaded, decodes_float8=True)
        _raise_for_undecodable_nvfp4_layers(mod, loaded)

        variant = override_fields.pop("variant", None) or get_qwen3_5_variant(state_dict, prefix)
        if variant is None:
            raise NotAMatchError("hidden size does not match a known Qwen3.5 variant")
        if variant in QWEN3_5_FINAL_NORM_VARIANTS:
            _raise_if_not_whole(state_dict, prefix, Qwen35VariantType(variant))
        roles = [ModelRole(type=ModelType.TextLLM)] if serves_as_text_llm else []
        return cls(**override_fields, variant=variant, roles=roles)


#: The llama.cpp architecture of the dense Qwen3.5. Exact on purpose: `qwen35moe` is another model.
_QWEN3_5_GGUF_ARCHITECTURE = "qwen35"
#: Layer 0's linear-attention input projection. Newer llama.cpp converters merge its gate into the same tensor.
_QWEN3_5_GGUF_LINEAR_ATTENTION_KEYS = ("blk.0.attn_qkv.weight", "blk.0.attn_qkv_gate.weight")


class Qwen35Encoder_GGUF_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for a llama.cpp GGUF of a Qwen3.5 language model, used as a text encoder.

    llama.cpp keeps the vision tower in a companion `mmproj-*.gguf`, which text encoding does not read and this config
    does not accept. No Text LLM role, although the file is the whole language model: that loader builds safetensors.
    """

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen35Encoder] = Field(default=ModelType.Qwen35Encoder)
    format: Literal[ModelFormat.GGUFQuantized] = Field(default=ModelFormat.GGUFQuantized)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    variant: Qwen35VariantType = Field(description="Qwen3.5 model size variant")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        if mod.path.suffix.lower() != ".gguf":
            raise NotAMatchError(f"expected a .gguf file, got {mod.path.suffix or '(no suffix)'}")
        architecture = mod.metadata().get("general.architecture")
        if architecture != _QWEN3_5_GGUF_ARCHITECTURE:
            raise NotAMatchError(f"GGUF architecture is {architecture!r}, not {_QWEN3_5_GGUF_ARCHITECTURE!r}")

        # Checked whatever the caller overrides: an override says which Qwen3.5 this is, not that its tensors are there.
        variant = _variant_from_gguf_state_dict(mod.load_state_dict())
        return cls(**{"variant": variant, **override_fields})


def _variant_from_gguf_state_dict(state_dict: dict[str | int, Any]) -> Qwen35VariantType:
    """The variant the embedding width names, once the file is known to hold that whole model.

    `InvalidMatchError` throughout: the architecture already identified the file, so it is refused with the reason
    instead of registering as an unknown model.
    """
    shape = getattr(state_dict.get("token_embd.weight"), "shape", ())
    if len(shape) != 2 or not any(key in state_dict for key in _QWEN3_5_GGUF_LINEAR_ATTENTION_KEYS):
        raise InvalidMatchError(
            "this Qwen3.5 GGUF lacks the token embedding or the first layer, as one that holds only the "
            "multi-token-prediction head does. Install the language model (e.g. 'Qwen3.5-9B-Q4_K_M.gguf')."
        )
    variant = _QWEN3_5_HIDDEN_SIZES.get(int(shape[1]))
    if variant is None:
        raise InvalidMatchError(
            f"this Qwen3.5 GGUF has hidden size {int(shape[1])}. InvokeAI uses the 4B (2560) and the 9B (4096)."
        )
    lacks = _lacking(state_dict, "blk.", "output_norm.weight", variant)
    if lacks:
        raise InvalidMatchError(f"this Qwen3.5 GGUF is incomplete: it lacks {' and '.join(lacks)}. Re-fetch the file.")
    return variant
