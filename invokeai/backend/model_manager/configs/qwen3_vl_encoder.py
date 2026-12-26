from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Self

import torch
from pydantic import Field

from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Config_Base, ModelRole
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    get_config_dict_or_raise,
    raise_for_class_name,
    raise_for_override_fields,
    raise_if_not_dir,
    raise_if_not_file,
)
from invokeai.backend.model_manager.configs.qwen3_5_encoder import has_qwen3_5_linear_attention
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, read_shard_index_weight_map
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, Qwen3VLVariantType
from invokeai.backend.model_manager.util.qwen3_vl import (
    drop_qwen3vl_unloaded_keys,
    is_qwen3vl_visual_key,
    qwen3vl_lm_head_entries,
    qwen3vl_lm_head_hints,
    qwen3vl_lm_head_refusal,
    qwen3vl_target_key,
    qwen3vl_token_embedding,
)
from invokeai.backend.quantization.fp8_scaled import (
    COMFY_QUANT_SUFFIX,
    FP8_WEIGHT_DTYPES,
    iter_weight_scale_pairs,
    parse_quantization_metadata,
    reject_undecoded_mx_scale,
)
from invokeai.backend.quantization.int8_convrot import (
    INT8_TENSORWISE_FORMAT,
    read_comfy_quant_markers,
    reject_unmarked_int8_weights,
)
from invokeai.backend.quantization.nvfp4 import find_nvfp4_layers
from invokeai.backend.qwen3_vl.qwen3_vl_assets import (
    load_bundled_qwen3_vl_config_dict,
    qwen3_vl_ties_word_embeddings,
)
from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger(__name__)

# The two Qwen3-VL encoders v7 can build, by language-model width. Both have 36 layers, so the
# width alone identifies the variant. Anything else -- including MiniMax H3's truncated
# Qwen3-VL-32B, which has its own config class -- is not one of these and must not install as one:
# the loader builds the architecture from a HuggingFace config chosen by this variant, and a
# mismatch surfaces as a shape error thousands of tensors into the load.
_QWEN3_VL_VARIANT_BY_HIDDEN_SIZE = {
    2560: Qwen3VLVariantType.Qwen3VL_4B,
    4096: Qwen3VLVariantType.Qwen3VL_8B,
}
_QWEN3_VL_NUM_HIDDEN_LAYERS = 36


def _variant_from_hidden_size(hidden_size: Any) -> Qwen3VLVariantType:
    variant = _QWEN3_VL_VARIANT_BY_HIDDEN_SIZE.get(hidden_size) if isinstance(hidden_size, int) else None
    if variant is None:
        supported = ", ".join(str(size) for size in sorted(_QWEN3_VL_VARIANT_BY_HIDDEN_SIZE))
        raise NotAMatchError(f"unsupported Qwen3-VL hidden size {hidden_size} (supported: {supported})")
    return variant


def _variant_from_config(config_path: Path) -> Qwen3VLVariantType:
    config = get_config_dict_or_raise(config_path)
    text_config = config.get("text_config", config)
    if not isinstance(text_config, dict):
        raise NotAMatchError("Qwen3-VL text_config must be an object")
    variant = _variant_from_hidden_size(text_config.get("hidden_size"))
    num_hidden_layers = text_config.get("num_hidden_layers")
    if num_hidden_layers != _QWEN3_VL_NUM_HIDDEN_LAYERS:
        raise NotAMatchError(f"expected {_QWEN3_VL_NUM_HIDDEN_LAYERS} Qwen3-VL layers, got {num_hidden_layers}")
    return variant


def _has_complete_pretrained_weights(weights_path: Path) -> bool:
    if (weights_path / "model.safetensors").is_file() or (weights_path / "pytorch_model.bin").is_file():
        return True

    for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index_path = weights_path / index_name
        if not index_path.is_file():
            continue
        try:
            weight_map = read_shard_index_weight_map(index_path)
        except (OSError, ValueError):
            return False
        # `is_file` follows links: a HuggingFace cache snapshot links each shard to `../../blobs/...`.
        return all((weights_path / filename).is_file() for filename in set(weight_map.values()))
    return False


def _variant_from_checkpoint_shape(state_dict: dict[str | int, Any]) -> Qwen3VLVariantType:
    embed_keys = (
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.embed_tokens.weight",
        "embed_tokens.weight",
    )
    embed = next((state_dict[key] for key in embed_keys if key in state_dict), None)
    shape = getattr(embed, "shape", ())
    variant = _variant_from_hidden_size(shape[1] if len(shape) >= 2 else None)
    if not any(isinstance(key, str) and f".layers.{_QWEN3_VL_NUM_HIDDEN_LAYERS - 1}." in key for key in state_dict):
        raise NotAMatchError(
            f"a Qwen3-VL encoder checkpoint must contain language-model layer {_QWEN3_VL_NUM_HIDDEN_LAYERS - 1}"
        )
    return variant


def _raise_for_undecodable_nvfp4_layers(mod: ModelOnDisk, state_dict: dict[str | int, Any]) -> None:
    """Refuse at install time an nvfp4 layer the loader would refuse at the first generation.

    The loader's own check, over the tensors the loader reads -- so a visual tower or LM head it drops cannot
    get a file refused. It turns away AWQ builds, packed weights without nvfp4's per-tensor global scale,
    malformed layers, and layers neither a ComfyUI ``.comfy_quant`` marker nor the safetensors header names as
    nvfp4 (ModelOpt-style exports among them). Identification holds meta tensors, whose markers have no bytes to
    parse, so those are read from the file -- whenever a kept key is a marker, which is when the check consults
    them -- and passed beside the header rather than over it: as at load, either one naming a layer nvfp4 is
    enough.
    """
    refusal = _nvfp4_refusal(mod, drop_qwen3vl_unloaded_keys(state_dict))
    if refusal is not None:
        raise InvalidMatchError(f"this Qwen3-VL encoder cannot be loaded: {refusal}")


def _nvfp4_refusal(mod: ModelOnDisk, entries: dict[str | int, Any]) -> str | None:
    """Why a loader would refuse the nvfp4 layers among `entries`, part of the file's state dict; None if it would not."""
    markers = None
    if any(isinstance(key, str) and key.endswith(COMFY_QUANT_SUFFIX) for key in entries):
        markers = read_comfy_quant_markers(mod.path)
    try:
        find_nvfp4_layers(entries, header_layers=parse_quantization_metadata(mod.metadata()), markers=markers)
    except ValueError as e:
        return str(e)
    return None


@lru_cache(maxsize=None)
def _vision_tower_shapes(variant: Qwen3VLVariantType) -> Mapping[str, tuple[int, ...]]:
    """The variant's vision tower as the loader builds it: each weight's name, relative to the tower, and its shape.

    Built on the meta device through `torch.device`, a context of this thread only. `accelerate.init_empty_weights`
    patches `nn.Module` for every thread, and identification runs beside generations, outside the model load lock.
    """
    from transformers import Qwen3VLConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    vision_config = Qwen3VLConfig.from_dict(load_bundled_qwen3_vl_config_dict(variant)).vision_config
    with torch.device("meta"):
        tower = Qwen3VLVisionModel._from_config(vision_config)
    return MappingProxyType({key: tuple(tensor.shape) for key, tensor in tower.state_dict().items()})


def _vision_tower_refusal(
    mod: ModelOnDisk, state_dict: dict[str | int, Any], variant: Qwen3VLVariantType
) -> str | None:
    """Why the vision tower loader (`krea2._load_qwen3vl_visual_tower`) would refuse the file's tower, or None.

    Read from the header's meta tensors and the file's markers, by the loader's own rules where they read no tensor
    data: one key per tower weight across both spellings, every weight the variant's tower has, at its shape unless
    packed, no fp8 weight scaled by an MX exponent grid, every int8 weight claimed by an ``int8_tensorwise`` marker,
    and nvfp4 layers the loader decodes. The Text LLM view loads the tower with its language model, so a tower that
    would fail this way would take the text side down with it; such a file serves as a text-only Text LLM instead.
    """
    tower = {key: value for key, value in state_dict.items() if is_qwen3vl_visual_key(key)}
    by_name: dict[str, Any] = {}
    for key, value in tower.items():
        name = qwen3vl_target_key(str(key)).removeprefix("visual.")
        if name in by_name:
            return f"its vision tower holds '{name}' under two spellings"
        by_name[name] = value

    expected = _vision_tower_shapes(variant)
    missing = sorted(set(expected) - set(by_name))
    if missing:
        return f"its vision tower lacks {len(missing)} weight(s), e.g. {missing[:3]}"
    # A packed nvfp4 weight has a shape of its own; the nvfp4 check below judges those.
    misshapen = sorted(
        name
        for name, shape in expected.items()
        if by_name[name].dtype.is_floating_point and tuple(by_name[name].shape) != shape
    )
    if misshapen:
        return f"its vision tower has {len(misshapen)} weight(s) of another shape, e.g. {misshapen[:3]}"

    # The tower loader folds its weight scales without decoding MX grids, so it refuses them; the header has the dtype.
    for weight_key, scale_key in iter_weight_scale_pairs(tower):
        if tower[weight_key].dtype in FP8_WEIGHT_DTYPES:
            try:
                reject_undecoded_mx_scale(weight_key.removesuffix(".weight"), tower[scale_key])
            except NotImplementedError as e:
                return str(e)

    markers: dict[str, Any] = {}
    if any(isinstance(key, str) and key.endswith(COMFY_QUANT_SUFFIX) for key in tower):
        # As the loader claims them: per-tensor markers of the int8 format, no header entries.
        markers = {
            layer: marker
            for layer, marker in read_comfy_quant_markers(mod.path).items()
            if marker.get("format") == INT8_TENSORWISE_FORMAT
        }
    try:
        reject_unmarked_int8_weights(tower, markers, "Qwen3-VL vision tower")
    except ValueError as e:
        return str(e)
    return _nvfp4_refusal(mod, tower)


class Qwen3VLEncoder_Qwen3VLEncoder_Config(Config_Base):
    """Configuration for standalone Qwen3-VL text encoder models (diffusers-like directory format).

    Used by Krea-2 (4B) and Ideogram 4 (8B), whose text conditioning comes from a Qwen3-VL model
    (``Qwen3VLModel``). The model weights are expected either in a ``text_encoder`` subfolder of the
    model directory or directly at the root (standalone download). This is distinct from the text-only
    ``Qwen3Encoder`` (Z-Image / FLUX.2 Klein) and the Qwen2.5-VL ``QwenVLEncoder`` (Qwen Image).
    """

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3VLEncoder] = Field(default=ModelType.Qwen3VLEncoder)
    format: Literal[ModelFormat.Qwen3VLEncoder] = Field(default=ModelFormat.Qwen3VLEncoder)
    variant: Qwen3VLVariantType = Field(
        description="Which Qwen3-VL encoder this is. The consuming architecture is fixed: Krea-2 needs "
        "the 4B, Ideogram 4 the 8B, and the two are not interchangeable."
    )
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)

        raise_for_override_fields(cls, override_fields)

        # Exclude full pipeline models - these should be matched as main models, not just encoders.
        model_index_path = mod.path / "model_index.json"
        transformer_path = mod.path / "transformer"
        if model_index_path.exists() or transformer_path.exists():
            raise NotAMatchError(
                "directory looks like a full diffusers pipeline (has model_index.json or transformer folder), "
                "not a standalone Qwen3-VL encoder"
            )

        # Support both a nested text_encoder/config.json and a standalone config.json at the root.
        config_path_nested = mod.path / "text_encoder" / "config.json"
        config_path_direct = mod.path / "config.json"

        if config_path_nested.exists():
            expected_config_path = config_path_nested
        elif config_path_direct.exists():
            expected_config_path = config_path_direct
        else:
            raise NotAMatchError(f"unable to load config file: {config_path_nested} does not exist")

        # Qwen3-VL uses the Qwen3VLModel / Qwen3VLForConditionalGeneration architecture.
        raise_for_class_name(
            expected_config_path,
            {
                "Qwen3VLModel",
                "Qwen3VLForConditionalGeneration",
            },
        )
        variant = override_fields.pop("variant", None) or _variant_from_config(expected_config_path)

        if config_path_nested.exists():
            weights_path = mod.path / "text_encoder"
            tokenizer_path = mod.path / "tokenizer"
        else:
            weights_path = mod.path
            tokenizer_path = mod.path

        has_weights = _has_complete_pretrained_weights(weights_path)
        has_tokenizer = (tokenizer_path / "tokenizer.json").exists() or (
            (tokenizer_path / "vocab.json").exists() and (tokenizer_path / "merges.txt").exists()
        )
        if not has_weights:
            raise NotAMatchError("standalone Qwen3-VL encoder directory does not contain model weights")
        if not has_tokenizer:
            raise NotAMatchError("standalone Qwen3-VL encoder directory does not contain tokenizer files")

        return cls(**override_fields, variant=variant)


def _is_qwen3_vl_encoder_state_dict(state_dict: dict[str | int, Any]) -> bool:
    """True for a single-file Qwen3-VL encoder: a Qwen3 text decoder PLUS a visual tower.

    The visual tower (``visual.*`` / ``model.visual.*``) distinguishes Qwen3-VL from the text-only
    ``Qwen3Encoder`` (Z-Image / FLUX.2 Klein), which has ``model.layers.*`` but no visual tower. Gated
    DeltaNet (``linear_attn``) layers distinguish it from a multimodal Qwen3.5 export (MOSS-Image's
    encoder), which has a ``language_model.layers.*`` decoder and a visual tower as well.
    """
    if has_qwen3_5_linear_attention(state_dict):
        return False
    str_keys = [k for k in state_dict if isinstance(k, str)]
    has_text_decoder = any(".layers." in k and ("model." in k or k.startswith("layers.")) for k in str_keys)
    has_visual_tower = any(k.startswith(("visual.", "model.visual.")) or ".visual." in k for k in str_keys)
    return has_text_decoder and has_visual_tower


class Qwen3VLEncoder_Checkpoint_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for a single-file Qwen3-VL text encoder checkpoint (ComfyUI ``qwen3vl_4b_*`` /
    ``qwen3vl_8b_*``).

    Distinguished from the text-only ``Qwen3Encoder`` checkpoint (Z-Image) by the presence of the
    Qwen3-VL visual tower. Neither the config nor the tokenizer is bundled in a single-file
    checkpoint; the loader supplies both from the copies vendored in ``invokeai.backend.qwen3_vl``,
    selecting the config by the recorded variant.
    """

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3VLEncoder] = Field(default=ModelType.Qwen3VLEncoder)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    variant: Qwen3VLVariantType = Field(
        description="Which Qwen3-VL encoder this is. The consuming architecture is fixed: Krea-2 needs "
        "the 4B, Ideogram 4 the 8B, and the two are not interchangeable."
    )
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        if mod.path.suffix.lower() != ".safetensors":
            raise NotAMatchError(f"expected a .safetensors file, got {mod.path.suffix or '(no suffix)'}")

        state_dict = mod.load_state_dict()
        if not _is_qwen3_vl_encoder_state_dict(state_dict):
            raise NotAMatchError("state dict does not look like a single-file Qwen3-VL encoder")
        # Ahead of the variant, whose width is read off the embedding: an undecodable repack that packs the
        # embedding too would fail there instead, and register as an unknown model with the reason only in the log.
        _raise_for_undecodable_nvfp4_layers(mod, state_dict)
        variant = override_fields.pop("variant", None) or _variant_from_checkpoint_shape(state_dict)

        return cls(**override_fields, variant=variant, roles=_text_llm_roles(mod, state_dict, variant))


def _vision_tower_loads(mod: ModelOnDisk, state_dict: dict[str | int, Any], variant: Qwen3VLVariantType) -> bool:
    """Whether `_vision_tower_refusal` finds nothing to refuse. The answer is one flag of one role, so a check that
    fails itself (a tower the rules did not foresee, a config the installed transformers no longer builds) counts as
    no, rather than failing the install of a working encoder."""
    try:
        return _vision_tower_refusal(mod, state_dict, variant) is None
    except (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError):
        logger.warning(
            f"Could not check the vision tower of {mod.path.name}; its Text LLM role reads text only. "
            "Re-identify the model to check again.",
            exc_info=True,
        )
        return False


def _text_llm_roles(mod: ModelOnDisk, state_dict: dict[str | int, Any], variant: Qwen3VLVariantType) -> list[ModelRole]:
    """The Text LLM role of a single file that is a whole Qwen3-VL Instruct chat model.

    The language model is complete already (the config requires it); generating also takes an LM head. A variant
    whose config ties it to the token embedding (the 4B) has one in every file. Otherwise the file must carry one the
    Text LLM view widens on load, by the rule its loader applies (`qwen3vl_lm_head_refusal`); a file without one stays
    an encoder only. The role names the view's format (`TextLLM_Qwen3VLEncoder_Config`), and whether the view reads
    images: when the file's vision tower loads (`_vision_tower_loads`).

    Whether the head ties is a property of the tensors, so the geometry decides it. The variant a user overrode the
    record with is only the fallback for a file whose shapes name none.
    """
    try:
        variant = _variant_from_checkpoint_shape(state_dict)
    except NotAMatchError:
        pass
    if not qwen3_vl_ties_word_embeddings(variant):
        head = qwen3vl_lm_head_entries(state_dict)
        if "weight" not in head:
            return []
        hints = qwen3vl_lm_head_hints(mod.path, mod.metadata())
        if qwen3vl_lm_head_refusal(head, hints, qwen3vl_token_embedding(state_dict)) is not None:
            return []
    return [
        ModelRole(
            type=ModelType.TextLLM,
            format=ModelFormat.Qwen3VLEncoder,
            variant=variant,
            supports_images=_vision_tower_loads(mod, state_dict, variant),
        )
    ]


_QWEN3_VL_GGUF_ARCHITECTURE = "qwen3vl"
_QWEN3_VL_GGUF_EMBED_KEY = "token_embd.weight"


def _variant_from_gguf_state_dict(state_dict: dict[str | int, Any]) -> Qwen3VLVariantType:
    """Derive the variant from the tensors, and reject a file whose tensors are incomplete.

    Deliberately not taken from the ``embedding_length``/``block_count`` metadata: a file can carry a
    complete KV block and only some of the tensors. Matching on metadata alone would install such a file,
    offer it in the encoder picker, and fail at the user's first generation rather than at install time.

    Raises ``InvalidMatchError``, not ``NotAMatchError``: the caller runs this only after the
    architecture metadata identified the file as a Qwen3-VL encoder, so "recognised and unusable" is
    the accurate verdict. It is also the only one the user ever sees -- ``allow_unknown_models``
    defaults to True, so a ``NotAMatchError`` here would register the file as an ``Unknown`` model
    and leave the reason in the server log.
    """
    embed = state_dict.get(_QWEN3_VL_GGUF_EMBED_KEY)
    if embed is None:
        raise InvalidMatchError(
            f"a Qwen3-VL encoder GGUF must contain '{_QWEN3_VL_GGUF_EMBED_KEY}'; this file does not. "
            "Install the language tower (e.g. 'Qwen3VL-4B-Instruct-Q4_K_M.gguf'), not a companion file."
        )
    shape = getattr(embed, "shape", ())
    try:
        variant = _variant_from_hidden_size(shape[1] if len(shape) >= 2 else None)
    except NotAMatchError as e:
        raise InvalidMatchError(f"unsupported Qwen3-VL encoder GGUF: {e}") from e

    last_layer = _QWEN3_VL_NUM_HIDDEN_LAYERS - 1
    if not any(isinstance(key, str) and key.startswith(f"blk.{last_layer}.") for key in state_dict):
        raise InvalidMatchError(
            f"this Qwen3-VL encoder GGUF is incomplete: it carries no 'blk.{last_layer}.*' tensors, but a "
            f"Qwen3-VL encoder has {_QWEN3_VL_NUM_HIDDEN_LAYERS} layers. Re-fetch the file."
        )
    return variant


class Qwen3VLEncoder_GGUF_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for a single-file GGUF Qwen3-VL encoder (llama.cpp, e.g.
    ``Qwen3VL-4B-Instruct-Q4_K_M.gguf``).

    llama.cpp splits Qwen3-VL across two files: the language tower -- all a text prompt needs -- and a
    companion ``mmproj-*.gguf`` holding the visual tower. Only the language tower is accepted here, so a
    GGUF encoder encodes text only; the ``mmproj`` file installs as a ``Qwen3VLVisionTower_GGUF_Config``,
    which an edit that reads reference images takes beside the encoder.

    Identified by the ``general.architecture`` metadata, which is the only honest discriminator: a
    Qwen3-VL language tower is structurally indistinguishable from a text-only Qwen3 of the same
    size (both 36 layers at hidden 2560 for the 4B), so a shape probe would accept a stock Qwen3
    GGUF as a Krea-2 encoder. That file loads without error and produces silently wrong
    conditioning, which is precisely the failure identification exists to prevent.
    """

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3VLEncoder] = Field(default=ModelType.Qwen3VLEncoder)
    format: Literal[ModelFormat.GGUFQuantized] = Field(default=ModelFormat.GGUFQuantized)
    variant: Qwen3VLVariantType = Field(
        description="Which Qwen3-VL encoder this is. The consuming architecture is fixed: Krea-2 needs "
        "the 4B, Ideogram 4 the 8B, and the two are not interchangeable."
    )
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        if mod.path.suffix.lower() != ".gguf":
            raise NotAMatchError(f"expected a .gguf file, got {mod.path.suffix or '(no suffix)'}")

        # `mod.metadata()` reads and caches every scalar GGUF field, and identification probes many
        # configs against the same ModelOnDisk -- so this costs one shared read rather than a second
        # mmap plus the full GC that closing a reader forces.
        architecture = mod.metadata().get("general.architecture")
        if architecture is None:
            raise NotAMatchError("not a readable GGUF file, or it carries no 'general.architecture' field")
        # Deliberately exact: the MoE Qwen3-VL variants report "qwen3vlmoe" and need a different
        # transformers architecture than the one the loader builds.
        if architecture != _QWEN3_VL_GGUF_ARCHITECTURE:
            raise NotAMatchError(f"GGUF architecture is {architecture!r}, not {_QWEN3_VL_GGUF_ARCHITECTURE!r}")

        # Run unconditionally, even when the caller overrode `variant`. This is the only check that
        # the file holds a whole encoder, and an override says which Qwen3-VL it is -- not that the
        # tensors are all there. Deriving first and letting the override win afterwards keeps both.
        variant = _variant_from_gguf_state_dict(mod.load_state_dict())

        # `override_fields` is one dict shared by every candidate config in this sweep, so it must not
        # be mutated: popping here would erase a user's variant override for every class probed after
        # this one, and the probe order is a set iteration (see `Config_Base.CONFIG_CLASSES`).
        #
        # No Text LLM role, although the file is the whole chat model: its GGML layers dequantize on every
        # forward, so generation ran at about 0.1 tokens/s on an RTX 4090.
        return cls(**{"variant": variant, **override_fields})


_MMPROJ_PROJECTOR = "qwen3vl_merger"


def _variant_from_mmproj(mod: ModelOnDisk) -> Qwen3VLVariantType:
    """The Qwen3-VL a llama.cpp ``mmproj`` belongs to, from the width its projector emits.

    ``clip.vision.projection_dim`` is the language model's hidden size, which the tower's merger projects
    into. Raises ``InvalidMatchError`` once the file is known to be a Qwen3-VL projector: ``NotAMatchError``
    would let it register as an ``Unknown`` model with the reason only in the server log.
    """
    metadata = mod.metadata()
    try:
        variant = _variant_from_hidden_size(metadata.get("clip.vision.projection_dim"))
    except NotAMatchError as e:
        raise InvalidMatchError(f"unsupported Qwen3-VL vision tower: {e}") from e

    depth = load_bundled_qwen3_vl_config_dict(variant)["vision_config"]["depth"]
    state_dict = mod.load_state_dict()
    required = (f"v.blk.{depth - 1}.attn_qkv.weight", "v.patch_embd.weight.1", "v.position_embd.weight", "mm.2.weight")
    absent = [name for name in required if name not in state_dict]
    if metadata.get("clip.vision.block_count") != depth or absent:
        raise InvalidMatchError(
            f"this Qwen3-VL {variant.value} vision tower is incomplete or of another build: expected {depth} "
            f"blocks (tensors {', '.join(required)}); the file declares "
            f"{metadata.get('clip.vision.block_count')} and lacks {absent or 'none of them'}."
        )
    return variant


class Qwen3VLVisionTower_GGUF_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for the vision tower of a llama.cpp Qwen3-VL (``mmproj-*.gguf``).

    llama.cpp keeps the tower out of the language-tower GGUF, so a GGUF encoder cannot read reference images
    by itself. This file is that tower; the loader renames it into the HuggingFace ``Qwen3VLVisionModel`` the
    other encoders' towers are, so it stands in for the tower they would bring.

    Identified by its ``clip`` architecture, ``mmproj`` type and the ``qwen3vl_merger`` projector, which is
    what tells it from another model's vision tower; the variant is the width that projector emits.
    """

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3VLVisionTower] = Field(default=ModelType.Qwen3VLVisionTower)
    format: Literal[ModelFormat.GGUFQuantized] = Field(default=ModelFormat.GGUFQuantized)
    variant: Qwen3VLVariantType = Field(
        description="Which Qwen3-VL this tower belongs to. It pairs only with the encoder of the same variant."
    )
    cpu_only: bool | None = Field(
        default=None,
        description="Whether this model should run on CPU only. Set it like the encoder's: they must share a device",
    )

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        if mod.path.suffix.lower() != ".gguf":
            raise NotAMatchError(f"expected a .gguf file, got {mod.path.suffix or '(no suffix)'}")

        metadata = mod.metadata()
        if metadata.get("general.architecture") != "clip" or metadata.get("general.type") != "mmproj":
            raise NotAMatchError("not a llama.cpp mmproj GGUF")
        if metadata.get("clip.projector_type") != _MMPROJ_PROJECTOR:
            raise NotAMatchError(
                f"mmproj projector is {metadata.get('clip.projector_type')!r}, not {_MMPROJ_PROJECTOR!r}"
            )

        # Run even when the caller overrode `variant`: an override says which Qwen3-VL the file is, not that
        # its tensors are all there. `override_fields` is shared by every candidate config, so it is not popped.
        return cls(**{"variant": _variant_from_mmproj(mod), **override_fields})


_MINIMAX_H3_TE_METADATA_KEY = "minimax_h3_te"
_MINIMAX_H3_TE_HIDDEN_SIZE = 5120


class Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for MiniMax H3's truncated Qwen3-VL-32B conditioning encoder single files
    (Comfy-Org ``qwen3vl_32b_minimax_h3_*.safetensors`` and mirrors).

    These are NOT complete Qwen3-VL-32B checkpoints: the language stack is truncated to the 50
    layers H3 conditions on (the file's ``minimax_h3_te`` metadata records the contract:
    "unnormalized_hidden_after_layer_50"), the final norm and LM head are omitted, and the
    bf16/int8-convrot repacks quantize only the 50 language layers (vision tower stays bf16).

    Identified primarily by the explicit ``minimax_h3_te`` safetensors metadata; a structural
    fallback covers metadata-stripped re-uploads. ``Qwen3VLEncoder_Checkpoint_Config`` accepts only
    the two widths it can build (2560 and 4096), so neither config can claim the other's files.

    The nvfp4 repacks share this layout and are accepted here, but the loader rejects their
    quantization format early (header-only check) with a clear error - mirroring how the H3
    transformer checkpoint config treats fp8_scaled files.
    """

    base: Literal[BaseModelType.MiniMaxH3] = Field(default=BaseModelType.MiniMaxH3)
    type: Literal[ModelType.Qwen3VLEncoder] = Field(default=ModelType.Qwen3VLEncoder)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        if mod.path.suffix.lower() != ".safetensors":
            raise NotAMatchError(f"expected a .safetensors file, got {mod.path.suffix or '(no suffix)'}")

        state_dict = mod.load_state_dict()
        # The structural minimum holds on BOTH paths: a re-tagged arbitrary file must not install
        # on the strength of its metadata alone and fail only after the ~25 GiB load.
        if (
            "model.layers.0.self_attn.q_proj.weight" not in state_dict
            or "visual.blocks.0.attn.qkv.weight" not in state_dict
        ):
            raise NotAMatchError("state dict does not look like a MiniMax H3 Qwen3-VL-32B encoder")

        if _MINIMAX_H3_TE_METADATA_KEY not in mod.metadata():
            # Structural fallback for metadata-stripped re-uploads: additionally require the
            # 32B hidden size and no layer beyond the H3 truncation point. (A full 64-layer 32B
            # encoder is deliberately NOT matched - H3 conditioning requires the truncated stack
            # or the diffusers folder install.)
            embed = state_dict.get("model.embed_tokens.weight")
            shape = getattr(embed, "shape", ())
            if len(shape) < 2 or shape[1] != _MINIMAX_H3_TE_HIDDEN_SIZE:
                raise NotAMatchError("state dict does not look like a MiniMax H3 Qwen3-VL-32B encoder")
            if any(isinstance(key, str) and ".layers.50." in key for key in state_dict):
                raise NotAMatchError(
                    "state dict looks like a full (untruncated) Qwen3-VL-32B - MiniMax H3 requires the "
                    "50-layer truncated conditioning encoder"
                )

        return cls(**override_fields)
