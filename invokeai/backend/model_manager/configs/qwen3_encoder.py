import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, Optional, Self

from pydantic import Field
from safetensors import SafetensorError

from invokeai.backend.model_manager.configs.base import Checkpoint_Config_Base, Config_Base
from invokeai.backend.model_manager.configs.identification_utils import (
    InvalidMatchError,
    NotAMatchError,
    raise_for_class_name,
    raise_for_override_fields,
    raise_if_not_dir,
    raise_if_not_file,
    raise_if_sdnq_settings_unreadable,
)
from invokeai.backend.model_manager.model_on_disk import (
    ModelOnDisk,
    read_safetensors_header,
    read_safetensors_index,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, Qwen3VariantType
from invokeai.backend.model_manager.util.llamacpp_keys import is_llamacpp_decoder_state_dict
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.sdnq.detection import (
    folder_has_sdnq_marker,
    safetensors_have_sdnq_keys,
    safetensors_tensor_names,
)
from invokeai.backend.quantization.sdnq.loaders import sdnq_weight_shape
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor


def _has_qwen3_keys(state_dict: dict[str | int, Any]) -> bool:
    """Check if state dict contains Qwen3 model keys.

    Supports both:
    - PyTorch/diffusers format: model.layers.0., model.embed_tokens.weight
    - GGUF/llama.cpp format: blk.0., token_embd.weight
    """
    # PyTorch/diffusers format indicators
    pytorch_indicators = ["model.layers.0.", "model.embed_tokens.weight"]
    # GGUF/llama.cpp format indicators
    gguf_indicators = ["blk.0.", "token_embd.weight"]

    for key in state_dict.keys():
        if isinstance(key, str):
            # Check PyTorch format
            for indicator in pytorch_indicators:
                if key.startswith(indicator) or key == indicator:
                    return True
            # Check GGUF format
            for indicator in gguf_indicators:
                if key.startswith(indicator) or key == indicator:
                    return True
    return False


def _has_ggml_tensors(state_dict: dict[str | int, Any]) -> bool:
    """Check if state dict contains GGML tensors (GGUF quantized)."""
    return any(isinstance(v, GGMLTensor) for v in state_dict.values())


def _has_sdnq_tensors(state_dict: dict[str | int, Any]) -> bool:
    """Check if state dict contains SDNQTensor instances."""
    return any(isinstance(v, SDNQTensor) for v in state_dict.values())


def _has_sdnq_keys(state_dict: dict[str | int, Any]) -> bool:
    """Check if state dict has SDNQ-style keys (weight + scale pairs)."""
    keys = {k for k in state_dict.keys() if isinstance(k, str)}
    return any(key.endswith(".weight") and f"{key[: -len('.weight')]}.scale" in keys for key in keys)


_TEXT_ENCODER_SUBDIR = "text_encoder"


def resolve_qwen3_encoder_dir(model_path: Path) -> Path:
    """The directory a Qwen3 encoder's weights and quantization marker actually live in.

    Two layouts ship in the wild: a ``text_encoder+tokenizer`` download, where the weights sit under
    ``text_encoder/`` next to a sibling ``tokenizer/``, and a standalone ``text_encoder`` download
    whose files sit at the root. Identification and the loaders must resolve that the same way, or
    identification accepts a folder the loader then cannot open - so this is the one implementation,
    and `Qwen3EncoderSDNQLoader` calls it too.
    """
    nested = model_path / _TEXT_ENCODER_SUBDIR
    return nested if nested.is_dir() else model_path


def _encoder_dirs(mod: ModelOnDisk) -> tuple[Path, ...]:
    """The directories a Qwen3 encoder folder probe is allowed to look at.

    Deliberately not `mod.weight_files()`: that is an `rglob` over the whole tree, so for a full SDNQ
    pipeline bundle it finds the transformer's and VAE's shards and reports the *bundle* as an SDNQ
    encoder. The loaders only ever open the root or `text_encoder/`, so identification must judge the
    folder on exactly that set.
    """
    nested = mod.path / _TEXT_ENCODER_SUBDIR
    return (mod.path, nested) if nested.is_dir() else (mod.path,)


def _folder_tensor_names(mod: ModelOnDisk) -> set[str]:
    """Tensor names declared by the safetensors of the encoder folder at `mod.path`.

    Folder probes must not go through ``ModelOnDisk.load_state_dict()``. It refuses to pick a file
    when a folder holds more than one weight file and raises ``ValueError`` — not a
    ``NotAMatchError`` — which aborts that config's probe rather than declining the model, so a
    sharded encoder ends up stored as ``unknown``. Every folder-layout Qwen3 encoder we ship is
    sharded: the FLUX.2 Klein 4B/9B and Z-Image ``text_encoder`` downloads are 2-4 shards each.
    """
    names: set[str] = set()
    for folder in _encoder_dirs(mod):
        names |= safetensors_tensor_names(folder.glob("*.safetensors"))
    return names


def folder_is_sdnq_quantized(mod: ModelOnDisk, *, tolerate_deep_marker: bool = False) -> bool:
    """True if the Qwen3 encoder folder at `mod.path` holds SDNQ-quantized weights.

    `Qwen3Encoder_Qwen3Encoder_Config` and `Qwen3Encoder_SDNQ_Folder_Config` must be mutually
    exclusive: one rejects what the other requires. That only holds if both ask the *same* question,
    so both call this. They used to ask different ones — the unquantized config looked for the marker
    in `text_encoder/` as well and for keys across every shard, while the SDNQ config looked only at
    the root and only at safetensors sitting directly in it. A markerless SDNQ encoder in the nested
    `text_encoder/` layout was therefore rejected by *both* and stored as `unknown`.
    """
    for folder in _encoder_dirs(mod):
        try:
            if folder_has_sdnq_marker(folder):
                return True
        except RecursionError:
            if not tolerate_deep_marker:
                raise
    return safetensors_have_sdnq_keys(f for folder in _encoder_dirs(mod) for f in folder.glob("*.safetensors"))


def _has_t5_encoder_keys(state_dict: dict[str | int, Any]) -> bool:
    """Check if state dict looks like a llama.cpp T5 encoder.

    T5 encoder GGUFs (e.g. city96/t5-v1_1-xxl-encoder-gguf) also carry a ``token_embd.weight`` tensor,
    which makes them satisfy the Qwen3 GGUF key heuristic. But their transformer blocks use the ``enc.``
    prefix (``enc.blk.*``, ``enc.output_norm.weight``), which a Qwen3 encoder never has. We use this to
    keep the T5 and Qwen3 encoder configs mutually exclusive.
    """
    for key in state_dict.keys():
        if isinstance(key, str) and (key.startswith("enc.blk.") or key == "enc.output_norm.weight"):
            return True
    return False


def _has_gemma2_keys(state_dict: dict[str | int, Any]) -> bool:
    """Check if a state dict looks like a llama.cpp Gemma-2/3 model.

    Gemma GGUFs also carry ``token_embd.weight`` + ``blk.*`` keys, so they satisfy the generic Qwen3 GGUF
    heuristic (``_has_qwen3_keys``). But Gemma uses post-attention and post-feedforward RMSNorms
    (``blk.*.post_attention_norm``, ``blk.*.post_ffw_norm``) that a Qwen3 encoder never has (Qwen3 has
    ``attn_q_norm``/``attn_k_norm`` instead). We use this to keep the Gemma2 and Qwen3 encoder configs
    mutually exclusive so a Gemma GGUF is not misidentified as a Qwen3 encoder.
    """
    for key in state_dict.keys():
        if isinstance(key, str) and (".post_attention_norm" in key or ".post_ffw_norm" in key):
            return True
    return False


def _has_qwen_vl_visual_tower(tensor_names: Iterable[str | int]) -> bool:
    """Check if the tensor names bundle a Qwen-VL vision tower (Qwen2-VL / Qwen2.5-VL / Qwen3-VL).

    VL encoders ship a visual tower alongside the language model, whereas a text-only Qwen3 encoder
    never does. A VL file otherwise satisfies the Qwen3 key heuristic (it has ``model.layers.*`` /
    ``model.embed_tokens.weight`` too), so without this check it matches *both* the text-only Qwen3
    config and the VL config and the tiebreak can misroute it. We use it to keep them mutually exclusive.

    The predicate deliberately mirrors ``_is_qwen3_vl_encoder_state_dict`` (qwen3_vl_encoder.py) so both
    sides agree on what counts as a visual tower - crucially including the nested ``model.visual.*``
    layout that ComfyUI single-file Qwen3-VL checkpoints use. Matching only bare ``visual.blocks.*``
    missed that layout, letting a single-file Qwen3-VL 4B encoder match both configs and get misrouted to
    the text-only Qwen3 type - silently breaking the single-file/GGUF Krea-2 encoder install path.

    Takes any iterable of names so a folder probe can pass the union of its safetensors headers; a
    state dict iterates over its keys, so existing call sites are unaffected.
    """
    for key in tensor_names:
        if isinstance(key, str) and (key.startswith(("visual.", "model.visual.")) or ".visual." in key):
            return True
    return False


def _has_qwen3_specific_keys(tensor_names: Iterable[str | int]) -> bool:
    """Check for Qwen3-only QK-normalization weights (``q_norm``/``k_norm`` per attention block).

    Qwen3 adds an RMSNorm on the query and key projections that Qwen2 does not have. A Qwen2
    causal LM otherwise satisfies the generic ``_has_qwen3_keys`` heuristic (same ``model.layers.*``
    / ``model.embed_tokens.weight`` layout), so this is the discriminator that keeps a Qwen2 file
    from being accepted as a Qwen3 encoder the loader would fail to build. Covers both the
    PyTorch/diffusers naming and the llama.cpp/GGUF naming.

    Takes any iterable of names, so a folder probe can pass safetensors header keys instead of a
    state dict it cannot load.
    """
    for key in tensor_names:
        if not isinstance(key, str):
            continue
        if ".self_attn.q_norm." in key or ".self_attn.k_norm." in key:
            return True
        if ".attn_q_norm." in key or ".attn_k_norm." in key:  # llama.cpp / GGUF layout
            return True
    return False


def _has_qwen3_5_layers(tensor_names: Iterable[str | int]) -> bool:
    """Check for Qwen3.5's Gated DeltaNet layers, which a Qwen3 model never has.

    Qwen3.5 is as wide as Qwen3 at 4B (2560) and keeps the `model.layers.*` / `q_norm` naming on its
    full-attention layers, so it satisfies every heuristic above and would install as a Qwen3 4B
    encoder the Qwen3 loader cannot build. Its linear-attention layers are named `linear_attn` in
    PyTorch exports and `ssm_*` in llama.cpp ones.
    """
    return any(isinstance(key, str) and (".linear_attn." in key or ".ssm_" in key) for key in tensor_names)


_QWEN3_HIDDEN_SIZES = {
    1024: Qwen3VariantType.Qwen3_06B,
    2560: Qwen3VariantType.Qwen3_4B,
    4096: Qwen3VariantType.Qwen3_8B,
}


def qwen3_variant_from_hidden_size(hidden_size: Any) -> Optional[Qwen3VariantType]:
    """The Qwen3 variant of a hidden size, or None for a size no Qwen3 encoder comes in."""
    return _QWEN3_HIDDEN_SIZES.get(hidden_size) if isinstance(hidden_size, int) else None


def _get_qwen3_variant_from_state_dict(state_dict: dict[str | int, Any]) -> Optional[Qwen3VariantType]:
    """Determine Qwen3 variant (0.6B, 4B, or 8B) from state dict based on hidden_size.

    The hidden_size can be determined from the embed_tokens.weight tensor shape:
    - Qwen3 0.6B: hidden_size = 1024
    - Qwen3 4B: hidden_size = 2560
    - Qwen3 8B: hidden_size = 4096

    For GGUF format, the key is 'token_embd.weight'.
    For PyTorch format, the key is 'model.embed_tokens.weight'.
    """
    # Try to find embed_tokens weight
    embed_key = None
    for key in state_dict.keys():
        if isinstance(key, str):
            if key == "model.embed_tokens.weight" or key == "token_embd.weight":
                embed_key = key
                break

    if embed_key is None:
        return None

    tensor = state_dict[embed_key]

    # Get hidden_size from tensor shape
    # Shape is [vocab_size, hidden_size]
    if isinstance(tensor, GGMLTensor):
        # GGUF tensor
        if hasattr(tensor, "shape") and len(tensor.shape) >= 2:
            hidden_size = tensor.shape[1]
        else:
            return None
    elif hasattr(tensor, "shape"):
        # PyTorch tensor
        if len(tensor.shape) >= 2:
            hidden_size = tensor.shape[1]
        else:
            return None
    else:
        return None

    # Unknown sizes mean this is NOT a recognized Qwen3 variant (could be another causal LM in GGUF format such as
    # Mistral or Llama, which use identical llama.cpp key naming).
    return qwen3_variant_from_hidden_size(hidden_size)


def _has_expert_layers(tensor_names: Iterable[str | int]) -> bool:
    """Check for a mixture-of-experts feed-forward (`mlp.experts.*`), such as Qwen3MoE's.

    It has Qwen3's q_norm/k_norm too, but the dense `mlp.gate_proj` the loader builds is not there.
    """
    return any(isinstance(key, str) and ".mlp.experts." in key for key in tensor_names)


def _read_shard_descriptors(file: Path) -> dict[str, Any]:
    """The tensor descriptors of one safetensors file as objects, or {} where neither reader accepts the file.

    The loader also reads a descriptor written as an array, which `read_safetensors_header` refuses.
    `read_safetensors_index` reads both forms but wants the whole payload, which looking at shapes does not need.
    """
    try:
        return read_safetensors_header(file)
    except OSError:
        return {}
    except ValueError:
        pass
    try:
        header, _ = read_safetensors_index(file)
    except (OSError, SafetensorError):
        return {}
    return {
        name: dict(zip(("dtype", "shape", "data_offsets"), entry, strict=True)) if isinstance(entry, list) else entry
        for name, entry in header.items()
    }


def _read_folder_descriptors(folder: Path) -> dict[str, Any]:
    """The tensor descriptors of all safetensors directly in `folder`, the files the SDNQ loader reads."""
    descriptors: dict[str, Any] = {}
    for file in sorted(folder.glob("*.safetensors")):
        descriptors.update(_read_shard_descriptors(file))
    return descriptors


# What `Qwen3EncoderSDNQLoader` reads its model's sizes from, under exactly these names, and the attention head width
# it builds every Qwen3 size with.
QWEN3_EMBEDDING_WEIGHT = "model.embed_tokens.weight"
QWEN3_LAYER0_WEIGHTS = (
    "model.layers.0.self_attn.q_proj.weight",
    "model.layers.0.self_attn.k_proj.weight",
    "model.layers.0.mlp.gate_proj.weight",
)
QWEN3_HEAD_DIM = 128

# The QK-normalization weights of that model, which are the ones the loader loads. The layer number is spelled as the
# model spells it: a tensor under another spelling, such as "00", belongs to no layer and is ignored by the loader.
_QWEN3_QK_NORM_WEIGHT = re.compile(r"model\.layers\.(?:0|[1-9]\d*)\.self_attn\.[qk]_norm\.weight")


def _reject_weights_the_sdnq_loader_cannot_build(folder: Path) -> None:
    """Refuse SDNQ weights in `folder` that `Qwen3EncoderSDNQLoader` cannot build a Qwen3 from.

    It checks that the tensors the loader reads its configuration from are there, that the token embedding is
    two-dimensional, and that the QK-normalization weights the loader loads are there and as wide as it builds them.
    Anything else that stops a load is left to the loader.
    """
    headers = _read_folder_descriptors(folder)
    missing = [name for name in (QWEN3_EMBEDDING_WEIGHT, *QWEN3_LAYER0_WEIGHTS) if name not in headers]
    if missing:
        raise NotAMatchError(f"the SDNQ Qwen3 encoder loader builds from {missing}, which {folder} does not hold")
    embedding_shape = list(sdnq_weight_shape(folder, QWEN3_EMBEDDING_WEIGHT, headers))
    if len(embedding_shape) != 2:
        raise NotAMatchError(f"the SDNQ Qwen3 encoder loader needs a 2D token embedding, not {embedding_shape}")
    qk_norms = sorted(name for name in headers if _QWEN3_QK_NORM_WEIGHT.fullmatch(name))
    if not qk_norms:
        raise NotAMatchError(f"the SDNQ Qwen3 encoder loader needs q_norm/k_norm weights, which {folder} does not hold")
    for name in qk_norms:
        shape = list(sdnq_weight_shape(folder, name, headers))
        if shape != [QWEN3_HEAD_DIM]:
            raise NotAMatchError(
                f"{name} has shape {shape}; the SDNQ Qwen3 encoder loader builds {QWEN3_HEAD_DIM}-wide attention heads"
            )


def _qwen3_variant_from_sdnq_embedding(folder: Path) -> Optional[Qwen3VariantType]:
    """The variant named by the width the loader gives the token embedding of the SDNQ weights in `folder`."""
    headers = _read_folder_descriptors(folder)
    if QWEN3_EMBEDDING_WEIGHT not in headers:
        return None
    shape = sdnq_weight_shape(folder, QWEN3_EMBEDDING_WEIGHT, headers)
    return qwen3_variant_from_hidden_size(shape[1]) if len(shape) == 2 else None


class Qwen3Encoder_Checkpoint_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for single-file Qwen3 Encoder models (safetensors)."""

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3Encoder] = Field(default=ModelType.Qwen3Encoder)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    variant: Qwen3VariantType = Field(description="Qwen3 model size variant (4B or 8B)")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        cls._validate_looks_like_qwen3_model(mod)

        cls._validate_does_not_look_like_gguf_quantized(mod)

        # Determine variant from state dict
        variant = cls._get_variant_or_default(mod)

        variant = override_fields.pop("variant", None) or variant
        return cls(variant=variant, **override_fields)

    @classmethod
    def _get_variant_or_default(cls, mod: ModelOnDisk) -> Qwen3VariantType:
        """Get the variant from state dict, raising NotAMatch when the size does not match a known Qwen3 variant.

        We previously defaulted to 4B for unknown sizes, but that swallowed other causal-LM GGUFs
        (Mistral, Llama, ...) which share llama.cpp tensor naming with Qwen3.
        """
        state_dict = mod.load_state_dict()
        variant = _get_qwen3_variant_from_state_dict(state_dict)
        if variant is None:
            raise NotAMatchError("hidden size does not match a known Qwen3 variant")
        return variant

    @classmethod
    def _validate_looks_like_qwen3_model(cls, mod: ModelOnDisk) -> None:
        state_dict = mod.load_state_dict()
        if not _has_qwen3_keys(state_dict):
            raise NotAMatchError("state dict does not look like a Qwen3 model")
        # Reject T5 encoders: they share the token_embd.weight key with Qwen3 GGUFs but use the ``enc.``
        # block prefix, and must be classified as T5Encoder (Qwen3 encoders never have ``enc.blk.*`` keys).
        if _has_t5_encoder_keys(state_dict):
            raise NotAMatchError("state dict looks like a T5 encoder (has 'enc.blk.*' keys), not a Qwen3 encoder")
        # Reject Gemma-2/3 encoders: their GGUFs also carry token_embd.weight + blk.* keys but use
        # post-attention / post-feedforward norms a Qwen3 encoder never has; they must be classified as
        # Gemma2Encoder (otherwise a Gemma GGUF matches both configs and can be re-identified wrongly).
        if _has_gemma2_keys(state_dict):
            raise NotAMatchError(
                "state dict looks like a Gemma-2 encoder (has post_attention_norm/post_ffw_norm keys), "
                "not a Qwen3 encoder"
            )
        # Reject Qwen2.5-VL / Qwen2-VL encoders: they carry a visual tower and must be
        # classified as QwenVLEncoder (text-only Qwen3 encoders never have one).
        if _has_qwen_vl_visual_tower(state_dict):
            raise NotAMatchError(
                "state dict bundles a Qwen-VL visual tower; this is a Qwen-VL encoder, not a text-only Qwen3 encoder"
            )
        # Reject Qwen3.5: same width as Qwen3 at 4B, a different architecture (`Qwen35Encoder_*`).
        if _has_qwen3_5_layers(state_dict):
            raise NotAMatchError("state dict has Qwen3.5 linear-attention layers; this is a Qwen3.5 encoder, not Qwen3")

    @classmethod
    def _validate_does_not_look_like_gguf_quantized(cls, mod: ModelOnDisk) -> None:
        has_ggml = _has_ggml_tensors(mod.load_state_dict())
        if has_ggml:
            raise NotAMatchError("state dict looks like GGUF quantized")


# Transformers architectures the unquantized Qwen3 encoder config accepts.
_QWEN3_ENCODER_ARCHITECTURES = {
    "Qwen2VLForConditionalGeneration",
    "Qwen2ForCausalLM",
    "Qwen3ForCausalLM",
}

# Architectures the SDNQ Qwen encoder loaders can actually instantiate. Both the standalone
# Qwen3EncoderSDNQLoader and the FLUX.2 / Z-Image pipeline loaders reconstruct a text-only
# Qwen3Config + Qwen3ForCausalLM from the state dict, so they can only load a Qwen3 model: a Qwen2
# state dict lacks Qwen3-specific parameters (q/k normalization), and a Qwen-VL state dict also
# carries visual-tower weights. Accepting those classes during identification produces folders the
# loader's strict incomplete-load guard would reject, so the SDNQ paths must narrow to this set.
_SDNQ_LOADABLE_QWEN_ARCHITECTURES = {"Qwen3ForCausalLM"}


class Qwen3Encoder_Qwen3Encoder_Config(Config_Base):
    """Configuration for Qwen3 Encoder models in a diffusers-like format.

    The model weights are expected to be in a folder called text_encoder inside the model directory,
    compatible with Qwen2VLForConditionalGeneration or similar architectures used by Z-Image.
    """

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3Encoder] = Field(default=ModelType.Qwen3Encoder)
    format: Literal[ModelFormat.Qwen3Encoder] = Field(default=ModelFormat.Qwen3Encoder)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    variant: Qwen3VariantType = Field(description="Qwen3 model size variant (4B or 8B)")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)

        raise_for_override_fields(cls, override_fields)

        # Exclude full pipeline models - these should be matched as main models, not just Qwen3 encoders.
        # Full pipelines have model_index.json at root (diffusers format) or a transformer subfolder.
        model_index_path = mod.path / "model_index.json"
        transformer_path = mod.path / "transformer"
        if model_index_path.exists() or transformer_path.exists():
            raise NotAMatchError(
                "directory looks like a full diffusers pipeline (has model_index.json or transformer folder), "
                "not a standalone Qwen3 encoder"
            )

        # Check for text_encoder config - support both:
        # 1. Full model structure: model_root/text_encoder/config.json
        # 2. Standalone text_encoder download: model_root/config.json (when text_encoder subfolder is downloaded separately)
        config_path_nested = mod.path / "text_encoder" / "config.json"
        config_path_direct = mod.path / "config.json"

        if config_path_nested.exists():
            expected_config_path = config_path_nested
        elif config_path_direct.exists():
            # Standalone text_encoder downloads do not bundle tokenizer files. If we see tokenizer files at the
            # root next to config.json, this is a complete causal LM (TextLLM), not a Qwen3 encoder subfolder.
            tokenizer_files = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
            if any((mod.path / f).exists() for f in tokenizer_files):
                # Such a folder installs as a Text LLM that also serves as a Qwen3 encoder (see text_llm.py).
                raise NotAMatchError(
                    "directory looks like a complete causal LM (config.json and tokenizer files at root), "
                    "not a standalone Qwen3 encoder"
                )
            expected_config_path = config_path_direct
        else:
            raise NotAMatchError(
                f"unable to load config file(s): {{PosixPath('{config_path_nested}'): 'file does not exist'}}"
            )

        # Qwen3 uses Qwen2VLForConditionalGeneration or similar
        raise_for_class_name(expected_config_path, _QWEN3_ENCODER_ARCHITECTURES)

        # Reject SDNQ-quantized encoders so Qwen3Encoder_SDNQ_Folder_Config matches them instead.
        # A real SDNQ Qwen3 encoder has the same Qwen3 config class name as an unquantized one, so
        # without this guard both configs accept the folder — and since they share the Qwen3Encoder
        # type, the factory tiebreak is non-deterministic. If it picked this (unquantized) config,
        # the non-SDNQ loader would then mis-read the packed uint8 weights.
        cls._reject_if_sdnq_quantized(mod)

        # Determine variant from config.json hidden_size
        variant = cls._get_variant_from_config(expected_config_path)

        variant = override_fields.pop("variant", None) or variant
        return cls(variant=variant, **override_fields)

    @classmethod
    def _reject_if_sdnq_quantized(cls, mod: ModelOnDisk) -> None:
        # Shared with Qwen3Encoder_SDNQ_Folder_Config so the two configs cannot both reject (or both
        # accept) the same folder.
        # A marker nested too deep leaves it to the keys, here and in the SDNQ config, which refuses SDNQ weights whose
        # settings cannot be read. A Text LLM folder asks without this: nothing there would refuse them.
        if folder_is_sdnq_quantized(mod, tolerate_deep_marker=True):
            raise NotAMatchError("folder is SDNQ-quantized; use Qwen3Encoder_SDNQ_Folder_Config")

    @classmethod
    def _get_variant_from_config(cls, config_path) -> Qwen3VariantType:
        """Get variant from config.json based on hidden_size, or raise NotAMatch if unknown."""
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                config = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            raise NotAMatchError(f"unable to read Qwen3 config.json: {e}") from e

        hidden_size = config.get("hidden_size")
        variant = qwen3_variant_from_hidden_size(hidden_size)
        if variant is None:
            raise NotAMatchError(f"hidden_size {hidden_size} does not match a known Qwen3 variant")
        return variant


# The llama.cpp architecture `Qwen3EncoderGGUFLoader` builds a `Qwen3ForCausalLM` for. Exact on purpose: the MoE
# Qwen3 reports "qwen3moe" and has a different module tree.
_QWEN3_GGUF_ARCHITECTURES = frozenset({"qwen3"})


class Qwen3Encoder_GGUF_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for GGUF-quantized Qwen3 Encoder models."""

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3Encoder] = Field(default=ModelType.Qwen3Encoder)
    format: Literal[ModelFormat.GGUFQuantized] = Field(default=ModelFormat.GGUFQuantized)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    variant: Qwen3VariantType = Field(description="Qwen3 model size variant (4B or 8B)")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        cls._validate_looks_like_qwen3_model(mod)

        cls._validate_looks_like_gguf_quantized(mod)

        # Determine variant from state dict
        variant = cls._get_variant_or_default(mod)

        variant = override_fields.pop("variant", None) or variant
        return cls(variant=variant, **override_fields)

    @classmethod
    def _get_variant_or_default(cls, mod: ModelOnDisk) -> Qwen3VariantType:
        """Get the variant from state dict, raising NotAMatch when the size does not match a known Qwen3 variant.

        We previously defaulted to 4B for unknown sizes, but that swallowed other causal-LM GGUFs
        (Mistral, Llama, ...) which share llama.cpp tensor naming with Qwen3.
        """
        state_dict = mod.load_state_dict()
        variant = _get_qwen3_variant_from_state_dict(state_dict)
        if variant is None:
            raise NotAMatchError("hidden size does not match a known Qwen3 variant")
        return variant

    @classmethod
    def _validate_looks_like_qwen3_model(cls, mod: ModelOnDisk) -> None:
        state_dict = mod.load_state_dict()
        if not _has_qwen3_keys(state_dict):
            raise NotAMatchError("state dict does not look like a Qwen3 model")
        # Reject T5 encoders: they share the token_embd.weight key with Qwen3 GGUFs but use the ``enc.``
        # block prefix, and must be classified as T5Encoder (Qwen3 encoders never have ``enc.blk.*`` keys).
        if _has_t5_encoder_keys(state_dict):
            raise NotAMatchError("state dict looks like a T5 encoder (has 'enc.blk.*' keys), not a Qwen3 encoder")
        # Reject Gemma-2/3 encoders: their GGUFs also carry token_embd.weight + blk.* keys but use
        # post-attention / post-feedforward norms a Qwen3 encoder never has; they must be classified as
        # Gemma2Encoder (otherwise a Gemma GGUF matches both configs and can be re-identified wrongly).
        if _has_gemma2_keys(state_dict):
            raise NotAMatchError(
                "state dict looks like a Gemma-2 encoder (has post_attention_norm/post_ffw_norm keys), "
                "not a Qwen3 encoder"
            )
        # Reject Qwen2.5-VL / Qwen2-VL encoders: they carry a visual tower and must be
        # classified as QwenVLEncoder (text-only Qwen3 encoders never have one).
        if _has_qwen_vl_visual_tower(state_dict):
            raise NotAMatchError(
                "state dict bundles a Qwen-VL visual tower; this is a Qwen-VL encoder, not a text-only Qwen3 encoder"
            )
        # Reject Qwen3.5: same width as Qwen3 at 4B, a different architecture (`Qwen35Encoder_*`).
        if _has_qwen3_5_layers(state_dict):
            raise NotAMatchError("state dict has Qwen3.5 linear-attention layers; this is a Qwen3.5 encoder, not Qwen3")
        cls._reject_unsupported_architecture(mod, state_dict)

    @classmethod
    def _reject_unsupported_architecture(cls, mod: ModelOnDisk, state_dict: dict[str | int, Any]) -> None:
        """Accept a llama.cpp file only when its architecture metadata says it is the Qwen3 the loader builds.

        llama.cpp names tensors by role, not by architecture, so the key and width checks above cannot tell a
        Qwen3 from any other decoder of the same width: without this, a 4096-wide Llama or Mistral would pass as
        Qwen3 8B. A Qwen-VL language tower has no visual tower to probe for either (llama.cpp keeps that in a
        separate ``mmproj-*.gguf``), so it matches a text-only Qwen3 in full. Only the metadata separates them.
        """
        # `mod.metadata()` caches a GGUF's scalar fields across the whole identification sweep and
        # yields {} for anything it cannot read, so a non-GGUF simply finds no architecture here and
        # is left to `_validate_looks_like_gguf_quantized`.
        architecture = mod.metadata().get("general.architecture")
        # Checked first for its reason, which names the encoder type the file belongs to. Broader than the Qwen3-VL
        # config's exact match on purpose: rejecting a variant we cannot build (e.g. "qwen3vlmoe") is correct here,
        # whereas accepting one there would not be.
        if architecture is not None and architecture.startswith("qwen3vl"):
            raise NotAMatchError(
                f"GGUF architecture is {architecture!r}: this is a Qwen3-VL encoder (Krea-2 / Ideogram 4), "
                "not a text-only Qwen3 encoder"
            )
        # Only for llama.cpp-named files: theirs are the keys that say nothing about the architecture.
        if is_llamacpp_decoder_state_dict(state_dict) and architecture not in _QWEN3_GGUF_ARCHITECTURES:
            raise NotAMatchError(
                f"GGUF architecture is {architecture!r}; the Qwen3 encoder loader builds only "
                f"{sorted(_QWEN3_GGUF_ARCHITECTURES)}"
            )

    @classmethod
    def _validate_looks_like_gguf_quantized(cls, mod: ModelOnDisk) -> None:
        has_ggml = _has_ggml_tensors(mod.load_state_dict())
        if not has_ggml:
            raise NotAMatchError("state dict does not look like GGUF quantized")


class Qwen3Encoder_SDNQ_Config(Checkpoint_Config_Base, Config_Base):
    """Configuration for SDNQ-quantized Qwen3 Encoder models (single file)."""

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3Encoder] = Field(default=ModelType.Qwen3Encoder)
    format: Literal[ModelFormat.SDNQQuantized] = Field(default=ModelFormat.SDNQQuantized)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    variant: Qwen3VariantType = Field(description="Qwen3 model size variant (4B or 8B)")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)

        raise_for_override_fields(cls, override_fields)

        cls._validate_looks_like_qwen3_model(mod)

        cls._validate_looks_like_sdnq_quantized(mod)

        variant = cls._get_variant_or_default(mod)

        variant = override_fields.pop("variant", None) or variant
        return cls(variant=variant, **override_fields)

    @classmethod
    def _get_variant_or_default(cls, mod: ModelOnDisk) -> Qwen3VariantType:
        """Get variant from state dict, defaulting to 4B if unknown."""
        state_dict = mod.load_state_dict()
        variant = _get_qwen3_variant_from_state_dict(state_dict)
        return variant if variant is not None else Qwen3VariantType.Qwen3_4B

    @classmethod
    def _validate_looks_like_qwen3_model(cls, mod: ModelOnDisk) -> None:
        state_dict = mod.load_state_dict()
        if not _has_qwen3_keys(state_dict):
            raise NotAMatchError("state dict does not look like a Qwen3 model")
        # The SDNQ Qwen3 encoder loader always builds a text-only Qwen3ForCausalLM, so identification
        # must reject anything it cannot load. _has_qwen3_keys is generic across Qwen2/Qwen3/Qwen-VL:
        #  - a Qwen-VL file bundles a visual tower (unexpected weights), and
        #  - a Qwen2 causal LM lacks the Qwen3 QK-norm params (missing weights).
        # Mirror the folder config's architecture guard using the single file's state-dict keys.
        if _has_qwen_vl_visual_tower(state_dict):
            raise NotAMatchError(
                "state dict bundles a Qwen-VL visual tower; this is a Qwen-VL encoder, not a text-only Qwen3 encoder"
            )
        # Reject Qwen3.5: same width as Qwen3 at 4B, a different architecture (`Qwen35Encoder_*`).
        if _has_qwen3_5_layers(state_dict):
            raise NotAMatchError("state dict has Qwen3.5 linear-attention layers; this is a Qwen3.5 encoder, not Qwen3")
        if not _has_qwen3_specific_keys(state_dict):
            raise NotAMatchError(
                "state dict lacks Qwen3 QK-normalization (q_norm/k_norm) weights; looks like a Qwen2 model, "
                "which the SDNQ Qwen3 encoder loader cannot build"
            )

    @classmethod
    def _validate_looks_like_sdnq_quantized(cls, mod: ModelOnDisk) -> None:
        state_dict = mod.load_state_dict()
        if not _has_sdnq_tensors(state_dict) and not _has_sdnq_keys(state_dict):
            raise NotAMatchError("state dict does not look like SDNQ quantized")


class Qwen3Encoder_SDNQ_Folder_Config(Config_Base):
    """Configuration for folder-based SDNQ-quantized Qwen3 Encoder models.

    Used for SDNQ bundles where the text_encoder is a folder containing
    quantization_config.json and safetensors files with SDNQ keys.
    """

    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    type: Literal[ModelType.Qwen3Encoder] = Field(default=ModelType.Qwen3Encoder)
    format: Literal[ModelFormat.SDNQQuantized] = Field(default=ModelFormat.SDNQQuantized)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    variant: Qwen3VariantType = Field(description="Qwen3 model size variant (4B or 8B)")

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)

        raise_for_override_fields(cls, override_fields)

        # Exclude full pipeline models, mirroring Qwen3Encoder_Qwen3Encoder_Config. An SDNQ bundle's
        # transformer and VAE are SDNQ-quantized too, so without this the bundle root answers "yes"
        # to the SDNQ question and registers as a Qwen3 encoder whenever the Main config declines it
        # (an interrupted download, a corrupt model_index.json) - at a path this loader cannot open.
        cls._reject_if_pipeline(mod)

        # Shared with the rejection guard in Qwen3Encoder_Qwen3Encoder_Config: exactly one of the two
        # configs claims a given folder. A corrupt or foreign quantization_config.json falls through
        # to the key check there instead of aborting this probe with a JSONDecodeError.
        if not folder_is_sdnq_quantized(mod, tolerate_deep_marker=True):
            raise NotAMatchError("directory does not look like an SDNQ-quantized Qwen3 encoder")

        # A root config.json next to tokenizer files is a complete causal LM (TextLLM), not a Qwen3
        # *encoder* subfolder. Mirror the guard in Qwen3Encoder_Qwen3Encoder_Config so an SDNQ
        # causal-LM download is left to the TextLLM path instead of being stored as qwen3_encoder.
        cls._reject_if_complete_causal_lm(mod)

        # Being SDNQ-quantized is not enough: an SDNQ transformer, VAE or other component folder
        # also has a quantization_config.json with quant_method="sdnq". Without verifying the folder
        # is actually a Qwen3 encoder, such a folder would be stored as type=qwen3_encoder and only
        # blow up later in the loader when Qwen-specific weights are missing. Require either a Qwen3
        # architecture in the (text_encoder/)config.json or Qwen3-specific state-dict keys.
        cls._validate_is_qwen3_encoder(mod)

        raise_if_sdnq_settings_unreadable(resolve_qwen3_encoder_dir(mod.path))

        variant = override_fields.pop("variant", None) or cls._get_variant_from_dir(mod)
        return cls(variant=variant, **override_fields)

    @staticmethod
    def resolve_text_encoder_dir(model_path: Path) -> Path:
        """The directory `Qwen3EncoderSDNQLoader` opens for this config's weights and marker.

        Exposed on the config so the loader resolves the layout exactly as identification did, the
        way `T5Encoder_SDNQ_Config` already does for its own two layouts.
        """
        return resolve_qwen3_encoder_dir(model_path)

    @classmethod
    def _reject_if_pipeline(cls, mod: ModelOnDisk) -> None:
        # Same signals as Qwen3Encoder_Qwen3Encoder_Config: model_index.json at the root (diffusers
        # pipeline) or a transformer subfolder. A standalone encoder download has neither.
        if (mod.path / "model_index.json").exists() or (mod.path / "transformer").exists():
            raise NotAMatchError(
                "directory looks like a full diffusers pipeline (has model_index.json or transformer folder), "
                "not a standalone Qwen3 encoder"
            )

    @classmethod
    def _reject_if_complete_causal_lm(cls, mod: ModelOnDisk) -> None:
        # Only applies to the root-config layout: an encoder subfolder (text_encoder/config.json) is
        # unambiguous. When config.json sits at the root next to tokenizer files, this is a complete
        # causal LM, not a Qwen3 encoder subfolder (matches Qwen3Encoder_Qwen3Encoder_Config).
        if (mod.path / "text_encoder" / "config.json").exists():
            return
        if not (mod.path / "config.json").exists():
            return
        tokenizer_files = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json")
        if any((mod.path / f).exists() for f in tokenizer_files):
            raise NotAMatchError(
                "directory looks like a complete causal LM (config.json and tokenizer files at root), "
                "not a standalone Qwen3 encoder"
            )

    @classmethod
    def _validate_is_qwen3_encoder(cls, mod: ModelOnDisk) -> None:
        # Strongest signal: a transformers-style config.json naming the architecture. The SDNQ
        # encoder loader can only build Qwen3ForCausalLM, so we accept only that class here. Crucially,
        # when a config.json declares a *different* architecture (e.g. Qwen2ForCausalLM or the
        # multimodal Qwen2VLForConditionalGeneration), we reject rather than falling through to the
        # key heuristic: the loader would fail on the missing Qwen3 params / extra visual-tower
        # weights, so identification must not accept a folder it cannot load.
        for cfg_path in (mod.path / "config.json", mod.path / "text_encoder" / "config.json"):
            if not cfg_path.exists():
                continue
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except (json.JSONDecodeError, OSError, RecursionError):
                continue
            names: set[str] = set(cfg.get("architectures") or [])
            class_name = cfg.get("_class_name")
            if isinstance(class_name, str):
                names.add(class_name)
            if not names:
                continue
            if names & _SDNQ_LOADABLE_QWEN_ARCHITECTURES:
                return
            raise NotAMatchError(
                f"architecture {sorted(names)} is not loadable by the SDNQ Qwen3 encoder loader "
                "(only Qwen3ForCausalLM is supported)"
            )

        # Fallback for folders without a usable config.json architecture: check the tensor names. The
        # generic Qwen keys (model.layers. / model.embed_tokens.weight) are NOT enough — Qwen2 and
        # Qwen2-VL folders carry exactly the same ones, and the loader reconstructs a text-only
        # Qwen3ForCausalLM that fails on Qwen2's missing q/k-norm params and on Qwen-VL's visual
        # tower. Mirror the single-file path: reject a bundled visual tower and require the
        # Qwen3-only q/k-norm weights. An SDNQ transformer/VAE folder has transformer_blocks. /
        # decoder. keys instead and is rejected by both checks. Names come from the safetensors
        # headers because a sharded folder has no single state dict to load — that path used to
        # yield no signal at all and reject every sharded markerless SDNQ encoder.
        tensor_names = _folder_tensor_names(mod)

        if _has_qwen_vl_visual_tower(tensor_names):
            raise NotAMatchError(
                "state dict bundles a Qwen-VL visual tower; this is a Qwen-VL encoder, not a text-only Qwen3 encoder"
            )
        # Qwen3.5 has those weights too. Its config.json would say so, but it may be absent or unreadable.
        if _has_qwen3_5_layers(tensor_names):
            raise NotAMatchError("state dict has Qwen3.5 linear-attention layers; this is a Qwen3.5 encoder, not Qwen3")
        if _has_expert_layers(tensor_names):
            raise NotAMatchError(
                "state dict has mixture-of-experts layers; the SDNQ Qwen3 encoder loader builds only the dense Qwen3"
            )
        if _has_qwen3_specific_keys(tensor_names):
            folder = resolve_qwen3_encoder_dir(mod.path)
            # First, so that such settings are named: the shapes below are read through them.
            raise_if_sdnq_settings_unreadable(folder)
            _reject_weights_the_sdnq_loader_cannot_build(folder)
            return

        raise NotAMatchError(
            "directory does not look like a Qwen3 encoder (no Qwen3 config class, and no Qwen3-only "
            "q_norm/k_norm keys in the state dict)"
        )

    @classmethod
    def _get_variant_from_dir(cls, mod: ModelOnDisk) -> Qwen3VariantType:
        """The variant of the embedding's width, which is what the loader builds the encoder with.

        `config.json`'s `hidden_size` decides where the weights show no known width (no embedding under that name,
        or one of a width no Qwen3 size has), and 4B where no config says either. A config that is there but cannot
        be read is not the same as none: it may have named another size, so then the model is refused.
        """
        if variant := _qwen3_variant_from_sdnq_embedding(resolve_qwen3_encoder_dir(mod.path)):
            return variant

        unreadable: list[str] = []
        for cfg_path in (mod.path / "config.json", mod.path / "text_encoder" / "config.json"):
            if not cfg_path.exists():
                continue
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
            except (json.JSONDecodeError, OSError, RecursionError) as e:
                unreadable.append(f"{cfg_path} ({e})")
                continue
            if variant := qwen3_variant_from_hidden_size(cfg.get("hidden_size")):
                return variant
        if unreadable:
            raise InvalidMatchError(
                "the size of this Qwen3 encoder cannot be determined: its weight headers and SDNQ settings do not "
                f"show it and {', '.join(unreadable)} cannot be read. Download the file again or replace it."
            )
        return Qwen3VariantType.Qwen3_4B
