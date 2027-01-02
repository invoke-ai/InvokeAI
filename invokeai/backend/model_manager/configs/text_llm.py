from typing import (
    Literal,
    Self,
)

from pydantic import Field, model_validator
from typing_extensions import Any

from invokeai.backend.model_manager.configs.base import (
    Checkpoint_Config_Base,
    Config_Base,
    Diffusers_Config_Base,
    ModelRole,
)
from invokeai.backend.model_manager.configs.gemma4_encoder import is_ltx2_gemma4_encoder_folder
from invokeai.backend.model_manager.configs.identification_utils import (
    NotAMatchError,
    common_config_paths,
    get_class_name_from_config_dict_or_raise,
    get_config_dict_or_raise,
    raise_for_override_fields,
    raise_if_not_dir,
    raise_if_not_file,
)
from invokeai.backend.model_manager.configs.qwen3_5_encoder import (
    QWEN3_5_FINAL_NORM_VARIANTS,
    get_qwen3_5_variant,
    is_text_llm_qwen3_5_file,
    qwen3_5_final_norm_scale_problem,
    raise_for_unsupported_qwen3_5_quantization,
)
from invokeai.backend.model_manager.configs.qwen3_encoder import (
    folder_is_sdnq_quantized,
    qwen3_variant_from_hidden_size,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
    Qwen3VLVariantType,
)
from invokeai.backend.qwen3_5.qwen3_5_vl import QWEN3_5_VL_LANGUAGE_MODEL_PREFIX

# Gemma-2-2b's hidden size. Only this size is handled by the dedicated PiD Gemma2 encoder config; larger
# Gemma 2 variants (9B=3584, 27B=4608) are rejected there and must stay classifiable as a generic TextLLM.
_GEMMA2_2B_HIDDEN_SIZE = 2304

# Multimodal architectures the TextLLM loader builds with their vision tower, by the transformers auto class that
# builds them. `AutoModelForCausalLM` maps Gemma-4 onto its conditional-generation class, but Qwen3.5 onto the
# text-only `Qwen3_5ForCausalLM`, so the loader takes `AutoModelForImageTextToText` for the second set. Only listed
# classes are accepted, so a vision-language folder never becomes a TextLLM unless the loader is known to build it.
CAUSAL_LM_MULTIMODAL_TEXT_LLMS = frozenset({"Gemma4ForConditionalGeneration"})
IMAGE_TEXT_TO_TEXT_LLMS = frozenset({"Qwen3_5ForConditionalGeneration"})
_MULTIMODAL_TEXT_LLMS = CAUSAL_LM_MULTIMODAL_TEXT_LLMS | IMAGE_TEXT_TO_TEXT_LLMS

# Files that let `AutoProcessor` build the image side of a multimodal checkpoint.
_PROCESSOR_CONFIG_FILES = ("processor_config.json", "preprocessor_config.json")

_SUPPORTS_IMAGES_DESCRIPTION = (
    "Whether the model has a vision tower and processor, so Expand Prompt can condition on an image"
)


def _qwen3_encoder_roles(mod: ModelOnDisk, config_dict: dict[str, Any], class_name: str) -> list[ModelRole]:
    """The Qwen3 encoder role of a complete Qwen3 causal-LM folder.

    `Qwen3EncoderLoader` reads the standalone layout: config.json at the folder root, unquantized. Qwen2, Qwen-VL and
    quantized folders, and sizes no Qwen3 encoder comes in, serve no such role.
    """
    if class_name != "Qwen3ForCausalLM" or not (mod.path / "config.json").is_file():
        return []
    if "quantization_config" in config_dict or folder_is_sdnq_quantized(mod):
        return []
    variant = qwen3_variant_from_hidden_size(config_dict.get("hidden_size"))
    if variant is None:
        return []
    return [ModelRole(type=ModelType.Qwen3Encoder, format=ModelFormat.Qwen3Encoder, variant=variant)]


class TextLLM_Diffusers_Config(Diffusers_Config_Base, Config_Base):
    """Model config for a language model folder: a causal LM (Llama, Phi, Qwen, Mistral, ...) or an allow-listed
    vision-language model (Gemma-4, Qwen3.5)."""

    type: Literal[ModelType.TextLLM] = Field(default=ModelType.TextLLM)
    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    supports_images: bool = Field(default=False, description=_SUPPORTS_IMAGES_DESCRIPTION)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_dir(mod)

        raise_for_override_fields(cls, override_fields)

        # Check that the model's architecture is a causal language model.
        # This covers LlamaForCausalLM, PhiForCausalLM, Phi3ForCausalLM, Qwen2ForCausalLM,
        # MistralForCausalLM, GemmaForCausalLM, GPTNeoXForCausalLM, etc.
        config_dict = get_config_dict_or_raise(common_config_paths(mod.path))
        class_name = get_class_name_from_config_dict_or_raise(config_dict)
        if not class_name.endswith("ForCausalLM") and class_name not in _MULTIMODAL_TEXT_LLMS:
            raise NotAMatchError(f"model architecture '{class_name}' is not a causal language model")

        # During *automatic* classification, defer to the dedicated PiD Gemma2 encoder config — but only
        # for the hidden size that config actually accepts (2304 = Gemma-2-2b). Larger Gemma 2 variants
        # (9B=3584, 27B=4608) are rejected by the encoder config, so they must remain classifiable as a
        # generic TextLLM here rather than falling through to Unknown. An explicit `type=text_llm` request
        # always keeps the model as TextLLM (the generic AutoModelForCausalLM loader supports these).
        explicitly_requested_text_llm = override_fields.get("type") == ModelType.TextLLM
        if (
            not explicitly_requested_text_llm
            and class_name == "Gemma2ForCausalLM"
            and config_dict.get("hidden_size") == _GEMMA2_2B_HIDDEN_SIZE
        ):
            raise NotAMatchError(
                "architecture 'Gemma2ForCausalLM' (2304-dim Gemma-2-2b) is handled by the PiD encoder config, not TextLLM"
            )

        # Likewise defer to the LTX-2 Gemma-4 encoder config -- and only where it would actually
        # claim the folder (the LTX single-file layout), so stock sharded Gemma-4-12B stays a TextLLM.
        if not explicitly_requested_text_llm and is_ltx2_gemma4_encoder_folder(mod.path):
            raise NotAMatchError(
                f"architecture '{class_name}' in the LTX-2 single-file layout is handled by the LTX-2 Gemma-4 "
                "encoder config, not TextLLM"
            )

        # Verify tokenizer files exist to avoid runtime failures
        tokenizer_files = {"tokenizer.json", "tokenizer.model", "tokenizer_config.json"}
        if not any((mod.path / f).exists() for f in tokenizer_files):
            raise NotAMatchError(
                f"no tokenizer files found in '{mod.path}' "
                f"(expected at least one of: {', '.join(sorted(tokenizer_files))})"
            )

        # Only an allow-listed multimodal class is known to load with its vision tower through the generic loader.
        supports_images = (
            class_name in _MULTIMODAL_TEXT_LLMS
            and "vision_config" in config_dict
            and any((mod.path / f).exists() for f in _PROCESSOR_CONFIG_FILES)
        )
        return cls(
            **override_fields, supports_images=supports_images, roles=_qwen3_encoder_roles(mod, config_dict, class_name)
        )


class TextLLM_Checkpoint_Config(Checkpoint_Config_Base, Config_Base):
    """Model config for a single-file Qwen3.5 vision-language model, run as a text LLM.

    The layout is transformers' own `Qwen3_5ForConditionalGeneration` state dict, as ComfyUI exports the FLUX.3
    prompt upsampler (bf16, or `int8_tensorwise` with a multi-token-prediction head the loader drops). The file
    carries weights only; the loader supplies config, tokenizer and processor from the vendored Qwen3.5 assets,
    which exist for the 9B. The same file can also serve as a Qwen3.5 encoder for MOSS-Image when its final norm
    is unscaled.
    """

    type: Literal[ModelType.TextLLM] = Field(default=ModelType.TextLLM)
    format: Literal[ModelFormat.Checkpoint] = Field(default=ModelFormat.Checkpoint)
    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    # True for every file this config accepts: it requires the vision tower, and the processor is vendored.
    supports_images: bool = Field(default=True, description=_SUPPORTS_IMAGES_DESCRIPTION)

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise_if_not_file(mod)
        if mod.path.suffix.lower() != ".safetensors":
            raise NotAMatchError("a single-file Qwen3.5 vision-language model is a .safetensors file")

        raise_for_override_fields(cls, override_fields)

        state_dict = mod.load_state_dict()
        if not is_text_llm_qwen3_5_file(mod.path, state_dict):
            raise NotAMatchError(
                "state dict is not a whole Qwen3.5 vision-language model (model.language_model.*, model.visual.*, "
                "lm_head) of a size with a vendored config"
            )
        raise_for_unsupported_qwen3_5_quantization(mod, state_dict)
        variant = get_qwen3_5_variant(state_dict, QWEN3_5_VL_LANGUAGE_MODEL_PREFIX)
        roles = []
        # The Text LLM can decode a marked unrotated INT8 norm. The encoder role needs an unscaled final norm.
        if variant not in QWEN3_5_FINAL_NORM_VARIANTS or not qwen3_5_final_norm_scale_problem(
            state_dict, QWEN3_5_VL_LANGUAGE_MODEL_PREFIX
        ):
            roles.append(ModelRole(type=ModelType.Qwen35Encoder, variant=variant))
        return cls(**override_fields, roles=roles)


class TextLLM_Qwen3VLEncoder_Config(Checkpoint_Config_Base, Config_Base):
    """A single-file Qwen3-VL encoder in its Text LLM role: the whole Qwen3-VL Instruct chat model, run on text only.

    Never identified and never stored. `Qwen3VLEncoder_Checkpoint_Config` records the role, with this format and the
    variant, when its file can generate, and `roles.view_as` builds this config from the encoder record. The format
    names what the view loads, the encoder's file through the encoder's decode. A class of its own keeps the Qwen3.5
    checkpoint config as it is: no `variant` on its records, and no Qwen3-VL load path a record could be edited into.
    """

    type: Literal[ModelType.TextLLM] = Field(default=ModelType.TextLLM)
    format: Literal[ModelFormat.Qwen3VLEncoder] = Field(default=ModelFormat.Qwen3VLEncoder)
    base: Literal[BaseModelType.Any] = Field(default=BaseModelType.Any)
    variant: Qwen3VLVariantType = Field(description="Which Qwen3-VL the encoder file is")
    cpu_only: bool | None = Field(default=None, description="Whether this model should run on CPU only")
    # The vision tower stays on disk, so the view has no processor.
    supports_images: bool = Field(default=False, description=_SUPPORTS_IMAGES_DESCRIPTION)

    @model_validator(mode="after")
    def _is_an_encoder_view(self) -> Self:
        # `view_as` lists the encoder among the view's roles. Without it the fields come from elsewhere, such as a
        # Qwen3-VL encoder folder whose type was changed by hand, which this view cannot load.
        if not any(role.type == ModelType.Qwen3VLEncoder for role in self.roles):
            raise ValueError("a Qwen3-VL encoder's Text LLM view names the encoder among its roles")
        return self

    @classmethod
    def from_model_on_disk(cls, mod: ModelOnDisk, override_fields: dict[str, Any]) -> Self:
        raise NotAMatchError(
            "a Qwen3-VL encoder file serves as a Text LLM through its role; it is identified as the encoder"
        )
