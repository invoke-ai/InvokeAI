import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TypeVar,
    Union,
)

from pydantic import BaseModel, Discriminator, TypeAdapter, ValidationError
from typing_extensions import Annotated, Any

from invokeai.app.services.config.config_default import get_config
from invokeai.app.util.misc import uuid_string
from invokeai.backend.architectures import resolve_default_settings
from invokeai.backend.model_hash.model_hash import HASHING_ALGORITHMS
from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.birefnet import BiRefNet_Checkpoint_Config, BiRefNet_Diffusers_Config
from invokeai.backend.model_manager.configs.clip_embed import (
    CLIPEmbed_Checkpoint_G_Config,
    CLIPEmbed_Checkpoint_L_Config,
    CLIPEmbed_Diffusers_G_Config,
    CLIPEmbed_Diffusers_L_Config,
)
from invokeai.backend.model_manager.configs.clip_vision import CLIPVision_Diffusers_Config
from invokeai.backend.model_manager.configs.controlnet import (
    ControlAdapterDefaultSettings,
    ControlNet_Checkpoint_Anima_Config,
    ControlNet_Checkpoint_Flux2_Config,
    ControlNet_Checkpoint_FLUX_Config,
    ControlNet_Checkpoint_QwenImage_Config,
    ControlNet_Checkpoint_SD1_Config,
    ControlNet_Checkpoint_SD2_Config,
    ControlNet_Checkpoint_SDXL_Config,
    ControlNet_Checkpoint_ZImage_Config,
    ControlNet_Diffusers_FLUX_Config,
    ControlNet_Diffusers_SD1_Config,
    ControlNet_Diffusers_SD2_Config,
    ControlNet_Diffusers_SDXL_Config,
)
from invokeai.backend.model_manager.configs.default_settings import (
    WEIGHT_STORAGE,
    WEIGHT_STORAGE_VALUES,
    MainModelDefaultSettings,
)
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig
from invokeai.backend.model_manager.configs.flux_redux import FLUXRedux_Checkpoint_Config
from invokeai.backend.model_manager.configs.gemma2_encoder import (
    Gemma2Encoder_Gemma2Encoder_Config,
    Gemma2Encoder_GGUF_Config,
)
from invokeai.backend.model_manager.configs.gemma4_encoder import (
    Gemma4Encoder_Gemma4Encoder_LTX2_Config,
    Gemma4Encoder_GGUF_LTX2_Config,
)
from invokeai.backend.model_manager.configs.identification_utils import (
    FolderOfModelFilesError,
    InvalidMatchError,
    NotAMatchError,
)
from invokeai.backend.model_manager.configs.ip_adapter import (
    IPAdapter_Checkpoint_Anima_Config,
    IPAdapter_Checkpoint_FLUX_Config,
    IPAdapter_Checkpoint_SD1_Config,
    IPAdapter_Checkpoint_SD2_Config,
    IPAdapter_Checkpoint_SDXL_Config,
    IPAdapter_InvokeAI_SD1_Config,
    IPAdapter_InvokeAI_SD2_Config,
    IPAdapter_InvokeAI_SDXL_Config,
)
from invokeai.backend.model_manager.configs.kandinsky_image_sr import (
    KandinskyImageSR_Checkpoint_Config,
    KandinskyImageSR_Diffusers_Config,
    KandinskyImageSR_GGUF_Config,
)
from invokeai.backend.model_manager.configs.llava_onevision import LlavaOnevision_Diffusers_Config
from invokeai.backend.model_manager.configs.lora import (
    ControlLoRA_LyCORIS_FLUX_Config,
    ControlLoRA_LyCORIS_Krea2_Config,
    LoRA_Diffusers_Flux2_Config,
    LoRA_Diffusers_Flux3_Config,
    LoRA_Diffusers_FLUX_Config,
    LoRA_Diffusers_Ideogram4_Config,
    LoRA_Diffusers_MossImage_Config,
    LoRA_Diffusers_SD1_Config,
    LoRA_Diffusers_SD2_Config,
    LoRA_Diffusers_SD3_Config,
    LoRA_Diffusers_SDXL_Config,
    LoRA_Diffusers_ZImage_Config,
    LoRA_LyCORIS_Anima_Config,
    LoRA_LyCORIS_ErnieImage_Config,
    LoRA_LyCORIS_Flux2_Config,
    LoRA_LyCORIS_Flux3_Config,
    LoRA_LyCORIS_FLUX_Config,
    LoRA_LyCORIS_Ideogram4_Config,
    LoRA_LyCORIS_Krea2_Config,
    LoRA_LyCORIS_LTX2_Config,
    LoRA_LyCORIS_MiniMaxH3_Config,
    LoRA_LyCORIS_MiniMaxH3Image_Config,
    LoRA_LyCORIS_MossImage_Config,
    LoRA_LyCORIS_QwenImage21_Config,
    LoRA_LyCORIS_QwenImage_Config,
    LoRA_LyCORIS_SD1_Config,
    LoRA_LyCORIS_SD2_Config,
    LoRA_LyCORIS_SD3_Config,
    LoRA_LyCORIS_SDXL_Config,
    LoRA_LyCORIS_Wan_Config,
    LoRA_LyCORIS_ZImage_Config,
    LoRA_OMI_FLUX_Config,
    LoRA_OMI_SDXL_Config,
    LoraModelDefaultSettings,
)
from invokeai.backend.model_manager.configs.ltx2_duration_head import LTX2DurationHead_Checkpoint_Config
from invokeai.backend.model_manager.configs.main import (
    Main_BnBNF4_FLUX_Config,
    Main_Checkpoint_Anima_Config,
    Main_Checkpoint_ErnieImage_Config,
    Main_Checkpoint_Flux2_Config,
    Main_Checkpoint_Flux3_Config,
    Main_Checkpoint_FLUX_Config,
    Main_Checkpoint_Ideogram4_Config,
    Main_Checkpoint_Krea2_Config,
    Main_Checkpoint_LTX2_Config,
    Main_Checkpoint_MiniMaxH3_Config,
    Main_Checkpoint_MiniMaxH3Image_Config,
    Main_Checkpoint_MossImage_Config,
    Main_Checkpoint_QwenImage21_Config,
    Main_Checkpoint_QwenImage_Config,
    Main_Checkpoint_SD1_Config,
    Main_Checkpoint_SD2_Config,
    Main_Checkpoint_SD3_Config,
    Main_Checkpoint_SDXL_Config,
    Main_Checkpoint_SDXLRefiner_Config,
    Main_Checkpoint_Wan_Config,
    Main_Checkpoint_ZImage_Config,
    Main_Diffusers_CogView4_Config,
    Main_Diffusers_ErnieImage_Config,
    Main_Diffusers_Flux2_Config,
    Main_Diffusers_Flux3_Config,
    Main_Diffusers_FLUX_Config,
    Main_Diffusers_Ideogram4_Config,
    Main_Diffusers_Krea2_Config,
    Main_Diffusers_LTX2_Config,
    Main_Diffusers_MiniMaxH3_Config,
    Main_Diffusers_MiniMaxH3Image_Config,
    Main_Diffusers_MossImage_Config,
    Main_Diffusers_QwenImage21_Config,
    Main_Diffusers_QwenImage_Config,
    Main_Diffusers_SD1_Config,
    Main_Diffusers_SD2_Config,
    Main_Diffusers_SD3_Config,
    Main_Diffusers_SDXL_Config,
    Main_Diffusers_SDXLRefiner_Config,
    Main_Diffusers_SenseNova_Config,
    Main_Diffusers_Wan_Config,
    Main_Diffusers_ZImage_Config,
    Main_GGUF_Anima_Config,
    Main_GGUF_ErnieImage_Config,
    Main_GGUF_Flux2_Config,
    Main_GGUF_Flux3_Config,
    Main_GGUF_FLUX_Config,
    Main_GGUF_Ideogram4_Config,
    Main_GGUF_Krea2_Config,
    Main_GGUF_LTX2_Config,
    Main_GGUF_MossImage_Config,
    Main_GGUF_QwenImage21_Config,
    Main_GGUF_QwenImage_Config,
    Main_GGUF_SD3_Config,
    Main_GGUF_Wan_Config,
    Main_GGUF_ZImage_Config,
    Main_SDNQ_Diffusers_Flux2_Config,
    Main_SDNQ_Diffusers_FLUX_Config,
    Main_SDNQ_Diffusers_ZImage_Config,
    Main_SDNQ_Flux2_Config,
    Main_SDNQ_FLUX_Config,
    Main_SDNQ_ZImage_Config,
)
from invokeai.backend.model_manager.configs.mistral_encoder import (
    MistralEncoder_Checkpoint_Config,
    MistralEncoder_Diffusers_Config,
    MistralEncoder_GGUF_Config,
)
from invokeai.backend.model_manager.configs.pid_decoder import (
    PiDDecoder_Checkpoint_Flux2_Config,
    PiDDecoder_Checkpoint_FLUX_Config,
    PiDDecoder_Checkpoint_QwenImage_Config,
    PiDDecoder_Checkpoint_SD3_Config,
    PiDDecoder_Checkpoint_SDXL_Config,
)
from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_encoder import (
    Qwen3Encoder_Checkpoint_Config,
    Qwen3Encoder_GGUF_Config,
    Qwen3Encoder_Qwen3Encoder_Config,
    Qwen3Encoder_SDNQ_Config,
    Qwen3Encoder_SDNQ_Folder_Config,
)
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
    Qwen3VLEncoder_Checkpoint_Config,
    Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config,
    Qwen3VLEncoder_GGUF_Config,
    Qwen3VLEncoder_Qwen3VLEncoder_Config,
    Qwen3VLVisionTower_GGUF_Config,
)
from invokeai.backend.model_manager.configs.qwen_vl_encoder import (
    QwenVLEncoder_Checkpoint_Config,
    QwenVLEncoder_Diffusers_Config,
    QwenVLEncoder_GGUF_Config,
)
from invokeai.backend.model_manager.configs.sam3 import SAM3_Diffusers_Config
from invokeai.backend.model_manager.configs.siglip import SigLIP_Diffusers_Config
from invokeai.backend.model_manager.configs.spandrel import Spandrel_Checkpoint_Config
from invokeai.backend.model_manager.configs.t2i_adapter import (
    T2IAdapter_Diffusers_SD1_Config,
    T2IAdapter_Diffusers_SDXL_Config,
)
from invokeai.backend.model_manager.configs.t5_encoder import (
    T5Encoder_BnBLLMint8_Config,
    T5Encoder_Checkpoint_Config,
    T5Encoder_GGUF_Config,
    T5Encoder_SDNQ_Config,
    T5Encoder_T5Encoder_Config,
)
from invokeai.backend.model_manager.configs.text_llm import (
    TextLLM_Checkpoint_Config,
    TextLLM_Diffusers_Config,
    TextLLM_Qwen3VLEncoder_Config,
)
from invokeai.backend.model_manager.configs.textual_inversion import (
    TI_File_SD1_Config,
    TI_File_SD2_Config,
    TI_File_SDXL_Config,
    TI_Folder_SD1_Config,
    TI_Folder_SD2_Config,
    TI_Folder_SDXL_Config,
)
from invokeai.backend.model_manager.configs.tiny_autoencoder import (
    TinyAutoencoder_Checkpoint_Flux2_Config,
    TinyAutoencoder_Checkpoint_FLUX_Config,
    TinyAutoencoder_Checkpoint_LTX2_Config,
    TinyAutoencoder_Checkpoint_QwenImage21_Config,
    TinyAutoencoder_Checkpoint_SD1_Config,
    TinyAutoencoder_Checkpoint_SD3_Config,
    TinyAutoencoder_Checkpoint_SDXL_Config,
    TinyAutoencoder_Checkpoint_Wan_Config,
)
from invokeai.backend.model_manager.configs.unknown import Unknown_Config
from invokeai.backend.model_manager.configs.vae import (
    VAE_Checkpoint_Anima_Config,
    VAE_Checkpoint_Flux2_Config,
    VAE_Checkpoint_FLUX_Config,
    VAE_Checkpoint_QwenImage21_Config,
    VAE_Checkpoint_QwenImage_Config,
    VAE_Checkpoint_SD1_Config,
    VAE_Checkpoint_SD2_Config,
    VAE_Checkpoint_SD3_Config,
    VAE_Checkpoint_SDXL_Config,
    VAE_Checkpoint_Wan_Config,
    VAE_Diffusers_Flux2_Config,
    VAE_Diffusers_FLUX_Config,
    VAE_Diffusers_QwenImage21_Config,
    VAE_Diffusers_SD1_Config,
    VAE_Diffusers_SD3_Config,
    VAE_Diffusers_SDXL_Config,
    VAE_Diffusers_Wan_Config,
)
from invokeai.backend.model_manager.configs.wan_t5_encoder import (
    WanT5Encoder_GGUF_Config,
    WanT5Encoder_WanT5Encoder_Config,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk, read_safetensors_header
from invokeai.backend.model_manager.search import MODEL_FOLDER_MARKER_FILES
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelSourceType,
    ModelType,
    variant_type_adapter,
)
from invokeai.backend.quantization.fp8_scaled import (
    INVOKEAI_GENERATED_FP8_HINT,
    header_is_mxfp8,
    parse_quantization_metadata,
)
from invokeai.backend.quantization.gguf.loaders import COMFY_QUANT_KEY_PREFIX, parse_gguf_convrot_markers

logger = logging.getLogger(__name__)

_FP8_SAFETENSORS_DTYPES = frozenset({"F8_E4M3", "F8_E5M2"})

# What single-file checkpoints bundle beside their denoiser. Float8 weights there say nothing about the denoiser.
_BUNDLED_COMPONENT_KEY_PREFIXES = ("cond_stage_model.", "conditioner.", "first_stage_model.", "text_encoders.", "vae.")

# Where a diffusers folder keeps its denoiser. A single-component folder (a ControlNet) keeps it at the root.
_DENOISER_SUBFOLDERS = frozenset({"transformer", "unet"})

# The `.safetensors` twins of the LoRA/embedding markers in MODEL_FOLDER_MARKER_FILES. Not in that set: ModelSearch
# treats these as single files. Identification still spares a folder that holds one.
_SAFETENSORS_FOLDER_MARKERS = frozenset({"pytorch_lora_weights.safetensors", "learned_embeds.safetensors"})

SettingsT = TypeVar("SettingsT", bound=BaseModel)


def _denoiser_stores_float8_weights(
    mod: ModelOnDisk, *, mxfp8_is_lossy: bool = True, skip_generated_fp8_default: bool = False
) -> bool:
    """Whether the denoiser's weights are stored in a float8 the storage cast can reproduce, judged by the safetensors
    headers and never by a file name.

    Only headers are read, a few KB each. A header that cannot be read is no evidence of float8 weights: identification
    did not need that file, and picking a default setting is no reason to fail an install.

    Scaled fp8 checkpoints count too. They briefly did not: FP8 Storage used to fold their per-tensor scales away and
    let the layerwise cast re-encode the result as *unscaled* fp8, which on `flux-2-klein-4b-fp8` flushed 3.4% of the
    weights to zero for the byte count the file already had. The loaders now keep such a file in its own scaled form
    instead, so switching the setting on is lossless and worth doing by default.

    A float8 tensor named as a scale (`<layer>.weight_scale`) is not evidence: nvfp4 stores its block scales in
    F8_E4M3 beside a packed U8 weight, and they are not fp8 weights. For such a build FP8 Storage would store only the
    layers the file ships in full precision, a lossy trade rather than the lossless keep a scaled-fp8 file gets, so
    it is left to the user instead of switched on. An nvfp4 file that also stores scaled fp8 weights (Qwen-Image's
    nvfp4 build) still counts.

    A file whose fp8 weights all carry an MX block-scale grid (MXFP8, `header_is_mxfp8`) does not count either. The
    loaders unpack its block-scaled layers to bf16, and FP8 Storage would cast them back to fp8 without the block
    scale: blocks whose scale is far below 1 flush to zero. Like bf16, it is left to the user, who can still switch it
    on knowingly. A file that mixes MX layers with scaled fp8 layers still counts: its scaled layers stay packed, the
    model then holds fp8 weights and the cast is skipped, so the MX layers are never re-encoded. `mxfp8_is_lossy` is
    False for Wan, whose loader never re-encodes a layer it unpacked with its scale.
    """
    if mod.path.is_file():
        candidates = [mod.path]
    else:
        candidates = [
            path
            for path in mod.weight_files()
            if path.parent == mod.path or path.relative_to(mod.path).parts[0] in _DENOISER_SUBFOLDERS
        ]

    stores_float8 = False
    stores_invoke_scaled_fp8 = False
    denoiser_header: dict[str, Any] = {}
    for path in candidates:
        if path.suffix != ".safetensors":
            continue
        try:
            header = read_safetensors_header(path)
        except (OSError, ValueError) as e:
            logger.debug(f"Could not read the safetensors header of {path} to look for float8 weights: {e}")
            continue
        denoiser = {key: info for key, info in header.items() if not key.startswith(_BUNDLED_COMPONENT_KEY_PREFIXES)}
        denoiser_header.update(denoiser)
        if skip_generated_fp8_default:
            stores_invoke_scaled_fp8 = stores_invoke_scaled_fp8 or any(
                isinstance(hint, dict) and hint.get(INVOKEAI_GENERATED_FP8_HINT) is True
                for hint in parse_quantization_metadata(mod.metadata(path)).values()
            )
        stores_float8 = stores_float8 or any(
            isinstance(info, dict) and info.get("dtype") in _FP8_SAFETENSORS_DTYPES
            for key, info in denoiser.items()
            if not key.endswith("_scale")
        )
    return stores_float8 and not stores_invoke_scaled_fp8 and not (mxfp8_is_lossy and header_is_mxfp8(denoiser_header))


def _identified_default_settings(
    recommended: SettingsT | None,
    settings_cls: type[SettingsT],
    mod: ModelOnDisk,
    override_fields: dict[str, Any] | None,
    # Quoted: `AnyModelConfig` is the union of the concrete config classes and is assembled further down
    # this module. `Config_Base` would not do — it declares none of base/type/format, which only a concrete
    # class does (enforced by `__pydantic_init_subclass__`).
    config: "AnyModelConfig",
    weight_storage_if_supported: bool = False,
) -> SettingsT | None:
    """Layer install settings and applicable storage defaults over the model's recommendations.

    An install setting wins over detection in both directions. Fields the settings class does not have (a main-model
    field sent along with a LoRA install) are dropped, since nothing would read them.

    FP8 Storage is enabled only where the model's own loader implements it. It used to be enabled for any float8
    denoiser whose format was not already quantized, which wrote `fp8_storage: true` onto records whose loader ignores
    it -- a Wan fp8 install was told its weights were halved and then loaded at bf16 size. `fp8_storage_verdict` is the
    same answer the loader gate and the API row give; see `load/fp8_capability.py`.

    A request sent with the install is dropped for such a model rather than stored. The detail panel does not offer the
    control where the loader ignores it, so a stored `true` would be a value nobody can see or clear again -- and the
    Add Models flow has one FP8 Storage checkbox for whatever is being installed, so it is easy to send for a model
    that cannot use it.
    """
    requested = (override_fields or {}).get("default_settings") or {}
    update = {
        name: value for name, value in requested.items() if name in settings_cls.model_fields and value is not None
    }

    # Imported here, not at module scope: `model_loader_registry` imports this module, so the reverse edge would close
    # a cycle. Identification runs long after import time, and the import is a `sys.modules` hit after the first.
    from invokeai.backend.model_manager.load.fp8_capability import (
        fp8_storage_verdict,
        weight_storage_options_for_config,
    )

    options = weight_storage_options_for_config(config)
    migrated = "dense" in options
    selector_requested = "weight_storage" in requested
    selector_reset = selector_requested and requested["weight_storage"] is None
    selector_supported = "weight_storage" in settings_cls.model_fields
    skipped = unsupported_weight_storage_preference(
        config, requested.get("weight_storage"), weight_storage_if_supported, options=options
    )

    if skipped is not None:
        selector_requested = False
        update.pop("weight_storage", None)
        update.pop("fp8_storage", None)
    elif selector_requested and not selector_reset:
        choice = requested["weight_storage"]
        if choice != "default" and choice not in options:
            available = ", ".join(options)
            raise ValueError(
                f"Weight storage choice {choice!r} is unavailable for {config.base.value}/{config.type.value}/"
                f"{config.format.value}. Supported choices are: {available}."
            )
        if choice == "default":
            # Some model types have no selector field. Default is still a valid neutral install choice for them.
            if selector_supported:
                update["weight_storage"] = choice
            update.pop("fp8_storage", None)
        elif selector_supported:
            update["weight_storage"] = choice
            # The old switch remains true only when it itself expresses the legacy FP8 choice.
            update["fp8_storage"] = True if choice == "fp8" else None
        else:
            # Non-selector settings can still honor the legacy FP8 action where their loader supports it.
            update["fp8_storage"] = True
    elif selector_reset:
        # An explicit selector reset wins over a conflicting compatibility switch.
        update.pop("fp8_storage", None)

    if not fp8_storage_verdict(config.base, config.type, config.format).supported:
        update.pop("fp8_storage", None)
    elif (
        not selector_requested
        and "fp8_storage" not in update
        and not migrated
        and _denoiser_stores_float8_weights(
            # Wan is lossless: `_load_from_singlefile` in load/model_loaders/wan.py passes a `skip=` that keeps every scaled
            # layer out of the cast.
            mod,
            mxfp8_is_lossy=config.base != BaseModelType.Wan,
            skip_generated_fp8_default=(
                config.base is BaseModelType.LTX2 and getattr(config, "generation", None) == "2.5"
            ),
        )
    ):
        logger.info(f"{mod.name}: denoiser weights are stored in float8, enabling FP8 Storage by default")
        update["fp8_storage"] = True

    if not update:
        return recommended
    current = recommended.model_dump() if recommended is not None else {}
    return settings_cls.model_validate({**current, **update})


def unsupported_weight_storage_preference(
    config: "AnyModelConfig",
    choice: Any,
    weight_storage_if_supported: bool,
    *,
    options: tuple[WEIGHT_STORAGE, ...] | None = None,
) -> WEIGHT_STORAGE | None:
    """Return a known, unsupported storage token only when an install explicitly allows skipping it."""
    if not weight_storage_if_supported or choice not in WEIGHT_STORAGE_VALUES or choice == "default":
        return None

    if options is None:
        from invokeai.backend.model_manager.load.fp8_capability import weight_storage_options_for_config

        options = weight_storage_options_for_config(config)

    return choice if choice not in options else None


def validate_weight_storage_choice(
    config: "AnyModelConfig", choice: Any, weight_storage_if_supported: bool
) -> WEIGHT_STORAGE | None:
    """Validate one requested choice and return it when preference mode skips it."""
    if choice is None or choice == "default":
        return None

    from invokeai.backend.model_manager.load.fp8_capability import weight_storage_options_for_config

    options = weight_storage_options_for_config(config)
    skipped = unsupported_weight_storage_preference(config, choice, weight_storage_if_supported, options=options)
    if choice not in options and skipped is None:
        available = ", ".join(options)
        raise ValueError(
            f"Weight storage choice {choice!r} is unavailable for {config.base.value}/{config.type.value}/"
            f"{config.format.value}. Supported choices are: {available}."
        )
    return skipped


def _validate_weight_storage_choice(
    config: "AnyModelConfig", override_fields: dict[str, Any] | None, weight_storage_if_supported: bool = False
) -> None:
    requested = (override_fields or {}).get("default_settings") or {}
    if not isinstance(requested, dict) or "weight_storage" not in requested:
        return

    validate_weight_storage_choice(config, requested["weight_storage"], weight_storage_if_supported)


app_config = get_config()

#: The suffixes of the files the factory identifies as single-file models, and looks for in a folder without a
#: recognized model config.
SINGLE_FILE_MODEL_SUFFIXES = {
    ".safetensors",
    ".ckpt",
    ".pt",
    ".pth",
    ".bin",
    ".gguf",
    ".onnx",
}

# Known config file names for diffusers/transformers models
_CONFIG_FILES = {
    "model_index.json",
    "modular_model_index.json",
    "config.json",
}

# Maximum number of files in a directory to be considered a model
_MAX_FILES_IN_MODEL_DIR = 50

# Maximum depth to search for model files in directories
_MAX_SEARCH_DEPTH = 2

# Classes introduced by the versions pinned by this checkout may not exist in the interpreter used by
# lightweight config tests. Keep explicit markers only for those newly supported classes; established
# classes are resolved from the installed Diffusers/Transformers exports below.
_PINNED_MODEL_CLASS_MARKERS = {
    "Krea2Pipeline",
    # MOSS-Image's pipeline is remote code upstream; its classes are vendored under invokeai/backend/moss_image.
    "MOSSImagePipeline",
    # Kandinsky ImageSR's pipeline lives in kandinskylab's own package; its transformer is vendored under
    # invokeai/backend/kandinsky_image_sr.
    "KandinskyImageSRPipeline",
}


def _is_known_model_marker(config_name: str, config: Any) -> bool:
    """Return whether a root config names a class/model type provided by our model libraries."""
    import diffusers
    import transformers
    from diffusers import ModularPipeline
    from diffusers.models.modeling_utils import ModelMixin
    from diffusers.pipelines.pipeline_utils import DiffusionPipeline
    from transformers import PretrainedConfig, PreTrainedModel
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES

    if not isinstance(config, dict):
        return False

    def has_model_export(module: Any, name: Any, expected_bases: tuple[type, ...]) -> bool:
        if not isinstance(name, str) or not name:
            return False
        try:
            exported = getattr(module, name, None)
            return (
                isinstance(exported, type) and exported not in expected_bases and issubclass(exported, expected_bases)
            )
        except Exception:
            return False

    if config_name in ("model_index.json", "modular_model_index.json"):
        class_name = config.get("_class_name")
        # Non-str _class_name (e.g. a list) must read as "not a marker", not TypeError on the set lookup.
        # A modular_model_index.json names a ModularPipeline, which does not derive from DiffusionPipeline.
        return (isinstance(class_name, str) and class_name in _PINNED_MODEL_CLASS_MARKERS) or has_model_export(
            diffusers, class_name, (DiffusionPipeline, ModularPipeline)
        )

    class_name = config.get("_class_name")
    if (
        (isinstance(class_name, str) and class_name in _PINNED_MODEL_CLASS_MARKERS)
        or has_model_export(diffusers, class_name, (ModelMixin, DiffusionPipeline))
        or has_model_export(transformers, class_name, (PreTrainedModel, PretrainedConfig))
    ):
        return True
    model_type = config.get("model_type")
    if model_type == "neo_chat" and config.get("architectures") == ["NEOChatModel"]:
        return True
    if isinstance(model_type, str) and model_type in CONFIG_MAPPING_NAMES:
        return True
    architectures = config.get("architectures")
    return isinstance(architectures, list) and any(
        has_model_export(transformers, name, (PreTrainedModel,)) for name in architectures
    )


# The types are listed explicitly because IDEs/LSPs can't identify the correct types
# when AnyModelConfig is constructed dynamically using ModelConfigBase.all_config_classes
AnyModelConfig = Annotated[
    Union[
        # Main (Pipeline) - diffusers format
        Annotated[Main_Diffusers_SD1_Config, Main_Diffusers_SD1_Config.get_tag()],
        Annotated[Main_Diffusers_SD2_Config, Main_Diffusers_SD2_Config.get_tag()],
        Annotated[Main_Diffusers_SDXL_Config, Main_Diffusers_SDXL_Config.get_tag()],
        Annotated[Main_Diffusers_SDXLRefiner_Config, Main_Diffusers_SDXLRefiner_Config.get_tag()],
        Annotated[Main_Diffusers_SD3_Config, Main_Diffusers_SD3_Config.get_tag()],
        Annotated[Main_Diffusers_FLUX_Config, Main_Diffusers_FLUX_Config.get_tag()],
        Annotated[Main_Diffusers_Flux2_Config, Main_Diffusers_Flux2_Config.get_tag()],
        Annotated[Main_Diffusers_CogView4_Config, Main_Diffusers_CogView4_Config.get_tag()],
        Annotated[Main_Diffusers_QwenImage_Config, Main_Diffusers_QwenImage_Config.get_tag()],
        Annotated[Main_Diffusers_QwenImage21_Config, Main_Diffusers_QwenImage21_Config.get_tag()],
        Annotated[Main_Diffusers_Wan_Config, Main_Diffusers_Wan_Config.get_tag()],
        Annotated[Main_Diffusers_ZImage_Config, Main_Diffusers_ZImage_Config.get_tag()],
        Annotated[Main_Diffusers_ErnieImage_Config, Main_Diffusers_ErnieImage_Config.get_tag()],
        Annotated[Main_Diffusers_Ideogram4_Config, Main_Diffusers_Ideogram4_Config.get_tag()],
        Annotated[Main_Diffusers_Krea2_Config, Main_Diffusers_Krea2_Config.get_tag()],
        Annotated[Main_Diffusers_Flux3_Config, Main_Diffusers_Flux3_Config.get_tag()],
        Annotated[Main_Diffusers_MiniMaxH3_Config, Main_Diffusers_MiniMaxH3_Config.get_tag()],
        Annotated[Main_Diffusers_MiniMaxH3Image_Config, Main_Diffusers_MiniMaxH3Image_Config.get_tag()],
        Annotated[Main_Diffusers_LTX2_Config, Main_Diffusers_LTX2_Config.get_tag()],
        Annotated[Main_Diffusers_MossImage_Config, Main_Diffusers_MossImage_Config.get_tag()],
        Annotated[Main_Diffusers_SenseNova_Config, Main_Diffusers_SenseNova_Config.get_tag()],
        # Main (Pipeline) - checkpoint format
        # IMPORTANT: FLUX.2 must be checked BEFORE FLUX.1 because FLUX.2 has specific validation
        # that will reject FLUX.1 models, but FLUX.1 validation may incorrectly match FLUX.2 models
        Annotated[Main_Checkpoint_SD1_Config, Main_Checkpoint_SD1_Config.get_tag()],
        Annotated[Main_Checkpoint_SD2_Config, Main_Checkpoint_SD2_Config.get_tag()],
        Annotated[Main_Checkpoint_SDXL_Config, Main_Checkpoint_SDXL_Config.get_tag()],
        Annotated[Main_Checkpoint_SDXLRefiner_Config, Main_Checkpoint_SDXLRefiner_Config.get_tag()],
        Annotated[Main_Checkpoint_Flux2_Config, Main_Checkpoint_Flux2_Config.get_tag()],
        Annotated[Main_Checkpoint_FLUX_Config, Main_Checkpoint_FLUX_Config.get_tag()],
        Annotated[Main_Checkpoint_QwenImage_Config, Main_Checkpoint_QwenImage_Config.get_tag()],
        Annotated[Main_Checkpoint_QwenImage21_Config, Main_Checkpoint_QwenImage21_Config.get_tag()],
        Annotated[Main_Checkpoint_Wan_Config, Main_Checkpoint_Wan_Config.get_tag()],
        Annotated[Main_Checkpoint_ZImage_Config, Main_Checkpoint_ZImage_Config.get_tag()],
        Annotated[Main_Checkpoint_ErnieImage_Config, Main_Checkpoint_ErnieImage_Config.get_tag()],
        Annotated[Main_Checkpoint_Ideogram4_Config, Main_Checkpoint_Ideogram4_Config.get_tag()],
        Annotated[Main_Checkpoint_Krea2_Config, Main_Checkpoint_Krea2_Config.get_tag()],
        Annotated[Main_Checkpoint_Flux3_Config, Main_Checkpoint_Flux3_Config.get_tag()],
        Annotated[Main_Checkpoint_Anima_Config, Main_Checkpoint_Anima_Config.get_tag()],
        Annotated[Main_Checkpoint_MiniMaxH3_Config, Main_Checkpoint_MiniMaxH3_Config.get_tag()],
        Annotated[Main_Checkpoint_MiniMaxH3Image_Config, Main_Checkpoint_MiniMaxH3Image_Config.get_tag()],
        Annotated[Main_Checkpoint_LTX2_Config, Main_Checkpoint_LTX2_Config.get_tag()],
        Annotated[Main_Checkpoint_MossImage_Config, Main_Checkpoint_MossImage_Config.get_tag()],
        # Main (Pipeline) - quantized formats
        # IMPORTANT: FLUX.2 must be checked BEFORE FLUX.1 because FLUX.2 has specific validation
        # that will reject FLUX.1 models, but FLUX.1 validation may incorrectly match FLUX.2 models
        Annotated[Main_BnBNF4_FLUX_Config, Main_BnBNF4_FLUX_Config.get_tag()],
        Annotated[Main_GGUF_Flux2_Config, Main_GGUF_Flux2_Config.get_tag()],
        Annotated[Main_GGUF_FLUX_Config, Main_GGUF_FLUX_Config.get_tag()],
        Annotated[Main_GGUF_QwenImage_Config, Main_GGUF_QwenImage_Config.get_tag()],
        Annotated[Main_GGUF_QwenImage21_Config, Main_GGUF_QwenImage21_Config.get_tag()],
        Annotated[Main_GGUF_Wan_Config, Main_GGUF_Wan_Config.get_tag()],
        Annotated[Main_GGUF_ZImage_Config, Main_GGUF_ZImage_Config.get_tag()],
        Annotated[Main_GGUF_Krea2_Config, Main_GGUF_Krea2_Config.get_tag()],
        Annotated[Main_GGUF_Flux3_Config, Main_GGUF_Flux3_Config.get_tag()],
        Annotated[Main_GGUF_Ideogram4_Config, Main_GGUF_Ideogram4_Config.get_tag()],
        Annotated[Main_GGUF_ErnieImage_Config, Main_GGUF_ErnieImage_Config.get_tag()],
        Annotated[Main_GGUF_LTX2_Config, Main_GGUF_LTX2_Config.get_tag()],
        Annotated[Main_GGUF_MossImage_Config, Main_GGUF_MossImage_Config.get_tag()],
        Annotated[Main_GGUF_Anima_Config, Main_GGUF_Anima_Config.get_tag()],
        Annotated[Main_Checkpoint_SD3_Config, Main_Checkpoint_SD3_Config.get_tag()],
        Annotated[Main_GGUF_SD3_Config, Main_GGUF_SD3_Config.get_tag()],
        # IMPORTANT: FLUX.2 must be listed BEFORE FLUX.1 here. An ambiguous SDNQ transformer
        # checkpoint (prefixed FLUX.2 keys) can look like a FLUX.1 main model, so FLUX.2 must get
        # first refusal. Main_SDNQ_FLUX_Config additionally rejects FLUX.2 state dicts to keep the
        # two mutually exclusive regardless of iteration order.
        Annotated[Main_SDNQ_Flux2_Config, Main_SDNQ_Flux2_Config.get_tag()],
        Annotated[Main_SDNQ_Diffusers_Flux2_Config, Main_SDNQ_Diffusers_Flux2_Config.get_tag()],
        Annotated[Main_SDNQ_FLUX_Config, Main_SDNQ_FLUX_Config.get_tag()],
        Annotated[Main_SDNQ_Diffusers_FLUX_Config, Main_SDNQ_Diffusers_FLUX_Config.get_tag()],
        Annotated[Main_SDNQ_ZImage_Config, Main_SDNQ_ZImage_Config.get_tag()],
        Annotated[Main_SDNQ_Diffusers_ZImage_Config, Main_SDNQ_Diffusers_ZImage_Config.get_tag()],
        # VAE - checkpoint format
        Annotated[VAE_Checkpoint_SD1_Config, VAE_Checkpoint_SD1_Config.get_tag()],
        Annotated[VAE_Checkpoint_SD2_Config, VAE_Checkpoint_SD2_Config.get_tag()],
        Annotated[VAE_Checkpoint_SDXL_Config, VAE_Checkpoint_SDXL_Config.get_tag()],
        Annotated[VAE_Checkpoint_FLUX_Config, VAE_Checkpoint_FLUX_Config.get_tag()],
        Annotated[VAE_Checkpoint_SD3_Config, VAE_Checkpoint_SD3_Config.get_tag()],
        Annotated[VAE_Checkpoint_Flux2_Config, VAE_Checkpoint_Flux2_Config.get_tag()],
        # Wan and Qwen-Image share the 16-channel AutoencoderKLWan layout. The order here decides
        # nothing (see "Configs must exclude each other" in new-model-integration.mdx): both configs
        # defer on `_filename_suggests_wan`, which is what hands a file named for Wan to Wan.
        Annotated[VAE_Checkpoint_Wan_Config, VAE_Checkpoint_Wan_Config.get_tag()],
        Annotated[VAE_Checkpoint_QwenImage_Config, VAE_Checkpoint_QwenImage_Config.get_tag()],
        Annotated[VAE_Checkpoint_Anima_Config, VAE_Checkpoint_Anima_Config.get_tag()],
        Annotated[VAE_Checkpoint_QwenImage21_Config, VAE_Checkpoint_QwenImage21_Config.get_tag()],
        # VAE - diffusers format
        Annotated[VAE_Diffusers_SD1_Config, VAE_Diffusers_SD1_Config.get_tag()],
        Annotated[VAE_Diffusers_SDXL_Config, VAE_Diffusers_SDXL_Config.get_tag()],
        Annotated[VAE_Diffusers_FLUX_Config, VAE_Diffusers_FLUX_Config.get_tag()],
        Annotated[VAE_Diffusers_SD3_Config, VAE_Diffusers_SD3_Config.get_tag()],
        Annotated[VAE_Diffusers_Flux2_Config, VAE_Diffusers_Flux2_Config.get_tag()],
        Annotated[VAE_Diffusers_Wan_Config, VAE_Diffusers_Wan_Config.get_tag()],
        Annotated[VAE_Diffusers_QwenImage21_Config, VAE_Diffusers_QwenImage21_Config.get_tag()],
        # PiD Decoder - checkpoint format
        Annotated[PiDDecoder_Checkpoint_FLUX_Config, PiDDecoder_Checkpoint_FLUX_Config.get_tag()],
        Annotated[PiDDecoder_Checkpoint_Flux2_Config, PiDDecoder_Checkpoint_Flux2_Config.get_tag()],
        Annotated[PiDDecoder_Checkpoint_SD3_Config, PiDDecoder_Checkpoint_SD3_Config.get_tag()],
        Annotated[PiDDecoder_Checkpoint_SDXL_Config, PiDDecoder_Checkpoint_SDXL_Config.get_tag()],
        Annotated[PiDDecoder_Checkpoint_QwenImage_Config, PiDDecoder_Checkpoint_QwenImage_Config.get_tag()],
        # Tiny AutoEncoder (denoise preview decoder) - checkpoint format
        Annotated[TinyAutoencoder_Checkpoint_SD1_Config, TinyAutoencoder_Checkpoint_SD1_Config.get_tag()],
        Annotated[TinyAutoencoder_Checkpoint_SDXL_Config, TinyAutoencoder_Checkpoint_SDXL_Config.get_tag()],
        Annotated[TinyAutoencoder_Checkpoint_SD3_Config, TinyAutoencoder_Checkpoint_SD3_Config.get_tag()],
        Annotated[TinyAutoencoder_Checkpoint_FLUX_Config, TinyAutoencoder_Checkpoint_FLUX_Config.get_tag()],
        Annotated[TinyAutoencoder_Checkpoint_Flux2_Config, TinyAutoencoder_Checkpoint_Flux2_Config.get_tag()],
        Annotated[
            TinyAutoencoder_Checkpoint_QwenImage21_Config, TinyAutoencoder_Checkpoint_QwenImage21_Config.get_tag()
        ],
        Annotated[TinyAutoencoder_Checkpoint_Wan_Config, TinyAutoencoder_Checkpoint_Wan_Config.get_tag()],
        Annotated[TinyAutoencoder_Checkpoint_LTX2_Config, TinyAutoencoder_Checkpoint_LTX2_Config.get_tag()],
        # ControlNet - checkpoint format
        Annotated[ControlNet_Checkpoint_SD1_Config, ControlNet_Checkpoint_SD1_Config.get_tag()],
        Annotated[ControlNet_Checkpoint_SD2_Config, ControlNet_Checkpoint_SD2_Config.get_tag()],
        Annotated[ControlNet_Checkpoint_SDXL_Config, ControlNet_Checkpoint_SDXL_Config.get_tag()],
        Annotated[ControlNet_Checkpoint_FLUX_Config, ControlNet_Checkpoint_FLUX_Config.get_tag()],
        Annotated[ControlNet_Checkpoint_ZImage_Config, ControlNet_Checkpoint_ZImage_Config.get_tag()],
        Annotated[ControlNet_Checkpoint_Anima_Config, ControlNet_Checkpoint_Anima_Config.get_tag()],
        Annotated[ControlNet_Checkpoint_QwenImage_Config, ControlNet_Checkpoint_QwenImage_Config.get_tag()],
        Annotated[ControlNet_Checkpoint_Flux2_Config, ControlNet_Checkpoint_Flux2_Config.get_tag()],
        # ControlNet - diffusers format
        Annotated[ControlNet_Diffusers_SD1_Config, ControlNet_Diffusers_SD1_Config.get_tag()],
        Annotated[ControlNet_Diffusers_SD2_Config, ControlNet_Diffusers_SD2_Config.get_tag()],
        Annotated[ControlNet_Diffusers_SDXL_Config, ControlNet_Diffusers_SDXL_Config.get_tag()],
        Annotated[ControlNet_Diffusers_FLUX_Config, ControlNet_Diffusers_FLUX_Config.get_tag()],
        # LoRA and Control LoRA: one recognition per file decides between these classes, in the precedence of
        # `LORA_FAMILIES` (invokeai/backend/patches/lora_conversions/lora_families.py).
        # LoRA - LyCORIS format
        Annotated[LoRA_LyCORIS_SD1_Config, LoRA_LyCORIS_SD1_Config.get_tag()],
        Annotated[LoRA_LyCORIS_SD2_Config, LoRA_LyCORIS_SD2_Config.get_tag()],
        Annotated[LoRA_LyCORIS_SDXL_Config, LoRA_LyCORIS_SDXL_Config.get_tag()],
        Annotated[LoRA_LyCORIS_Flux2_Config, LoRA_LyCORIS_Flux2_Config.get_tag()],
        Annotated[LoRA_LyCORIS_FLUX_Config, LoRA_LyCORIS_FLUX_Config.get_tag()],
        Annotated[LoRA_LyCORIS_ZImage_Config, LoRA_LyCORIS_ZImage_Config.get_tag()],
        Annotated[LoRA_LyCORIS_Krea2_Config, LoRA_LyCORIS_Krea2_Config.get_tag()],
        Annotated[LoRA_LyCORIS_QwenImage_Config, LoRA_LyCORIS_QwenImage_Config.get_tag()],
        Annotated[LoRA_LyCORIS_QwenImage21_Config, LoRA_LyCORIS_QwenImage21_Config.get_tag()],
        Annotated[LoRA_LyCORIS_Flux3_Config, LoRA_LyCORIS_Flux3_Config.get_tag()],
        Annotated[LoRA_LyCORIS_LTX2_Config, LoRA_LyCORIS_LTX2_Config.get_tag()],
        Annotated[LoRA_LyCORIS_MiniMaxH3_Config, LoRA_LyCORIS_MiniMaxH3_Config.get_tag()],
        Annotated[LoRA_LyCORIS_MiniMaxH3Image_Config, LoRA_LyCORIS_MiniMaxH3Image_Config.get_tag()],
        Annotated[LoRA_LyCORIS_MossImage_Config, LoRA_LyCORIS_MossImage_Config.get_tag()],
        Annotated[LoRA_LyCORIS_ErnieImage_Config, LoRA_LyCORIS_ErnieImage_Config.get_tag()],
        Annotated[LoRA_LyCORIS_Ideogram4_Config, LoRA_LyCORIS_Ideogram4_Config.get_tag()],
        Annotated[LoRA_LyCORIS_SD3_Config, LoRA_LyCORIS_SD3_Config.get_tag()],
        Annotated[LoRA_LyCORIS_Wan_Config, LoRA_LyCORIS_Wan_Config.get_tag()],
        Annotated[LoRA_LyCORIS_Anima_Config, LoRA_LyCORIS_Anima_Config.get_tag()],
        # LoRA - OMI format
        Annotated[LoRA_OMI_SDXL_Config, LoRA_OMI_SDXL_Config.get_tag()],
        Annotated[LoRA_OMI_FLUX_Config, LoRA_OMI_FLUX_Config.get_tag()],
        # LoRA - diffusers format
        Annotated[LoRA_Diffusers_SD1_Config, LoRA_Diffusers_SD1_Config.get_tag()],
        Annotated[LoRA_Diffusers_SD2_Config, LoRA_Diffusers_SD2_Config.get_tag()],
        Annotated[LoRA_Diffusers_SDXL_Config, LoRA_Diffusers_SDXL_Config.get_tag()],
        Annotated[LoRA_Diffusers_SD3_Config, LoRA_Diffusers_SD3_Config.get_tag()],
        Annotated[LoRA_Diffusers_Flux2_Config, LoRA_Diffusers_Flux2_Config.get_tag()],
        Annotated[LoRA_Diffusers_FLUX_Config, LoRA_Diffusers_FLUX_Config.get_tag()],
        Annotated[LoRA_Diffusers_Flux3_Config, LoRA_Diffusers_Flux3_Config.get_tag()],
        Annotated[LoRA_Diffusers_MossImage_Config, LoRA_Diffusers_MossImage_Config.get_tag()],
        Annotated[LoRA_Diffusers_Ideogram4_Config, LoRA_Diffusers_Ideogram4_Config.get_tag()],
        Annotated[LoRA_Diffusers_ZImage_Config, LoRA_Diffusers_ZImage_Config.get_tag()],
        # ControlLoRA - LyCORIS format
        Annotated[ControlLoRA_LyCORIS_FLUX_Config, ControlLoRA_LyCORIS_FLUX_Config.get_tag()],
        Annotated[ControlLoRA_LyCORIS_Krea2_Config, ControlLoRA_LyCORIS_Krea2_Config.get_tag()],
        # T5 Encoder - all formats
        Annotated[T5Encoder_T5Encoder_Config, T5Encoder_T5Encoder_Config.get_tag()],
        Annotated[T5Encoder_BnBLLMint8_Config, T5Encoder_BnBLLMint8_Config.get_tag()],
        Annotated[T5Encoder_SDNQ_Config, T5Encoder_SDNQ_Config.get_tag()],
        Annotated[T5Encoder_GGUF_Config, T5Encoder_GGUF_Config.get_tag()],
        Annotated[T5Encoder_Checkpoint_Config, T5Encoder_Checkpoint_Config.get_tag()],
        # Qwen3-VL Encoder (Qwen3-VL multimodal encoder for Krea-2) - checked BEFORE the text-only Qwen3
        # encoder so single-file VL checkpoints (which also carry generic model.layers.* keys) are not
        # misclassified as the Z-Image Qwen3 encoder. The VL probe requires the visual tower.
        # MiniMax H3's truncated 32B conditioning encoder goes first: it matches on explicit
        # safetensors metadata without reading tensors, and the Krea-2 config below is locked to
        # the 4B shape so neither can claim the other's files.
        Annotated[Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config, Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.get_tag()],
        Annotated[Qwen3VLEncoder_Checkpoint_Config, Qwen3VLEncoder_Checkpoint_Config.get_tag()],
        # Kept mutually exclusive with Qwen3Encoder_GGUF_Config by an architecture-metadata check on
        # both sides, NOT by position in this list: identification iterates `Config_Base.CONFIG_CLASSES`
        # (a set) and `matches_sort_key` puts both encoders in the same bucket, so a double match would
        # be resolved by arbitrary set-iteration order. The check is load-bearing because llama.cpp
        # keeps the visual tower in a separate mmproj file -- a Qwen3-VL GGUF has none to probe for and
        # satisfies the text-only Qwen3 GGUF heuristic in full.
        Annotated[Qwen3VLEncoder_GGUF_Config, Qwen3VLEncoder_GGUF_Config.get_tag()],
        Annotated[Qwen3VLEncoder_Qwen3VLEncoder_Config, Qwen3VLEncoder_Qwen3VLEncoder_Config.get_tag()],
        Annotated[Qwen3VLVisionTower_GGUF_Config, Qwen3VLVisionTower_GGUF_Config.get_tag()],
        Annotated[Qwen35Encoder_Checkpoint_Config, Qwen35Encoder_Checkpoint_Config.get_tag()],
        # Qwen3 Encoder
        Annotated[Qwen3Encoder_Qwen3Encoder_Config, Qwen3Encoder_Qwen3Encoder_Config.get_tag()],
        Annotated[Qwen3Encoder_Checkpoint_Config, Qwen3Encoder_Checkpoint_Config.get_tag()],
        Annotated[Qwen3Encoder_GGUF_Config, Qwen3Encoder_GGUF_Config.get_tag()],
        Annotated[Qwen3Encoder_SDNQ_Config, Qwen3Encoder_SDNQ_Config.get_tag()],
        Annotated[Qwen3Encoder_SDNQ_Folder_Config, Qwen3Encoder_SDNQ_Folder_Config.get_tag()],
        # Mistral Encoder (used by FLUX.2 [dev])
        Annotated[MistralEncoder_Diffusers_Config, MistralEncoder_Diffusers_Config.get_tag()],
        Annotated[MistralEncoder_Checkpoint_Config, MistralEncoder_Checkpoint_Config.get_tag()],
        Annotated[MistralEncoder_GGUF_Config, MistralEncoder_GGUF_Config.get_tag()],
        # Gemma 2 Encoder (used by PiD)
        Annotated[Gemma2Encoder_Gemma2Encoder_Config, Gemma2Encoder_Gemma2Encoder_Config.get_tag()],
        Annotated[Gemma4Encoder_Gemma4Encoder_LTX2_Config, Gemma4Encoder_Gemma4Encoder_LTX2_Config.get_tag()],
        Annotated[Gemma4Encoder_GGUF_LTX2_Config, Gemma4Encoder_GGUF_LTX2_Config.get_tag()],
        Annotated[Gemma2Encoder_GGUF_Config, Gemma2Encoder_GGUF_Config.get_tag()],
        # Qwen VL Encoder (Qwen2.5-VL multimodal encoder for Qwen Image)
        Annotated[QwenVLEncoder_Diffusers_Config, QwenVLEncoder_Diffusers_Config.get_tag()],
        Annotated[QwenVLEncoder_Checkpoint_Config, QwenVLEncoder_Checkpoint_Config.get_tag()],
        # Text only: llama.cpp keeps the vision tower in a separate mmproj file, which this config refuses.
        Annotated[QwenVLEncoder_GGUF_Config, QwenVLEncoder_GGUF_Config.get_tag()],
        # Wan T5 Encoder (UMT5-XXL for Wan 2.2)
        Annotated[WanT5Encoder_WanT5Encoder_Config, WanT5Encoder_WanT5Encoder_Config.get_tag()],
        Annotated[WanT5Encoder_GGUF_Config, WanT5Encoder_GGUF_Config.get_tag()],
        # TI - file format
        Annotated[TI_File_SD1_Config, TI_File_SD1_Config.get_tag()],
        Annotated[TI_File_SD2_Config, TI_File_SD2_Config.get_tag()],
        Annotated[TI_File_SDXL_Config, TI_File_SDXL_Config.get_tag()],
        # TI - folder format
        Annotated[TI_Folder_SD1_Config, TI_Folder_SD1_Config.get_tag()],
        Annotated[TI_Folder_SD2_Config, TI_Folder_SD2_Config.get_tag()],
        Annotated[TI_Folder_SDXL_Config, TI_Folder_SDXL_Config.get_tag()],
        # IP Adapter - InvokeAI format
        Annotated[IPAdapter_InvokeAI_SD1_Config, IPAdapter_InvokeAI_SD1_Config.get_tag()],
        Annotated[IPAdapter_InvokeAI_SD2_Config, IPAdapter_InvokeAI_SD2_Config.get_tag()],
        Annotated[IPAdapter_InvokeAI_SDXL_Config, IPAdapter_InvokeAI_SDXL_Config.get_tag()],
        # IP Adapter - checkpoint format
        Annotated[IPAdapter_Checkpoint_SD1_Config, IPAdapter_Checkpoint_SD1_Config.get_tag()],
        Annotated[IPAdapter_Checkpoint_SD2_Config, IPAdapter_Checkpoint_SD2_Config.get_tag()],
        Annotated[IPAdapter_Checkpoint_SDXL_Config, IPAdapter_Checkpoint_SDXL_Config.get_tag()],
        Annotated[IPAdapter_Checkpoint_FLUX_Config, IPAdapter_Checkpoint_FLUX_Config.get_tag()],
        Annotated[IPAdapter_Checkpoint_Anima_Config, IPAdapter_Checkpoint_Anima_Config.get_tag()],
        # T2I Adapter - diffusers format
        Annotated[T2IAdapter_Diffusers_SD1_Config, T2IAdapter_Diffusers_SD1_Config.get_tag()],
        Annotated[T2IAdapter_Diffusers_SDXL_Config, T2IAdapter_Diffusers_SDXL_Config.get_tag()],
        # Misc models
        Annotated[Spandrel_Checkpoint_Config, Spandrel_Checkpoint_Config.get_tag()],
        Annotated[KandinskyImageSR_Diffusers_Config, KandinskyImageSR_Diffusers_Config.get_tag()],
        Annotated[KandinskyImageSR_GGUF_Config, KandinskyImageSR_GGUF_Config.get_tag()],
        Annotated[KandinskyImageSR_Checkpoint_Config, KandinskyImageSR_Checkpoint_Config.get_tag()],
        Annotated[CLIPEmbed_Diffusers_G_Config, CLIPEmbed_Diffusers_G_Config.get_tag()],
        Annotated[CLIPEmbed_Diffusers_L_Config, CLIPEmbed_Diffusers_L_Config.get_tag()],
        Annotated[CLIPEmbed_Checkpoint_G_Config, CLIPEmbed_Checkpoint_G_Config.get_tag()],
        Annotated[CLIPEmbed_Checkpoint_L_Config, CLIPEmbed_Checkpoint_L_Config.get_tag()],
        Annotated[CLIPVision_Diffusers_Config, CLIPVision_Diffusers_Config.get_tag()],
        Annotated[SigLIP_Diffusers_Config, SigLIP_Diffusers_Config.get_tag()],
        Annotated[SAM3_Diffusers_Config, SAM3_Diffusers_Config.get_tag()],
        Annotated[BiRefNet_Diffusers_Config, BiRefNet_Diffusers_Config.get_tag()],
        Annotated[BiRefNet_Checkpoint_Config, BiRefNet_Checkpoint_Config.get_tag()],
        Annotated[FLUXRedux_Checkpoint_Config, FLUXRedux_Checkpoint_Config.get_tag()],
        Annotated[LTX2DurationHead_Checkpoint_Config, LTX2DurationHead_Checkpoint_Config.get_tag()],
        Annotated[LlavaOnevision_Diffusers_Config, LlavaOnevision_Diffusers_Config.get_tag()],
        Annotated[TextLLM_Diffusers_Config, TextLLM_Diffusers_Config.get_tag()],
        Annotated[TextLLM_Checkpoint_Config, TextLLM_Checkpoint_Config.get_tag()],
        Annotated[TextLLM_Qwen3VLEncoder_Config, TextLLM_Qwen3VLEncoder_Config.get_tag()],
        Annotated[ExternalApiModelConfig, ExternalApiModelConfig.get_tag()],
        # Unknown model (fallback)
        Annotated[Unknown_Config, Unknown_Config.get_tag()],
    ],
    Discriminator(Config_Base.get_model_discriminator_value),
]

AnyModelConfigValidator = TypeAdapter[AnyModelConfig](AnyModelConfig)
"""Pydantic TypeAdapter for the AnyModelConfig union, used for parsing and validation.

If you need to parse/validate a dict or JSON into an AnyModelConfig, you should probably use
ModelConfigFactory.from_dict or ModelConfigFactory.from_json instead as they may implement
additional logic in the future.
"""


@dataclass
class ModelClassificationResult:
    """Result of attempting to classify a model on disk into a specific model config.

    Attributes:
        match: The best matching model config, or None if no match was found.
        results: A mapping of model config class names to either an instance of that class (if it matched)
            or an Exception (if it didn't match or an error occurred during matching).
    """

    config: AnyModelConfig | None
    details: dict[str, AnyModelConfig | Exception]

    @property
    def all_matches(self) -> list[AnyModelConfig]:
        """Returns a list of all matching model configs found."""
        return [r for r in self.details.values() if isinstance(r, Config_Base)]

    @property
    def match_count(self) -> int:
        """Returns the number of matching model configs found."""
        return len(self.all_matches)

    @property
    def invalid_matches(self) -> list[InvalidMatchError]:
        """Rejections from config classes that recognised the model but found it unusable.

        Non-empty means `config` is None because Invoke refused the model (a broken file, or a folder that is
        not one model), not because it is unidentifiable — callers can report the specific reason instead of a
        generic "could not identify".
        """
        return [r for r in self.details.values() if isinstance(r, InvalidMatchError)]


class ModelConfigFactory:
    @staticmethod
    def _detach_traceback(e: Exception) -> Exception:
        """Drop the traceback and exception chain from a failed match before it is stored.

        A stored traceback pins the frames of the config class that raised it, and those frames hold the
        model's whole state dict in their locals. Exception/traceback/frame is a reference cycle, so the
        state dict survives until the cyclic collector runs - and that collector is driven by object
        counts, while a state dict is a few thousand objects holding gigabytes. Installing a queue of
        models therefore accumulates every probed checkpoint in RAM (and, for safetensors, keeps the file
        mapped, which is why moving the file afterwards needs retries on Windows).

        Nothing reads these tracebacks: `details` is only ever consumed for the exception's type and
        message.
        """
        e.__traceback__ = None
        e.__context__ = None
        e.__cause__ = None
        return e

    @staticmethod
    def _raise_for_unsupported_gguf_quantization(mod: ModelOnDisk, config: Config_Base) -> None:
        """Refuse a GGUF whose ComfyUI-GGUF quantization the matched config's loader cannot decode.

        Here rather than in each GGUF config: the question is the same for all of them, and a GGUF config
        added later is refused by default instead of installing a file it fails on at the first render.
        `InvalidMatchError`, so the installer shows the reason rather than registering an unknown model.
        Read from the cached metadata, so a large file is not re-read once per candidate.
        """
        if getattr(config, "format", None) is not ModelFormat.GGUFQuantized:
            return
        metadata = mod.metadata()
        decodes = type(config).DECODES_GGUF_CONVROT
        if not decodes:
            # Nothing this config's loader runs decodes any of the converter's schemes, so whatever its
            # JSON says is beside the point -- parsing it first would report a detail of the scheme (a
            # marker on a tensor that is not a weight, say) in place of the reason the file is refused.
            if any(key.startswith(COMFY_QUANT_KEY_PREFIX) for key in metadata):
                raise InvalidMatchError(
                    f"{mod.path.name} uses ComfyUI-GGUF's own quantization (Q8_CR, Q4_CR or similar), which this "
                    "model type cannot load yet. Use a GGML-quantized (Q8_0, Q4_K, ...) or safetensors build instead."
                )
            return
        try:
            markers = parse_gguf_convrot_markers(metadata, mod.path.name)
        except ValueError as e:
            raise InvalidMatchError(str(e)) from None
        undecodable = sorted({m["format"] for m in markers.values()} - decodes)
        if undecodable:
            names = {"int8_tensorwise": "Q8_CR", "int4_tensorwise": "Q4_CR"}
            kinds = " and ".join(names.get(fmt, fmt) for fmt in undecodable)
            raise InvalidMatchError(
                f"{mod.path.name} is a ComfyUI-GGUF convrot ({kinds}) file, which this model type cannot load "
                "yet. Use a GGML-quantized (Q8_0, Q4_K, ...) or safetensors build instead."
            )

    @staticmethod
    def _gguf_file_refusal(mod: ModelOnDisk) -> InvalidMatchError | None:
        """The reason a `.gguf` file cannot be installed whatever model it holds, or None.

        Two files no loader reads: a part of a llama.cpp multi-part GGUF (gguf-py writes every key,
        `general.architecture` included, into part 1 only and gives every part `split.*` keys), and a file whose
        header cannot be parsed. Neither has an architecture key to match on, so without this they would
        register as Unknown models, and part 1 would pass any family check that looks at metadata alone.
        """
        if mod.path.suffix != ".gguf" or not mod.path.is_file():
            return None
        if (error := mod.metadata_read_error()) is not None:
            return InvalidMatchError(
                f"{mod.path.name} could not be read as a GGUF file ({error}). If the file is incomplete or corrupt, "
                "download it again."
            )
        metadata = mod.metadata()
        count = metadata.get("split.count")
        if isinstance(count, int) and count > 1:
            part = metadata.get("split.no")
            which = f"part {part + 1} of {count}" if isinstance(part, int) else f"one of {count} parts"
            return InvalidMatchError(
                f"{mod.path.name} is {which} of a multi-part GGUF, which cannot be loaded. Join the parts into "
                "one file with llama.cpp's `llama-gguf-split --merge`, then install the joined file."
            )
        return None

    @staticmethod
    def _plain_folder_refusal(mod: ModelOnDisk) -> FolderOfModelFilesError | None:
        """The refusal for a folder that matched no config class and is not a model folder, or None.

        Installing it as one Unknown model would move or register the whole folder for no usable model.
        """
        if not mod.path.is_dir() or any(
            (mod.path / name).is_file() for name in (*MODEL_FOLDER_MARKER_FILES, *_SAFETENSORS_FOLDER_MARKERS)
        ):
            return None
        return FolderOfModelFilesError("it is a folder of model files, not one model Invoke recognizes.")

    @staticmethod
    def from_dict(fields: dict[str, Any]) -> AnyModelConfig:
        """Return the appropriate config object from raw dict values."""
        model = AnyModelConfigValidator.validate_python(fields)
        return model

    @staticmethod
    def from_json(json: str | bytes | bytearray) -> AnyModelConfig:
        """Return the appropriate config object from json."""
        model = AnyModelConfigValidator.validate_json(json)
        return model

    @staticmethod
    def build_common_fields(
        mod: ModelOnDisk,
        override_fields: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Builds the common fields for all model configs.

        Args:
            mod: The model on disk to extract fields from.
            overrides: A optional dictionary of fields to override. These fields will take precedence over the values
                extracted from the model on disk.

        - Casts string fields to their Enum types.
        - Does not validate the fields against the model config schema.
        """

        _overrides: dict[str, Any] = override_fields or {}
        fields: dict[str, Any] = {}

        if "type" in _overrides:
            fields["type"] = ModelType(_overrides["type"])

        if "format" in _overrides:
            fields["format"] = ModelFormat(_overrides["format"])

        if "base" in _overrides:
            fields["base"] = BaseModelType(_overrides["base"])

        if "source_type" in _overrides:
            fields["source_type"] = ModelSourceType(_overrides["source_type"])

        if "variant" in _overrides:
            fields["variant"] = variant_type_adapter.validate_strings(_overrides["variant"])

        fields["path"] = mod.path.as_posix()
        fields["source"] = _overrides.get("source") or fields["path"]
        fields["source_type"] = _overrides.get("source_type") or ModelSourceType.Path
        fields["name"] = _overrides.get("name") or mod.name
        fields["hash"] = _overrides.get("hash") or mod.hash()
        fields["key"] = _overrides.get("key") or uuid_string()
        fields["description"] = _overrides.get("description")
        fields["source_urls"] = _overrides.get("source_urls") or []
        fields["file_size"] = _overrides.get("file_size") or mod.size()

        return fields

    @staticmethod
    def _validate_path_looks_like_model(path: Path) -> None:
        """Perform basic sanity checks to ensure a path looks like a model.

        This prevents wasting time trying to identify obviously non-model paths like
        home directories or downloads folders. Raises RuntimeError if the path doesn't
        pass basic checks.

        Args:
            path: The path to validate

        Raises:
            ValueError: If the path doesn't look like a model, or a root config file is nested too deeply to read
        """
        if path.is_file():
            # For files, just check the extension
            if path.suffix.lower() not in SINGLE_FILE_MODEL_SUFFIXES:
                raise ValueError(
                    f"File extension {path.suffix} is not a recognized model format. "
                    f"Expected one of: {', '.join(sorted(SINGLE_FILE_MODEL_SUFFIXES))}"
                )
        else:
            # Recognized Diffusers/Transformers configs are safe model markers. A generic config.json
            # is not sufficient because many large application directories contain one.
            recognized_root_config = False
            for config_name in _CONFIG_FILES:
                config_path = path / config_name
                if not config_path.exists():
                    continue
                try:
                    # Model config.json files are UTF-8; read explicitly so a non-ASCII value does not
                    # raise UnicodeDecodeError under a cp1252 (Windows) locale and get mis-treated as
                    # "unrecognized", which would wrongly reject a valid model directory.
                    config = json.loads(config_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                except RecursionError as e:
                    # Not skipped: without its root config a pipeline folder is claimed by one of its components.
                    raise ValueError(f"{config_path} is not valid JSON: it is nested too deeply to read") from e
                # Every root config is read, so that which one is unreadable does not depend on the set's order.
                recognized_root_config = recognized_root_config or _is_known_model_marker(config_name, config)
            if recognized_root_config:
                return

            # For directories, do a quick file count check with early exit
            total_files = 0
            # Ignore hidden files and directories
            paths_to_check = (
                p
                for p in path.rglob("*")
                if not p.name.startswith(".") and not any(part.startswith(".") for part in p.parts)
            )
            for item in paths_to_check:
                if item.is_file():
                    total_files += 1
                    if total_files > _MAX_FILES_IN_MODEL_DIR:
                        raise ValueError(
                            f"Directory contains more than {_MAX_FILES_IN_MODEL_DIR} files. "
                            "This looks like a general-purpose directory rather than a model. "
                            "Please provide a path to a specific model file or model directory."
                        )

            # Otherwise, search for model files within depth limit
            def find_model_files(current_path: Path, depth: int) -> bool:
                if depth > _MAX_SEARCH_DEPTH:
                    return False
                try:
                    for item in current_path.iterdir():
                        if item.is_file() and item.suffix.lower() in SINGLE_FILE_MODEL_SUFFIXES:
                            return True
                        elif item.is_dir() and find_model_files(item, depth + 1):
                            return True
                except PermissionError:
                    pass
                return False

            if not find_model_files(path, 0):
                raise ValueError(
                    f"No model files or config files found in directory {path}. "
                    f"Expected to find model files with extensions: {', '.join(sorted(SINGLE_FILE_MODEL_SUFFIXES))} "
                    f"or config files: {', '.join(sorted(_CONFIG_FILES))}"
                )

    @staticmethod
    def matches_sort_key(m: AnyModelConfig) -> int:
        """Sort key function to prioritize model config matches in case of multiple matches."""

        # It is possible that we have multiple matches. We need to prioritize them.

        # Known cases where multiple matches can occur:
        # - SD main models can look like a LoRA when they have merged in LoRA weights. Prefer the main model.
        # - SD main models in diffusers format can look like a CLIP Embed; they have a text_encoder folder with
        #   a config.json file. Prefer the main model.

        # Given the above cases, we can prioritize the matches by type. If we find more cases, we may need a more
        # sophisticated approach.
        match m.type:
            case ModelType.Main:
                return 0
            case ModelType.LoRA:
                return 1
            case ModelType.CLIPEmbed:
                return 2
            case _:
                return 3

    @staticmethod
    def from_model_on_disk(
        mod: str | Path | ModelOnDisk,
        override_fields: dict[str, Any] | None = None,
        hash_algo: HASHING_ALGORITHMS = "blake3_single",
        allow_unknown: bool = True,
        weight_storage_if_supported: bool = False,
    ) -> ModelClassificationResult:
        """Classify a model on disk and return the best matching model config.

        Args:
            mod: The model on disk to classify. Can be a path (str or Path) or a ModelOnDisk instance.
            override_fields: Optional dictionary of fields to override. These fields will take precedence
                over the values extracted from the model on disk, but this cannot force a match if the
                model on disk doesn't actually match the config class.
            hash_algo: The hashing algorithm to use when computing the model hash if needed.

        Returns:
            A ModelClassificationResult containing the best matching model config (or None if no match)
            and a mapping of all attempted model config classes to either an instance of that class (if it matched)
            or an Exception (if it didn't match or an error occurred during matching).

        Raises:
            ValueError: If the provided path doesn't look like a model.
        """
        if isinstance(mod, Path | str):
            mod = ModelOnDisk(Path(mod), hash_algo)

        # Perform basic sanity checks before attempting any config matching
        # This rejects obviously non-model paths early, saving time
        ModelConfigFactory._validate_path_looks_like_model(mod.path)

        # A property of the file, not of any model family: no candidate runs on a file nothing can load.
        if refusal := ModelConfigFactory._gguf_file_refusal(mod):
            return ModelClassificationResult(config=None, details={"gguf_file": refusal})

        # We will always need these fields to build any model config.
        fields = ModelConfigFactory.build_common_fields(mod, override_fields)

        # Store results as a mapping of config class to either an instance of that class or an exception
        # that was raised when trying to build it.
        details: dict[str, AnyModelConfig | Exception] = {}

        # Try to build an instance of each model config class that uses the classify API.
        # Each class will either return an instance of itself or raise NotAMatch if it doesn't match.
        # Other exceptions may be raised if something unexpected happens during matching or building.
        for candidate_class in filter(lambda x: x is not Unknown_Config, Config_Base.CONFIG_CLASSES):
            candidate_name = candidate_class.__name__
            try:
                # A copy per candidate: candidates pop the overrides they consume, and FLUX.2 LoRA configs fill in a
                # detected variant. Sharing one dict would hand later candidates whatever earlier ones left behind,
                # so an override would reach a config or not depending on the set's iteration order.
                candidate_fields = dict(fields)
                # Preserve the explicit encoder choice for InvokeAI IP-Adapter probes; this field is not part of
                # the common model record changes, but re-identification can carry it from the stored config.
                if (
                    override_fields is not None
                    and "image_encoder_model_id" in override_fields
                    and "image_encoder_model_id" in candidate_class.model_fields
                ):
                    candidate_fields["image_encoder_model_id"] = override_fields["image_encoder_model_id"]
                # Technically, from_model_on_disk returns a Config_Base, but in practice it will always be a member of
                # the AnyModelConfig union.
                candidate = candidate_class.from_model_on_disk(mod, candidate_fields)
                ModelConfigFactory._raise_for_unsupported_gguf_quantization(mod, candidate)
                details[candidate_name] = candidate  # type: ignore
            except NotAMatchError as e:
                # This means the model didn't match this config class. It's not an error, just no match.
                details[candidate_name] = ModelConfigFactory._detach_traceback(e)
            except InvalidMatchError as e:
                # This means the model *is* this config class' kind of model, but is unusable (e.g. a
                # truncated checkpoint). Recorded like any other result here; the fallback below is
                # what treats it differently from a plain no-match.
                details[candidate_name] = ModelConfigFactory._detach_traceback(e)
            except ValidationError as e:
                # This means the model matched, but we couldn't create the pydantic model instance for the config.
                # Maybe invalid overrides were provided?
                details[candidate_name] = ModelConfigFactory._detach_traceback(e)
            except Exception as e:
                # Some other unexpected error occurred. Store the exception for reporting later.
                details[candidate_name] = ModelConfigFactory._detach_traceback(e)

        # Extract just the successful matches
        matches = [r for r in details.values() if isinstance(r, Config_Base)]

        if not matches:
            if any(isinstance(r, InvalidMatchError) for r in details.values()):
                # A config class recognised the model and rejected it as unusable. That is not the same
                # as "unidentifiable": falling back to Unknown_Config here would register a file we know
                # to be broken as a normal model record, so the rejection wins over allow_unknown.
                return ModelClassificationResult(config=None, details=details)
            if refusal := ModelConfigFactory._plain_folder_refusal(mod):
                # Whether or not Unknown is allowed, the specific reason beats the generic one.
                details["plain_folder"] = refusal
                return ModelClassificationResult(config=None, details=details)
            if not allow_unknown:
                # No matches and we are not allowed to fall back to Unknown_Config
                return ModelClassificationResult(config=None, details=details)
            else:
                # Fall back to Unknown_Config
                # This should always succeed as Unknown_Config.from_model_on_disk never raises NotAMatch
                config = Unknown_Config.from_model_on_disk(mod, fields)
                _validate_weight_storage_choice(config, override_fields, weight_storage_if_supported)
                details[Unknown_Config.__name__] = config
                return ModelClassificationResult(config=config, details=details)

        matches.sort(key=ModelConfigFactory.matches_sort_key)
        config = matches[0]

        _validate_weight_storage_choice(config, override_fields, weight_storage_if_supported)

        # Now do any post-processing needed for specific model types/bases/etc.
        match config.type:
            case ModelType.Main:
                # Variant, name and path all narrow the result: four architectures have
                # per-variant defaults, and ERNIE-Image-Turbo has no variant on the config at all,
                # so its name is the only signal. What each architecture recommends lives in
                # invokeai/backend/architectures/defs/.
                variant = getattr(config, "variant", None)
                config.default_settings = _identified_default_settings(
                    resolve_default_settings(config.base, variant, config.name, config.path),
                    MainModelDefaultSettings,
                    mod,
                    override_fields,
                    config=config,
                    weight_storage_if_supported=weight_storage_if_supported,
                )
            case ModelType.ControlNet | ModelType.T2IAdapter | ModelType.ControlLoRa:
                config.default_settings = _identified_default_settings(
                    ControlAdapterDefaultSettings.from_model_name(config.name),
                    ControlAdapterDefaultSettings,
                    mod,
                    override_fields,
                    config=config,
                    weight_storage_if_supported=weight_storage_if_supported,
                )
            case ModelType.LoRA:
                config.default_settings = _identified_default_settings(
                    LoraModelDefaultSettings(),
                    LoraModelDefaultSettings,
                    mod,
                    override_fields,
                    config=config,
                    weight_storage_if_supported=weight_storage_if_supported,
                )
            case _:
                pass

        return ModelClassificationResult(config=config, details=details)


MODEL_NAME_TO_PREPROCESSOR = {
    "canny": "canny_image_processor",
    "mlsd": "mlsd_image_processor",
    "depth": "depth_anything_image_processor",
    "bae": "normalbae_image_processor",
    "normal": "normalbae_image_processor",
    "sketch": "pidi_image_processor",
    "scribble": "lineart_image_processor",
    "lineart anime": "lineart_anime_image_processor",
    "lineart_anime": "lineart_anime_image_processor",
    "lineart": "lineart_image_processor",
    "soft": "hed_image_processor",
    "softedge": "hed_image_processor",
    "hed": "hed_image_processor",
    "shuffle": "content_shuffle_image_processor",
    "pose": "dw_openpose_image_processor",
    "mediapipe": "mediapipe_face_processor",
    "pidi": "pidi_image_processor",
    "zoe": "zoe_depth_image_processor",
    "color": "color_map_image_processor",
}
