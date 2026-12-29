from enum import Enum
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, RootModel, TypeAdapter
from pydantic.fields import _Unset
from pydantic_core import PydanticUndefined

from invokeai.app.util.metaenum import MetaEnum
from invokeai.backend.image_util.segment_anything.shared import BoundingBox
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ClipVariantType,
    ModelFormat,
    ModelType,
    ModelVariantType,
    SubModelType,
)
from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger()

if TYPE_CHECKING:
    from invokeai.backend.model_manager.configs.factory import AnyModelConfig


class UIType(str, Enum, metaclass=MetaEnum):
    """
    Type hints for the UI for situations in which the field type is not enough to infer the correct UI type.

    - Model Fields
    The most common node-author-facing use will be for model fields. Internally, there is no difference
    between SD-1, SD-2 and SDXL model fields - they all use the class `MainModelField`. To ensure the
    base-model-specific UI is rendered, use e.g. `ui_type=UIType.SDXLMainModelField` to indicate that
    the field is an SDXL main model field.

    - Any Field
    We cannot infer the usage of `typing.Any` via schema parsing, so you *must* use `ui_type=UIType.Any` to
    indicate that the field accepts any type. Use with caution. On inputs, this renders as a connection-only field.

    - Scheduler Field
    Special handling in the UI is needed for this field, which otherwise would be parsed as a plain enum field.

    - Internal Fields
    Similar to the Any Field, the `collect` and `iterate` nodes make use of `typing.Any`. To facilitate
    handling these types in the client, we use `UIType._Collection` and `UIType._CollectionItem`. These
    should not be used by node authors.

    - DEPRECATED Fields
    These types are deprecated and should not be used by node authors. A warning will be logged if one is
    used, and the type will be ignored. They are included here for backwards compatibility.
    """

    # region Misc Field Types
    Scheduler = "SchedulerField"
    Any = "AnyField"
    SavedWorkflow = "SavedWorkflowField"
    # endregion

    # region Internal Field Types
    _Collection = "CollectionField"
    _CollectionItem = "CollectionItemField"
    _IsIntermediate = "IsIntermediate"
    # endregion

    # region DEPRECATED
    Boolean = "DEPRECATED_Boolean"
    Color = "DEPRECATED_Color"
    Conditioning = "DEPRECATED_Conditioning"
    Control = "DEPRECATED_Control"
    Float = "DEPRECATED_Float"
    Image = "DEPRECATED_Image"
    Integer = "DEPRECATED_Integer"
    Latents = "DEPRECATED_Latents"
    String = "DEPRECATED_String"
    BooleanCollection = "DEPRECATED_BooleanCollection"
    ColorCollection = "DEPRECATED_ColorCollection"
    ConditioningCollection = "DEPRECATED_ConditioningCollection"
    ControlCollection = "DEPRECATED_ControlCollection"
    FloatCollection = "DEPRECATED_FloatCollection"
    ImageCollection = "DEPRECATED_ImageCollection"
    IntegerCollection = "DEPRECATED_IntegerCollection"
    LatentsCollection = "DEPRECATED_LatentsCollection"
    StringCollection = "DEPRECATED_StringCollection"
    BooleanPolymorphic = "DEPRECATED_BooleanPolymorphic"
    ColorPolymorphic = "DEPRECATED_ColorPolymorphic"
    ConditioningPolymorphic = "DEPRECATED_ConditioningPolymorphic"
    ControlPolymorphic = "DEPRECATED_ControlPolymorphic"
    FloatPolymorphic = "DEPRECATED_FloatPolymorphic"
    ImagePolymorphic = "DEPRECATED_ImagePolymorphic"
    IntegerPolymorphic = "DEPRECATED_IntegerPolymorphic"
    LatentsPolymorphic = "DEPRECATED_LatentsPolymorphic"
    StringPolymorphic = "DEPRECATED_StringPolymorphic"
    UNet = "DEPRECATED_UNet"
    Vae = "DEPRECATED_Vae"
    CLIP = "DEPRECATED_CLIP"
    Collection = "DEPRECATED_Collection"
    CollectionItem = "DEPRECATED_CollectionItem"
    Enum = "DEPRECATED_Enum"
    WorkflowField = "DEPRECATED_WorkflowField"
    BoardField = "DEPRECATED_BoardField"
    MetadataItem = "DEPRECATED_MetadataItem"
    MetadataItemCollection = "DEPRECATED_MetadataItemCollection"
    MetadataItemPolymorphic = "DEPRECATED_MetadataItemPolymorphic"
    MetadataDict = "DEPRECATED_MetadataDict"

    # Deprecated Model Field Types - use ui_model_[base|type|variant|format] instead
    MainModel = "DEPRECATED_MainModelField"
    CogView4MainModel = "DEPRECATED_CogView4MainModelField"
    FluxMainModel = "DEPRECATED_FluxMainModelField"
    SD3MainModel = "DEPRECATED_SD3MainModelField"
    SDXLMainModel = "DEPRECATED_SDXLMainModelField"
    SDXLRefinerModel = "DEPRECATED_SDXLRefinerModelField"
    ONNXModel = "DEPRECATED_ONNXModelField"
    VAEModel = "DEPRECATED_VAEModelField"
    FluxVAEModel = "DEPRECATED_FluxVAEModelField"
    LoRAModel = "DEPRECATED_LoRAModelField"
    ControlNetModel = "DEPRECATED_ControlNetModelField"
    IPAdapterModel = "DEPRECATED_IPAdapterModelField"
    T2IAdapterModel = "DEPRECATED_T2IAdapterModelField"
    T5EncoderModel = "DEPRECATED_T5EncoderModelField"
    CLIPEmbedModel = "DEPRECATED_CLIPEmbedModelField"
    CLIPLEmbedModel = "DEPRECATED_CLIPLEmbedModelField"
    CLIPGEmbedModel = "DEPRECATED_CLIPGEmbedModelField"
    SpandrelImageToImageModel = "DEPRECATED_SpandrelImageToImageModelField"
    ControlLoRAModel = "DEPRECATED_ControlLoRAModelField"
    SigLipModel = "DEPRECATED_SigLipModelField"
    FluxReduxModel = "DEPRECATED_FluxReduxModelField"
    LlavaOnevisionModel = "DEPRECATED_LLaVAModelField"
    Imagen3Model = "DEPRECATED_Imagen3ModelField"
    Imagen4Model = "DEPRECATED_Imagen4ModelField"
    ChatGPT4oModel = "DEPRECATED_ChatGPT4oModelField"
    Gemini2_5Model = "DEPRECATED_Gemini2_5ModelField"
    FluxKontextModel = "DEPRECATED_FluxKontextModelField"
    Veo3Model = "DEPRECATED_Veo3ModelField"
    RunwayModel = "DEPRECATED_RunwayModelField"
    # endregion


class UIComponent(str, Enum, metaclass=MetaEnum):
    """
    The type of UI component to use for a field, used to override the default components, which are
    inferred from the field type.
    """

    None_ = "none"
    Textarea = "textarea"
    Slider = "slider"
    VideoFrameIndex = "video-frame-index"


class FieldDescriptions:
    denoising_start = "When to start denoising, expressed a percentage of total steps"
    denoising_end = "When to stop denoising, expressed a percentage of total steps"
    cfg_scale = "Classifier-Free Guidance scale"
    cfg_rescale_multiplier = "Rescale multiplier for CFG guidance, used for models trained with zero-terminal SNR"
    hidiffusion = "Apply HiDiffusion (RAU-Net + MSW-MSA) for higher-resolution denoising"
    hidiffusion_raunet = "Apply HiDiffusion RAU-Net blocks"
    hidiffusion_window_attn = "Apply HiDiffusion window attention blocks"
    hidiffusion_auto_ratios = "Use model- and resolution-specific presets for both HiDiffusion ratios"
    hidiffusion_t1_ratio = (
        "Override the duration of HiDiffusion's primary RAU-Net stage (upstream code key T1_ratio). "
        "At extreme resolutions this is the later of the two RAU-Net cutoffs."
    )
    hidiffusion_t2_ratio = (
        "Override the duration of HiDiffusion's additional extreme-resolution RAU-Net stage (upstream code key "
        "T2_ratio). This is the earlier cutoff when both stages are active and cannot exceed T1; excessive values "
        "can reduce composition diversity or introduce artifacts."
    )
    scheduler = "Scheduler to use during inference"
    positive_cond = "Positive conditioning tensor"
    negative_cond = "Negative conditioning tensor"
    noise = "Noise tensor"
    clip = "CLIP (tokenizer, text encoder, LoRAs) and skipped layer count"
    t5_encoder = "T5 tokenizer and text encoder"
    glm_encoder = "GLM (THUDM) tokenizer and text encoder"
    qwen3_encoder = "Qwen3 tokenizer and text encoder"
    qwen3_vl_encoder = "Qwen3-VL tokenizer and text encoder"
    qwen3_5_encoder = "Qwen3.5 tokenizer and text encoder"
    mistral_encoder = "Mistral tokenizer/processor and text encoder"
    clip_embed_model = "CLIP Embed loader"
    clip_g_model = "CLIP-G Embed loader"
    unet = "UNet (scheduler, LoRAs)"
    transformer = "Transformer"
    mmditx = "MMDiTX"
    vae = "VAE"
    cond = "Conditioning tensor"
    controlnet_model = "ControlNet model to load"
    vae_model = "VAE model to load"
    lora_model = "LoRA model to load"
    control_lora_model = "Control LoRA model to load"
    main_model = "Main model (UNet, VAE, CLIP) to load"
    flux_model = "Flux model (Transformer) to load"
    sd3_model = "SD3 model (MMDiTX) to load"
    cogview4_model = "CogView4 model (Transformer) to load"
    z_image_model = "Z-Image model (Transformer) to load"
    flux2_dev_model = "FLUX.2 [dev] model (Transformer) to load"
    krea2_model = "Krea-2 model (Transformer) to load"
    qwen_image_2_1_model = "Qwen-Image-2.1 model (Transformer) to load"
    flux3_model = "FLUX.3 model (Transformer) to load"
    qwen_image_model = "Qwen Image Edit model (Transformer) to load"
    qwen_vl_encoder = "Qwen2.5-VL tokenizer, processor and text/vision encoder"
    wan_model = "Wan 2.2 model (Transformer) to load"
    wan_t5_encoder = "UMT5-XXL tokenizer and text encoder for Wan 2.2"
    wan_ref_image = "Reference-image (VAE-latent) conditioning for Wan 2.2 I2V."
    minimax_h3_model = "MiniMax H3 model (Transformer) to load"
    minimax_h3_text_encoder = "Qwen3-VL-32B tokenizer, processor and text encoder for MiniMax H3"
    minimax_h3_frame_conditioning = "First/last-keyframe (VAE-latent) conditioning for MiniMax H3"
    minimax_h3_audio_vae = "Audio VAE (stereo, 32 kHz) for MiniMax H3"
    minimax_h3_reference_media = "One ordered Ref2VA reference (image or video) for MiniMax H3"
    minimax_h3_reference_conditioning = "Ordered, VAE-encoded Ref2VA reference conditioning for MiniMax H3"
    ltx2_model = "LTX-2 model (Transformer) to load"
    ltx2_text_encoder = "Gemma-4 tokenizer and text encoder, and the LTX-2 text connectors"
    ltx2_audio_vae = "Audio VAE (mel spectrogram) for LTX-2"
    ltx2_vocoder = "Vocoder (48 kHz stereo) for LTX-2"
    ltx2_latent_upsampler = "x2 spatial latent upscaler for LTX-2's refine pass"
    ltx2_audio_conditioning = "A soundtrack to generate a picture for (audio-to-video)"
    ltx2_full_video_conditioning = "A clip to generate a soundtrack for (video-to-audio)"
    ltx2_video_conditioning = "First-frame (VAE-latent) conditioning for LTX-2"
    moss_image_model = "MOSS-Image model (Transformer) to load"
    moss_image_uncond_skip_layers = (
        "Zero-based transformer blocks the negative (unconditional) branch skips. Empty skips none. Used only when "
        "cfg_scale > 1."
    )
    sdxl_main_model = "SDXL Main model (UNet, VAE, CLIP1, CLIP2) to load"
    sdxl_refiner_model = "SDXL Refiner Main Modde (UNet, VAE, CLIP2) to load"
    onnx_main_model = "ONNX Main model (UNet, VAE, CLIP) to load"
    spandrel_image_to_image_model = "Image-to-Image model"
    vllm_model = "VLLM model"
    lora_weight = "The weight at which the LoRA is applied to each model"
    compel_prompt = "Prompt to be parsed by Compel to create a conditioning tensor"
    raw_prompt = "Raw prompt text (no parsing)"
    sdxl_aesthetic = "The aesthetic score to apply to the conditioning tensor"
    skipped_layers = "Number of layers to skip in text encoder"
    seed = "Seed for random number generation"
    steps = "Number of steps to run"
    width = "Width of output (px)"
    height = "Height of output (px)"
    control = "ControlNet(s) to apply"
    ip_adapter = "IP-Adapter to apply"
    t2i_adapter = "T2I-Adapter(s) to apply"
    denoised_latents = "Denoised latents tensor"
    latents = "Latents tensor"
    strength = "Strength of denoising (proportional to steps)"
    metadata = "Optional metadata to be saved with the image"
    metadata_collection = "Collection of Metadata"
    metadata_item_polymorphic = "A single metadata item or collection of metadata items"
    metadata_item_label = "Label for this metadata item"
    metadata_item_value = "The value for this metadata item (may be any type)"
    workflow = "Optional workflow to be saved with the image"
    interp_mode = "Interpolation mode"
    torch_antialias = "Whether or not to apply antialiasing (bilinear or bicubic only)"
    fp32 = "Whether or not to use full float32 precision"
    precision = "Precision to use"
    tiled = "Processing using overlapping tiles (reduce memory consumption)"
    vae_tile_size = "The tile size for VAE tiling in pixels (image space). If set to 0, the default tile size for the model will be used. Larger tile sizes generally produce better results at the cost of higher memory usage."
    detect_res = "Pixel resolution for detection"
    image_res = "Pixel resolution for output image"
    safe_mode = "Whether or not to use safe mode"
    scribble_mode = "Whether or not to use scribble mode"
    scale_factor = "The factor by which to scale"
    blend_alpha = (
        "Blending factor. 0.0 = use input A only, 1.0 = use input B only, 0.5 = 50% mix of input A and input B."
    )
    num_1 = "The first number"
    num_2 = "The second number"
    denoise_mask = "A mask of the region to apply the denoising process to. Values of 0.0 represent the regions to be fully denoised, and 1.0 represent the regions to be preserved."
    board = "The board to save the image to"
    image = "The image to process"
    tile_size = "Tile size"
    inclusive_low = "The inclusive low value"
    exclusive_high = "The exclusive high value"
    decimal_places = "The number of decimal places to round to"
    freeu_s1 = 'Scaling factor for stage 1 to attenuate the contributions of the skip features. This is done to mitigate the "oversmoothing effect" in the enhanced denoising process.'
    freeu_s2 = 'Scaling factor for stage 2 to attenuate the contributions of the skip features. This is done to mitigate the "oversmoothing effect" in the enhanced denoising process.'
    freeu_b1 = "Scaling factor for stage 1 to amplify the contributions of backbone features."
    freeu_b2 = "Scaling factor for stage 2 to amplify the contributions of backbone features."
    instantx_control_mode = "The control mode for InstantX ControlNet union models. Ignored for other ControlNet models. The standard mapping is: canny (0), tile (1), depth (2), blur (3), pose (4), gray (5), low quality (6). Negative values will be treated as 'None'."
    flux_redux_conditioning = "FLUX Redux conditioning tensor"
    vllm_model = "The VLLM model to use"
    text_llm_model = "The text language model to use for text generation"
    flux_fill_conditioning = "FLUX Fill conditioning tensor"
    flux_kontext_conditioning = "FLUX Kontext conditioning (reference image)"


class ImageField(BaseModel):
    """An image primitive field"""

    image_name: str = Field(description="The name of the image")


class FileField(BaseModel):
    """A managed file primitive field"""

    file_id: str = Field(description="The id of the managed file")


class VideoField(BaseModel):
    """A video primitive field"""

    video_name: str = Field(description="The name of the video")


class BoardField(BaseModel):
    """A board primitive field"""

    board_id: str = Field(description="The id of the board")


class StylePresetField(BaseModel):
    """A style preset primitive field"""

    style_preset_id: str = Field(description="The id of the style preset")


class SystemPromptField(BaseModel):
    """A system prompt primitive field"""

    system_prompt_id: str = Field(description="The id of the system prompt")


class DenoiseMaskField(BaseModel):
    """An inpaint mask field"""

    mask_name: str = Field(description="The name of the mask image")
    masked_latents_name: Optional[str] = Field(default=None, description="The name of the masked image latents")
    gradient: bool = Field(default=False, description="Used for gradient inpainting")


class TensorField(BaseModel):
    """A tensor primitive field."""

    tensor_name: str = Field(description="The name of a tensor.")


class LatentsField(BaseModel):
    """A latents tensor primitive field"""

    latents_name: str = Field(description="The name of the latents")
    seed: Optional[int] = Field(default=None, description="Seed used to generate this latents")


class ColorField(BaseModel):
    """A color primitive field"""

    r: int = Field(ge=0, le=255, description="The red component")
    g: int = Field(ge=0, le=255, description="The green component")
    b: int = Field(ge=0, le=255, description="The blue component")
    a: int = Field(ge=0, le=255, description="The alpha component")

    def tuple(self) -> Tuple[int, int, int, int]:
        return (self.r, self.g, self.b, self.a)


class ModelIdentifierField(BaseModel):
    key: str = Field(description="The model's unique key")
    hash: str = Field(description="The model's BLAKE3 hash")
    name: str = Field(description="The model's name")
    base: BaseModelType = Field(description="The model's base model type")
    type: ModelType = Field(
        description="The model's type, or a role it serves as (see its config's `roles`) when a node asks for it in "
        "that role"
    )
    submodel_type: SubModelType | None = Field(
        description="The submodel to load, if this is a main model",
        default=None,
    )

    @classmethod
    def from_config(
        cls, config: "AnyModelConfig", submodel_type: Optional[SubModelType] = None
    ) -> "ModelIdentifierField":
        return cls(
            key=config.key,
            hash=config.hash,
            name=config.name,
            base=config.base,
            type=config.type,
            submodel_type=submodel_type,
        )


class LoRAMetadataField(BaseModel):
    """LoRA Metadata Field"""

    model: ModelIdentifierField = Field(description=FieldDescriptions.lora_model)
    weight: float = Field(description=FieldDescriptions.lora_weight)
    target: Optional[
        Literal["high", "low", "both", "transformer", "unet", "text_encoder", "text_encoder_1", "text_encoder_2"]
    ] = Field(
        default=None,
        description="Component targeted by this LoRA (e.g., 'high', 'low', 'both' for Wan 2.2 A14B; "
        "'transformer', 'unet', 'text_encoder', 'text_encoder_1', or 'text_encoder_2' when applied to only "
        "one component)",
    )
    low_noise_weight: Optional[float] = Field(
        default=None,
        description="Weight for the low-noise expert when target is 'both' and it differs from the high-noise weight",
    )
    branch: Optional[Literal["positive", "negative"]] = Field(
        default=None,
        description="Conditioning branch targeted by this LoRA when positive and negative branches differ.",
    )
    scope: Optional[Literal["global", "regional"]] = Field(
        default=None,
        description="Conditioning scope targeted by this LoRA when global and masked regional conditionings differ.",
    )


class FluxConditioningField(BaseModel):
    """A conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    mask: Optional[TensorField] = Field(
        default=None,
        description="The mask associated with this conditioning tensor. Excluded regions should be set to False, "
        "included regions should be set to True.",
    )
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    t5_encoder: Optional[ModelIdentifierField] = Field(default=None, description="Standalone T5 encoder model")
    clip_embed_model: Optional[ModelIdentifierField] = Field(default=None, description="Standalone CLIP embed model")
    mistral_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Mistral encoder model"
    )
    mistral_source: Optional[ModelIdentifierField] = Field(default=None, description="Source model for Mistral encoder")
    qwen3_encoder: Optional[ModelIdentifierField] = Field(default=None, description="Standalone Qwen3 encoder model")
    qwen3_source: Optional[ModelIdentifierField] = Field(default=None, description="Source model for Qwen3 encoder")
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")


class FluxReduxConditioningField(BaseModel):
    """A FLUX Redux conditioning tensor primitive value"""

    conditioning: TensorField = Field(description="The Redux image conditioning tensor.")
    mask: Optional[TensorField] = Field(
        default=None,
        description="The mask associated with this conditioning tensor. Excluded regions should be set to False, "
        "included regions should be set to True.",
    )


class FluxFillConditioningField(BaseModel):
    """A FLUX Fill conditioning field."""

    image: ImageField = Field(description="The FLUX Fill reference image.")
    mask: TensorField = Field(description="The FLUX Fill inpaint mask.")


class FluxKontextConditioningField(BaseModel):
    """A conditioning field for FLUX Kontext (reference image)."""

    image: ImageField = Field(description="The Kontext reference image.")


class SD3ConditioningField(BaseModel):
    """A conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    t5_encoder: Optional[ModelIdentifierField] = Field(default=None, description="Standalone T5 encoder model")
    clip_l_model: Optional[ModelIdentifierField] = Field(default=None, description="Standalone CLIP-L model")
    clip_g_model: Optional[ModelIdentifierField] = Field(default=None, description="Standalone CLIP-G model")
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")


class CogView4ConditioningField(BaseModel):
    """A conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    glm_encoder: Optional[ModelIdentifierField] = Field(default=None, description="Standalone GLM encoder model")


class ZImageConditioningField(BaseModel):
    """A Z-Image conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    mask: Optional[TensorField] = Field(
        default=None,
        description="The mask associated with this conditioning tensor for regional prompting. "
        "Excluded regions should be set to False, included regions should be set to True.",
    )
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    qwen3_encoder: Optional[ModelIdentifierField] = Field(default=None, description="Standalone Qwen3 encoder model")
    qwen3_source: Optional[ModelIdentifierField] = Field(default=None, description="Source model for Qwen3 encoder")
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")
    seed_variance_enabled: Optional[bool] = Field(default=None, description="Whether seed variance is enabled")
    seed_variance_strength: Optional[float] = Field(default=None, description="Seed variance strength")
    seed_variance_randomize_percent: Optional[float] = Field(
        default=None, description="Seed variance randomize percent"
    )
    seed_variance_seed: Optional[int] = Field(default=None, description="Independent seed used for seed variance noise")


class ErnieImageConditioningField(BaseModel):
    """An ERNIE-Image conditioning tensor primitive value."""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    mistral_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Mistral encoder model"
    )


class Ideogram4ConditioningField(BaseModel):
    """An Ideogram 4 conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    color_palette: Optional[list[str]] = Field(default=None, description="Color palette")
    ideogram4_caption: Optional[str] = Field(default=None, description="Structured JSON caption encoded for Ideogram 4")
    qwen3_vl_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3-VL encoder model"
    )
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")


class QwenImageConditioningField(BaseModel):
    """A Qwen Image Edit conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    quantization: Optional[str] = Field(default=None, description="Quantization mode")
    qwen_image_qwen_vl_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen-VL encoder model"
    )
    qwen_image_component_source: Optional[ModelIdentifierField] = Field(
        default=None, description="Qwen Image component source model"
    )
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")


class Krea2ConditioningField(BaseModel):
    """A Krea-2 conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    mask: Optional[TensorField] = Field(
        default=None,
        description="The mask associated with this conditioning tensor for regional prompting. "
        "Excluded regions should be set to False, included regions should be set to True.",
    )
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    qwen3_vl_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3-VL encoder model"
    )
    qwen3_vl_vision_tower: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3-VL vision tower model"
    )
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")
    rebalance_enabled: Optional[bool] = Field(default=None, description="Whether conditioning rebalance is enabled")
    rebalance_multiplier: Optional[float] = Field(default=None, description="Conditioning rebalance multiplier")
    rebalance_weights: Optional[str] = Field(
        default=None, description="Conditioning rebalance weights (comma-separated string)"
    )
    seed_variance_enabled: Optional[bool] = Field(default=None, description="Whether seed variance is enabled")
    seed_variance_strength: Optional[float] = Field(default=None, description="Seed variance strength")
    seed_variance_randomize_percent: Optional[float] = Field(
        default=None, description="Seed variance randomize percent"
    )
    seed_variance_seed: Optional[int] = Field(default=None, description="Independent seed used for seed variance noise")


class QwenImage21ConditioningField(BaseModel):
    """A Qwen-Image-2.1 conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    qwen3_vl_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3-VL encoder model"
    )
    qwen3_vl_vision_tower: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3-VL vision tower model"
    )


class Flux3ConditioningField(BaseModel):
    """A FLUX.3 conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    flux3_caption: Optional[str] = Field(default=None, description="Structured layout prompt / caption")
    qwen3_encoder: Optional[ModelIdentifierField] = Field(default=None, description="Standalone Qwen3 encoder model")
    qwen3_vl_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3-VL encoder model"
    )
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")


class Krea2StyleReferenceField(BaseModel):
    """Style-reference conditioning for Krea-2 shared-KV reference attention.

    Carries the VAE-encoded reference latents plus the tuning parameters that shape how strongly, and in
    which frequency bands, the reference influences the target. The reference must be encoded at exactly
    the denoise node's resolution, so the dims travel with it for an early, legible mismatch error.

    Only ``style_strength`` is meant for everyday use; it modulates several of the others. The remainder
    are exposed for tuning and should be left at their defaults.
    """

    reference_latents_name: str = Field(description="Name of the saved [1, 16, 1, H/8, W/8] reference latents.")
    width: int = Field(description="Image width the reference was encoded at (must match denoise width).")
    height: int = Field(description="Image height the reference was encoded at (must match denoise height).")
    style_strength: float = Field(
        default=1.0,
        description="Overall style strength. 0 makes the denoise node skip the reference entirely.",
    )
    blocks: str = Field(default="7-27", description="Transformer blocks the reference is injected into.")
    ref_k_strength: float = Field(default=1.06, description="Multiplier on the reference key path.")
    adain_strength: float = Field(default=0.85, description="Reference statistics applied to the target Q/K.")
    value_mode: Literal["target", "raw_reference", "ref_mean", "target_adain", "target_adain_plus_ref"] = Field(
        default="target_adain_plus_ref", description="How the reference value vectors are constructed."
    )
    value_adain_strength: float = Field(
        default=0.65,
        description="Reference statistics applied to the target value path. Has no effect while ref_value_mix is 1.0.",
    )
    ref_value_mix: float = Field(default=1.0, description="How much raw reference value signal is kept.")
    high_scale_start: float = Field(default=1.04, description="High-frequency reference key scale at step 0.")
    high_scale_end: float = Field(default=0.0, description="High-frequency reference key scale at the last step.")
    low_scale_start: float = Field(default=1.0, description="Low-frequency reference key scale at step 0.")
    low_scale_end: float = Field(default=1.10, description="Low-frequency reference key scale at the last step.")
    beta: float = Field(default=2.5, description="Exponent of the high-to-low frequency falloff curve.")


class AnimaConditioningField(BaseModel):
    """An Anima conditioning tensor primitive value.

    Anima conditioning contains Qwen3 0.6B hidden states and T5-XXL token IDs,
    which are combined by the LLM Adapter inside the transformer.
    """

    conditioning_name: str = Field(description="The name of conditioning tensor")
    mask: Optional[TensorField] = Field(
        default=None,
        description="The mask associated with this conditioning tensor for regional prompting. "
        "Excluded regions should be set to False, included regions should be set to True.",
    )
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    qwen3_encoder: Optional[ModelIdentifierField] = Field(default=None, description="Standalone Qwen3 encoder model")
    qwen3_5_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3.5 encoder model"
    )
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")


class WanConditioningField(BaseModel):
    """A Wan 2.2 conditioning tensor primitive value.

    Wan conditioning is the UMT5-XXL hidden state for the prompt plus an attention
    mask marking valid (non-padding) tokens.
    """

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    wan_t5_encoder_model: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Wan T5 encoder model"
    )
    wan_component_source: Optional[ModelIdentifierField] = Field(default=None, description="Wan component source model")


class WanRefImageConditioningField(BaseModel):
    """Reference-image conditioning for Wan 2.2 I2V.

    Carries the 20-channel VAE-latent condition tensor (4-channel first-frame
    mask + 16-channel ref-image latents). The denoise loop concatenates this
    to the 16-channel noise latents along the channel dim each step, producing
    the 36-channel input the I2V-A14B transformer expects.

    Also carries the spatial dims and frame count used to encode the image so
    the denoise node can sanity-check the user's width/height/num_frames — a
    latent temporal-dim mismatch is hard to debug from the downstream error.
    """

    condition_tensor_name: str = Field(description="Name of the saved [1, 20, T_lat, H/8, W/8] condition tensor.")
    width: int = Field(description="Image width used during VAE encoding (matches denoise width).")
    height: int = Field(description="Image height used during VAE encoding (matches denoise height).")
    num_frames: int = Field(
        default=1,
        description="Pixel-frame count the condition was built for. 1 for single-frame I2V "
        "(image output), 81+ for video.",
    )


class MiniMaxH3ConditioningField(BaseModel):
    """A MiniMax H3 conditioning primitive value.

    H3 conditioning is the layer-50 Qwen3-VL hidden state plus the per-row modality tags the
    packed-sequence layout is built from (vision-block rows are tagged as video).
    """

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    minimax_h3_text_encoder_model: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone MiniMax H3 text encoder model"
    )
    minimax_h3_component_source: Optional[ModelIdentifierField] = Field(
        default=None, description="MiniMax H3 component source model"
    )


class MiniMaxH3ImageConditioningField(BaseModel):
    """A MiniMax-H3-Image conditioning primitive value.

    The layer-50 Qwen3-VL hidden state, the per-row modality tags the packed-sequence layout is built from, and
    the names of the reference images the encoder presented to its vision tower.
    """

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    qwen3_vl_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3-VL text encoder model"
    )
    minimax_h3_image_component_source: Optional[ModelIdentifierField] = Field(
        default=None, description="MiniMax-H3-Image component source model"
    )


class LTX2ConditioningField(BaseModel):
    """An LTX-2 conditioning primitive value.

    LTX-2 conditioning is a pair of prompt streams, one per modality, already projected by the
    text connectors, plus the token mask the connectors emit alongside them.
    """

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    ltx2_text_encoder_model: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone LTX-2 text encoder model"
    )
    ltx2_component_source: Optional[ModelIdentifierField] = Field(
        default=None, description="LTX-2 component source model"
    )


class MossImageConditioningField(BaseModel):
    """A MOSS-Image conditioning tensor primitive value."""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    prompt: Optional[str] = Field(default=None, description="The prompt text")
    layout_prompt: Optional[str] = Field(default=None, description="Layout prompt string")
    qwen3_5_encoder: Optional[ModelIdentifierField] = Field(
        default=None, description="Standalone Qwen3.5 encoder model"
    )
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")


class LTX2VideoConditioningField(BaseModel):
    """A frame (VAE-latent) held at one point in an LTX-2 generation.

    The canvas the frame was encoded at rides along so the denoise node can reject a mismatch
    with a named error rather than a shape failure inside the transformer.
    """

    latents_name: str = Field(description="Name of the saved [1, 128, 1, H/32, W/32] latent tensor.")
    width: int = Field(description="Pixel width the frame was encoded at (matches denoise width).")
    height: int = Field(description="Pixel height the frame was encoded at (matches denoise height).")
    strength: float = Field(default=1.0, description="How strongly the frame is held, 0 (ignored) to 1 (kept exactly).")
    frame_index: int = Field(
        default=0,
        description="Latent frame the image is held at. 0 is the first frame; negative counts from the end, "
        "so -1 is the last. Resolved against the clip's own length by the denoise node, which is why an "
        "encode stays valid when the frame count changes.",
    )


class LTX2AudioConditioningField(BaseModel):
    """A soundtrack held frozen while the picture is generated (audio-to-video).

    LTX-2 conditions both streams through one mask, so this is the audio-side mirror of
    :class:`LTX2VideoConditioningField`: the rows it names are held clean and the video is free.
    The clip's own length decides the generation's, so the frame count it implies rides along and
    the denoise node refuses a mismatch by name.
    """

    latents_name: str = Field(description="Name of the saved packed [1, L, 128] audio latent tensor.")
    num_audio_latents: int = Field(description="Rows in the saved tensor; 25 per second of source audio.")
    num_frames: int = Field(description="Pixel frames the soundtrack covers, snapped down to 8n + 1.")
    fps: float = Field(description="Frame rate the frame count was derived at.")
    source_video_name: str = Field(description="The clip the soundtrack was taken from, for muxing it back.")


class LTX2FullVideoConditioningField(BaseModel):
    """A whole clip held frozen while its soundtrack is generated (video-to-audio).

    Distinct from :class:`LTX2VideoConditioningField`, which anchors a single frame: this one holds
    *every* video token, so the transformer's video stream is a given and only the audio is
    sampled. The canvas and length ride along for the same reason the first-frame field carries a
    canvas -- a mismatch should be named, not discovered inside the transformer.
    """

    latents_name: str = Field(description="Name of the saved [1, 128, T, H/32, W/32] latent tensor.")
    width: int = Field(description="Pixel width the clip was encoded at.")
    height: int = Field(description="Pixel height the clip was encoded at.")
    num_frames: int = Field(description="Pixel frames the clip covers.")
    fps: float = Field(description="The clip's own frame rate, which the generation adopts.")
    source_video_name: str = Field(
        description="The clip these latents were encoded from. The decode muxes its own frames back in rather "
        "than rendering the held latents, which would hand the user a VAE round trip of footage they already have."
    )


class MiniMaxH3FrameConditioningField(BaseModel):
    """First/last-keyframe conditioning for MiniMax H3 (FL2VA).

    Carries the CLEAN (not yet noise-augmented) packed keyframe conditioning rows; the denoise
    node noise-augments them to t=0.999 with the request seed's first draws. Width/height ride
    along so the denoise node can reject a canvas mismatch instead of failing inside the
    transformer.
    """

    condition_rows_name: str = Field(description="Name of the saved (num_condition_rows, 96) rows tensor.")
    keyframe_anchors: list[str] = Field(
        description='Which end each keyframe anchors, in packed order ("first" / "last").'
    )
    width: int = Field(description="Canvas width used during VAE encoding (matches denoise width).")
    height: int = Field(description="Canvas height used during VAE encoding (matches denoise height).")


class MiniMaxH3ReferenceMediaField(BaseModel):
    """One ordered Ref2VA reference for MiniMax H3: the raw media plus its conditioning options.

    Carries no tensors — both the Prompt node and the Reference Conditioning node normalize
    the same media independently (the FL2VA keyframe precedent), and the denoise node
    cross-checks the two sides via the signature embedded in each side's output. Exactly one
    of ``image`` / ``video`` is set; ``video_conditioning`` selects which streams a video
    reference conditions ("audio" maps to upstream's standalone audio-reference kind, sourced
    from the video's soundtrack).
    """

    image: Optional[ImageField] = Field(default=None, description="The reference image, for an image reference.")
    video: Optional[VideoField] = Field(default=None, description="The reference video, for a video/audio reference.")
    video_conditioning: Literal["video_audio", "video", "audio"] = Field(
        default="video_audio",
        description="Which streams a video reference conditions: video + soundtrack, video only, or soundtrack only.",
    )
    image_detail: Literal["max", "match"] = Field(
        default="max",
        description="Image reference sizing: 'max' (2048 px short edge, highest fidelity) or 'match' "
        "(scaled to the generation's pixel area, several times faster).",
    )
    start_frame: int = Field(
        default=0, description="First source frame of a video reference (inclusive, 0-based; negative from the end)."
    )
    end_frame: int = Field(
        default=-1, description="Last source frame of a video reference (inclusive; negative from the end)."
    )


class MiniMaxH3EncodedReferenceField(BaseModel):
    """One VAE-encoded Ref2VA reference, in packed order."""

    kind: Literal["image", "video", "audio"] = Field(description="The reference's packed-block kind.")
    video_rows_name: Optional[str] = Field(
        default=None, description="Name of the saved clean (N, 96) visual rows tensor. None for 'audio'."
    )
    latent_frames: Optional[int] = Field(default=None, description="Latent frame count of the visual rows.")
    latent_height: Optional[int] = Field(default=None, description="Latent height of the visual rows.")
    latent_width: Optional[int] = Field(default=None, description="Latent width of the visual rows.")
    audio_rows_name: Optional[str] = Field(
        default=None, description="Name of the saved clean (A, 32) soundtrack rows tensor, when the reference has one."
    )


class MiniMaxH3ReferenceConditioningField(BaseModel):
    """Ordered, VAE-encoded Ref2VA reference conditioning for MiniMax H3.

    Rows are CLEAN: the denoise node noise-augments the visual rows to t=0.999 with the
    request seed's leading draws; audio rows are never noised. ``signature`` is the ordered
    per-reference fingerprint the denoise node compares against the prompt conditioning's,
    so the two sides cannot silently disagree about what was encoded.
    """

    references: list[MiniMaxH3EncodedReferenceField] = Field(description="The encoded references, in packed order.")
    num_frames: int = Field(description="The generated frame count the references were truncated for.")
    signature: list[str] = Field(description="Ordered structural fingerprint, one entry per reference.")
    width: int = Field(default=1344, description="Target canvas width the references were prepared for.")
    height: int = Field(default=768, description="Target canvas height the references were prepared for.")


class ConditioningField(BaseModel):
    """A conditioning tensor primitive value"""

    conditioning_name: str = Field(description="The name of conditioning tensor")
    mask: Optional[TensorField] = Field(
        default=None,
        description="The mask associated with this conditioning tensor. Excluded regions should be set to False, "
        "included regions should be set to True.",
    )
    prompt: Optional[str] = Field(default=None, description="The positive or negative prompt text")
    style_prompt: Optional[str] = Field(default=None, description="The style prompt text (e.g. SDXL)")
    skipped_layers: Optional[int] = Field(default=None, description="CLIP skip layer count")
    aesthetic_score: Optional[float] = Field(default=None, description="SDXL aesthetic score")
    loras: Optional[list[LoRAMetadataField]] = Field(default=None, description="LoRAs applied to text encoders")


class BoundingBoxField(BoundingBox):
    """A bounding box primitive value."""

    score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="The score associated with the bounding box. In the range [0, 1]. This value is typically set "
        "when the bounding box was produced by a detector and has an associated confidence score.",
    )


class MetadataField(RootModel[dict[str, Any]]):
    """
    Pydantic model for metadata with custom root of type dict[str, Any].
    Metadata is stored without a strict schema.
    """

    root: dict[str, Any] = Field(description="The metadata")


MetadataFieldValidator = TypeAdapter(MetadataField)


class Input(str, Enum, metaclass=MetaEnum):
    """
    The type of input a field accepts.
    - `Input.Direct`: The field must have its value provided directly, when the invocation and field \
      are instantiated.
    - `Input.Connection`: The field must have its value provided by a connection.
    - `Input.Any`: The field may have its value provided either directly or by a connection.
    """

    Connection = "connection"
    Direct = "direct"
    Any = "any"


class FieldKind(str, Enum, metaclass=MetaEnum):
    """
    The kind of field.
    - `Input`: An input field on a node.
    - `Output`: An output field on a node.
    - `Internal`: A field which is treated as an input, but cannot be used in node definitions. Metadata is
    one example. It is provided to nodes via the WithMetadata class, and we want to reserve the field name
    "metadata" for this on all nodes. `FieldKind` is used to short-circuit the field name validation logic,
    allowing "metadata" for that field.
    - `NodeAttribute`: The field is a node attribute. These are fields which are not inputs or outputs,
    but which are used to store information about the node. For example, the `id` and `type` fields are node
    attributes.

    The presence of this in `json_schema_extra["field_kind"]` is used when initializing node schemas on app
    startup, and when generating the OpenAPI schema for the workflow editor.
    """

    Input = "input"
    Output = "output"
    Internal = "internal"
    NodeAttribute = "node_attribute"


class OutputScope(str, Enum, metaclass=MetaEnum):
    """
    The execution scope for an output field.
    - `Iteration`: The field emits values for a loop body's current iteration.
    - `Final`: The field emits values after a loop boundary completes.
    """

    Iteration = "iteration"
    Final = "final"


class InputFieldJSONSchemaExtra(BaseModel):
    """
    Extra attributes to be added to input fields and their OpenAPI schema. Used during graph execution,
    and by the workflow editor during schema parsing and UI rendering.
    """

    input: Input
    field_kind: FieldKind
    orig_required: bool = True
    default: Optional[Any] = None
    orig_default: Optional[Any] = None
    ui_hidden: bool = False
    ui_type: Optional[UIType] = None
    ui_component: Optional[UIComponent] = None
    ui_order: Optional[int] = None
    ui_choice_labels: Optional[dict[str, str]] = None
    ui_model_base: Optional[list[BaseModelType]] = None
    ui_model_type: Optional[list[ModelType]] = None
    ui_model_variant: Optional[list[ClipVariantType | ModelVariantType]] = None
    ui_model_format: Optional[list[ModelFormat]] = None
    ui_model_provider_id: Optional[list[str]] = None

    model_config = ConfigDict(
        validate_assignment=True,
        json_schema_serialization_defaults_required=True,
        use_enum_values=True,
    )


class WithMetadata(BaseModel):
    """
    Inherit from this class if your node needs a metadata input field.
    """

    metadata: Optional[MetadataField] = Field(
        default=None,
        description=FieldDescriptions.metadata,
        json_schema_extra=InputFieldJSONSchemaExtra(
            field_kind=FieldKind.Internal,
            input=Input.Connection,
            orig_required=False,
        ).model_dump(exclude_none=True),
    )


class WithWorkflow:
    workflow = None

    def __init_subclass__(cls) -> None:
        logger.warning(
            f"{cls.__module__.split('.')[0]}.{cls.__name__}: WithWorkflow is deprecated. Use `context.workflow` to access the workflow."
        )
        super().__init_subclass__()


class WithBoard(BaseModel):
    """
    Inherit from this class if your node needs a board input field.
    """

    board: Optional[BoardField] = Field(
        default=None,
        description=FieldDescriptions.board,
        json_schema_extra=InputFieldJSONSchemaExtra(
            field_kind=FieldKind.Internal,
            input=Input.Direct,
            orig_required=False,
        ).model_dump(exclude_none=True),
    )


class OutputFieldJSONSchemaExtra(BaseModel):
    """
    Extra attributes to be added to input fields and their OpenAPI schema. Used by the workflow editor
    during schema parsing and UI rendering.
    """

    field_kind: FieldKind
    ui_hidden: bool = False
    ui_order: Optional[int] = None
    ui_type: Optional[UIType] = None
    output_scope: Optional[OutputScope] = None

    model_config = ConfigDict(
        validate_assignment=True,
        json_schema_serialization_defaults_required=True,
        use_enum_values=True,
    )


def migrate_model_ui_type(ui_type: UIType | str, json_schema_extra: dict[str, Any]) -> bool:
    """Migrate deprecated model-specifier ui_type values to new-style ui_model_[base|type|variant|format] in json_schema_extra."""
    if not isinstance(ui_type, UIType):
        ui_type = UIType(ui_type)

    ui_model_type: list[ModelType] | None = None
    ui_model_base: list[BaseModelType] | None = None
    ui_model_format: list[ModelFormat] | None = None
    ui_model_variant: list[ClipVariantType | ModelVariantType] | None = None

    match ui_type:
        case UIType.MainModel:
            ui_model_base = [BaseModelType.StableDiffusion1, BaseModelType.StableDiffusion2]
            ui_model_type = [ModelType.Main]
        case UIType.CogView4MainModel:
            ui_model_base = [BaseModelType.CogView4]
            ui_model_type = [ModelType.Main]
        case UIType.FluxMainModel:
            ui_model_base = [BaseModelType.Flux]
            ui_model_type = [ModelType.Main]
        case UIType.SD3MainModel:
            ui_model_base = [BaseModelType.StableDiffusion3]
            ui_model_type = [ModelType.Main]
        case UIType.SDXLMainModel:
            ui_model_base = [BaseModelType.StableDiffusionXL]
            ui_model_type = [ModelType.Main]
        case UIType.SDXLRefinerModel:
            ui_model_base = [BaseModelType.StableDiffusionXLRefiner]
            ui_model_type = [ModelType.Main]
        case UIType.VAEModel:
            ui_model_type = [ModelType.VAE]
        case UIType.FluxVAEModel:
            ui_model_base = [BaseModelType.Flux, BaseModelType.Flux2]
            ui_model_type = [ModelType.VAE]
        case UIType.LoRAModel:
            ui_model_type = [ModelType.LoRA]
        case UIType.ControlNetModel:
            ui_model_type = [ModelType.ControlNet]
        case UIType.IPAdapterModel:
            ui_model_type = [ModelType.IPAdapter]
        case UIType.T2IAdapterModel:
            ui_model_type = [ModelType.T2IAdapter]
        case UIType.T5EncoderModel:
            ui_model_type = [ModelType.T5Encoder]
        case UIType.CLIPEmbedModel:
            ui_model_type = [ModelType.CLIPEmbed]
        case UIType.CLIPLEmbedModel:
            ui_model_type = [ModelType.CLIPEmbed]
            ui_model_variant = [ClipVariantType.L]
        case UIType.CLIPGEmbedModel:
            ui_model_type = [ModelType.CLIPEmbed]
            ui_model_variant = [ClipVariantType.G]
        case UIType.SpandrelImageToImageModel:
            ui_model_type = [ModelType.SpandrelImageToImage]
        case UIType.ControlLoRAModel:
            ui_model_type = [ModelType.ControlLoRa]
        case UIType.SigLipModel:
            ui_model_type = [ModelType.SigLIP]
        case UIType.FluxReduxModel:
            ui_model_type = [ModelType.FluxRedux]
        case UIType.LlavaOnevisionModel:
            ui_model_type = [ModelType.LlavaOnevision]
        case _:
            pass

    did_migrate = False

    if ui_model_type is not None:
        json_schema_extra["ui_model_type"] = [m.value for m in ui_model_type]
        did_migrate = True
    if ui_model_base is not None:
        json_schema_extra["ui_model_base"] = [m.value for m in ui_model_base]
        did_migrate = True
    if ui_model_format is not None:
        json_schema_extra["ui_model_format"] = [m.value for m in ui_model_format]
        did_migrate = True
    if ui_model_variant is not None:
        json_schema_extra["ui_model_variant"] = [m.value for m in ui_model_variant]
        did_migrate = True

    return did_migrate


def InputField(
    # copied from pydantic's Field
    # TODO: Can we support default_factory?
    default: Any = _Unset,
    default_factory: Callable[[], Any] | None = _Unset,
    title: str | None = _Unset,
    description: str | None = _Unset,
    pattern: str | None = _Unset,
    strict: bool | None = _Unset,
    gt: float | None = _Unset,
    ge: float | None = _Unset,
    lt: float | None = _Unset,
    le: float | None = _Unset,
    multiple_of: float | None = _Unset,
    allow_inf_nan: bool | None = _Unset,
    max_digits: int | None = _Unset,
    decimal_places: int | None = _Unset,
    min_length: int | None = _Unset,
    max_length: int | None = _Unset,
    # custom
    input: Input = Input.Any,
    ui_type: Optional[UIType] = None,
    ui_component: Optional[UIComponent] = None,
    ui_hidden: Optional[bool] = None,
    ui_order: Optional[int] = None,
    ui_choice_labels: Optional[dict[str, str]] = None,
    ui_model_base: Optional[BaseModelType | list[BaseModelType]] = None,
    ui_model_type: Optional[ModelType | list[ModelType]] = None,
    ui_model_variant: Optional[ClipVariantType | ModelVariantType | list[ClipVariantType | ModelVariantType]] = None,
    ui_model_format: Optional[ModelFormat | list[ModelFormat]] = None,
    ui_model_provider_id: Optional[str | list[str]] = None,
) -> Any:
    """
    Creates an input field for an invocation.

    This is a wrapper for Pydantic's [Field](https://docs.pydantic.dev/latest/api/fields/#pydantic.fields.Field)
    that adds a few extra parameters to support graph execution and the node editor UI.

    If the field is a `ModelIdentifierField`, use the `ui_model_[base|type|variant|format]` args to filter the model list
    in the Workflow Editor. Otherwise, use `ui_type` to provide extra type hints for the UI.

    Don't use both `ui_type` and `ui_model_[base|type|variant|format]` - if both are provided, a warning will be
    logged and `ui_type` will be ignored.

    Args:
        input: The kind of input this field requires.
        - `Input.Direct` means a value must be provided on instantiation.
        - `Input.Connection` means the value must be provided by a connection.
        - `Input.Any` means either will do.

        ui_type: Optionally provides an extra type hint for the UI. In some situations, the field's type is not enough
        to infer the correct UI type. For example, Scheduler fields are enums, but we want to render a special scheduler
        dropdown in the UI. Use `UIType.Scheduler` to indicate this.

        ui_component: Optionally specifies a specific component to use in the UI. The UI will always render a suitable
        component, but sometimes you want something different than the default. For example, a `string` field will
        default to a single-line input, but you may want a multi-line textarea instead. In this case, you could use
        `UIComponent.Textarea`.

        ui_hidden: Specifies whether or not this field should be hidden in the UI.

        ui_order: Specifies the order in which this field should be rendered in the UI. If omitted, the field will be
        rendered after all fields with an explicit order, in the order they are defined in the Invocation class.

        ui_model_base: Specifies the base model architectures to filter the model list by in the Workflow Editor. For
        example, `ui_model_base=BaseModelType.StableDiffusionXL` will show only SDXL architecture models. This arg is
        only valid if this Input field is annotated as a `ModelIdentifierField`.

        ui_model_type: Specifies the model type(s) to filter the model list by in the Workflow Editor. For example,
        `ui_model_type=ModelType.VAE` will show only VAE models. This arg is only valid if this Input field is
        annotated as a `ModelIdentifierField`.

        ui_model_variant: Specifies the model variant(s) to filter the model list by in the Workflow Editor. For example,
        `ui_model_variant=ModelVariantType.Inpainting` will show only inpainting models. This arg is only valid if this
        Input field is annotated as a `ModelIdentifierField`.

        ui_model_format: Specifies the model format(s) to filter the model list by in the Workflow Editor. For example,
        `ui_model_format=ModelFormat.Diffusers` will show only models in the diffusers format. This arg is only valid
        if this Input field is annotated as a `ModelIdentifierField`.

        ui_model_provider_id: Specifies the external provider id(s) to filter the model list by in the Workflow Editor.
        For example, `ui_model_provider_id="openai"` will show only models registered under the OpenAI external provider.
        This arg is only valid if this Input field is annotated as a `ModelIdentifierField` and the target models are
        external API models.

        ui_choice_labels: Specifies the labels to use for the choices in an enum field. If omitted, the enum values
        will be used. This arg is only valid if the field is annotated with as a `Literal`. For example,
        `Literal["choice1", "choice2", "choice3"]` with `ui_choice_labels={"choice1": "Choice 1", "choice2": "Choice 2",
        "choice3": "Choice 3"}` will render a dropdown with the labels "Choice 1", "Choice 2" and "Choice 3".
    """

    json_schema_extra_ = InputFieldJSONSchemaExtra(
        input=input,
        field_kind=FieldKind.Input,
    )

    if ui_component is not None:
        json_schema_extra_.ui_component = ui_component
    if ui_hidden is not None:
        json_schema_extra_.ui_hidden = ui_hidden
    if ui_order is not None:
        json_schema_extra_.ui_order = ui_order
    if ui_choice_labels is not None:
        json_schema_extra_.ui_choice_labels = ui_choice_labels
    if ui_model_base is not None:
        if isinstance(ui_model_base, list):
            json_schema_extra_.ui_model_base = ui_model_base
        else:
            json_schema_extra_.ui_model_base = [ui_model_base]
    if ui_model_type is not None:
        if isinstance(ui_model_type, list):
            json_schema_extra_.ui_model_type = ui_model_type
        else:
            json_schema_extra_.ui_model_type = [ui_model_type]
    if ui_model_variant is not None:
        if isinstance(ui_model_variant, list):
            json_schema_extra_.ui_model_variant = ui_model_variant
        else:
            json_schema_extra_.ui_model_variant = [ui_model_variant]
    if ui_model_format is not None:
        if isinstance(ui_model_format, list):
            json_schema_extra_.ui_model_format = ui_model_format
        else:
            json_schema_extra_.ui_model_format = [ui_model_format]
    if ui_model_provider_id is not None:
        if isinstance(ui_model_provider_id, list):
            json_schema_extra_.ui_model_provider_id = ui_model_provider_id
        else:
            json_schema_extra_.ui_model_provider_id = [ui_model_provider_id]
    if ui_type is not None:
        json_schema_extra_.ui_type = ui_type

    """
    There is a conflict between the typing of invocation definitions and the typing of an invocation's
    `invoke()` function.

    On instantiation of a node, the invocation definition is used to create the python class. At this time,
    any number of fields may be optional, because they may be provided by connections.

    On calling of `invoke()`, however, those fields may be required.

    For example, consider an ResizeImageInvocation with an `image: ImageField` field.

    `image` is required during the call to `invoke()`, but when the python class is instantiated,
    the field may not be present. This is fine, because that image field will be provided by a
    connection from an ancestor node, which outputs an image.

    This means we want to type the `image` field as optional for the node class definition, but required
    for the `invoke()` function.

    If we use `typing.Optional` in the node class definition, the field will be typed as optional in the
    `invoke()` method, and we'll have to do a lot of runtime checks to ensure the field is present - or
    any static type analysis tools will complain.

    To get around this, in node class definitions, we type all fields correctly for the `invoke()` function,
    but secretly make them optional in `InputField()`. We also store the original required bool and/or default
    value. When we call `invoke()`, we use this stored information to do an additional check on the class.
    """

    if default_factory is not _Unset and default_factory is not None:
        default = default_factory()
        logger.warning('"default_factory" is not supported, calling it now to set "default"')

    # These are the args we may wish pass to the pydantic `Field()` function
    field_args = {
        "default": default,
        "title": title,
        "description": description,
        "pattern": pattern,
        "strict": strict,
        "gt": gt,
        "ge": ge,
        "lt": lt,
        "le": le,
        "multiple_of": multiple_of,
        "allow_inf_nan": allow_inf_nan,
        "max_digits": max_digits,
        "decimal_places": decimal_places,
        "min_length": min_length,
        "max_length": max_length,
    }

    # We only want to pass the args that were provided, otherwise the `Field()`` function won't work as expected
    provided_args = {k: v for (k, v) in field_args.items() if v is not PydanticUndefined}

    # Because we are manually making fields optional, we need to store the original required bool for reference later
    json_schema_extra_.orig_required = default is PydanticUndefined

    # Make Input.Any and Input.Connection fields optional, providing None as a default if the field doesn't already have one
    if input is Input.Any or input is Input.Connection:
        default_ = None if default is PydanticUndefined else default
        provided_args.update({"default": default_})
        if default is not PydanticUndefined:
            # Before invoking, we'll check for the original default value and set it on the field if the field has no value
            json_schema_extra_.default = default
            json_schema_extra_.orig_default = default
    elif default is not PydanticUndefined:
        default_ = default
        provided_args.update({"default": default_})
        json_schema_extra_.orig_default = default_

    return Field(
        **provided_args,
        json_schema_extra=json_schema_extra_.model_dump(exclude_unset=True),
    )


def OutputField(
    # copied from pydantic's Field
    default: Any = _Unset,
    title: str | None = _Unset,
    description: str | None = _Unset,
    pattern: str | None = _Unset,
    strict: bool | None = _Unset,
    gt: float | None = _Unset,
    ge: float | None = _Unset,
    lt: float | None = _Unset,
    le: float | None = _Unset,
    multiple_of: float | None = _Unset,
    allow_inf_nan: bool | None = _Unset,
    max_digits: int | None = _Unset,
    decimal_places: int | None = _Unset,
    min_length: int | None = _Unset,
    max_length: int | None = _Unset,
    # custom
    ui_type: Optional[UIType] = None,
    ui_hidden: bool = False,
    ui_order: Optional[int] = None,
    output_scope: Optional[OutputScope] = None,
) -> Any:
    """
    Creates an output field for an invocation output.

    This is a wrapper for Pydantic's [Field](https://docs.pydantic.dev/1.10/usage/schema/#field-customization)
    that adds a few extra parameters to support graph execution and the node editor UI.

    Args:
        ui_type: Optionally provides an extra type hint for the UI. In some situations, the field's type is not enough
        to infer the correct UI type. For example, Scheduler fields are enums, but we want to render a special scheduler
        dropdown in the UI. Use `UIType.Scheduler` to indicate this.

        ui_hidden: Specifies whether or not this field should be hidden in the UI.

        ui_order: Specifies the order in which this field should be rendered in the UI. If omitted, the field will be
        rendered after all fields with an explicit order, in the order they are defined in the Invocation class.

        output_scope: Optionally specifies whether this output is scoped to a loop iteration or to the final loop
        result. Unscoped outputs have the normal invocation output behavior.
    """

    return Field(
        default=default,
        title=title,
        description=description,
        pattern=pattern,
        strict=strict,
        gt=gt,
        ge=ge,
        lt=lt,
        le=le,
        multiple_of=multiple_of,
        allow_inf_nan=allow_inf_nan,
        max_digits=max_digits,
        decimal_places=decimal_places,
        min_length=min_length,
        max_length=max_length,
        json_schema_extra=OutputFieldJSONSchemaExtra(
            ui_hidden=ui_hidden,
            ui_order=ui_order,
            ui_type=ui_type,
            output_scope=output_scope,
            field_kind=FieldKind.Output,
        ).model_dump(exclude_none=True),
    )
