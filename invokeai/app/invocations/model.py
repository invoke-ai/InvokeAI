import copy
from typing import List, Optional

from pydantic import BaseModel, Field

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    Classification,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    ImageField,
    Input,
    InputField,
    OutputField,
    TensorField,
)
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.shared.models import FreeUConfig
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, SubModelType

# An SDNQ-quantized pipeline install (Z-Image / FLUX.2 Klein) is only self-contained when it ships
# every component its loader reads from a fixed subfolder: the transformer, the VAE and the Qwen3
# encoder (text_encoder + tokenizer). A truthy `submodels` dict is not sufficient — Main_SDNQ_Diffusers_*
# configs record whichever submodels they recognize from model_index.json, so a partial (or
# partially recognized) pipeline can expose only the transformer, and a malformed index can advertise
# the components while omitting the transformer every loader requests. Treating either as
# self-contained moves the failure from readiness/model-loader validation to runtime submodel loading.
_REQUIRED_PIPELINE_SUBMODELS = frozenset(
    {SubModelType.Transformer, SubModelType.VAE, SubModelType.TextEncoder, SubModelType.Tokenizer}
)


def is_self_contained_sdnq_pipeline(config: AnyModelConfig) -> bool:
    """True if `config` is an SDNQ pipeline that ships its own transformer, VAE and Qwen3
    (text_encoder + tokenizer) submodels, so a single install can supply every component. Returns
    False for single-file / GGUF models and for partial pipelines missing any required submodel."""
    if getattr(config, "format", None) != ModelFormat.SDNQQuantized:
        return False
    submodels = getattr(config, "submodels", None) or {}
    return _REQUIRED_PIPELINE_SUBMODELS.issubset(submodels.keys())


# FLUX.1 needs two text encoders, so its pipelines must additionally ship the T5 pair on top of the
# CLIP one above. A FLUX.2 / Z-Image pipeline is complete without them.
_REQUIRED_FLUX1_PIPELINE_SUBMODELS = _REQUIRED_PIPELINE_SUBMODELS | {
    SubModelType.TextEncoder2,
    SubModelType.Tokenizer2,
}


def is_self_contained_sdnq_flux1_pipeline(config: AnyModelConfig) -> bool:
    """True if `config` is an SDNQ FLUX.1 pipeline that ships every component the graph needs:
    transformer, VAE, CLIP (text_encoder + tokenizer) and T5 (text_encoder_2 + tokenizer_2).

    Stricter than `is_self_contained_sdnq_pipeline`, which describes the single-encoder pipelines.
    A FLUX.1 folder missing the T5 pair still needs an external T5 selected."""
    if getattr(config, "format", None) != ModelFormat.SDNQQuantized:
        return False
    submodels = getattr(config, "submodels", None) or {}
    return _REQUIRED_FLUX1_PIPELINE_SUBMODELS.issubset(submodels.keys())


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


class LoRAField(BaseModel):
    lora: ModelIdentifierField = Field(description="Info to load lora model")
    weight: float = Field(description="Weight to apply to lora model")


class RegionalLoRAField(LoRAField):
    mask: TensorField = Field(description="The region of the image the LoRA applies to")
    # Used by families whose image self-attention is open, so far Z-Image. The others do not offer them.
    transition: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description="How far the soft border reaches to each side, as a share of the region's depth: the distance from "
        "its border to its farthest point. 0 is a hard edge. "
        "Used by families whose image self-attention is open, so far Z-Image.",
    )
    separation: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="Share of the denoising steps, from the first, in which the region is kept apart. "
        "Used by families whose image self-attention is open, so far Z-Image.",
    )


def active_regional_loras(regional_loras: List[RegionalLoRAField]) -> List[RegionalLoRAField]:
    """The region LoRAs that change anything: one of weight 0 is neither loaded nor restricts what it runs with."""
    return [lora for lora in regional_loras if lora.weight != 0]


def check_regional_lora_family(
    family: BaseModelType, *, lora: ModelIdentifierField, model: Optional[ModelIdentifierField]
) -> None:
    """Refuse a LoRA or model of another family in a regional loader: its denoise node would ignore the LoRA."""
    for what, identifier in (("LoRA", lora), ("model", model)):
        if identifier is not None and identifier.base is not family:
            raise ValueError(
                f"This regional LoRA node is for {family.value} models, but the {what} '{identifier.name}' is for "
                f"{identifier.base.value} models."
            )


class UNetField(BaseModel):
    unet: ModelIdentifierField = Field(description="Info to load unet submodel")
    scheduler: ModelIdentifierField = Field(description="Info to load scheduler submodel")
    loras: List[LoRAField] = Field(description="LoRAs to apply on model loading")
    seamless_axes: List[str] = Field(default_factory=list, description='Axes("x" and "y") to which apply seamless')
    freeu_config: Optional[FreeUConfig] = Field(default=None, description="FreeU configuration")
    regional_loras: List[RegionalLoRAField] = Field(
        default_factory=list, description="LoRAs to apply to a region of the image only"
    )


class CLIPField(BaseModel):
    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")
    skipped_layers: int = Field(description="Number of skipped layers in text_encoder")
    loras: List[LoRAField] = Field(description="LoRAs to apply on model loading")


class T5EncoderField(BaseModel):
    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")
    loras: List[LoRAField] = Field(description="LoRAs to apply on model loading")


class GlmEncoderField(BaseModel):
    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")


class QwenVLEncoderField(BaseModel):
    """Field for Qwen2.5-VL encoder used by Qwen Image Edit models."""

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")
    loras: list[LoRAField] = Field(default_factory=list, description="LoRAs to apply on model loading")


class Qwen3EncoderField(BaseModel):
    """Field for Qwen3 text encoder used by Z-Image models."""

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")
    loras: List[LoRAField] = Field(default_factory=list, description="LoRAs to apply on model loading")


class MistralEncoderField(BaseModel):
    """Field for the Mistral text encoder used by FLUX.2 [dev].

    The "tokenizer" submodel actually points to the multimodal processor (AutoProcessor /
    Mistral3Processor), which wraps the tokenizer plus the chat template needed by FLUX.2.
    """

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer / processor submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")
    loras: List[LoRAField] = Field(default_factory=list, description="LoRAs to apply on model loading")


class Mistral3EncoderField(BaseModel):
    """Field for Mistral3 text encoder used by ERNIE-Image models."""

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")


class PromptEnhancerField(BaseModel):
    """Field for the optional ERNIE-Image prompt-enhancer (Ministral3ForCausalLM)."""

    tokenizer: ModelIdentifierField = Field(description="Info to load PE tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load PE causal-LM submodel")


class Qwen3VLEncoderField(BaseModel):
    """Field for the Qwen3-VL text encoder used by Krea-2 and Qwen-Image-2.1 models."""

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")
    vision_tower: ModelIdentifierField | None = Field(
        default=None,
        description="Info to load the vision tower of a GGUF encoder, which has none of its own",
    )
    loras: List[LoRAField] = Field(default_factory=list, description="LoRAs to apply on model loading")


class Qwen35EncoderField(BaseModel):
    """Field for a Qwen3.5 text encoder: the 4B Anima-3.8B's semantic connector reads, or MOSS-Image's 9B."""

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")


class WanT5EncoderField(BaseModel):
    """Field for the UMT5-XXL text encoder used by Wan 2.2 models."""

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")
    loras: List[LoRAField] = Field(default_factory=list, description="LoRAs to apply on model loading")


class MiniMaxH3TextEncoderField(BaseModel):
    """Field for the Qwen3-VL-32B conditioner used by MiniMax H3 models.

    Unlike :class:`Qwen3VLEncoderField`, H3 also needs the Qwen3VLProcessor — even for
    text-only prompts (its multimodal token-type ids drive Qwen3-VL's 3D rotary layout), and
    for feeding first/last keyframes to the conditioner as vision context.
    """

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    processor: ModelIdentifierField = Field(description="Info to load processor submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")


class MiniMaxH3AdaLNOverlayField(BaseModel):
    """Hybrid AdaLN overlay for MiniMax H3: the AdaLN modulation projections of a second task
    transformer (typically Ref2VA) swapped onto the loaded transformer (typically FL2VA) at
    denoise time, for an inclusive block range and optionally the final layer."""

    overlay: ModelIdentifierField = Field(description="The single-file H3 transformer the AdaLN projections come from.")
    start_block: int = Field(description="First transformer block (inclusive) whose AdaLN projection is overlaid.")
    end_block: int = Field(description="Last transformer block (inclusive) whose AdaLN projection is overlaid.")
    include_final_layer: bool = Field(description="Whether the final-layer AdaLN projection is overlaid too.")


class MiniMaxH3TransformerField(BaseModel):
    """Transformer field for MiniMax H3 models (FL2VA or Ref2VA)."""

    transformer: ModelIdentifierField = Field(description="Info to load Transformer submodel")
    loras: List[LoRAField] = Field(default_factory=list, description="LoRAs to apply on model loading")
    variant: Optional[str] = Field(
        default=None,
        description="The task variant of the loaded transformer ('fl2va' / 'ref2va'), stamped by the model "
        "loader so the denoise node can reject a task/conditioning mismatch.",
    )
    adaln_overlay: Optional[MiniMaxH3AdaLNOverlayField] = Field(
        default=None,
        description="Hybrid AdaLN overlay applied on top of the transformer at denoise time, if any.",
    )


class LTX2TextEncoderField(BaseModel):
    """Field for the LTX-2 prompt conditioner: the Gemma-4 tower and the text connectors.

    The connectors are a separate model, not a submodel of the encoder: they consume the stacked
    per-layer hidden states and produce the two per-modality streams the transformer reads.
    """

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")
    connectors: ModelIdentifierField = Field(description="Info to load the text connectors submodel")


class LTX2TransformerField(BaseModel):
    """Transformer field for LTX-2 models."""

    transformer: ModelIdentifierField = Field(description="Info to load Transformer submodel")
    loras: List[LoRAField] = Field(default_factory=list, description="LoRAs to apply on model loading")
    variant: Optional[str] = Field(
        default=None,
        description="The loaded transformer's variant ('ltx2_dev' / 'ltx2_distilled'), stamped by the model "
        "loader so the denoise node can pick the schedule the checkpoint was trained for.",
    )


class LTX2VocoderField(BaseModel):
    """Vocoder field for LTX-2: mel spectrogram to 48 kHz stereo waveform."""

    vocoder: ModelIdentifierField = Field(description="Info to load vocoder submodel")


class LTX2LatentUpsamplerField(BaseModel):
    """Latent upsampler field for LTX-2: the x2 spatial upscaler the refine pass runs on top of."""

    latent_upsampler: ModelIdentifierField = Field(description="Info to load the latent upsampler submodel")


class VAEField(BaseModel):
    vae: ModelIdentifierField = Field(description="Info to load vae submodel")
    seamless_axes: List[str] = Field(default_factory=list, description='Axes("x" and "y") to which apply seamless')


class Gemma2EncoderField(BaseModel):
    """Field for the Gemma-2 text encoder used by PiD decoders."""

    tokenizer: ModelIdentifierField = Field(description="Info to load tokenizer submodel")
    text_encoder: ModelIdentifierField = Field(description="Info to load text_encoder submodel")


class PiDDecoderField(BaseModel):
    """Field for a PiD (Pixel Diffusion Decoder) checkpoint."""

    decoder: ModelIdentifierField = Field(description="Info to load PiD decoder checkpoint")


class ControlLoRAField(LoRAField):
    img: ImageField = Field(description="Image to use in structural conditioning")


class TransformerField(BaseModel):
    transformer: ModelIdentifierField = Field(description="Info to load Transformer submodel")
    loras: List[LoRAField] = Field(description="LoRAs to apply on model loading")
    # Image metadata records `loras` only: a recall applies each of those to the whole image, without its mask.
    regional_loras: List[RegionalLoRAField] = Field(
        default_factory=list, description="LoRAs to apply to a region of the image only"
    )


class WanTransformerField(BaseModel):
    """Transformer field for Wan 2.2 models.

    Wan 2.2 A14B is a Mixture-of-Experts model with two transformer experts:
    a high-noise expert (active at large timesteps) and a low-noise expert
    (active at small timesteps). TI2V-5B is a single-transformer model and only
    populates ``transformer``.

    ``boundary_ratio`` matches Diffusers' ``WanPipeline`` semantics: it's the
    boundary timestep as a fraction of ``num_train_timesteps`` (typically 1000),
    so ``boundary_ratio=0.875`` means the high-noise expert handles t >= 875 and
    the low-noise expert handles t < 875.
    """

    transformer: ModelIdentifierField = Field(
        description="Primary transformer submodel. For A14B this is the high-noise expert."
    )
    transformer_low_noise: ModelIdentifierField | None = Field(
        default=None,
        description="Low-noise transformer expert (Wan 2.2 A14B only). None for TI2V-5B.",
    )
    loras: List[LoRAField] = Field(
        default_factory=list,
        description="LoRAs to apply to the primary transformer. For A14B applied to the high-noise expert.",
    )
    loras_low_noise: List[LoRAField] = Field(
        default_factory=list,
        description="LoRAs to apply to the low-noise expert (Wan 2.2 A14B). The Wan LoRA loader "
        "routes 'both'- and 'low'-targeted LoRAs here; if empty, no LoRAs are applied to the "
        "low-noise expert (a 'high'-targeted LoRA must not leak onto it).",
    )
    boundary_ratio: float = Field(
        default=0.875,
        ge=0.0,
        le=1.0,
        description="Boundary timestep as a fraction of num_train_timesteps (Wan 2.2 A14B only). "
        "High-noise expert: t >= boundary_ratio * num_train_timesteps. Low-noise expert: t below. "
        "Ignored for TI2V-5B.",
    )


@invocation_output("unet_output")
class UNetOutput(BaseInvocationOutput):
    """Base class for invocations that output a UNet field."""

    unet: UNetField = OutputField(description=FieldDescriptions.unet, title="UNet")


@invocation_output("vae_output")
class VAEOutput(BaseInvocationOutput):
    """Base class for invocations that output a VAE field"""

    vae: VAEField = OutputField(description=FieldDescriptions.vae, title="VAE")


@invocation_output("clip_output")
class CLIPOutput(BaseInvocationOutput):
    """Base class for invocations that output a CLIP field"""

    clip: CLIPField = OutputField(description=FieldDescriptions.clip, title="CLIP")


@invocation_output("model_loader_output")
class ModelLoaderOutput(UNetOutput, CLIPOutput, VAEOutput):
    """Model loader output"""

    pass


@invocation_output("model_identifier_output")
class ModelIdentifierOutput(BaseInvocationOutput):
    """Model identifier output"""

    model: ModelIdentifierField = OutputField(description="Model identifier", title="Model")


@invocation(
    "model_identifier",
    title="Any Model",
    tags=["model"],
    category="model",
    version="1.0.1",
)
class ModelIdentifierInvocation(BaseInvocation):
    """Selects any model, outputting it its identifier. Be careful with this one! The identifier will be accepted as
    input for any model, even if the model types don't match. If you connect this to a mismatched input, you'll get an
    error."""

    model: ModelIdentifierField = InputField(description="The model to select", title="Model")

    def invoke(self, context: InvocationContext) -> ModelIdentifierOutput:
        if not context.models.exists(self.model.key):
            raise Exception(f"Unknown model {self.model.key}")

        return ModelIdentifierOutput(model=self.model)


@invocation(
    "main_model_loader",
    title="Main Model - SD1.5, SD2",
    tags=["model"],
    category="model",
    version="1.0.4",
)
class MainModelLoaderInvocation(BaseInvocation):
    """Loads a main model, outputting its submodels."""

    model: ModelIdentifierField = InputField(
        description=FieldDescriptions.main_model,
        ui_model_base=[BaseModelType.StableDiffusion1, BaseModelType.StableDiffusion2],
        ui_model_type=ModelType.Main,
    )
    # TODO: precision?

    def invoke(self, context: InvocationContext) -> ModelLoaderOutput:
        # TODO: not found exceptions
        if not context.models.exists(self.model.key):
            raise Exception(f"Unknown model {self.model.key}")

        unet = self.model.model_copy(update={"submodel_type": SubModelType.UNet})
        scheduler = self.model.model_copy(update={"submodel_type": SubModelType.Scheduler})
        tokenizer = self.model.model_copy(update={"submodel_type": SubModelType.Tokenizer})
        text_encoder = self.model.model_copy(update={"submodel_type": SubModelType.TextEncoder})
        vae = self.model.model_copy(update={"submodel_type": SubModelType.VAE})

        return ModelLoaderOutput(
            unet=UNetField(unet=unet, scheduler=scheduler, loras=[]),
            clip=CLIPField(tokenizer=tokenizer, text_encoder=text_encoder, loras=[], skipped_layers=0),
            vae=VAEField(vae=vae),
        )


@invocation_output("lora_loader_output")
class LoRALoaderOutput(BaseInvocationOutput):
    """Model loader output"""

    unet: Optional[UNetField] = OutputField(default=None, description=FieldDescriptions.unet, title="UNet")
    clip: Optional[CLIPField] = OutputField(default=None, description=FieldDescriptions.clip, title="CLIP")


@invocation("lora_loader", title="Apply LoRA - SD1.5", tags=["model"], category="model", version="1.0.4")
class LoRALoaderInvocation(BaseInvocation):
    """Apply selected lora to unet and text_encoder."""

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.StableDiffusion1,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    unet: Optional[UNetField] = InputField(
        default=None,
        description=FieldDescriptions.unet,
        input=Input.Connection,
        title="UNet",
    )
    clip: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP",
    )

    def invoke(self, context: InvocationContext) -> LoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise Exception(f"Unknown lora: {lora_key}!")

        if self.unet is not None and any(lora.lora.key == lora_key for lora in self.unet.loras):
            raise Exception(f'LoRA "{lora_key}" already applied to unet')

        if self.clip is not None and any(lora.lora.key == lora_key for lora in self.clip.loras):
            raise Exception(f'LoRA "{lora_key}" already applied to clip')

        output = LoRALoaderOutput()

        if self.unet is not None:
            output.unet = self.unet.model_copy(deep=True)
            output.unet.loras.append(
                LoRAField(
                    lora=self.lora,
                    weight=self.weight,
                )
            )

        if self.clip is not None:
            output.clip = self.clip.model_copy(deep=True)
            output.clip.loras.append(
                LoRAField(
                    lora=self.lora,
                    weight=self.weight,
                )
            )

        return output


@invocation_output("lora_selector_output")
class LoRASelectorOutput(BaseInvocationOutput):
    """Model loader output"""

    lora: LoRAField = OutputField(description="LoRA model and weight", title="LoRA")


@invocation("lora_selector", title="Select LoRA", tags=["model"], category="model", version="1.0.3")
class LoRASelectorInvocation(BaseInvocation):
    """Selects a LoRA model and weight."""

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)

    def invoke(self, context: InvocationContext) -> LoRASelectorOutput:
        return LoRASelectorOutput(lora=LoRAField(lora=self.lora, weight=self.weight))


@invocation(
    "lora_collection_loader", title="Apply LoRA Collection - SD1.5", tags=["model"], category="model", version="1.1.3"
)
class LoRACollectionLoader(BaseInvocation):
    """Applies a collection of LoRAs to the provided UNet and CLIP models."""

    loras: Optional[LoRAField | list[LoRAField]] = InputField(
        default=None,
        description="LoRA models and weights. May be a single LoRA or collection.",
        title="LoRAs",
        ui_model_base=[BaseModelType.StableDiffusion1, BaseModelType.StableDiffusion2],
        ui_model_type=ModelType.LoRA,
    )
    unet: Optional[UNetField] = InputField(
        default=None,
        description=FieldDescriptions.unet,
        input=Input.Connection,
        title="UNet",
    )
    clip: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP",
    )

    def invoke(self, context: InvocationContext) -> LoRALoaderOutput:
        output = LoRALoaderOutput()
        loras = self.loras if isinstance(self.loras, list) else [self.loras]
        added_loras: list[str] = []

        if self.unet is not None:
            output.unet = self.unet.model_copy(deep=True)
        if self.clip is not None:
            output.clip = self.clip.model_copy(deep=True)

        for lora in loras:
            if lora is None:
                continue
            if lora.lora.key in added_loras:
                continue

            if not context.models.exists(lora.lora.key):
                raise Exception(f"Unknown lora: {lora.lora.key}!")

            assert lora.lora.base in (BaseModelType.StableDiffusion1, BaseModelType.StableDiffusion2)

            added_loras.append(lora.lora.key)

            if self.unet is not None and output.unet is not None:
                output.unet.loras.append(lora)

            if self.clip is not None and output.clip is not None:
                output.clip.loras.append(lora)

        return output


@invocation_output("sdxl_lora_loader_output")
class SDXLLoRALoaderOutput(BaseInvocationOutput):
    """SDXL LoRA Loader Output"""

    unet: Optional[UNetField] = OutputField(default=None, description=FieldDescriptions.unet, title="UNet")
    clip: Optional[CLIPField] = OutputField(default=None, description=FieldDescriptions.clip, title="CLIP 1")
    clip2: Optional[CLIPField] = OutputField(default=None, description=FieldDescriptions.clip, title="CLIP 2")


@invocation(
    "sdxl_lora_loader",
    title="Apply LoRA - SDXL",
    tags=["lora", "model"],
    category="model",
    version="1.0.5",
)
class SDXLLoRALoaderInvocation(BaseInvocation):
    """Apply selected lora to unet and text_encoder."""

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.StableDiffusionXL,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    unet: Optional[UNetField] = InputField(
        default=None,
        description=FieldDescriptions.unet,
        input=Input.Connection,
        title="UNet",
    )
    clip: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP 1",
    )
    clip2: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP 2",
    )

    def invoke(self, context: InvocationContext) -> SDXLLoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise Exception(f"Unknown lora: {lora_key}!")

        if self.unet is not None and any(lora.lora.key == lora_key for lora in self.unet.loras):
            raise Exception(f'LoRA "{lora_key}" already applied to unet')

        if self.clip is not None and any(lora.lora.key == lora_key for lora in self.clip.loras):
            raise Exception(f'LoRA "{lora_key}" already applied to clip')

        if self.clip2 is not None and any(lora.lora.key == lora_key for lora in self.clip2.loras):
            raise Exception(f'LoRA "{lora_key}" already applied to clip2')

        output = SDXLLoRALoaderOutput()

        if self.unet is not None:
            output.unet = self.unet.model_copy(deep=True)
            output.unet.loras.append(
                LoRAField(
                    lora=self.lora,
                    weight=self.weight,
                )
            )

        if self.clip is not None:
            output.clip = self.clip.model_copy(deep=True)
            output.clip.loras.append(
                LoRAField(
                    lora=self.lora,
                    weight=self.weight,
                )
            )

        if self.clip2 is not None:
            output.clip2 = self.clip2.model_copy(deep=True)
            output.clip2.loras.append(
                LoRAField(
                    lora=self.lora,
                    weight=self.weight,
                )
            )

        return output


@invocation(
    "sdxl_regional_lora_loader",
    title="Apply Regional LoRA - SDXL",
    tags=["model", "lora", "regional"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class SDXLRegionalLoRALoaderInvocation(BaseInvocation):
    """Applies a LoRA to the region of the image that the mask selects.

    The UNet applies the LoRA inside the mask only. The text encoders have no image position, so the LoRA applies to
    all of what they encode: wire the CLIP outputs into the prompt node of this region, not into other prompts.
    """

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="LoRA",
        ui_model_base=BaseModelType.StableDiffusionXL,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(default=0.75, description=FieldDescriptions.lora_weight)
    mask: TensorField = InputField(description="The region the LoRA applies to.", input=Input.Connection)
    unet: Optional[UNetField] = InputField(
        default=None,
        description=FieldDescriptions.unet,
        input=Input.Connection,
        title="UNet",
    )
    clip: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP 1",
    )
    clip2: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP 2",
    )

    def invoke(self, context: InvocationContext) -> SDXLLoRALoaderOutput:
        lora_key = self.lora.key

        if not context.models.exists(lora_key):
            raise Exception(f"Unknown lora: {lora_key}!")

        if self.clip is not None and any(lora.lora.key == lora_key for lora in self.clip.loras):
            raise Exception(f'LoRA "{lora_key}" already applied to clip')

        if self.clip2 is not None and any(lora.lora.key == lora_key for lora in self.clip2.loras):
            raise Exception(f'LoRA "{lora_key}" already applied to clip2')

        check_regional_lora_family(
            BaseModelType.StableDiffusionXL, lora=self.lora, model=None if self.unet is None else self.unet.unet
        )

        output = SDXLLoRALoaderOutput()

        if self.unet is not None:
            output.unet = self.unet.model_copy(deep=True)
            output.unet.regional_loras.append(RegionalLoRAField(lora=self.lora, weight=self.weight, mask=self.mask))

        if self.clip is not None:
            output.clip = self.clip.model_copy(deep=True)
            output.clip.loras.append(LoRAField(lora=self.lora, weight=self.weight))

        if self.clip2 is not None:
            output.clip2 = self.clip2.model_copy(deep=True)
            output.clip2.loras.append(LoRAField(lora=self.lora, weight=self.weight))

        return output


@invocation(
    "sdxl_lora_collection_loader",
    title="Apply LoRA Collection - SDXL",
    tags=["model"],
    category="model",
    version="1.1.3",
)
class SDXLLoRACollectionLoader(BaseInvocation):
    """Applies a collection of SDXL LoRAs to the provided UNet and CLIP models."""

    loras: Optional[LoRAField | list[LoRAField]] = InputField(
        default=None,
        description="LoRA models and weights. May be a single LoRA or collection.",
        title="LoRAs",
        ui_model_base=[BaseModelType.StableDiffusionXL],
        ui_model_type=ModelType.LoRA,
    )
    unet: Optional[UNetField] = InputField(
        default=None,
        description=FieldDescriptions.unet,
        input=Input.Connection,
        title="UNet",
    )
    clip: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP",
    )
    clip2: Optional[CLIPField] = InputField(
        default=None,
        description=FieldDescriptions.clip,
        input=Input.Connection,
        title="CLIP 2",
    )

    def invoke(self, context: InvocationContext) -> SDXLLoRALoaderOutput:
        output = SDXLLoRALoaderOutput()
        loras = self.loras if isinstance(self.loras, list) else [self.loras]
        added_loras: list[str] = []

        if self.unet is not None:
            output.unet = self.unet.model_copy(deep=True)

        if self.clip is not None:
            output.clip = self.clip.model_copy(deep=True)

        if self.clip2 is not None:
            output.clip2 = self.clip2.model_copy(deep=True)

        for lora in loras:
            if lora is None:
                continue
            if lora.lora.key in added_loras:
                continue

            if not context.models.exists(lora.lora.key):
                raise Exception(f"Unknown lora: {lora.lora.key}!")

            assert lora.lora.base is BaseModelType.StableDiffusionXL

            added_loras.append(lora.lora.key)

            if self.unet is not None and output.unet is not None:
                output.unet.loras.append(lora)

            if self.clip is not None and output.clip is not None:
                output.clip.loras.append(lora)

            if self.clip2 is not None and output.clip2 is not None:
                output.clip2.loras.append(lora)

        return output


@invocation(
    "vae_loader",
    title="VAE Model - SD1.5, SD2, SDXL, SD3, FLUX",
    tags=["vae", "model"],
    category="model",
    version="1.0.4",
)
class VAELoaderInvocation(BaseInvocation):
    """Loads a VAE model, outputting a VaeLoaderOutput"""

    vae_model: ModelIdentifierField = InputField(
        description=FieldDescriptions.vae_model,
        title="VAE",
        ui_model_base=[
            BaseModelType.StableDiffusion1,
            BaseModelType.StableDiffusion2,
            BaseModelType.StableDiffusionXL,
            BaseModelType.StableDiffusion3,
            BaseModelType.Flux,
            BaseModelType.Flux2,
        ],
        ui_model_type=ModelType.VAE,
    )

    def invoke(self, context: InvocationContext) -> VAEOutput:
        key = self.vae_model.key

        if not context.models.exists(key):
            raise Exception(f"Unknown vae: {key}!")

        return VAEOutput(vae=VAEField(vae=self.vae_model))


@invocation_output("seamless_output")
class SeamlessModeOutput(BaseInvocationOutput):
    """Modified Seamless Model output"""

    unet: Optional[UNetField] = OutputField(default=None, description=FieldDescriptions.unet, title="UNet")
    vae: Optional[VAEField] = OutputField(default=None, description=FieldDescriptions.vae, title="VAE")


@invocation(
    "seamless",
    title="Apply Seamless - SD1.5, SDXL",
    tags=["seamless", "model"],
    category="model",
    version="1.0.2",
)
class SeamlessModeInvocation(BaseInvocation):
    """Applies the seamless transformation to the Model UNet and VAE."""

    unet: Optional[UNetField] = InputField(
        default=None,
        description=FieldDescriptions.unet,
        input=Input.Connection,
        title="UNet",
    )
    vae: Optional[VAEField] = InputField(
        default=None,
        description=FieldDescriptions.vae_model,
        input=Input.Connection,
        title="VAE",
    )
    seamless_y: bool = InputField(default=True, input=Input.Any, description="Specify whether Y axis is seamless")
    seamless_x: bool = InputField(default=True, input=Input.Any, description="Specify whether X axis is seamless")

    def invoke(self, context: InvocationContext) -> SeamlessModeOutput:
        # Conditionally append 'x' and 'y' based on seamless_x and seamless_y
        unet = copy.deepcopy(self.unet)
        vae = copy.deepcopy(self.vae)

        seamless_axes_list = []

        if self.seamless_x:
            seamless_axes_list.append("x")
        if self.seamless_y:
            seamless_axes_list.append("y")

        if unet is not None:
            unet.seamless_axes = seamless_axes_list
        if vae is not None:
            vae.seamless_axes = seamless_axes_list

        return SeamlessModeOutput(unet=unet, vae=vae)


@invocation("freeu", title="Apply FreeU - SD1.5, SDXL", tags=["freeu"], category="model", version="1.0.2")
class FreeUInvocation(BaseInvocation):
    """
    Applies FreeU to the UNet. Suggested values (b1/b2/s1/s2):

    SD1.5: 1.2/1.4/0.9/0.2,
    SD2: 1.1/1.2/0.9/0.2,
    SDXL: 1.1/1.2/0.6/0.4,
    """

    unet: UNetField = InputField(description=FieldDescriptions.unet, input=Input.Connection, title="UNet")
    b1: float = InputField(default=1.2, ge=-1, le=3, description=FieldDescriptions.freeu_b1)
    b2: float = InputField(default=1.4, ge=-1, le=3, description=FieldDescriptions.freeu_b2)
    s1: float = InputField(default=0.9, ge=-1, le=3, description=FieldDescriptions.freeu_s1)
    s2: float = InputField(default=0.2, ge=-1, le=3, description=FieldDescriptions.freeu_s2)

    def invoke(self, context: InvocationContext) -> UNetOutput:
        self.unet.freeu_config = FreeUConfig(s1=self.s1, s2=self.s2, b1=self.b1, b2=self.b2)
        return UNetOutput(unet=self.unet)
