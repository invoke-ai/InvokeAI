"""Native SenseNova image generation and editing workflow invocations."""

import math
from contextlib import ExitStack

import torch
from PIL import Image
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
    LatentsField,
    OutputField,
    WithBoard,
    WithMetadata,
)
from invokeai.app.invocations.metadata import (
    LatentsMetaOutput,
    build_denoise_metadata,
    serialize_lora_metadata,
)
from invokeai.app.invocations.model import LoRAField, ModelIdentifierField
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.invocations.sensenova.self_correction import run_self_correction
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel
from invokeai.backend.sensenova.editing_conditioning import encode_reference_patches, tokenize_edit_prompt
from invokeai.backend.sensenova.lora import apply_sensenova_loras
from invokeai.backend.sensenova.reference_images import MAX_REFERENCE_IMAGES, preprocess_reference_image
from invokeai.backend.sensenova.sampling import (
    MAX_TIMESTEP_SHIFT,
    MIN_TIMESTEP_SHIFT,
    denoise,
    guidance_branches,
    tokenize_prompt,
    validate_image_size,
    validate_vision_image_size,
)
from invokeai.backend.sensenova.working_memory import (
    estimate_sensenova_working_memory,
    estimate_working_memory_bytes,
    supports_calibrated_working_memory,
)
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    SenseNovaConditioningInfo,
)
from invokeai.backend.stable_diffusion.extensions.preview import PipelineIntermediateState


class SenseNovaConditioningField(BaseModel):
    """Tokenized SenseNova prompt and the model it was prepared for."""

    conditioning_name: str = Field(description="Saved prompt conditioning.")
    model: ModelIdentifierField = Field(description="Model used for tokenization.")
    # The prompt invocation keeps this in sync with the saved conditioning.
    # Native interleaved inference uses the original text, not the ordinary image prefix.
    prompt: str = Field(description="Original positive prompt.")


@invocation_output("sensenova_model_loader_output")
class SenseNovaModelLoaderOutput(BaseInvocationOutput):
    """Unified SenseNova model identifier."""

    model: ModelIdentifierField = OutputField(description="SenseNova main model.")


@invocation(
    "sensenova_model_loader",
    title="Main Model - SenseNova",
    tags=["model", "sensenova"],
    category="model",
    version="1.0.0",
    classification=Classification.Prototype,
)
class SenseNovaModelLoaderInvocation(BaseInvocation):
    """Select a native SenseNova model and its embedded tokenizer."""

    model: ModelIdentifierField = InputField(
        description="SenseNova main model.",
        input=Input.Direct,
        ui_model_base=BaseModelType.SenseNova,
        ui_model_type=ModelType.Main,
    )

    def invoke(self, context: InvocationContext) -> SenseNovaModelLoaderOutput:
        config = context.models.get_config(self.model)

        if config.base != BaseModelType.SenseNova or config.type != ModelType.Main:
            raise ValueError("Select a SenseNova main model.")

        return SenseNovaModelLoaderOutput(
            model=ModelIdentifierField.from_config(config),
        )


@invocation_output("sensenova_conditioning_output")
class SenseNovaConditioningOutput(BaseInvocationOutput):
    """SenseNova prompt conditioning output."""

    conditioning: SenseNovaConditioningField = OutputField(description=FieldDescriptions.cond)


@invocation(
    "sensenova_prompt",
    title="Prompt - SenseNova",
    tags=["prompt", "conditioning", "sensenova"],
    category="conditioning",
    version="1.1.0",
    classification=Classification.Prototype,
)
class SenseNovaPromptInvocation(BaseInvocation):
    """Prepare text-only or reference-conditioned SenseNova prompt prefixes."""

    model: ModelIdentifierField = InputField(
        description="SenseNova main model.",
        input=Input.Connection,
    )

    prompt: str = InputField(
        default="",
        description="Positive image generation or editing prompt.",
    )

    reference_images: list[ImageField] | None = InputField(
        default=None,
        max_length=MAX_REFERENCE_IMAGES,
        description="Ordered reference images for instruction-based editing.",
    )

    def invoke(self, context: InvocationContext) -> SenseNovaConditioningOutput:
        config = context.models.get_config(self.model)

        if config.base != BaseModelType.SenseNova or config.type != ModelType.Main:
            raise ValueError("Select a SenseNova main model.")

        identifier = ModelIdentifierField.from_config(config)

        features: list[torch.Tensor] = []
        grids: list[torch.Tensor] = []
        if self.reference_images:
            if context.util.is_canceled():
                raise CanceledException

            handle = context.models.load(identifier, SubModelType.VisionEncoder)
            tower = handle.model
            if not isinstance(tower, NEOVisionModel):
                raise ValueError("Expected a SenseNova understanding vision tower.")

            max_side = tower.config.patch_size * tower.config.max_position_embeddings_vision

            if context.util.is_canceled():
                raise CanceledException

            with handle.model_on_device() as (_, tower):
                for reference in self.reference_images:
                    if context.util.is_canceled():
                        raise CanceledException

                    pixels, grid = preprocess_reference_image(
                        context.images.get_pil(reference.image_name, mode="RGBA"),
                        reference_count=len(self.reference_images),
                        max_side=max_side,
                    )
                    if context.util.is_canceled():
                        raise CanceledException

                    features.append(encode_reference_patches(tower, pixels, grid, device=handle.compute_device))
                    grids.append(grid)
                    del pixels

            del tower, handle

            if context.util.is_canceled():
                raise CanceledException

        tokenizer_handle = context.models.load(identifier, SubModelType.Tokenizer)

        with tokenizer_handle.model_in_ram() as tokenizer:
            template = tokenizer.init_kwargs["sensenova_template"]
            if features:
                conditioning = tokenize_edit_prompt(
                    tokenizer, self.prompt, template, torch.cat(features), torch.cat(grids)
                )
            else:
                conditioning = tokenize_prompt(tokenizer, self.prompt, template)

        if self.reference_images and context.util.is_canceled():
            raise CanceledException

        name = context.conditioning.save(ConditioningFieldData(conditionings=[conditioning]))

        return SenseNovaConditioningOutput(
            conditioning=SenseNovaConditioningField(
                conditioning_name=name,
                model=identifier,
                prompt=self.prompt,
            )
        )


@invocation(
    "sensenova_denoise",
    title="Denoise - SenseNova",
    tags=["image", "denoise", "sensenova"],
    category="image",
    version="1.4.0",
    classification=Classification.Prototype,
)
class SenseNovaDenoiseInvocation(BaseInvocation, WithMetadata):
    """Generate normalized RGB pixels with native Euler flow matching."""

    model: ModelIdentifierField = InputField(
        description="SenseNova main model.",
        input=Input.Connection,
    )

    conditioning: SenseNovaConditioningField = InputField(
        description=FieldDescriptions.positive_cond,
        input=Input.Connection,
    )

    width: int = InputField(
        default=1024,
        gt=0,
        multiple_of=32,
        description="Image width in pixels.",
    )

    height: int = InputField(
        default=1024,
        gt=0,
        multiple_of=32,
        description="Image height in pixels.",
    )

    steps: int = InputField(
        default=50,
        gt=0,
        description=FieldDescriptions.steps,
    )

    cfg_scale: float = InputField(
        default=4.0,
        ge=1.0,
        allow_inf_nan=False,
        description=FieldDescriptions.cfg_scale,
    )

    img_cfg_scale: float = InputField(
        default=1.0,
        ge=1.0,
        allow_inf_nan=False,
        description="Image guidance scale for reference-conditioned generation.",
    )

    seed: int = InputField(
        default=0,
        ge=0,
        le=4294967295,
        description="Random seed.",
    )

    timestep_shift: float = InputField(
        default=3.0,
        ge=MIN_TIMESTEP_SHIFT,
        le=MAX_TIMESTEP_SHIFT,
        allow_inf_nan=False,
        description="Shift applied to the native Euler time schedule.",
    )

    loras: list[LoRAField] | None = InputField(
        default=None,
        description="Native SenseNova generation-expert LoRAs.",
        title="LoRAs",
        ui_model_base=BaseModelType.SenseNova,
        ui_model_type=ModelType.LoRA,
    )

    self_correction: bool = InputField(
        default=False,
        description="Enable native self-correction for text-only image generation.",
    )

    max_revisions: int = InputField(
        default=1,
        ge=1,
        le=9,
        description="Maximum image revisions after the initial image. The model may stop earlier.",
    )

    critique_token_limit: int = InputField(
        default=2048,
        ge=512,
        le=32768,
        description="Maximum cumulative generated text tokens across the self-correction session.",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LatentsMetaOutput:
        validate_image_size(self.width, self.height)

        config = context.models.get_config(self.model)

        if config.base != BaseModelType.SenseNova or config.type != ModelType.Main:
            raise ValueError("Select a SenseNova main model.")

        identifier = ModelIdentifierField.from_config(config)

        if self.conditioning.model.key != identifier.key or self.conditioning.model.hash != identifier.hash:
            raise ValueError("SenseNova conditioning must be prepared with the same model.")

        data = context.conditioning.load(self.conditioning.conditioning_name)

        if len(data.conditionings) != 1 or not isinstance(data.conditionings[0], SenseNovaConditioningInfo):
            raise ValueError("Expected SenseNova prompt conditioning.")

        conditioning = data.conditionings[0]
        image_input_ids = conditioning.image_input_ids

        if self.self_correction and image_input_ids is not None:
            raise ValueError("SenseNova self-correction does not support reference images.")

        def check_cancel() -> None:
            if context.util.is_canceled():
                raise CanceledException

        def on_step(step: int, image: torch.Tensor) -> None:
            context.util.sd_step_callback(
                PipelineIntermediateState(
                    step=step,
                    total_steps=self.steps,
                    order=1,
                    timestep=self.steps - step,
                    latents=image,
                ),
                BaseModelType.SenseNova,
            )

        check_cancel()

        active_loras: list[LoRAField] = []
        seen_loras: set[str] = set()

        for lora in self.loras or []:
            check_cancel()

            if not math.isfinite(lora.weight):
                raise ValueError("SenseNova LoRA strength must be finite.")

            if lora.weight == 0:
                continue

            lora_config = context.models.get_config(lora.lora)

            if lora_config.base != BaseModelType.SenseNova or lora_config.type != ModelType.LoRA:
                raise ValueError("Select a native SenseNova LoRA.")

            if lora_config.key in seen_loras:
                raise ValueError("Duplicate SenseNova LoRA.")

            seen_loras.add(lora_config.key)
            active_loras.append(
                LoRAField(
                    lora=ModelIdentifierField.from_config(lora_config),
                    weight=lora.weight,
                )
            )

        if self.self_correction:
            # One additional progress step is reserved until the runner has completed.
            max_images = 1 + self.max_revisions
            total_steps = max_images * self.steps + 1

            def on_correction_step(image_number: int, step: int, image: torch.Tensor) -> None:
                context.util.sd_step_callback(
                    PipelineIntermediateState(
                        step=(image_number - 1) * self.steps + step,
                        total_steps=total_steps,
                        order=1,
                        timestep=self.steps - step,
                        latents=image,
                    ),
                    BaseModelType.SenseNova,
                )
                if image_number < max_images and step == self.steps:
                    context.util.signal_progress("Checking SenseNova image", image_number * self.steps / total_steps)

            # Native interleaved inference builds its own conversation prefixes from the original prompt.
            # The saved conditioning is still validated above for model identity and reference eligibility.
            context.util.signal_progress("Preparing SenseNova self-correction", 0.0)
            pixels = run_self_correction(
                context,
                identifier,
                self.conditioning.prompt,
                width=self.width,
                height=self.height,
                steps=self.steps,
                cfg_scale=self.cfg_scale,
                seed=self.seed,
                timestep_shift=self.timestep_shift,
                max_images=max_images,
                max_new_tokens=self.critique_token_limit,
                loras=active_loras,
                step_callback=on_correction_step,
                check_cancel=check_cancel,
            )
            check_cancel()
            context.util.sd_step_callback(
                PipelineIntermediateState(
                    step=total_steps,
                    total_steps=total_steps,
                    order=1,
                    timestep=0,
                    latents=pixels,
                ),
                BaseModelType.SenseNova,
            )
        else:
            handle = context.models.load(identifier)
            model = handle.model

            if not isinstance(model, NEOChatModel):
                raise ValueError("Expected a SenseNova NEO-unify model.")

            validate_vision_image_size(model, self.width, self.height)

            device = handle.compute_device
            positive_tokens = conditioning.positive_input_ids.shape[1]
            needs_image, needs_unconditional = guidance_branches(conditioning, self.cfg_scale, self.img_cfg_scale)
            unconditional_tokens = conditioning.unconditional_input_ids.shape[1] if needs_unconditional else 0
            image_conditioned_tokens = image_input_ids.shape[1] if needs_image and image_input_ids is not None else 0
            reference_tokens = 0
            if image_input_ids is not None:
                reference_embeds = conditioning.reference_embeds
                if reference_embeds is None or reference_embeds.ndim != 2 or reference_embeds.shape[0] == 0:
                    raise ValueError("SenseNova editing requires reference features.")
                reference_tokens = reference_embeds.shape[0]

            working_memory = None
            working_mem_bytes = None

            if not active_loras and supports_calibrated_working_memory(
                model,
                width=self.width,
                height=self.height,
                positive_tokens=positive_tokens,
                unconditional_tokens=unconditional_tokens,
                device=device,
                reference_tokens=reference_tokens,
            ):
                working_memory = estimate_sensenova_working_memory(
                    model,
                    width=self.width,
                    height=self.height,
                    positive_tokens=positive_tokens,
                    unconditional_tokens=unconditional_tokens,
                    device=device,
                )
            else:
                working_mem_bytes = estimate_working_memory_bytes(
                    model,
                    width=self.width,
                    height=self.height,
                    positive_tokens=positive_tokens,
                    unconditional_tokens=unconditional_tokens,
                    device=device,
                    image_conditioned_tokens=image_conditioned_tokens,
                    reference_tokens=reference_tokens,
                )

            with ExitStack() as stack:
                cached_weights, model = stack.enter_context(
                    handle.model_on_device(
                        working_mem_bytes=working_mem_bytes,
                        working_memory=working_memory,
                    )
                )

                if active_loras:
                    stack.enter_context(
                        apply_sensenova_loras(
                            model,
                            ((context.models.load(lora.lora), lora.weight) for lora in active_loras),
                            device=device,
                            cached_weights=cached_weights,
                            check_cancel=check_cancel,
                        )
                    )

                pixels = denoise(
                    model,
                    conditioning,
                    width=self.width,
                    height=self.height,
                    steps=self.steps,
                    cfg_scale=self.cfg_scale,
                    seed=self.seed,
                    device=handle.compute_device,
                    timestep_shift=self.timestep_shift,
                    img_cfg_scale=self.img_cfg_scale,
                    step_callback=on_step,
                    check_cancel=check_cancel,
                ).cpu()

        check_cancel()

        name = context.tensors.save(tensor=pixels)

        metadata = build_denoise_metadata(
            self.metadata,
            {
                "generation_mode": "sensenova_img2img" if image_input_ids is not None else "sensenova_txt2img",
                "model": identifier,
                "positive_prompt": self.conditioning.prompt,
                "loras": serialize_lora_metadata(active_loras),
                "width": self.width,
                "height": self.height,
                "steps": self.steps,
                "cfg_scale": self.cfg_scale,
                "seed": self.seed,
                "sensenova_timestep_shift": self.timestep_shift,
                "sensenova_img_cfg_scale": self.img_cfg_scale,
                "sensenova_self_correction": self.self_correction,
                "sensenova_max_revisions": self.max_revisions,
                "sensenova_critique_token_limit": self.critique_token_limit,
            },
        )

        return LatentsMetaOutput.build(
            latents_name=name,
            latents=pixels,
            seed=self.seed,
            metadata=metadata,
            width=self.width,
            height=self.height,
        )


def rgb_tensor_to_image(pixels: torch.Tensor) -> Image.Image:
    """Convert normalized RGB pixels using the reference rounding rule."""
    if pixels.ndim != 4 or pixels.shape[:2] != (1, 3):
        raise ValueError("Expected a single RGB tensor with shape [1, 3, H, W].")

    array = (
        (pixels[0].float() * 0.5 + 0.5)
        .clamp(0, 1)
        .permute(1, 2, 0)
        .mul(255)
        .round()
        .to(device="cpu", dtype=torch.uint8)
        .numpy()
    )

    return Image.fromarray(array)


@invocation(
    "sensenova_rgb_to_image",
    title="RGB to Image - SenseNova",
    tags=["image", "sensenova"],
    category="image",
    version="1.0.0",
    classification=Classification.Prototype,
)
class SenseNovaRGBToImageInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Convert SenseNova RGB output to an image without a VAE."""

    latents: LatentsField = InputField(
        description="Normalized RGB pixels from SenseNova denoise.",
        input=Input.Connection,
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        pixels = context.tensors.load(self.latents.latents_name)
        image = rgb_tensor_to_image(pixels)
        image_dto = context.images.save(image=image)

        return ImageOutput.build(image_dto)
