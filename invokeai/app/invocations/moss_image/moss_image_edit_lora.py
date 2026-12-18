"""Select a MOSS-Image edit LoRA and the reference images it conditions the denoise on."""

import math

import einops
import torch
import torch.nn.functional as F
from pydantic import Field, model_validator
from torchvision.transforms.functional import pil_to_tensor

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
)
from invokeai.app.invocations.model import LoRAField, ModelIdentifierField, VAEField
from invokeai.app.invocations.moss_image.moss_image_lora_loader import require_moss_image_lora
from invokeai.app.invocations.vae.flux2_vae_encode import Flux2VaeEncodeInvocation
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType
from invokeai.backend.moss_image.text_encoding import MOSS_MAX_REFERENCE_IMAGES

# ai-toolkit's `control_image_max_pixels`: a larger reference is scaled down to this area, a smaller one kept.
MOSS_REFERENCE_MAX_PIXELS = 1024 * 1024
# One transformer token per 16x16 pixels: a reference snaps to that grid.
MOSS_REFERENCE_GRID = 16

_BEGIN_DESCRIPTION = "When the edit LoRA and its references start to apply, as a fraction of this denoise's steps."
_END_DESCRIPTION = "When the edit LoRA and its references stop applying, as a fraction of this denoise's steps."
_KV_CACHE_DESCRIPTION = (
    "References attend only to each other, and their keys and values are computed once and reused every step "
    "(ai-toolkit's kv_cache, which thedeoxen's LoRAs were trained with). Off: the references join the sequence and "
    "attend to the image and prompt too. Match the setting the LoRA was trained with."
)


class MossImageEditLoRAField(LoRAField):
    """A MOSS-Image edit LoRA at its control strength, the reference latents it conditions on and when it applies."""

    reference_latents: list[LatentsField] = Field(
        description="FLUX.2 VAE latents of the references, in the order the prompt encoder read them."
    )
    begin_step_percent: float = Field(ge=0, le=1, description=_BEGIN_DESCRIPTION)
    end_step_percent: float = Field(ge=0, le=1, description=_END_DESCRIPTION)
    reference_kv_cache: bool = Field(description=_KV_CACHE_DESCRIPTION)

    @model_validator(mode="after")
    def _validate(self) -> "MossImageEditLoRAField":
        if not 1 <= len(self.reference_latents) <= MOSS_MAX_REFERENCE_IMAGES:
            raise ValueError(f"An edit LoRA takes 1 to {MOSS_MAX_REFERENCE_IMAGES} references.")
        if self.begin_step_percent >= self.end_step_percent:
            raise ValueError("begin_step_percent must be less than end_step_percent.")
        return self


@invocation_output("moss_image_edit_lora_output")
class MossImageEditLoRAOutput(BaseInvocationOutput):
    """MOSS-Image edit LoRA output."""

    edit_lora: MossImageEditLoRAField = OutputField(title="Edit LoRA", description="MOSS-Image edit LoRA")


def fit_reference(image: torch.Tensor) -> torch.Tensor:
    """A (1, 3, H, W) [0, 1] reference fitted as ai-toolkit fits it: scaled down, aspect kept, to at most 1 MP, then
    snapped to the 16 px grid, bilinearly."""
    height, width = image.shape[-2:]
    new_height, new_width = float(height), float(width)
    if height * width > MOSS_REFERENCE_MAX_PIXELS:
        ratio = height / width
        new_height = math.sqrt(MOSS_REFERENCE_MAX_PIXELS * ratio)
        new_width = new_height / ratio
    grid = MOSS_REFERENCE_GRID
    size = (max(grid, round(new_height / grid) * grid), max(grid, round(new_width / grid) * grid))
    if size == (height, width):
        return image
    return F.interpolate(image, size=size, mode="bilinear")


@invocation(
    "moss_image_edit_lora",
    title="Edit LoRA - MOSS-Image",
    tags=["lora", "edit", "control", "reference", "moss_image", "moss-image"],
    category="conditioning",
    version="1.1.0",
    classification=Classification.Prototype,
)
class MossImageEditLoRAInvocation(BaseInvocation):
    """Condition a MOSS-Image generation on reference images through an ai-toolkit edit LoRA (e.g. depth or pose).

    The references go to the transformer as clean latents beside the image. The LoRA and the references apply
    together, only between the begin and end percentages; the rest of the denoise runs without either. Give the
    positive and negative prompt encoders the same reference images, in the same order.

    With width and height set, every reference is stretched to that size; set them to the denoise size, as a
    reference smaller than the image leaves its edges uncontrolled. Unset, each reference is scaled down to at most
    one megapixel, aspect kept, as ai-toolkit trains.
    """

    lora: ModelIdentifierField = InputField(
        description=FieldDescriptions.lora_model,
        title="Edit LoRA",
        ui_model_base=BaseModelType.MossImage,
        ui_model_type=ModelType.LoRA,
    )
    weight: float = InputField(
        default=1.0, description="Control strength: the edit LoRA's weight. 0 turns the edit off, references included."
    )
    reference_images: list[ImageField] = InputField(
        min_length=1,
        max_length=MOSS_MAX_REFERENCE_IMAGES,
        description="The reference images (e.g. a depth map or pose), in the order the prompt encoders read them.",
    )
    vae: VAEField = InputField(
        description="The FLUX.2 VAE the references are encoded with.", input=Input.Connection, title="VAE"
    )
    begin_step_percent: float = InputField(default=0.0, ge=0, le=1, description=_BEGIN_DESCRIPTION)
    end_step_percent: float = InputField(default=1.0, ge=0, le=1, description=_END_DESCRIPTION)
    reference_kv_cache: bool = InputField(default=True, description=_KV_CACHE_DESCRIPTION, title="Reference KV Cache")
    width: int | None = InputField(
        default=None,
        ge=MOSS_REFERENCE_GRID,
        multiple_of=MOSS_REFERENCE_GRID,
        description="Width every reference is resized to, aspect not kept; set with height, to the denoise width. "
        "Unset: each reference is scaled down to at most one megapixel, aspect kept.",
    )
    height: int | None = InputField(
        default=None,
        ge=MOSS_REFERENCE_GRID,
        multiple_of=MOSS_REFERENCE_GRID,
        description="Height every reference is resized to, aspect not kept; set with width, to the denoise height. "
        "Unset: each reference is scaled down to at most one megapixel, aspect kept.",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> MossImageEditLoRAOutput:
        if self.begin_step_percent >= self.end_step_percent:
            raise ValueError("begin_step_percent must be less than end_step_percent.")
        if (self.width is None) != (self.height is None):
            raise ValueError("Set both width and height of the references, or neither.")
        require_moss_image_lora(context, self.lora)

        vae_info = context.models.load(self.vae.vae)
        reference_latents: list[LatentsField] = []
        for index, field in enumerate(self.reference_images, start=1):
            image = context.images.get_pil(field.image_name).convert("RGB")
            pixels = einops.rearrange(pil_to_tensor(image), "c h w -> 1 c h w").float() / 255.0
            if self.width is None or self.height is None:
                pixels = fit_reference(pixels)
            else:
                pixels = F.interpolate(pixels, size=(self.height, self.width), mode="bilinear")
            context.util.signal_progress(f"Encoding edit reference {index}")
            latents = Flux2VaeEncodeInvocation.vae_encode(
                context=context,
                vae_info=vae_info,
                image_tensor=pixels * 2 - 1,
                tiled=context.config.get().force_tiled_decode,
            )
            reference_latents.append(LatentsField(latents_name=context.tensors.save(tensor=latents.to("cpu"))))

        return MossImageEditLoRAOutput(
            edit_lora=MossImageEditLoRAField(
                lora=self.lora,
                weight=self.weight,
                reference_latents=reference_latents,
                begin_step_percent=self.begin_step_percent,
                end_step_percent=self.end_step_percent,
                reference_kv_cache=self.reference_kv_cache,
            )
        )
