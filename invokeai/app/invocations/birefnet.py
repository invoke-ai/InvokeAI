import torch
from pydantic import field_validator

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation, invocation_output
from invokeai.app.invocations.fields import (
    FieldDescriptions,
    ImageField,
    InputField,
    OutputField,
    WithBoard,
    WithMetadata,
)
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.image_records.image_records_common import ImageCategory
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.birefnet.preprocess import apply_matte, matte_from_probabilities, preprocess_image
from invokeai.backend.birefnet.working_memory import estimate_birefnet_working_memory
from invokeai.backend.model_manager.configs.birefnet import (
    MAX_RESOLUTION,
    MIN_RESOLUTION,
    RESOLUTION_STEP,
    BiRefNet_Checkpoint_Config,
    BiRefNet_Diffusers_Config,
)
from invokeai.backend.model_manager.taxonomy import ModelType


@invocation_output("birefnet_remove_background_output")
class BiRefNetOutput(ImageOutput):
    """The image with its background made transparent, and the alpha channel as a mask"""

    mask: ImageField = OutputField(description="The soft alpha channel of the output image, as a grayscale mask")


@invocation(
    "birefnet_remove_background",
    title="Remove Background (BiRefNet)",
    tags=["image", "background", "mask", "segmentation", "birefnet"],
    category="image",
    version="1.0.0",
)
class BiRefNetRemoveBackgroundInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Cut the foreground out of an image with a BiRefNet model: the output is the image with a soft alpha channel."""

    image: ImageField = InputField(description="The image to remove the background of")
    model: ModelIdentifierField = InputField(
        description=FieldDescriptions.birefnet_model,
        title="BiRefNet Model",
        ui_model_type=ModelType.BiRefNet,
    )
    resolution: int = InputField(
        default=0,
        description="The side, in pixels, the image is resized to for the model, from 256 to 4096 in steps of 32. 0 "
        "takes the one the model was trained at (1024, or 2048 for the HR releases).",
    )

    @field_validator("resolution")
    @classmethod
    def _validate_resolution(cls, value: int) -> int:
        if value != 0 and not (MIN_RESOLUTION <= value <= MAX_RESOLUTION and value % RESOLUTION_STEP == 0):
            raise ValueError(
                f"The resolution must be 0 (the model's own) or from {MIN_RESOLUTION} to {MAX_RESOLUTION} in steps "
                f"of {RESOLUTION_STEP}, not {value}."
            )
        return value

    def invoke(self, context: InvocationContext) -> BiRefNetOutput:
        config = context.models.get_config(self.model)
        if not isinstance(config, (BiRefNet_Diffusers_Config, BiRefNet_Checkpoint_Config)):
            raise ValueError(
                f"'{config.name}' is a {config.type.value} model, not a BiRefNet background removal model."
            )
        resolution = self.resolution or config.resolution
        # The source's own alpha is kept: the matte multiplies it.
        source = context.images.get_pil(self.image.image_name, mode="RGBA")

        loaded = context.models.load(self.model)
        # Read from the unlocked model, before the lock this reservation applies to.
        dtype = next(loaded.model.parameters()).dtype
        device = loaded.compute_device
        working_memory = estimate_birefnet_working_memory(
            loaded.model, height=resolution, width=resolution, device=device, dtype=dtype
        )
        batch = preprocess_image(source, resolution)

        if context.util.is_canceled():
            raise CanceledException
        with loaded.model_on_device(working_memory=working_memory) as (_, model), torch.no_grad():
            # Only the probabilities leave the lock, as float32 on the CPU: the resize and the alpha product need no GPU.
            probabilities = model(batch.to(device=device, dtype=dtype))[-1].float().sigmoid().cpu()
        if context.util.is_canceled():
            raise CanceledException

        matte = matte_from_probabilities(probabilities, source.width, source.height)
        cutout, mask = apply_matte(source, matte)
        image_dto = context.images.save(image=cutout)
        mask_dto = context.images.save(image=mask, image_category=ImageCategory.MASK)
        return BiRefNetOutput(
            image=ImageField(image_name=image_dto.image_name),
            width=image_dto.width,
            height=image_dto.height,
            mask=ImageField(image_name=mask_dto.image_name),
        )
