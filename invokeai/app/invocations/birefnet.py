import torch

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
        ge=0,
        le=MAX_RESOLUTION,
        multiple_of=RESOLUTION_STEP,
        description="The side, in pixels, the image is resized to for the model, up to 4096 in steps of 32. 0 "
        "takes the one the model was trained at (1024, or 2048 for the HR releases).",
    )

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
        # The pair is saved whole or not at all: the outputs of a node that failed are referenced by nothing, and a
        # retry would add a second mask to the gallery's assets. The mask goes first, so that one whose removal fails
        # too is left among the assets and not a cutout among the images.
        mask_dto = context.images.save(image=mask, image_category=ImageCategory.MASK)
        try:
            image_dto = context.images.save(image=cutout)
        except Exception:
            self._discard_mask(context, mask_dto.image_name)
            raise
        return BiRefNetOutput(
            image=ImageField(image_name=image_dto.image_name),
            width=image_dto.width,
            height=image_dto.height,
            mask=ImageField(image_name=mask_dto.image_name),
        )

    @staticmethod
    def _discard_mask(context: InvocationContext, image_name: str) -> None:
        """Delete the mask this run saved. A failure is logged, so that the error of the cutout is the one reported."""
        try:
            context._services.images.delete(image_name)
        except Exception as e:
            context.logger.warning(f"Could not delete the mask {image_name} of the failed background removal: {e}")
