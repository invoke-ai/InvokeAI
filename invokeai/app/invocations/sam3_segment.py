from collections.abc import Iterator
from contextlib import contextmanager

import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation
from invokeai.app.invocations.fields import BoundingBoxField, ImageField, InputField, TensorField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.invocations.primitives import MaskOutput
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.image_util.segment_anything.mask_refinement import refine_mask
from invokeai.backend.image_util.segment_anything.sam3_pipeline import (
    Sam3Instances,
    Sam3MaskFilter,
    find_sam3_instances,
    iter_instance_masks,
)
from invokeai.backend.image_util.segment_anything.sam3_working_memory import estimate_sam3_working_memory
from invokeai.backend.image_util.segment_anything.shared import BoundingBox
from invokeai.backend.model_manager.taxonomy import ModelType, SubModelType


@invocation(
    "sam3_segment",
    title="Segment Anything 3",
    tags=["prompt", "segmentation", "sam", "sam3"],
    category="segmentation",
    version="1.0.0",
)
class SAM3SegmentInvocation(BaseInvocation):
    """Finds every instance of what a text prompt and exemplar boxes describe with SAM 3, and merges their masks."""

    image: ImageField = InputField(description="The image to segment.")
    model: ModelIdentifierField = InputField(
        title="SAM 3 Model",
        description="The SAM 3 model, installed in the Model Manager.",
        ui_model_type=ModelType.SAM3,
    )
    prompt: str = InputField(
        default="",
        description="A short noun phrase naming what to segment, such as 'a red car'. May be empty when positive "
        "boxes are given. Longer than about 30 tokens, it is cut.",
    )
    positive_boxes: list[BoundingBoxField] | None = InputField(
        default=None,
        description="Exemplar boxes: instances that look like what a box shows are segmented. Pixels of the image; "
        "the part of a box outside the image is ignored. Where the model runs in bfloat16, coordinates are rounded, "
        "which can move a box's center by up to 8 px on a 4096 px image.",
    )
    negative_boxes: list[BoundingBoxField] | None = InputField(
        default=None,
        description="Exemplar boxes: instances that look like what a box shows are left out. Used together with a "
        "prompt or positive boxes; alone they ask for nothing. Rounded like the positive boxes.",
    )
    score_threshold: float = InputField(
        default=0.5, ge=0.0, le=1.0, description="The score an instance needs to be kept."
    )
    mask_threshold: float = InputField(
        default=0.5, ge=0.0, le=1.0, description="The probability from which a pixel belongs to its instance's mask."
    )
    mask_filter: Sam3MaskFilter = InputField(
        default="all", description="Which of the found instances to keep before merging them into the output."
    )
    apply_polygon_refinement: bool = InputField(
        default=True,
        description="Whether to smooth the edges of the masks and make each a single closed polygon (before merging).",
    )

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> MaskOutput:
        # The model expects a 3-channel RGB image.
        image = context.images.get_pil(self.image.image_name, mode="RGB")
        prompt = self.prompt.strip()
        positive = [_to_box(b) for b in self.positive_boxes or []]
        negative = [_to_box(b) for b in self.negative_boxes or []]

        # Negative boxes alone ask for nothing.
        instances = self._find(context, image, prompt, positive, negative) if prompt or positive else None

        combined = torch.zeros((image.height, image.width), dtype=torch.bool)
        if instances is not None:
            # One instance at a time, so that memory grows with the image and not with the instance count.
            for mask in iter_instance_masks(instances, image.height, image.width, self.mask_threshold):
                if context.util.is_canceled():
                    raise CanceledException
                if self.apply_polygon_refinement:
                    mask = refine_mask(mask)
                combined |= mask

        # Unsqueeze the channel dimension.
        combined = combined.unsqueeze(0)
        mask_tensor_name = context.tensors.save(combined)
        _, height, width = combined.shape
        return MaskOutput(mask=TensorField(tensor_name=mask_tensor_name), width=width, height=height)

    def _find(
        self,
        context: InvocationContext,
        image: Image.Image,
        prompt: str,
        positive: list[BoundingBox],
        negative: list[BoundingBox],
    ) -> Sam3Instances:
        with sam3_on_device(context, self.model) as (model, processor, device, dtype):
            return find_sam3_instances(
                model,
                processor,
                image,
                prompt,
                positive,
                negative,
                self.score_threshold,
                self.mask_threshold,
                self.mask_filter,
                device=device,
                dtype=dtype,
            )


@contextmanager
def sam3_on_device(
    context: InvocationContext, identifier: ModelIdentifierField
) -> Iterator[tuple[Sam3Model, Sam3Processor, torch.device, torch.dtype]]:
    """An installed SAM 3 model on its compute device, with the forward's working memory reserved, and what
    `find_sam3_instances` takes with it: the processor, the device and the dtype."""
    processor = context.models.load(identifier, SubModelType.Processor).model
    if not isinstance(processor, Sam3Processor):
        raise TypeError(f"Expected the SAM 3 processor, got {type(processor).__name__}.")
    if context.util.is_canceled():
        raise CanceledException
    loaded = context.models.load(identifier)
    # The weights are held in the dtype the model was loaded in, which its config records; `model.dtype` is that of
    # its first weight.
    loaded_model = loaded.model
    if not isinstance(loaded_model, Sam3Model):
        raise TypeError(f"Expected the SAM 3 model, got {type(loaded_model).__name__}.")
    dtype = loaded_model.config.dtype if isinstance(loaded_model.config.dtype, torch.dtype) else loaded_model.dtype
    estimate = estimate_sam3_working_memory(loaded_model.config, loaded.compute_device, dtype)
    with loaded.model_on_device(working_memory=estimate) as (_, model):
        if not isinstance(model, Sam3Model):
            raise TypeError(f"Expected the SAM 3 model, got {type(model).__name__}.")
        yield model, processor, loaded.compute_device, dtype


def _to_box(box: BoundingBoxField) -> BoundingBox:
    return BoundingBox(x_min=box.x_min, y_min=box.y_min, x_max=box.x_max, y_max=box.y_max)
