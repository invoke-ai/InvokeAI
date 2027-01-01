"""Redraw found objects one by one: cut each out with its surroundings, then put the redrawn cut-out back."""

import cv2
import numpy as np
import torch
from PIL import Image

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.fields import (
    BoundingBoxField,
    ImageField,
    InpaintRegionField,
    InputField,
    OutputField,
    TensorField,
    WithBoard,
    WithMetadata,
)
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.image_records.image_records_common import ImageCategory
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import InvocationContext

# The narrowest cut-out, as a multiple of the object's side.
MIN_CONTEXT = 1.1


def _load_mask(context: InvocationContext, field: TensorField, width: int, height: int) -> torch.Tensor:
    """The mask as a boolean [H, W] tensor of the image's size."""
    mask = context.tensors.load(field.tensor_name)
    if mask.dim() == 3 and mask.shape[0] == 1:
        mask = mask[0]
    if tuple(mask.shape) != (height, width):
        raise ValueError(
            f"Expected a mask with shape {(height, width)} (height, width) to match the image, got {tuple(mask.shape)}."
        )
    return mask if mask.dtype == torch.bool else mask > 0.5


def _place(center: float, side: int, image_side: int) -> int:
    """Where a cut-out side starts: centred on the object and inside the image, or around an image it is larger than."""
    if side > image_side:
        return -((side - image_side) // 2)
    return min(max(round(center - side / 2), 0), image_side - side)


def _overlap(region: InpaintRegionField, width: int, height: int) -> tuple[int, int, int, int]:
    """The part of the cut-out that lies on the image."""
    box = (
        max(region.x, 0),
        max(region.y, 0),
        min(region.x + region.width, width),
        min(region.y + region.height, height),
    )
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("The region lies outside the image.")
    return box


def _distance_to(mask: np.ndarray) -> np.ndarray:
    """Each pixel's distance to the nearest object pixel, 0 on the object."""
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)


@invocation_output("inpaint_regions_output")
class InpaintRegionsOutput(BaseInvocationOutput):
    """The objects to redraw."""

    regions: list[InpaintRegionField] = OutputField(
        title="Regions", description="One region per object, in the order of the masks. Connect it to a For loop."
    )


@invocation(
    "inpaint_regions",
    title="Inpaint Regions",
    tags=["inpaint", "mask", "object detection", "detail"],
    category="mask",
    version="1.0.0",
)
class InpaintRegionsInvocation(BaseInvocation):
    """Chooses a cut-out around each found object, in the aspect ratio of the size it is redrawn at.

    Empty masks are left out, as are objects too large to be enlarged at that size."""

    image: ImageField = InputField(description="The image the objects were found in.")
    masks: list[TensorField] = InputField(default=[], description="One mask per object, as large as the image.")
    bounding_boxes: list[BoundingBoxField] = InputField(
        default=[], description="The boxes of the same objects, in the same order. Their labels are passed on."
    )
    width: int = InputField(default=1024, gt=0, description="The width each object is redrawn at.")
    height: int = InputField(default=1024, gt=0, description="The height each object is redrawn at.")
    context: float = InputField(
        default=2.0,
        ge=MIN_CONTEXT,
        description="How large the cut-out is compared to the object. It is narrowed for large objects, so that it "
        "is not shrunk to the redraw size.",
    )

    def invoke(self, context: InvocationContext) -> InpaintRegionsOutput:
        if len(self.masks) != len(self.bounding_boxes):
            raise ValueError(f"Got {len(self.masks)} masks but {len(self.bounding_boxes)} bounding boxes.")

        dto = context.images.get_dto(self.image.image_name)
        regions: list[InpaintRegionField] = []
        for field, box in zip(self.masks, self.bounding_boxes, strict=True):
            if context.util.is_canceled():
                raise CanceledException
            mask = _load_mask(context, field, dto.width, dto.height)
            rows = mask.any(dim=1).nonzero()
            if len(rows) == 0:
                continue
            columns = mask.any(dim=0).nonzero()
            x_min, x_max = int(columns[0]), int(columns[-1]) + 1
            y_min, y_max = int(rows[0]), int(rows[-1]) + 1

            # The cut-out's size as a fraction of the redraw size, at which the object just fits.
            fit = max((x_max - x_min) / self.width, (y_max - y_min) / self.height)
            if fit * MIN_CONTEXT > 1:
                continue
            scale = min(fit * self.context, 1.0)
            width, height = max(1, round(self.width * scale)), max(1, round(self.height * scale))
            regions.append(
                InpaintRegionField(
                    mask=field,
                    label=box.label or "",
                    x=_place((x_min + x_max) / 2, width, dto.width),
                    y=_place((y_min + y_max) / 2, height, dto.height),
                    width=width,
                    height=height,
                )
            )
        return InpaintRegionsOutput(regions=regions)


@invocation_output("crop_inpaint_region_output")
class CropInpaintRegionOutput(BaseInvocationOutput):
    """One region, ready to be redrawn."""

    image: ImageField = OutputField(description="The cut-out at the redraw size.")
    mask: ImageField = OutputField(description="The inpaint mask of the cut-out: black is redrawn, white is kept.")
    label: str = OutputField(description="What was found in the region.")
    width: int = OutputField(description="The width of the cut-out in pixels.")
    height: int = OutputField(description="The height of the cut-out in pixels.")


@invocation(
    "crop_inpaint_region",
    title="Crop Inpaint Region",
    tags=["inpaint", "crop", "mask", "detail"],
    category="image",
    version="1.0.0",
)
class CropInpaintRegionInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Cuts one region out of an image, scales it to the redraw size and makes its inpaint mask."""

    image: ImageField = InputField(description="The image to cut from.")
    region: InpaintRegionField = InputField(description="The region to cut out.")
    width: int = InputField(default=1024, gt=0, description="The width to redraw at.")
    height: int = InputField(default=1024, gt=0, description="The height to redraw at.")
    edge: int = InputField(
        default=32, ge=0, description="How far around the object is redrawn too, in pixels at the redraw size."
    )

    def invoke(self, context: InvocationContext) -> CropInpaintRegionOutput:
        source = context.images.get_pil(self.image.image_name)
        region = self.region
        box = _overlap(region, source.width, source.height)
        mask = _load_mask(context, region.mask, source.width, source.height)
        x0, y0, x1, y1 = box
        pad = ((y0 - region.y, region.y + region.height - y1), (x0 - region.x, region.x + region.width - x1))

        pixels = np.pad(np.asarray(source.crop(box).convert("RGB")), (*pad, (0, 0)), mode="edge")
        size = (self.width, self.height)
        cut_out = Image.fromarray(pixels).resize(size, Image.Resampling.LANCZOS)

        object_pixels = np.pad(mask[y0:y1, x0:x1].cpu().numpy(), pad)
        scaled = Image.fromarray(object_pixels.astype(np.uint8) * 255).resize(size, Image.Resampling.BILINEAR)
        redraw = _distance_to(np.asarray(scaled) > 127) <= self.edge
        inpaint_mask = Image.fromarray(np.where(redraw, 0, 255).astype(np.uint8))

        image_dto = context.images.save(image=cut_out)
        mask_dto = context.images.save(image=inpaint_mask, image_category=ImageCategory.MASK)
        return CropInpaintRegionOutput(
            image=ImageField(image_name=image_dto.image_name),
            mask=ImageField(image_name=mask_dto.image_name),
            label=region.label,
            width=self.width,
            height=self.height,
        )


@invocation(
    "paste_inpaint_region",
    title="Paste Inpaint Region",
    tags=["inpaint", "paste", "detail"],
    category="image",
    version="1.0.0",
)
class PasteInpaintRegionInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Puts a redrawn region back: the object in full, fading out around it. Everything else stays as it was."""

    image: ImageField = InputField(description="The image the region was cut from.")
    painted: ImageField = InputField(description="The redrawn cut-out.")
    region: InpaintRegionField = InputField(description="The region the cut-out came from.")
    edge: int = InputField(
        default=32, ge=0, description="Width of the fade around the object, in pixels at the redraw size."
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        source = context.images.get_pil(self.image.image_name)
        if source.mode not in ("RGB", "RGBA"):
            source = source.convert("RGBA" if source.has_transparency_data else "RGB")
        region = self.region
        box = _overlap(region, source.width, source.height)
        mask = _load_mask(context, region.mask, source.width, source.height)
        x0, y0, x1, y1 = box

        painted = context.images.get_pil(self.painted.image_name, mode="RGB")
        edge = self.edge * region.width / painted.width
        painted = painted.resize((region.width, region.height), Image.Resampling.LANCZOS)
        part = (x0 - region.x, y0 - region.y, x1 - region.x, y1 - region.y)
        redrawn = np.asarray(painted.crop(part), dtype=np.float32)

        distance = _distance_to(mask[y0:y1, x0:x1].cpu().numpy())
        # The fade has to end before a side of the cut-out that lies inside the image, or it leaves a step there.
        inner_sides = (
            (x0 > 0, distance[:, 0]),
            (y0 > 0, distance[0]),
            (x1 < source.width, distance[:, -1]),
            (y1 < source.height, distance[-1]),
        )
        edge = min([edge, *(float(side.min()) for inside, side in inner_sides if inside)])
        # Smoothstep from 1 on the object to 0 at `edge` pixels from it.
        t = np.clip(1 - distance / max(edge, 1e-6), 0, 1)
        weight = (t * t * (3 - 2 * t))[..., None]

        area = np.array(source.crop(box))
        original = area[..., :3].astype(np.float32)
        area[..., :3] = np.rint(original + (redrawn - original) * weight).clip(0, 255).astype(np.uint8)

        result = source.copy()
        result.paste(Image.fromarray(area), (x0, y0))
        return ImageOutput.build(context.images.save(image=result))
