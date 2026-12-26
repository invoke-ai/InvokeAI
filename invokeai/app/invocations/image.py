from dataclasses import replace
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy
import torch
from PIL import Image, ImageChops, ImageFilter, ImageOps

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    Classification,
    invocation,
)
from invokeai.app.invocations.constants import IMAGE_MODES
from invokeai.app.invocations.fields import (
    BoundingBoxField,
    ColorField,
    FieldDescriptions,
    ImageField,
    InputField,
    WithBoard,
    WithMetadata,
)
from invokeai.app.invocations.precise_ops import (
    any_precise,
    mask_coverage,
    precise_source,
    require_same_size,
    rgba_unit,
    save_precise,
    unit_float32,
    unit_pixels,
    writable,
)
from invokeai.app.invocations.primitives import ImageOutput, StringOutput
from invokeai.app.services.image_records.image_records_common import ImageCategory
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.util.misc import SEED_MAX
from invokeai.app.util.path_safety import is_plain_filename, resolve_contained_path
from invokeai.backend.image_util.color_conversion import (
    lab_from_srgb,
    linear_srgb_from_oklab,
    linear_srgb_from_oklch,
    linear_srgb_from_srgb,
    oklab_from_linear_srgb,
    oklch_from_oklab,
    srgb_from_lab,
    srgb_from_linear_srgb,
)
from invokeai.backend.image_util.invisible_watermark import InvisibleWatermark
from invokeai.backend.image_util.raster.composite import (
    composite_layer,
    convert_channels,
    paste_blend,
    unit_srgb_raster,
)
from invokeai.backend.image_util.raster.convert import pil_refusal, quantize_unit
from invokeai.backend.image_util.raster.descriptor import AlphaMode, ColorEncoding, RasterChannels, ValueRange
from invokeai.backend.image_util.raster.raster import RasterImage
from invokeai.backend.image_util.raster.resample import resize_raster
from invokeai.backend.image_util.safety_checker import SafetyChecker


def _extract_alpha_channel(image: Image.Image) -> Image.Image | None:
    if image.mode in ("RGBA", "LA", "PA"):
        return image.getchannel("A")
    return None


def _restore_original_mode(image: Image.Image, mode: str, alpha_channel: Image.Image | None) -> Image.Image:
    if alpha_channel is None:
        return image.convert(mode)

    if mode == "RGBA":
        image = image.convert("RGB")
    elif mode == "LA":
        image = image.convert("L")
    elif mode == "PA":
        image = image.convert("P")
    else:
        return image.convert(mode)

    image.putalpha(alpha_channel)
    return image


def _opaque_value(dtype: numpy.dtype) -> int | float:
    return int(numpy.iinfo(dtype).max) if dtype.kind == "u" else 1


def _to_rgba_array(pixels: numpy.ndarray, channels: RasterChannels) -> numpy.ndarray:
    """RGBA pixels from L, LA, RGB or RGBA pixels like PIL's `convert("RGBA")`: gray is replicated, alpha is opaque."""
    if channels is RasterChannels.RGBA:
        return pixels
    out = numpy.empty(pixels.shape[:2] + (4,), pixels.dtype)
    if channels is RasterChannels.RGB:
        out[:, :, :3] = pixels
    else:
        out[:, :, :3] = pixels[:, :, :1]
    out[:, :, 3] = pixels[:, :, 1] if channels is RasterChannels.LA else _opaque_value(pixels.dtype)
    return out


def _crop_pad_raster(raster: RasterImage, box: tuple[int, int, int, int], rgba: bool) -> RasterImage:
    """The `box` (left, top, right, bottom) of the raster in its own dtype; outside the image everything is 0.

    Zero-filled like `Image.crop`, which for RGBA means transparent. With `rgba` the result is RGBA whatever the source
    channels, as `Image.new("RGBA", ...)` + `paste` makes it: only pixels inside the image become opaque.
    """
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if width < 1 or height < 1:
        raise ValueError(f"Cannot produce an image of size {(width, height)}")
    descriptor = raster.descriptor
    source = raster.view()
    out_descriptor = descriptor
    if rgba:
        out_descriptor = replace(
            descriptor,
            channels=RasterChannels.RGBA,
            alpha=AlphaMode.STRAIGHT,
            channel_count=4,
            # A gray profile cannot describe RGBA pixels.
            icc_profile=descriptor.icc_profile
            if descriptor.channels in (RasterChannels.RGB, RasterChannels.RGBA)
            else None,
        )
    out = numpy.zeros((height, width, out_descriptor.channel_count), source.dtype)
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(right, raster.width), min(bottom, raster.height)
    if x0 < x1 and y0 < y1:
        inside = source[y0:y1, x0:x1]
        if rgba:
            inside = _to_rgba_array(inside, descriptor.channels)
        out[y0 - top : y1 - top, x0 - left : x1 - left] = inside
    return RasterImage.from_array(out, out_descriptor)


@invocation("show_image", title="Show Image", tags=["image"], category="image", version="1.0.1")
class ShowImageInvocation(BaseInvocation):
    """Displays a provided image using the OS image viewer, and passes it forward in the pipeline."""

    image: ImageField = InputField(description="The image to show")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)
        image.show()

        # TODO: how to handle failure?

        return ImageOutput(
            image=ImageField(image_name=self.image.image_name),
            width=image.width,
            height=image.height,
        )


@invocation(
    "blank_image",
    title="Blank Image",
    tags=["image"],
    category="image",
    version="1.2.2",
)
class BlankImageInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Creates a blank image and forwards it to the pipeline"""

    width: int = InputField(default=512, description="The width of the image")
    height: int = InputField(default=512, description="The height of the image")
    mode: Literal["RGB", "RGBA"] = InputField(default="RGB", description="The mode of the image")
    color: ColorField = InputField(default=ColorField(r=0, g=0, b=0, a=255), description="The color of the image")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = Image.new(mode=self.mode, size=(self.width, self.height), color=self.color.tuple())

        image_dto = context.images.save(image=image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_crop",
    title="Crop Image",
    tags=["image", "crop"],
    category="image",
    version="1.2.2",
)
class ImageCropInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Crops an image to a specified box. The box can be outside of the image."""

    image: ImageField = InputField(description="The image to crop")
    x: int = InputField(default=0, description="The left x coordinate of the crop rectangle")
    y: int = InputField(default=0, description="The top y coordinate of the crop rectangle")
    width: int = InputField(default=512, gt=0, description="The width of the crop rectangle")
    height: int = InputField(default=512, gt=0, description="The height of the crop rectangle")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        # A precise source is cropped in its own dtype (no values change), so nothing is lost or widened.
        raster = precise_source(context, self.image.image_name)
        if raster is not None:
            box = (self.x, self.y, self.x + self.width, self.y + self.height)
            return ImageOutput.build(save_precise(context, _crop_pad_raster(raster, box, rgba=True)))

        image = context.images.get_pil(self.image.image_name)

        image_crop = Image.new(mode="RGBA", size=(self.width, self.height), color=(0, 0, 0, 0))
        image_crop.paste(image, (-self.x, -self.y))

        image_dto = context.images.save(image=image_crop)

        return ImageOutput.build(image_dto)


@invocation(
    invocation_type="img_pad_crop",
    title="Center Pad or Crop Image",
    category="image",
    tags=["image", "pad", "crop"],
    version="1.0.0",
)
class CenterPadCropInvocation(BaseInvocation):
    """Pad or crop an image's sides from the center by specified pixels. Positive values are outside of the image."""

    image: ImageField = InputField(description="The image to crop")
    left: int = InputField(
        default=0,
        description="Number of pixels to pad/crop from the left (negative values crop inwards, positive values pad outwards)",
    )
    right: int = InputField(
        default=0,
        description="Number of pixels to pad/crop from the right (negative values crop inwards, positive values pad outwards)",
    )
    top: int = InputField(
        default=0,
        description="Number of pixels to pad/crop from the top (negative values crop inwards, positive values pad outwards)",
    )
    bottom: int = InputField(
        default=0,
        description="Number of pixels to pad/crop from the bottom (negative values crop inwards, positive values pad outwards)",
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        raster = precise_source(context, self.image.image_name)
        if raster is not None:
            box = (-self.left, -self.top, raster.width + self.right, raster.height + self.bottom)
            return ImageOutput.build(save_precise(context, _crop_pad_raster(raster, box, rgba=True)))

        image = context.images.get_pil(self.image.image_name)

        # Calculate and create new image dimensions
        new_width = image.width + self.right + self.left
        new_height = image.height + self.top + self.bottom
        image_crop = Image.new(mode="RGBA", size=(new_width, new_height), color=(0, 0, 0, 0))

        # Paste new image onto input
        image_crop.paste(image, (self.left, self.top))

        image_dto = context.images.save(image=image_crop)

        return ImageOutput.build(image_dto)


@invocation(
    "img_paste",
    title="Paste Image",
    tags=["image", "paste"],
    category="image",
    version="1.2.3",
)
class ImagePasteInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Pastes an image into another image."""

    base_image: ImageField = InputField(description="The base image")
    image: ImageField = InputField(description="The image to paste")
    mask: Optional[ImageField] = InputField(
        default=None,
        description="The mask to use when pasting",
    )
    x: int = InputField(default=0, description="The left x coordinate at which to paste the image")
    y: int = InputField(default=0, description="The top y coordinate at which to paste the image")
    crop: bool = InputField(default=False, description="Crop to base image dimensions")

    def _invoke_precise(self, context: InvocationContext) -> ImageOutput:
        """The legacy composite in float: the image, scaled per channel (alpha included) by the inverted mask, is placed
        on a transparent layer and alpha-composited over the base."""
        base_dto = context.images.get_dto(self.base_image.image_name)
        image_dto = context.images.get_dto(self.image.image_name)
        min_x, min_y = min(0, self.x), min(0, self.y)
        width = max(base_dto.width, image_dto.width + self.x) - min_x
        height = max(base_dto.height, image_dto.height + self.y) - min_y

        # One canvas, composited in place: the base is written straight into it, the image goes over the region it
        # covers in row blocks, so the peak is the canvas plus one input image, not several full-size layers.
        canvas = numpy.zeros((height, width, 4), numpy.float32)
        base_left, base_top = abs(min_x), abs(min_y)
        canvas[base_top : base_top + base_dto.height, base_left : base_left + base_dto.width] = rgba_unit(
            context, self.base_image.image_name
        )
        image = rgba_unit(context, self.image.image_name)
        coverage = None
        if self.mask is not None:
            coverage = mask_coverage(ImageOps.invert(context.images.get_pil(self.mask.image_name, mode="L")))
            require_same_size(image, coverage)
        composite_layer(canvas, image, max(0, self.x), max(0, self.y), coverage)
        del image

        if self.crop:
            canvas = canvas[base_top : base_top + base_dto.height, base_left : base_left + base_dto.width]
        return ImageOutput.build(save_precise(context, unit_srgb_raster(canvas)))

    def invoke(self, context: InvocationContext) -> ImageOutput:
        if any_precise(context, self.base_image.image_name, self.image.image_name):
            return self._invoke_precise(context)

        base_image = context.images.get_pil(self.base_image.image_name, mode="RGBA")
        image = context.images.get_pil(self.image.image_name, mode="RGBA")
        mask = None
        if self.mask is not None:
            mask = context.images.get_pil(self.mask.image_name, mode="L")
            # ImageChops.multiply crops to the overlap instead of failing, so check the size up front.
            if mask.size != image.size:
                raise ValueError(f"Mask size {mask.size} does not match image size {image.size}")
            mask = ImageOps.invert(mask)
        # TODO: probably shouldn't invert mask here... should user be required to do it?

        min_x = min(0, self.x)
        min_y = min(0, self.y)
        max_x = max(base_image.width, image.width + self.x)
        max_y = max(base_image.height, image.height + self.y)

        new_image = Image.new(mode="RGBA", size=(max_x - min_x, max_y - min_y), color=(0, 0, 0, 0))
        new_image.paste(base_image, (abs(min_x), abs(min_y)))

        if mask is not None:
            # Scale only the alpha: pasting through the mask would also scale the color toward the transparent
            # black of temp_image, darkening every partially masked pixel.
            image.putalpha(ImageChops.multiply(image.getchannel("A"), mask))

        # Create a temporary image to paste the image with transparency
        temp_image = Image.new("RGBA", new_image.size)
        temp_image.paste(image, (max(0, self.x), max(0, self.y)))
        new_image = Image.alpha_composite(new_image, temp_image)

        if self.crop:
            base_w, base_h = base_image.size
            new_image = new_image.crop((abs(min_x), abs(min_y), abs(min_x) + base_w, abs(min_y) + base_h))

        image_dto = context.images.save(image=new_image)

        return ImageOutput.build(image_dto)


@invocation(
    "tomask",
    title="Mask from Alpha",
    tags=["image", "mask"],
    category="mask",
    version="1.3.0",
)
class MaskFromAlphaInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Extracts the alpha channel of an image as a mask."""

    image: ImageField = InputField(description="The image to create the mask from")
    invert: bool = InputField(default=False, description="Whether or not to invert the mask")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)

        if image.mode == "1":
            # A one-bit image is already a black and white mask. Use it as an L image so that it inverts correctly.
            image_mask = image.convert("L")
        elif image.mode != "P" and len(image.getbands()) == 1:
            # A grayscale image (L, I, I;16 or F) is already a mask, so use it as is.
            image_mask = image
        else:
            # Converting gives an image without an alpha channel a fully opaque one. Its last band is a color or
            # palette channel, not alpha.
            image_mask = image.convert("RGBA").getchannel("A")

        if self.invert:
            image_mask = ImageOps.invert(image_mask)

        image_dto = context.images.save(image=image_mask, image_category=ImageCategory.MASK)

        return ImageOutput.build(image_dto)


@invocation(
    "img_mul",
    title="Multiply Images",
    tags=["image", "multiply"],
    category="image",
    version="1.2.2",
)
class ImageMultiplyInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Multiplies two images together using `PIL.ImageChops.multiply()`."""

    image1: ImageField = InputField(description="The first image to multiply")
    image2: ImageField = InputField(description="The second image to multiply")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        if any_precise(context, self.image1.image_name, self.image2.image_name):
            first, first_channels = unit_pixels(context, self.image1.image_name)
            second, second_channels = unit_pixels(context, self.image2.image_name)
            if first_channels is not second_channels:
                raise ValueError("images do not match")  # as ImageChops.multiply, which only rejects another mode
            # ImageChops.multiply takes the top-left area both images share.
            rows, columns = min(first.shape[0], second.shape[0]), min(first.shape[1], second.shape[1])
            product = first[:rows, :columns] * second[:rows, :columns]
            return ImageOutput.build(save_precise(context, unit_srgb_raster(product)))

        image1 = context.images.get_pil(self.image1.image_name)
        image2 = context.images.get_pil(self.image2.image_name)

        multiply_image = ImageChops.multiply(image1, image2)

        image_dto = context.images.save(image=multiply_image)

        return ImageOutput.build(image_dto)


IMAGE_CHANNELS = Literal["A", "R", "G", "B"]


@invocation(
    "img_chan",
    title="Extract Image Channel",
    tags=["image", "channel"],
    category="image",
    version="1.2.2",
)
class ImageChannelInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Gets a channel from an image."""

    image: ImageField = InputField(description="The image to get the channel from")
    channel: IMAGE_CHANNELS = InputField(default="A", description="The channel to get")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        raster = context.images.get_raster(self.image.image_name)

        descriptor = raster.descriptor
        bands = descriptor.channels.value
        if self.channel not in bands:
            raise ValueError(f"No such channel {self.channel!r} in an image with channels {bands}")
        index = bands.index(self.channel)

        if descriptor.alpha is AlphaMode.PREMULTIPLIED and self.channel != "A":
            raise ValueError(
                f"Cannot take the {self.channel!r} channel of an image with premultiplied alpha: "
                "its color values are not the displayed ones"
            )
        # Alpha is never transfer-encoded, so the alpha channel is sRGB whatever the image's color encoding.
        color = ColorEncoding.SRGB if self.channel == "A" else descriptor.color
        channel_raster = RasterImage.from_array(
            raster.view()[:, :, index : index + 1],
            replace(
                descriptor,
                channels=RasterChannels.L,
                color=color,
                alpha=AlphaMode.NONE,
                channel_count=1,
                icc_profile=None,
            ),
        )

        keeps_precision = False
        if channel_raster.dtype.kind == "f":
            # A float (precise) source is displayed through a display quantization, which only means something for
            # sRGB values in [0, 1].
            if color is not ColorEncoding.SRGB or descriptor.value_range is not ValueRange.UNIT:
                raise ValueError(
                    f"Cannot take a displayable channel from a {color.value} image with "
                    f"{descriptor.value_range.value} values"
                )
            # With precise storage the channel keeps its precision; otherwise it is stored as an 8-bit PNG.
            keeps_precision = context.images.precise_storage_enabled
            if not keeps_precision:
                channel_raster = quantize_unit(channel_raster, numpy.uint8)
        refusal = pil_refusal(channel_raster)
        if refusal is not None and not keeps_precision:
            raise ValueError(f"Cannot take a displayable channel: {refusal}")

        image_dto = context.images.save_raster(channel_raster)

        return ImageOutput.build(image_dto)


@invocation(
    "img_conv",
    title="Convert Image Mode",
    tags=["image", "convert"],
    category="image",
    version="1.2.2",
)
class ImageConvertInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Converts an image to a different mode."""

    image: ImageField = InputField(description="The image to convert")
    mode: IMAGE_MODES = InputField(default="L", description="The mode to convert to")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)

        converted_image = image.convert(self.mode)

        image_dto = context.images.save(image=converted_image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_blur",
    title="Blur Image",
    tags=["image", "blur"],
    category="image",
    version="1.2.2",
)
class ImageBlurInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Blurs an image"""

    image: ImageField = InputField(description="The image to blur")
    radius: float = InputField(default=8.0, ge=0, description="The blur radius")
    # Metadata
    blur_type: Literal["gaussian", "box"] = InputField(default="gaussian", description="The type of blur")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name, mode="RGBA")

        # Split the image into RGBA channels
        r, g, b, a = image.split()

        # Premultiply RGB channels by alpha
        premultiplied_image = ImageChops.multiply(image, a.convert("RGBA"))
        premultiplied_image.putalpha(a)

        # Apply the blur
        blur = (
            ImageFilter.GaussianBlur(self.radius) if self.blur_type == "gaussian" else ImageFilter.BoxBlur(self.radius)
        )
        blurred_image = premultiplied_image.filter(blur)

        # Split the blurred image into RGBA channels
        r, g, b, a_orig = blurred_image.split()

        # Convert to float using NumPy. float 32/64 division are much faster than float 16
        r = numpy.array(r, dtype=numpy.float32)
        g = numpy.array(g, dtype=numpy.float32)
        b = numpy.array(b, dtype=numpy.float32)
        a = numpy.array(a_orig, dtype=numpy.float32) / 255.0  # Normalize alpha to [0, 1]

        # Unpremultiply RGB channels by alpha
        r /= a + 1e-6  # Add a small epsilon to avoid division by zero
        g /= a + 1e-6
        b /= a + 1e-6

        # Convert back to PIL images
        r = Image.fromarray(numpy.uint8(numpy.clip(r, 0, 255)))
        g = Image.fromarray(numpy.uint8(numpy.clip(g, 0, 255)))
        b = Image.fromarray(numpy.uint8(numpy.clip(b, 0, 255)))

        # Merge back into a single image
        result_image = Image.merge("RGBA", (r, g, b, a_orig))

        image_dto = context.images.save(image=result_image)

        return ImageOutput.build(image_dto)


@invocation(
    "unsharp_mask",
    title="Unsharp Mask",
    tags=["image", "unsharp_mask"],
    category="image",
    version="1.2.2",
)
class UnsharpMaskInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Applies an unsharp mask filter to an image"""

    image: ImageField = InputField(description="The image to use")
    radius: float = InputField(gt=0, description="Unsharp mask radius", default=2)
    strength: float = InputField(ge=0, description="Unsharp mask strength", default=50)

    def pil_from_array(self, arr):
        return Image.fromarray((arr * 255).astype("uint8"))

    def array_from_pil(self, img):
        return numpy.array(img) / 255

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)
        mode = image.mode

        alpha_channel = _extract_alpha_channel(image)
        image = image.convert("RGB")
        image_blurred = self.array_from_pil(image.filter(ImageFilter.GaussianBlur(radius=self.radius)))

        image = self.array_from_pil(image)
        image += (image - image_blurred) * (self.strength / 100.0)
        image = numpy.clip(image, 0, 1)
        image = self.pil_from_array(image)

        image = image.convert(mode)

        # Make the image RGBA if we had a source alpha channel
        if alpha_channel is not None:
            image.putalpha(alpha_channel)

        image_dto = context.images.save(image=image)

        return ImageOutput(
            image=ImageField(image_name=image_dto.image_name),
            width=image.width,
            height=image.height,
        )


@invocation(
    "unsharp_mask_oklab",
    title="Unsharp Mask (Oklab)",
    tags=["image", "unsharp_mask", "oklab"],
    category="image",
    version="1.0.0",
)
class OklabUnsharpMaskInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Applies an unsharp mask filter to an image in the Oklab color space"""

    image: ImageField = InputField(description="The image to use")
    radius: float = InputField(gt=0, description="Unsharp mask radius", default=2)
    strength: float = InputField(ge=0, description="Unsharp mask strength", default=50)

    def pil_from_tensor(self, tensor: torch.Tensor) -> Image.Image:
        array = torch.clamp(tensor, 0.0, 1.0).permute(1, 2, 0).cpu().numpy()
        return Image.fromarray((array * 255).astype("uint8"))

    def tensor_from_pil(self, img: Image.Image) -> torch.Tensor:
        return torch.from_numpy(numpy.array(img, dtype=numpy.float32) / 255.0).permute(2, 0, 1)

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)
        mode = image.mode

        alpha_channel = _extract_alpha_channel(image)
        image = image.convert("RGB")

        image_blurred = self.tensor_from_pil(image.filter(ImageFilter.GaussianBlur(radius=self.radius)))
        image_tensor = self.tensor_from_pil(image)

        image_oklab = oklab_from_linear_srgb(linear_srgb_from_srgb(image_tensor))
        image_blurred_oklab = oklab_from_linear_srgb(linear_srgb_from_srgb(image_blurred))

        image_oklab[0, ...] += (image_oklab[0, ...] - image_blurred_oklab[0, ...]) * (self.strength / 100.0)
        image_oklab = torch.clamp(image_oklab, -1.0, 1.0)

        image = _restore_original_mode(
            self.pil_from_tensor(srgb_from_linear_srgb(linear_srgb_from_oklab(image_oklab))),
            mode,
            alpha_channel,
        )

        image_dto = context.images.save(image=image)
        return ImageOutput.build(image_dto)


PIL_RESAMPLING_MODES = Literal[
    "nearest",
    "box",
    "bilinear",
    "hamming",
    "bicubic",
    "lanczos",
]


PIL_RESAMPLING_MAP = {
    "nearest": Image.Resampling.NEAREST,
    "box": Image.Resampling.BOX,
    "bilinear": Image.Resampling.BILINEAR,
    "hamming": Image.Resampling.HAMMING,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


@invocation(
    "img_resize",
    title="Resize Image",
    tags=["image", "resize"],
    category="image",
    version="1.2.2",
)
class ImageResizeInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Resizes an image to specific dimensions"""

    image: ImageField = InputField(description="The image to resize")
    width: int = InputField(default=512, gt=0, description="The width to resize to (px)")
    height: int = InputField(default=512, gt=0, description="The height to resize to (px)")
    resample_mode: PIL_RESAMPLING_MODES = InputField(default="bicubic", description="The resampling mode")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        resample_mode = PIL_RESAMPLING_MAP[self.resample_mode]

        raster = precise_source(context, self.image.image_name)
        if raster is not None:
            resized = resize_raster(unit_float32(raster), self.width, self.height, resample_mode)
            return ImageOutput.build(save_precise(context, resized))

        image = context.images.get_pil(self.image.image_name)

        resize_image = image.resize(
            (self.width, self.height),
            resample=resample_mode,
        )

        image_dto = context.images.save(image=resize_image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_scale",
    title="Scale Image",
    tags=["image", "scale"],
    category="image",
    version="1.2.2",
)
class ImageScaleInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Scales an image by a factor"""

    image: ImageField = InputField(description="The image to scale")
    scale_factor: float = InputField(
        default=2.0,
        gt=0,
        description="The factor by which to scale the image",
    )
    resample_mode: PIL_RESAMPLING_MODES = InputField(default="bicubic", description="The resampling mode")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        resample_mode = PIL_RESAMPLING_MAP[self.resample_mode]

        raster = precise_source(context, self.image.image_name)
        if raster is not None:
            width = int(raster.width * self.scale_factor)
            height = int(raster.height * self.scale_factor)
            resized = resize_raster(unit_float32(raster), width, height, resample_mode)
            return ImageOutput.build(save_precise(context, resized))

        image = context.images.get_pil(self.image.image_name)

        width = int(image.width * self.scale_factor)
        height = int(image.height * self.scale_factor)

        resize_image = image.resize(
            (width, height),
            resample=resample_mode,
        )

        image_dto = context.images.save(image=resize_image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_lerp",
    title="Lerp Image",
    tags=["image", "lerp"],
    category="image",
    version="1.2.2",
)
class ImageLerpInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Linear interpolation of all pixels of an image"""

    image: ImageField = InputField(description="The image to lerp")
    min: int = InputField(default=0, ge=0, le=255, description="The minimum output value")
    max: int = InputField(default=255, ge=0, le=255, description="The maximum output value")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        raster = precise_source(context, self.image.image_name)
        if raster is not None:
            # The legacy map in unit values, without the 8-bit truncation, on every channel including alpha (which
            # stays in [0, 1], as the map's outputs lie between min/255 and max/255). Color values beyond 0-1 are
            # kept; a display quantization clips them.
            pixels = unit_float32(raster).view() * numpy.float32((self.max - self.min) / 255)
            pixels += numpy.float32(self.min / 255)
            return ImageOutput.build(save_precise(context, RasterImage.from_array(pixels, raster.descriptor)))

        image = context.images.get_pil(self.image.image_name)

        image_arr = numpy.asarray(image, dtype=numpy.float32) / 255
        image_arr = image_arr * (self.max - self.min) + self.min

        lerp_image = Image.fromarray(numpy.uint8(image_arr))

        image_dto = context.images.save(image=lerp_image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_ilerp",
    title="Inverse Lerp Image",
    tags=["image", "ilerp"],
    category="image",
    version="1.2.2",
)
class ImageInverseLerpInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Inverse linear interpolation of all pixels of an image"""

    image: ImageField = InputField(description="The image to lerp")
    min: int = InputField(default=0, ge=0, le=255, description="The minimum input value")
    max: int = InputField(default=255, ge=0, le=255, description="The maximum input value")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        raster = precise_source(context, self.image.image_name)
        if raster is not None:
            # The legacy map in unit values, clamped to [0, 1]. max == min is a step at min (the legacy division by
            # zero gives 1 above it, 0 elsewhere).
            pixels = unit_float32(raster).view() - numpy.float32(self.min / 255)
            numpy.maximum(pixels, 0, out=pixels)
            if self.max == self.min:
                pixels = (pixels > 0).astype(numpy.float32)
            else:
                pixels /= numpy.float32((self.max - self.min) / 255)
                numpy.clip(pixels, 0.0, 1.0, out=pixels)
            return ImageOutput.build(save_precise(context, RasterImage.from_array(pixels, raster.descriptor)))

        image = context.images.get_pil(self.image.image_name)

        image_arr = numpy.asarray(image, dtype=numpy.float32)
        image_arr = numpy.minimum(numpy.maximum(image_arr - self.min, 0) / float(self.max - self.min), 1) * 255  # type: ignore [assignment]

        ilerp_image = Image.fromarray(numpy.uint8(image_arr))

        image_dto = context.images.save(image=ilerp_image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_nsfw",
    title="Blur NSFW Image",
    tags=["image", "nsfw"],
    category="image",
    version="1.2.3",
)
class ImageNSFWBlurInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Add blur to NSFW-flagged images"""

    image: ImageField = InputField(description="The image to check")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)

        logger = context.logger
        logger.debug("Running NSFW checker")
        image = SafetyChecker.blur_if_nsfw(image, models=context.models)

        image_dto = context.images.save(image=image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_watermark",
    title="Add Invisible Watermark",
    tags=["image", "watermark"],
    category="image",
    version="1.2.2",
)
class ImageWatermarkInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Add an invisible watermark to an image"""

    image: ImageField = InputField(description="The image to check")
    text: str = InputField(default="InvokeAI", description="Watermark text")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)
        new_image = InvisibleWatermark.add_watermark(image, self.text)
        image_dto = context.images.save(image=new_image)

        return ImageOutput.build(image_dto)


@invocation(
    "decode_watermark",
    title="Decode Invisible Watermark",
    tags=["image", "watermark"],
    category="image",
    version="1.0.0",
)
class DecodeInvisibleWatermarkInvocation(BaseInvocation):
    """Decode an invisible watermark from an image."""

    image: ImageField = InputField(description="The image to decode the watermark from")
    length: int = InputField(default=8, description="The expected watermark length in bytes")

    def invoke(self, context: InvocationContext) -> StringOutput:
        image = context.images.get_pil(self.image.image_name)
        watermark = InvisibleWatermark.decode_watermark(image, self.length)
        return StringOutput(value=watermark)


@invocation(
    "mask_edge",
    title="Mask Edge",
    tags=["image", "mask", "inpaint"],
    category="mask",
    version="1.2.2",
)
class MaskEdgeInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Applies an edge mask to an image"""

    image: ImageField = InputField(description="The image to apply the mask to")
    edge_size: int = InputField(description="The size of the edge")
    edge_blur: int = InputField(description="The amount of blur on the edge")
    low_threshold: int = InputField(description="First threshold for the hysteresis procedure in Canny edge detection")
    high_threshold: int = InputField(
        description="Second threshold for the hysteresis procedure in Canny edge detection"
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        mask = context.images.get_pil(self.image.image_name).convert("L")

        npimg = numpy.asarray(mask, dtype=numpy.uint8)
        npgradient = numpy.uint8(255 * (1.0 - numpy.floor(numpy.abs(0.5 - numpy.float32(npimg) / 255.0) * 2.0)))
        npedge = cv2.Canny(npimg, threshold1=self.low_threshold, threshold2=self.high_threshold)
        npmask = npgradient + npedge
        npmask = cv2.dilate(npmask, numpy.ones((3, 3), numpy.uint8), iterations=int(self.edge_size / 2))

        new_mask = Image.fromarray(npmask)

        if self.edge_blur > 0:
            new_mask = new_mask.filter(ImageFilter.BoxBlur(self.edge_blur))

        new_mask = ImageOps.invert(new_mask)

        image_dto = context.images.save(image=new_mask, image_category=ImageCategory.MASK)

        return ImageOutput.build(image_dto)


@invocation(
    "mask_combine",
    title="Combine Masks",
    tags=["image", "mask", "multiply"],
    category="mask",
    version="1.2.2",
)
class MaskCombineInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Combine two masks together by multiplying them using `PIL.ImageChops.multiply()`."""

    mask1: ImageField = InputField(description="The first mask to combine")
    mask2: ImageField = InputField(description="The second image to combine")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        mask1 = context.images.get_pil(self.mask1.image_name).convert("L")
        mask2 = context.images.get_pil(self.mask2.image_name).convert("L")

        combined_mask = ImageChops.multiply(mask1, mask2)

        image_dto = context.images.save(image=combined_mask, image_category=ImageCategory.MASK)

        return ImageOutput.build(image_dto)


@invocation(
    "color_correct",
    title="Color Correct",
    tags=["image", "color"],
    category="image",
    version="2.0.0",
)
class ColorCorrectInvocation(BaseInvocation, WithMetadata, WithBoard):
    """
    Matches the color histogram of a base image to a reference image, optionally
    using a mask to only color-correct certain regions of the base image.
    """

    base_image: ImageField = InputField(description="The image to color-correct")
    color_reference: ImageField = InputField(description="Reference image for color-correction")
    mask: Optional[ImageField] = InputField(default=None, description="Optional mask to limit color correction area")
    colorspace: Literal["RGB", "YCbCr", "YCbCr-Chroma", "YCbCr-Luma"] = InputField(
        default="RGB", description="Colorspace in which to apply histogram matching", title="Color Space"
    )

    def _match_histogram_channel(self, source: numpy.ndarray, reference: numpy.ndarray) -> numpy.ndarray:
        """Match histogram of source channel to reference channel using cumulative distribution functions."""
        # Compute histograms
        source_hist, _ = numpy.histogram(source.flatten(), bins=256, range=(0, 256))
        reference_hist, _ = numpy.histogram(reference.flatten(), bins=256, range=(0, 256))

        # Compute cumulative distribution functions
        source_cdf = source_hist.cumsum()
        reference_cdf = reference_hist.cumsum()

        # Normalize CDFs (avoid division by zero)
        if source_cdf[-1] > 0:
            source_cdf = source_cdf / source_cdf[-1]
        if reference_cdf[-1] > 0:
            reference_cdf = reference_cdf / reference_cdf[-1]

        # Create lookup table using linear interpolation
        lookup_table = numpy.interp(source_cdf, reference_cdf, numpy.arange(256))

        # Apply lookup table to source image
        return lookup_table[source].astype(numpy.uint8)

    def invoke(self, context: InvocationContext) -> ImageOutput:
        # Load images as RGBA
        base_image = context.images.get_pil(self.base_image.image_name, "RGBA")

        # Store original alpha channel
        original_alpha = base_image.getchannel("A")

        # Convert to working colorspace
        if self.colorspace == "RGB":
            base_array = numpy.asarray(base_image.convert("RGB"), dtype=numpy.uint8)
            ref_rgb = context.images.get_pil(self.color_reference.image_name, "RGB")
            ref_array = numpy.asarray(ref_rgb, dtype=numpy.uint8)
            channels_to_match = [0, 1, 2]  # R, G, B
        else:
            # Convert to YCbCr colorspace
            base_ycbcr = base_image.convert("YCbCr")
            ref_ycbcr = context.images.get_pil(self.color_reference.image_name, "YCbCr")

            base_array = numpy.asarray(base_ycbcr, dtype=numpy.uint8)
            ref_array = numpy.asarray(ref_ycbcr, dtype=numpy.uint8)

            # Determine which channels to match based on mode
            if self.colorspace == "YCbCr":
                channels_to_match = [0, 1, 2]  # Y, Cb, Cr
            elif self.colorspace == "YCbCr-Chroma":
                channels_to_match = [1, 2]  # Cb, Cr only
            else:  # YCbCr-Luma
                channels_to_match = [0]  # Y only

        # Apply histogram matching to selected channels
        corrected_array = base_array.copy()
        for channel_idx in channels_to_match:
            corrected_array[:, :, channel_idx] = self._match_histogram_channel(
                base_array[:, :, channel_idx], ref_array[:, :, channel_idx]
            )

        # Convert back to RGB if we were in YCbCr
        if self.colorspace != "RGB":
            corrected_image = Image.fromarray(corrected_array, mode="YCbCr").convert("RGB")
        else:
            corrected_image = Image.fromarray(corrected_array, mode="RGB")

        # Apply mask if provided (white = original, black = result)
        if self.mask is not None:
            # Load mask as grayscale
            mask_image = context.images.get_pil(self.mask.image_name, "L")
            # Start with corrected image, paste base image where mask is white
            result = corrected_image.copy()
            if mask_image.size != result.size:
                raise ValueError("Mask size must match base image size.")
            else:
                result.paste(base_image.convert("RGB"), mask=mask_image)
        else:
            result = corrected_image

        # Convert to RGBA and restore original alpha
        result = result.convert("RGBA")
        result.putalpha(original_alpha)

        # Save and return
        image_dto = context.images.save(image=result)
        return ImageOutput.build(image_dto)


@invocation(
    "img_hue_adjust",
    title="Adjust Image Hue",
    tags=["image", "hue"],
    category="image",
    version="1.2.3",
)
class ImageHueAdjustmentInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Adjusts the Hue of an image."""

    image: ImageField = InputField(description="The image to adjust")
    hue: int = InputField(default=0, description="The degrees by which to rotate the hue, 0-360")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        pil_image = context.images.get_pil(self.image.image_name)
        alpha_channel = _extract_alpha_channel(pil_image)

        # Convert image to HSV color space
        hsv_image = numpy.array(pil_image.convert("HSV"))

        # Convert hue from 0..360 to 0..256
        hue = int(256 * ((self.hue % 360) / 360))

        # Increment each hue and wrap around at 255. The shift is 0..255, so it fits in uint8 and the
        # in-place addition wraps at 256 on both numpy 1 and 2.
        hsv_image[:, :, 0] += hue

        # Convert back to PIL format and to original color mode
        pil_image = Image.fromarray(hsv_image, mode="HSV").convert("RGBA")

        # HSV has no alpha channel, so restore the original one
        if alpha_channel is not None:
            pil_image.putalpha(alpha_channel)

        image_dto = context.images.save(image=pil_image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_hue_adjust_oklch",
    title="Adjust Image Hue (Oklch)",
    tags=["image", "hue", "oklch"],
    category="image",
    version="1.0.0",
)
class OklchImageHueAdjustmentInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Adjusts the hue of an image in Oklch space."""

    image: ImageField = InputField(description="The image to adjust")
    hue: int = InputField(default=0, description="The degrees by which to rotate the hue, 0-360")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)
        mode = image.mode
        alpha_channel = _extract_alpha_channel(image)

        rgb = torch.from_numpy(numpy.asarray(image.convert("RGB"), dtype=numpy.float32) / 255.0).permute(2, 0, 1)
        oklch = oklch_from_oklab(oklab_from_linear_srgb(linear_srgb_from_srgb(rgb)))
        oklch[2, ...] = (oklch[2, ...] + self.hue) % 360.0

        image = _restore_original_mode(
            Image.fromarray(
                (
                    torch.clamp(srgb_from_linear_srgb(linear_srgb_from_oklch(oklch)), 0.0, 1.0)
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                    * 255.0
                ).astype(numpy.uint8),
                mode="RGB",
            ),
            mode,
            alpha_channel,
        )

        image_dto = context.images.save(image=image)
        return ImageOutput.build(image_dto)


COLOR_CHANNELS = Literal[
    "Red (RGBA)",
    "Green (RGBA)",
    "Blue (RGBA)",
    "Alpha (RGBA)",
    "Cyan (CMYK)",
    "Magenta (CMYK)",
    "Yellow (CMYK)",
    "Black (CMYK)",
    "Hue (HSV)",
    "Saturation (HSV)",
    "Value (HSV)",
    "Luminosity (LAB)",
    "A (LAB)",
    "B (LAB)",
    "Y (YCbCr)",
    "Cb (YCbCr)",
    "Cr (YCbCr)",
]

CHANNEL_FORMATS = {
    "Red (RGBA)": ("RGBA", 0),
    "Green (RGBA)": ("RGBA", 1),
    "Blue (RGBA)": ("RGBA", 2),
    "Alpha (RGBA)": ("RGBA", 3),
    "Cyan (CMYK)": ("CMYK", 0),
    "Magenta (CMYK)": ("CMYK", 1),
    "Yellow (CMYK)": ("CMYK", 2),
    "Black (CMYK)": ("CMYK", 3),
    "Hue (HSV)": ("HSV", 0),
    "Saturation (HSV)": ("HSV", 1),
    "Value (HSV)": ("HSV", 2),
    "Luminosity (LAB)": ("LAB", 0),
    "A (LAB)": ("LAB", 1),
    "B (LAB)": ("LAB", 2),
    "Y (YCbCr)": ("YCbCr", 0),
    "Cb (YCbCr)": ("YCbCr", 1),
    "Cr (YCbCr)": ("YCbCr", 2),
}

# LAB channels are edited in floating point with our own sRGB <-> CIELAB conversion. D50 is the reference white of PIL's
# LAB mode, which these nodes used before. L* is in 0..100; a* and b* are signed, with 0 as neutral.
LAB_CHANNEL_RANGES = {0: (0.0, 100.0), 1: (-128.0, 127.0), 2: (-128.0, 127.0)}


def _lab_from_rgba_image(image: Image.Image) -> torch.Tensor:
    """Convert an RGBA image to a 3xHxW float32 CIELAB (D50) tensor, ignoring alpha."""
    rgb = numpy.array(image.convert("RGB"))
    srgb = torch.from_numpy(rgb).permute(2, 0, 1).to(torch.float32) / 255.0
    return lab_from_srgb(srgb, reference_illuminant="D50")


def _rgba_image_from_lab(lab: torch.Tensor, alpha: Image.Image) -> Image.Image:
    """Convert a 3xHxW CIELAB (D50) tensor to an 8-bit RGBA image with the given alpha channel."""
    adjusted_srgb = srgb_from_lab(lab, reference_illuminant="D50")
    pixels = (adjusted_srgb.clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
    pil_image = Image.fromarray(pixels.permute(1, 2, 0).numpy(), mode="RGB").convert("RGBA")
    pil_image.putalpha(alpha)
    return pil_image


@invocation(
    "img_channel_offset",
    title="Offset Image Channel",
    tags=[
        "image",
        "offset",
        "red",
        "green",
        "blue",
        "alpha",
        "cyan",
        "magenta",
        "yellow",
        "black",
        "hue",
        "saturation",
        "luminosity",
        "value",
    ],
    category="image",
    version="1.2.4",
)
class ImageChannelOffsetInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Add or subtract a value from a specific color channel of an image.

    LAB channels are computed from sRGB in floating point with a D50 white point. The Luminosity offset is in 0..255
    units across the full L* range, and A/B offsets are in signed a*/b* units (0 is neutral). LAB results can differ
    slightly from versions before 1.2.4, which rounded LAB values to 8 bits before converting back."""

    image: ImageField = InputField(description="The image to adjust")
    channel: COLOR_CHANNELS = InputField(description="Which channel to adjust")
    offset: int = InputField(default=0, ge=-255, le=255, description="The amount to adjust the channel by")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name, "RGBA")

        # extract the channel and mode from the input and reference tuple
        mode = CHANNEL_FORMATS[self.channel][0]
        channel_number = CHANNEL_FORMATS[self.channel][1]

        if mode == "LAB":
            lab = _lab_from_rgba_image(image)
            channel_min, channel_max = LAB_CHANNEL_RANGES[channel_number]
            # The lightness offset keeps its 0..255 units, while L* spans 0..100
            offset_units = 100.0 / 255.0 if channel_number == 0 else 1.0
            lab[channel_number] = (lab[channel_number] + self.offset * offset_units).clamp(channel_min, channel_max)
            image_dto = context.images.save(image=_rgba_image_from_lab(lab, image.getchannel("A")))
            return ImageOutput.build(image_dto)

        # Convert PIL image to new format
        converted_image = numpy.array(image.convert(mode)).astype(int)
        image_channel = converted_image[:, :, channel_number]

        if self.channel == "Hue (HSV)":
            # loop around the values because hue is special
            image_channel = (image_channel + self.offset) % 256
        else:
            # Adjust the value, clipping to 0..255
            image_channel = numpy.clip(image_channel + self.offset, 0, 255)

        # Put the channel back into the image
        converted_image[:, :, channel_number] = image_channel

        # Convert back to RGBA format and output
        pil_image = Image.fromarray(converted_image.astype(numpy.uint8), mode=mode).convert("RGBA")

        # restore the alpha channel
        if self.channel != "Alpha (RGBA)":
            pil_image.putalpha(image.getchannel("A"))

        image_dto = context.images.save(image=pil_image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_channel_multiply",
    title="Multiply Image Channel",
    tags=[
        "image",
        "invert",
        "scale",
        "multiply",
        "red",
        "green",
        "blue",
        "alpha",
        "cyan",
        "magenta",
        "yellow",
        "black",
        "hue",
        "saturation",
        "luminosity",
        "value",
    ],
    category="image",
    version="1.2.4",
)
class ImageChannelMultiplyInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Scale a specific color channel of an image.

    LAB channels are computed from sRGB in floating point with a D50 white point. A/B are signed (0 is neutral), so
    scaling moves colors toward or away from neutral. Inverting maps L* to 100 - L* and a*/b* to -1 - value. LAB
    results can differ slightly from versions before 1.2.4, which rounded LAB values to 8 bits before converting back."""

    image: ImageField = InputField(description="The image to adjust")
    channel: COLOR_CHANNELS = InputField(description="Which channel to adjust")
    scale: float = InputField(default=1.0, ge=0.0, description="The amount to scale the channel by.")
    invert_channel: bool = InputField(default=False, description="Invert the channel after scaling")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name, "RGBA")

        # extract the channel and mode from the input and reference tuple
        mode = CHANNEL_FORMATS[self.channel][0]
        channel_number = CHANNEL_FORMATS[self.channel][1]

        if mode == "LAB":
            lab = _lab_from_rgba_image(image)
            channel_min, channel_max = LAB_CHANNEL_RANGES[channel_number]
            lab[channel_number] = (lab[channel_number] * self.scale).clamp(channel_min, channel_max)
            if self.invert_channel:
                lab[channel_number] = channel_min + channel_max - lab[channel_number]
            image_dto = context.images.save(image=_rgba_image_from_lab(lab, image.getchannel("A")))
            return ImageOutput.build(image_dto)

        # Convert PIL image to new format
        converted_image = numpy.array(image.convert(mode)).astype(float)
        image_channel = converted_image[:, :, channel_number]

        # Adjust the value, clipping to 0..255
        image_channel = numpy.clip(image_channel * self.scale, 0, 255)

        # Invert the channel if requested
        if self.invert_channel:
            image_channel = 255 - image_channel

        # Put the channel back into the image
        converted_image[:, :, channel_number] = image_channel

        # Convert back to RGBA format and output
        pil_image = Image.fromarray(converted_image.astype(numpy.uint8), mode=mode).convert("RGBA")

        # restore the alpha channel
        if self.channel != "Alpha (RGBA)":
            pil_image.putalpha(image.getchannel("A"))

        image_dto = context.images.save(image=pil_image)

        return ImageOutput.build(image_dto)


@invocation(
    "save_image",
    title="Save Image",
    tags=["primitives", "image"],
    category="image",
    version="1.2.2",
    use_cache=False,
)
class SaveImageInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Saves an image. Unlike an image primitive, this invocation stores a copy of the image."""

    image: ImageField = InputField(description=FieldDescriptions.image)

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)

        image_dto = context.images.save(image=image)

        return ImageOutput.build(image_dto)


@invocation(
    "save_image_to_file",
    title="Save Image (Gallery + File Export)",
    tags=["image", "export", "file", "save"],
    category="image",
    version="1.0.0",
    use_cache=False,
)
class SaveImageToFileInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Saves an image to the gallery (like the standard Save Image node) AND additionally exports a copy
    to the filesystem with a custom filename.

    Filename pattern: {prefix}{uuid}{suffix}.{file_format}
    - The UUID is the same UUID used for the gallery entry, so the exported file can be matched to the gallery item.
    - The gallery entry itself always uses the plain UUID (prefix/suffix apply only to the exported file on disk).
    - Board and Metadata inputs behave exactly like the standard Save Image node.
    - The export target is restricted to (subfolders of) the InvokeAI outputs folder — absolute paths are rejected.

    Example: prefix="hero_", suffix="_final", file_format="png" → "hero_<uuid>_final.png"
    """

    image: ImageField = InputField(description="The image to save and export")
    output_directory: str = InputField(
        default="",
        description=(
            "Target subdirectory (relative to the configured InvokeAI outputs folder) for the exported file. "
            "Leave empty to use the outputs folder directly. "
            "Example: 'my-exports' → <outputs>/my-exports/. Nested paths like 'exports/2026' are allowed. "
            "Absolute paths and path traversal ('..') are not allowed for security reasons. "
            "The directory is created automatically if it doesn't exist."
        ),
    )
    prefix: str = InputField(
        default="",
        description="Text prepended to the UUID in the exported filename. Example: 'portrait_' → 'portrait_<uuid>.png'",
    )
    suffix: str = InputField(
        default="",
        description="Text appended to the UUID (before the extension). Example: '_v2' → '<uuid>_v2.png'",
    )
    file_format: Literal["png", "jpg", "webp"] = InputField(
        default="png",
        description="File format for the exported file. PNG is lossless; JPG/WEBP are lossy and respect 'quality'.",
    )
    quality: int = InputField(
        default=95,
        ge=1,
        le=100,
        description="Compression quality for JPG and WEBP (1-100, higher = better quality, larger file). Ignored for PNG.",
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        # Validate every path input before the gallery save, so a rejected path leaves no orphan image behind.
        outputs_path = context.config.get().outputs_path
        assert outputs_path is not None

        if not self.output_directory:
            target_dir = outputs_path
        else:
            try:
                target_dir = resolve_contained_path(outputs_path, self.output_directory)
            except ValueError as e:
                raise ValueError(f"Invalid output_directory {self.output_directory!r}: {e}") from e

        # The real stem is the gallery uuid (hex and dashes), so a uuid-shaped placeholder checks the affixes
        # exactly: a separator, drive or `..` in prefix/suffix would otherwise steer the write out of target_dir.
        if not is_plain_filename(f"{self.prefix}00000000-0000-0000-0000-000000000000{self.suffix}.{self.file_format}"):
            raise ValueError(
                f"Invalid prefix {self.prefix!r} or suffix {self.suffix!r}: the exported filename must be a plain "
                "filename without path separators, '..', drive letters or reserved characters."
            )

        # Before the gallery save too: a refusal here (output_directory names an existing file) leaves nothing behind.
        target_dir.mkdir(parents=True, exist_ok=True)

        image = context.images.get_pil(self.image.image_name)

        image_dto = context.images.save(image=image)

        uuid = Path(image_dto.image_name).stem
        filename = f"{self.prefix}{uuid}{self.suffix}.{self.file_format}"

        target_path = target_dir / filename

        if self.file_format == "png":
            image.save(target_path, format="PNG")
        elif self.file_format == "jpg":
            if image.mode in ("RGBA", "LA", "P"):
                image = image.convert("RGB")
            image.save(target_path, format="JPEG", quality=self.quality)
        else:
            image.save(target_path, format="WEBP", quality=self.quality)

        return ImageOutput.build(image_dto)


def _paste_unit_images(
    context: InvocationContext, destination_name: str, source_name: str, coverage: numpy.ndarray
) -> RasterImage:
    """`destination.paste(source, (0, 0), mask)` in float: the source takes the destination's channels (as
    `Image.paste` converts it) and every channel is blended by the coverage."""
    destination, channels = unit_pixels(context, destination_name)
    source, source_channels = unit_pixels(context, source_name)
    require_same_size(source, coverage)
    source = convert_channels(source, source_channels, channels)
    return unit_srgb_raster(paste_blend(destination, source, 0, 0, coverage))


@invocation(
    "canvas_paste_back",
    title="Canvas Paste Back",
    tags=["image", "combine"],
    category="canvas",
    version="1.0.1",
)
class CanvasPasteBackInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Combines two images by using the mask provided. Intended for use on the Unified Canvas."""

    source_image: ImageField = InputField(description="The source image")
    target_image: ImageField = InputField(description="The target image")
    mask: ImageField = InputField(
        description="The mask to use when pasting",
    )
    mask_blur: int = InputField(default=0, ge=0, description="The amount to blur the mask by")

    def _prepare_mask(self, mask: Image.Image) -> Image.Image:
        mask_array = numpy.array(mask)
        kernel = numpy.ones((self.mask_blur, self.mask_blur), numpy.uint8)
        dilated_mask_array = cv2.erode(mask_array, kernel, iterations=3)
        dilated_mask = Image.fromarray(dilated_mask_array)
        if self.mask_blur > 0:
            mask = dilated_mask.filter(ImageFilter.GaussianBlur(self.mask_blur))
        return ImageOps.invert(mask.convert("L"))

    def invoke(self, context: InvocationContext) -> ImageOutput:
        if any_precise(context, self.source_image.image_name, self.target_image.image_name):
            mask = mask_coverage(self._prepare_mask(context.images.get_pil(self.mask.image_name)))
            return ImageOutput.build(
                save_precise(
                    context,
                    _paste_unit_images(context, self.source_image.image_name, self.target_image.image_name, mask),
                )
            )

        source_image = context.images.get_pil(self.source_image.image_name)
        target_image = context.images.get_pil(self.target_image.image_name)
        mask = self._prepare_mask(context.images.get_pil(self.mask.image_name))

        source_image.paste(target_image, (0, 0), mask)

        image_dto = context.images.save(image=source_image)
        return ImageOutput.build(image_dto)


@invocation(
    "mask_from_id",
    title="Mask from Segmented Image",
    tags=["image", "mask", "id"],
    category="mask",
    version="1.0.1",
)
class MaskFromIDInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Generate a mask for a particular color in an ID Map"""

    image: ImageField = InputField(description="The image to create the mask from")
    color: ColorField = InputField(description="ID color to mask")
    threshold: int = InputField(default=100, description="Threshold for color detection")
    invert: bool = InputField(default=False, description="Whether or not to invert the mask")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name, mode="RGBA")

        np_color = numpy.array(self.color.tuple())

        # Maybe there's a faster way to calculate this distance but I can't think of any right now.
        color_distance = numpy.linalg.norm(image - np_color, axis=-1)

        # Create a mask based on the threshold and the distance calculated above
        binary_mask = (color_distance < self.threshold).astype(numpy.uint8) * 255

        # Convert the mask back to PIL
        binary_mask_pil = Image.fromarray(binary_mask)

        if self.invert:
            binary_mask_pil = ImageOps.invert(binary_mask_pil)

        image_dto = context.images.save(image=binary_mask_pil, image_category=ImageCategory.MASK)

        return ImageOutput.build(image_dto)


@invocation(
    "canvas_v2_mask_and_crop",
    title="Canvas V2 Mask and Crop",
    tags=["image", "mask", "id"],
    category="canvas",
    version="1.0.0",
    classification=Classification.Deprecated,
)
class CanvasV2MaskAndCropInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Handles Canvas V2 image output masking and cropping"""

    source_image: ImageField | None = InputField(
        default=None,
        description="The source image onto which the masked generated image is pasted. If omitted, the masked generated image is returned with transparency.",
    )
    generated_image: ImageField = InputField(description="The image to apply the mask to")
    mask: ImageField = InputField(description="The mask to apply")
    mask_blur: int = InputField(default=0, ge=0, description="The amount to blur the mask by")

    def _prepare_mask(self, mask: Image.Image) -> Image.Image:
        mask_array = numpy.array(mask)
        kernel = numpy.ones((self.mask_blur, self.mask_blur), numpy.uint8)
        dilated_mask_array = cv2.erode(mask_array, kernel, iterations=3)
        dilated_mask = Image.fromarray(dilated_mask_array)
        if self.mask_blur > 0:
            mask = dilated_mask.filter(ImageFilter.GaussianBlur(self.mask_blur))
        return ImageOps.invert(mask.convert("L"))

    def invoke(self, context: InvocationContext) -> ImageOutput:
        mask = self._prepare_mask(context.images.get_pil(self.mask.image_name))

        names = [self.generated_image.image_name] + ([self.source_image.image_name] if self.source_image else [])
        if any_precise(context, *names):
            coverage = mask_coverage(mask)
            if self.source_image:
                raster = _paste_unit_images(
                    context, self.source_image.image_name, self.generated_image.image_name, coverage
                )
            else:
                # putalpha: gray becomes gray + alpha, color becomes RGBA, and the mask replaces any alpha.
                pixels, channels = unit_pixels(context, self.generated_image.image_name)
                require_same_size(pixels, coverage)
                with_alpha = (
                    RasterChannels.LA if channels in (RasterChannels.L, RasterChannels.LA) else RasterChannels.RGBA
                )
                pixels = writable(convert_channels(pixels, channels, with_alpha))
                pixels[:, :, -1] = coverage
                raster = unit_srgb_raster(pixels)
            return ImageOutput.build(save_precise(context, raster))

        if self.source_image:
            generated_image = context.images.get_pil(self.generated_image.image_name)
            source_image = context.images.get_pil(self.source_image.image_name)
            source_image.paste(generated_image, (0, 0), mask)
            image_dto = context.images.save(image=source_image)
        else:
            generated_image = context.images.get_pil(self.generated_image.image_name)
            generated_image.putalpha(mask)
            image_dto = context.images.save(image=generated_image)

        return ImageOutput.build(image_dto)


@invocation(
    "expand_mask_with_fade", title="Expand Mask with Fade", tags=["image", "mask"], category="mask", version="1.0.1"
)
class ExpandMaskWithFadeInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Expands a mask with a fade effect. The mask uses black to indicate areas to keep from the generated image and white for areas to discard.
    The mask is thresholded to create a binary mask, and then a distance transform is applied to create a fade effect.
    The fade size is specified in pixels, and the mask is expanded by that amount. The result is a mask with a smooth transition from black to white.
    If the fade size is 0, the mask is returned as-is.
    """

    mask: ImageField = InputField(description="The mask to expand")
    threshold: int = InputField(default=0, ge=0, le=255, description="The threshold for the binary mask (0-255)")
    fade_size_px: int = InputField(default=32, ge=0, description="The size of the fade in pixels")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        pil_mask = context.images.get_pil(self.mask.image_name, mode="L")

        if self.fade_size_px == 0:
            # If the fade size is 0, just return the mask as-is.
            image_dto = context.images.save(image=pil_mask, image_category=ImageCategory.MASK)
            return ImageOutput.build(image_dto)

        np_mask = numpy.asarray(pil_mask)

        # Threshold the mask to create a binary mask - 0 for black, 255 for white
        # If we don't threshold we can get some weird artifacts
        _, np_result = cv2.threshold(np_mask, self.threshold, 255, cv2.THRESH_BINARY)

        # Create a distance transform of the thresholded mask. Distances are measured to the
        # nearest black pixel, so the black region is exactly where dist == 0.
        dist = cv2.distanceTransform(np_result, cv2.DIST_L2, 5)

        # np_result is also the final image for everywhere except the fade band. The black
        # region is already 0, and everything at or beyond the fade distance is already 255,
        # which is what the forced 1.0 below works out to. Only the band still needs the
        # polynomial, and for the default 16px fade on a 1024x1024 mask that is a few
        # percent of the pixels rather than all of them.

        # The polynomial fit isn't perfect. Points beyond the fade distance are likely to be slightly less than 1.0,
        # even though the control points indicate that they should be exactly 1.0. This is due to the nature of the
        # polynomial fit, which is a best approximation of the control points but not an exact match.

        # When this occurs, the area outside the mask and fade-out will not be 100% transparent. For example, it may
        # have an alpha value of 1 instead of 0. So we must force pixels at or beyond the fade distance to exactly 1.0.
        # That forced 1.0 is 255, which those pixels already hold, so they are left untouched.

        # The fade band is the only part that still needs the polynomial. Building the mask
        # in place avoids a second full-size temporary.
        band = dist > 0
        band &= dist < self.fade_size_px

        if band.any():
            # Control points: x values (normalized distance) and corresponding fade pct y values.

            # There are some magic numbers here that are used to create a smooth transition:
            # - The first point is at 0% of fade size from edge of mask (meaning the edge of the mask), and is 0% fade (black)
            # - The second point is 1px from the edge of the mask and also has 0% fade, effectively expanding the mask
            #   by 1px. This fixes an issue where artifacts can occur at the edge of the mask
            # - The third point is at 20% of the fade size from the edge of the mask and has 20% fade
            # - The fourth point is at 80% of the fade size from the edge of the mask and has 90% fade
            # - The last point is at 100% of the fade size from the edge of the mask and has 100% fade (white)

            # x values: 0 = mask edge, 1 = fade_size_px from edge
            x_control = numpy.array([0.0, 1.0 / self.fade_size_px, 0.2, 0.8, 1.0])
            # y values: 0 = black, 1 = white
            y_control = numpy.array([0.0, 0.0, 0.2, 0.9, 1.0])

            # Fit a cubic polynomial that smoothly passes through the control points
            coeffs = numpy.polyfit(x_control, y_control, 3)
            poly = numpy.poly1d(coeffs)

            # Evaluate the polynomial on the band only. Normalizing just those distances is
            # the same as normalizing the whole image and clipping, because 0 < dist < fade_size_px
            # there. Calling the same poly() keeps the arithmetic identical to before rather
            # than depending on how a hand-written expression promotes dtypes.
            feather = poly(dist[band] / self.fade_size_px)

            # Clip any other values to ensure they're in the valid range [0,1]
            numpy.clip(feather, 0, 1, out=feather)

            np_result[band] = (feather * 255).astype(numpy.uint8)

        # Convert back to PIL, grayscale
        pil_result = Image.fromarray(np_result, mode="L")

        image_dto = context.images.save(image=pil_result, image_category=ImageCategory.MASK)

        return ImageOutput.build(image_dto)


@invocation(
    "apply_mask_to_image",
    title="Apply Mask to Image",
    tags=["image", "mask", "blend"],
    category="mask",
    version="1.0.0",
)
class ApplyMaskToImageInvocation(BaseInvocation, WithMetadata, WithBoard):
    """
    Extracts a region from a generated image using a mask and blends it seamlessly onto a source image.
    The mask uses black to indicate areas to keep from the generated image and white for areas to discard.
    """

    image: ImageField = InputField(description="The image from which to extract the masked region")
    mask: ImageField = InputField(description="The mask defining the region (black=keep, white=discard)")
    invert_mask: bool = InputField(
        default=False,
        description="Whether to invert the mask before applying it",
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        if context.images.has_precise_asset(self.image.image_name):
            pixels = writable(rgba_unit(context, self.image.image_name))
            mask = context.images.get_pil(self.mask.image_name, mode="L")
            coverage = mask_coverage(ImageOps.invert(mask) if self.invert_mask else mask)
            require_same_size(pixels, coverage)
            pixels[:, :, 3] = coverage
            return ImageOutput.build(save_precise(context, unit_srgb_raster(pixels)))

        # Load images
        image = context.images.get_pil(self.image.image_name, mode="RGBA")
        mask = context.images.get_pil(self.mask.image_name, mode="L")

        if self.invert_mask:
            # Invert the mask if requested
            mask = ImageOps.invert(mask.copy())

        # Combine the mask as the alpha channel of the image
        r, g, b, _ = image.split()  # Split the image into RGB and alpha channels
        result_image = Image.merge("RGBA", (r, g, b, mask))  # Use the mask as the new alpha channel

        # Save the resulting image
        image_dto = context.images.save(image=result_image)

        return ImageOutput.build(image_dto)


@invocation(
    "img_noise",
    title="Add Image Noise",
    tags=["image", "noise"],
    category="image",
    version="1.1.0",
)
class ImageNoiseInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Add noise to an image"""

    image: ImageField = InputField(description="The image to add noise to")
    mask: Optional[ImageField] = InputField(
        default=None, description="Optional mask determining where to apply noise (black=noise, white=no noise)"
    )
    seed: int = InputField(
        default=0,
        ge=0,
        le=SEED_MAX,
        description=FieldDescriptions.seed,
    )
    noise_type: Literal["gaussian", "salt_and_pepper"] = InputField(
        default="gaussian",
        description="The type of noise to add",
    )
    amount: float = InputField(default=0.1, ge=0, le=1, description="The amount of noise to add")
    noise_color: bool = InputField(default=True, description="Whether to add colored noise")
    size: int = InputField(default=1, ge=1, description="The size of the noise points")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name, mode="RGBA")

        # Save out the alpha channel
        alpha = image.getchannel("A")

        # Set the seed for numpy random
        rs = numpy.random.RandomState(numpy.random.MT19937(numpy.random.SeedSequence(self.seed)))

        if self.noise_type == "gaussian":
            if self.noise_color:
                noise = rs.normal(0, 1, (image.height // self.size, image.width // self.size, 3)) * 255
            else:
                noise = rs.normal(0, 1, (image.height // self.size, image.width // self.size)) * 255
                noise = numpy.stack([noise] * 3, axis=-1)
        elif self.noise_type == "salt_and_pepper":
            if self.noise_color:
                noise = rs.choice(
                    [0, 255], (image.height // self.size, image.width // self.size, 3), p=[1 - self.amount, self.amount]
                )
            else:
                noise = rs.choice(
                    [0, 255], (image.height // self.size, image.width // self.size), p=[1 - self.amount, self.amount]
                )
                noise = numpy.stack([noise] * 3, axis=-1)

        noise = Image.fromarray(noise.astype(numpy.uint8), mode="RGB").resize(
            (image.width, image.height), Image.Resampling.NEAREST
        )

        # Create a noisy version of the input image
        noisy_image = Image.blend(image.convert("RGB"), noise, self.amount).convert("RGBA")

        # Apply mask if provided
        if self.mask is not None:
            mask_image = context.images.get_pil(self.mask.image_name, mode="L")

            if mask_image.size != image.size:
                mask_image = mask_image.resize(image.size, Image.Resampling.LANCZOS)

            result_image = image.copy()
            mask_image = ImageOps.invert(mask_image)
            result_image.paste(noisy_image, (0, 0), mask=mask_image)
        else:
            result_image = noisy_image

        # Paste back the alpha channel from the original image
        result_image.putalpha(alpha)

        image_dto = context.images.save(image=result_image)

        return ImageOutput.build(image_dto)


@invocation(
    "crop_image_to_bounding_box",
    title="Crop Image to Bounding Box",
    category="image",
    version="1.0.0",
    tags=["image", "crop"],
)
class CropImageToBoundingBoxInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Crop an image to the given bounding box. If the bounding box is omitted, the image is cropped to the non-transparent pixels."""

    image: ImageField = InputField(description="The image to crop")
    bounding_box: BoundingBoxField | None = InputField(
        default=None, description="The bounding box to crop the image to"
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        raster = precise_source(context, self.image.image_name)
        if raster is not None:
            # The geometry comes from the display PNG, so what counts as content is what the gallery shows.
            box = (
                self.bounding_box.tuple()
                if self.bounding_box is not None
                else context.images.get_pil(self.image.image_name).getbbox()
            )
            if box is None:
                box = (0, 0, raster.width, raster.height)
            return ImageOutput.build(save_precise(context, _crop_pad_raster(raster, box, rgba=False)))

        image = context.images.get_pil(self.image.image_name)

        bounding_box = self.bounding_box.tuple() if self.bounding_box is not None else image.getbbox()

        cropped_image = image.crop(bounding_box)

        image_dto = context.images.save(image=cropped_image)
        return ImageOutput.build(image_dto)


@invocation(
    "paste_image_into_bounding_box",
    title="Paste Image into Bounding Box",
    category="image",
    version="1.0.0",
    tags=["image", "crop"],
)
class PasteImageIntoBoundingBoxInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Paste the source image into the target image at the given bounding box.

    The source image must be the same size as the bounding box, and the bounding box must fit within the target image."""

    source_image: ImageField = InputField(description="The image to paste")
    target_image: ImageField = InputField(description="The image to paste into")
    bounding_box: BoundingBoxField = InputField(description="The bounding box to paste the image into")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        bounding_box = self.bounding_box.tuple()
        if any_precise(context, self.source_image.image_name, self.target_image.image_name):
            source = rgba_unit(context, self.source_image.image_name)
            target = rgba_unit(context, self.target_image.image_name)
            if (bounding_box[2] - bounding_box[0], bounding_box[3] - bounding_box[1]) != (
                source.shape[1],
                source.shape[0],
            ):
                raise ValueError("images do not match")  # as Image.paste with a box of another size
            # The source's own alpha is the mask, and it blends every channel, alpha included.
            pasted = paste_blend(target, source, bounding_box[0], bounding_box[1], source[:, :, 3])
            return ImageOutput.build(save_precise(context, unit_srgb_raster(pasted)))

        source_image = context.images.get_pil(self.source_image.image_name, mode="RGBA")
        target_image = context.images.get_pil(self.target_image.image_name, mode="RGBA")

        target_image.paste(source_image, bounding_box, source_image)

        image_dto = context.images.save(image=target_image)
        return ImageOutput.build(image_dto)


@invocation(
    "flux_kontext_image_prep",
    title="FLUX Kontext Image Prep",
    tags=["image", "concatenate", "flux", "kontext"],
    category="conditioning",
    version="1.0.0",
)
class FluxKontextConcatenateImagesInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Prepares an image or images for use with FLUX Kontext. The first/single image is resized to the nearest
    preferred Kontext resolution. All other images are concatenated horizontally, maintaining their aspect ratio."""

    images: list[ImageField] = InputField(
        description="The images to concatenate",
        min_length=1,
        max_length=10,
    )

    use_preferred_resolution: bool = InputField(
        default=True, description="Use FLUX preferred resolutions for the first image"
    )

    def invoke(self, context: InvocationContext) -> ImageOutput:
        from invokeai.backend.flux.util import PREFERED_KONTEXT_RESOLUTIONS

        # Step 1: Load all images
        pil_images = []
        for image_field in self.images:
            image = context.images.get_pil(image_field.image_name, mode="RGBA")
            pil_images.append(image)

        # Step 2: Determine target resolution for the first image
        first_image = pil_images[0]
        width, height = first_image.size

        if self.use_preferred_resolution:
            aspect_ratio = width / height

            # Find the closest preferred resolution for the first image
            _, target_width, target_height = min(
                ((abs(aspect_ratio - w / h), w, h) for w, h in PREFERED_KONTEXT_RESOLUTIONS), key=lambda x: x[0]
            )

            # Apply BFL's scaling formula
            scaled_height = 2 * int(target_height / 16)
            final_height = 8 * scaled_height  # This will be consistent for all images
            scaled_width = 2 * int(target_width / 16)
            first_width = 8 * scaled_width
        else:
            # Use original dimensions of first image, ensuring divisibility by 16
            final_height = 16 * (height // 16)
            first_width = 16 * (width // 16)
            # Ensure minimum dimensions
            if final_height < 16:
                final_height = 16
            if first_width < 16:
                first_width = 16

        # Step 3: Process and resize all images with consistent height
        processed_images = []
        total_width = 0

        for i, image in enumerate(pil_images):
            if i == 0:
                # First image uses the calculated dimensions
                final_width = first_width
            else:
                # Subsequent images maintain aspect ratio with the same height
                img_aspect_ratio = image.width / image.height
                # Calculate width that maintains aspect ratio at the target height
                calculated_width = int(final_height * img_aspect_ratio)
                # Ensure width is divisible by 16 for proper VAE encoding
                final_width = 16 * (calculated_width // 16)
                # Ensure minimum width
                if final_width < 16:
                    final_width = 16

            # Resize image to calculated dimensions
            resized_image = image.resize((final_width, final_height), Image.Resampling.LANCZOS)
            processed_images.append(resized_image)
            total_width += final_width

        # Step 4: Concatenate images horizontally
        concatenated_image = Image.new("RGB", (total_width, final_height))
        x_offset = 0
        for img in processed_images:
            concatenated_image.paste(img, (x_offset, 0))
            x_offset += img.width

        # Save the concatenated image
        image_dto = context.images.save(image=concatenated_image)
        return ImageOutput.build(image_dto)
