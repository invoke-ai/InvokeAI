from typing import Optional

import torch

from invokeai.app.invocations.baseinvocation import (
    BaseInvocation,
    BaseInvocationOutput,
    invocation,
    invocation_output,
)
from invokeai.app.invocations.constants import LATENT_SCALE_FACTOR
from invokeai.app.invocations.fields import (
    AnimaConditioningField,
    BoundingBoxField,
    CogView4ConditioningField,
    ColorField,
    ConditioningField,
    DenoiseMaskField,
    ErnieImageConditioningField,
    FieldDescriptions,
    Flux3ConditioningField,
    FluxConditioningField,
    Ideogram4ConditioningField,
    Ideogram46ConditioningField,
    ImageField,
    Input,
    InputField,
    Krea2ConditioningField,
    Krea2StyleReferenceField,
    LatentsField,
    MiniMaxH3ConditioningField,
    MiniMaxH3ImageConditioningField,
    MossImageConditioningField,
    OutputField,
    QwenImage21ConditioningField,
    QwenImageConditioningField,
    SD3ConditioningField,
    TensorField,
    UIComponent,
    VideoField,
    WanConditioningField,
    WanRefImageConditioningField,
    ZImageConditioningField,
)
from invokeai.app.services.images.images_common import ImageDTO
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.app.services.videos.videos_common import VideoDTO

"""
Primitives: Boolean, Integer, Float, String, Image, Latents, Conditioning, Color
- primitive nodes
- primitive outputs
- primitive collection outputs
"""

# region Boolean


@invocation_output("boolean_output")
class BooleanOutput(BaseInvocationOutput):
    """Base class for nodes that output a single boolean"""

    value: bool = OutputField(description="The output boolean")


@invocation_output("boolean_collection_output")
class BooleanCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of booleans"""

    collection: list[bool] = OutputField(
        description="The output boolean collection",
    )


@invocation(
    "boolean", title="Boolean Primitive", tags=["primitives", "boolean"], category="primitives", version="1.0.1"
)
class BooleanInvocation(BaseInvocation):
    """A boolean primitive value"""

    value: bool = InputField(default=False, description="The boolean value")

    def invoke(self, context: InvocationContext) -> BooleanOutput:
        return BooleanOutput(value=self.value)


@invocation(
    "boolean_collection",
    title="Boolean Collection Primitive",
    tags=["primitives", "boolean", "collection"],
    category="primitives",
    version="1.0.2",
)
class BooleanCollectionInvocation(BaseInvocation):
    """A collection of boolean primitive values"""

    collection: list[bool] = InputField(default=[], description="The collection of boolean values")

    def invoke(self, context: InvocationContext) -> BooleanCollectionOutput:
        return BooleanCollectionOutput(collection=self.collection)


# endregion

# region Integer


@invocation_output("integer_output")
class IntegerOutput(BaseInvocationOutput):
    """Base class for nodes that output a single integer"""

    value: int = OutputField(description="The output integer")


@invocation_output("integer_collection_output")
class IntegerCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of integers"""

    collection: list[int] = OutputField(
        description="The int collection",
    )


@invocation(
    "integer", title="Integer Primitive", tags=["primitives", "integer"], category="primitives", version="1.0.1"
)
class IntegerInvocation(BaseInvocation):
    """An integer primitive value"""

    value: int = InputField(default=0, description="The integer value")

    def invoke(self, context: InvocationContext) -> IntegerOutput:
        return IntegerOutput(value=self.value)


@invocation(
    "integer_collection",
    title="Integer Collection Primitive",
    tags=["primitives", "integer", "collection"],
    category="primitives",
    version="1.0.2",
)
class IntegerCollectionInvocation(BaseInvocation):
    """A collection of integer primitive values"""

    collection: list[int] = InputField(default=[], description="The collection of integer values")

    def invoke(self, context: InvocationContext) -> IntegerCollectionOutput:
        return IntegerCollectionOutput(collection=self.collection)


# endregion

# region Float


@invocation_output("float_output")
class FloatOutput(BaseInvocationOutput):
    """Base class for nodes that output a single float"""

    value: float = OutputField(description="The output float")


@invocation_output("float_collection_output")
class FloatCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of floats"""

    collection: list[float] = OutputField(
        description="The float collection",
    )


@invocation("float", title="Float Primitive", tags=["primitives", "float"], category="primitives", version="1.0.1")
class FloatInvocation(BaseInvocation):
    """A float primitive value"""

    value: float = InputField(default=0.0, description="The float value")

    def invoke(self, context: InvocationContext) -> FloatOutput:
        return FloatOutput(value=self.value)


@invocation(
    "float_collection",
    title="Float Collection Primitive",
    tags=["primitives", "float", "collection"],
    category="primitives",
    version="1.0.2",
)
class FloatCollectionInvocation(BaseInvocation):
    """A collection of float primitive values"""

    collection: list[float] = InputField(default=[], description="The collection of float values")

    def invoke(self, context: InvocationContext) -> FloatCollectionOutput:
        return FloatCollectionOutput(collection=self.collection)


# endregion

# region String


@invocation_output("string_output")
class StringOutput(BaseInvocationOutput):
    """Base class for nodes that output a single string"""

    value: str = OutputField(description="The output string")


@invocation_output("string_collection_output")
class StringCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of strings"""

    collection: list[str] = OutputField(
        description="The output strings",
    )


@invocation("string", title="String Primitive", tags=["primitives", "string"], category="primitives", version="1.0.1")
class StringInvocation(BaseInvocation):
    """A string primitive value"""

    value: str = InputField(default="", description="The string value", ui_component=UIComponent.Textarea)

    def invoke(self, context: InvocationContext) -> StringOutput:
        return StringOutput(value=self.value)


@invocation(
    "string_collection",
    title="String Collection Primitive",
    tags=["primitives", "string", "collection"],
    category="primitives",
    version="1.0.2",
)
class StringCollectionInvocation(BaseInvocation):
    """A collection of string primitive values"""

    collection: list[str] = InputField(default=[], description="The collection of string values")

    def invoke(self, context: InvocationContext) -> StringCollectionOutput:
        return StringCollectionOutput(collection=self.collection)


# endregion

# region Image


@invocation_output("image_output")
class ImageOutput(BaseInvocationOutput):
    """Base class for nodes that output a single image"""

    image: ImageField = OutputField(description="The output image")
    width: int = OutputField(description="The width of the image in pixels")
    height: int = OutputField(description="The height of the image in pixels")

    @classmethod
    def build(cls, image_dto: ImageDTO) -> "ImageOutput":
        return cls(
            image=ImageField(image_name=image_dto.image_name),
            width=image_dto.width,
            height=image_dto.height,
        )


@invocation_output("image_collection_output")
class ImageCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of images"""

    collection: list[ImageField] = OutputField(
        description="The output images",
    )


@invocation("image", title="Image Primitive", tags=["primitives", "image"], category="primitives", version="1.0.2")
class ImageInvocation(BaseInvocation):
    """An image primitive value"""

    image: ImageField = InputField(description="The image to load")

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image_dto = context.images.get_dto(self.image.image_name)

        return ImageOutput.build(image_dto=image_dto)


@invocation(
    "image_collection",
    title="Image Collection Primitive",
    tags=["primitives", "image", "collection"],
    category="primitives",
    version="1.0.2",
)
class ImageCollectionInvocation(BaseInvocation):
    """A collection of image primitive values"""

    collection: Optional[list[ImageField]] = InputField(
        default=None,
        description="An optional image collection to append to",
        input=Input.Connection,
        title="Collection",
        ui_order=0,
    )
    images: Optional[list[ImageField]] = InputField(
        default=None,
        description="The images to append to the collection",
        input=Input.Direct,
        title="Images",
        ui_order=1,
    )

    def invoke(self, context: InvocationContext) -> ImageCollectionOutput:
        return ImageCollectionOutput(collection=[*(self.collection or []), *(self.images or [])])


# endregion

# region DenoiseMask


@invocation_output("denoise_mask_output")
class DenoiseMaskOutput(BaseInvocationOutput):
    """Base class for nodes that output a single image"""

    denoise_mask: DenoiseMaskField = OutputField(description="Mask for denoise model run")

    @classmethod
    def build(
        cls, mask_name: str, masked_latents_name: Optional[str] = None, gradient: bool = False
    ) -> "DenoiseMaskOutput":
        return cls(
            denoise_mask=DenoiseMaskField(
                mask_name=mask_name, masked_latents_name=masked_latents_name, gradient=gradient
            ),
        )


# endregion

# region Latents


@invocation_output("latents_output")
class LatentsOutput(BaseInvocationOutput):
    """Base class for nodes that output a single latents tensor"""

    latents: LatentsField = OutputField(description=FieldDescriptions.latents)
    width: int = OutputField(description=FieldDescriptions.width)
    height: int = OutputField(description=FieldDescriptions.height)

    @classmethod
    def build(cls, latents_name: str, latents: torch.Tensor, seed: Optional[int] = None) -> "LatentsOutput":
        return cls(
            latents=LatentsField(latents_name=latents_name, seed=seed),
            width=latents.size()[3] * LATENT_SCALE_FACTOR,
            height=latents.size()[2] * LATENT_SCALE_FACTOR,
        )


@invocation_output("latents_collection_output")
class LatentsCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of latents tensors"""

    collection: list[LatentsField] = OutputField(
        description=FieldDescriptions.latents,
    )


@invocation(
    "latents", title="Latents Primitive", tags=["primitives", "latents"], category="primitives", version="1.0.2"
)
class LatentsInvocation(BaseInvocation):
    """A latents tensor primitive value"""

    latents: LatentsField = InputField(description="The latents tensor", input=Input.Connection)

    def invoke(self, context: InvocationContext) -> LatentsOutput:
        latents = context.tensors.load(self.latents.latents_name)

        return LatentsOutput.build(self.latents.latents_name, latents)


@invocation(
    "latents_collection",
    title="Latents Collection Primitive",
    tags=["primitives", "latents", "collection"],
    category="primitives",
    version="1.0.1",
)
class LatentsCollectionInvocation(BaseInvocation):
    """A collection of latents tensor primitive values"""

    collection: list[LatentsField] = InputField(
        description="The collection of latents tensors",
    )

    def invoke(self, context: InvocationContext) -> LatentsCollectionOutput:
        return LatentsCollectionOutput(collection=self.collection)


# endregion

# region Color


@invocation_output("color_output")
class ColorOutput(BaseInvocationOutput):
    """Base class for nodes that output a single color"""

    color: ColorField = OutputField(description="The output color")


@invocation_output("color_collection_output")
class ColorCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of colors"""

    collection: list[ColorField] = OutputField(
        description="The output colors",
    )


@invocation("color", title="Color Primitive", tags=["primitives", "color"], category="primitives", version="1.0.1")
class ColorInvocation(BaseInvocation):
    """A color primitive value"""

    color: ColorField = InputField(default=ColorField(r=0, g=0, b=0, a=255), description="The color value")

    def invoke(self, context: InvocationContext) -> ColorOutput:
        return ColorOutput(color=self.color)


# endregion


# region Conditioning


@invocation_output("mask_output")
class MaskOutput(BaseInvocationOutput):
    """A torch mask tensor."""

    # shape: [1, H, W], dtype: bool
    mask: TensorField = OutputField(description="The mask.")
    width: int = OutputField(description="The width of the mask in pixels.")
    height: int = OutputField(description="The height of the mask in pixels.")


@invocation_output("flux_conditioning_output")
class FluxConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a single conditioning tensor"""

    conditioning: FluxConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "FluxConditioningOutput":
        return cls(conditioning=FluxConditioningField(conditioning_name=conditioning_name))


@invocation_output("flux_conditioning_collection_output")
class FluxConditioningCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of conditioning tensors"""

    collection: list[FluxConditioningField] = OutputField(
        description="The output conditioning tensors",
    )


@invocation_output("sd3_conditioning_output")
class SD3ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a single SD3 conditioning tensor"""

    conditioning: SD3ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "SD3ConditioningOutput":
        return cls(conditioning=SD3ConditioningField(conditioning_name=conditioning_name))


@invocation_output("cogview4_conditioning_output")
class CogView4ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a CogView text conditioning tensor."""

    conditioning: CogView4ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "CogView4ConditioningOutput":
        return cls(conditioning=CogView4ConditioningField(conditioning_name=conditioning_name))


@invocation_output("z_image_conditioning_output")
class ZImageConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a Z-Image text conditioning tensor."""

    conditioning: ZImageConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "ZImageConditioningOutput":
        return cls(conditioning=ZImageConditioningField(conditioning_name=conditioning_name))


@invocation_output("ernie_image_conditioning_output")
class ErnieImageConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output an ERNIE-Image text conditioning tensor."""

    conditioning: ErnieImageConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "ErnieImageConditioningOutput":
        return cls(conditioning=ErnieImageConditioningField(conditioning_name=conditioning_name))


@invocation_output("ideogram4_conditioning_output")
class Ideogram4ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output an Ideogram 4 text conditioning tensor."""

    conditioning: Ideogram4ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "Ideogram4ConditioningOutput":
        return cls(conditioning=Ideogram4ConditioningField(conditioning_name=conditioning_name))


@invocation_output("ideogram46_conditioning_output")
class Ideogram46ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output an Ideogram 4.6 text conditioning tensor."""

    conditioning: Ideogram46ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "Ideogram46ConditioningOutput":
        return cls(conditioning=Ideogram46ConditioningField(conditioning_name=conditioning_name))


@invocation_output("qwen_image_conditioning_output")
class QwenImageConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a Qwen Image Edit conditioning tensor."""

    conditioning: QwenImageConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "QwenImageConditioningOutput":
        return cls(conditioning=QwenImageConditioningField(conditioning_name=conditioning_name))


@invocation_output("krea2_conditioning_output")
class Krea2ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a Krea-2 conditioning tensor."""

    conditioning: Krea2ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str, mask: TensorField | None = None) -> "Krea2ConditioningOutput":
        return cls(conditioning=Krea2ConditioningField(conditioning_name=conditioning_name, mask=mask))


@invocation_output("qwen_image_2_1_conditioning_output")
class QwenImage21ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a Qwen-Image-2.1 conditioning tensor."""

    conditioning: QwenImage21ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "QwenImage21ConditioningOutput":
        return cls(conditioning=QwenImage21ConditioningField(conditioning_name=conditioning_name))


@invocation_output("flux3_conditioning_output")
class Flux3ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a FLUX.3 conditioning tensor."""

    conditioning: Flux3ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "Flux3ConditioningOutput":
        return cls(conditioning=Flux3ConditioningField(conditioning_name=conditioning_name))


@invocation_output("anima_conditioning_output")
class AnimaConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output an Anima text conditioning tensor."""

    conditioning: AnimaConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "AnimaConditioningOutput":
        return cls(conditioning=AnimaConditioningField(conditioning_name=conditioning_name))


@invocation_output("wan_conditioning_output")
class WanConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a Wan 2.2 text conditioning tensor."""

    conditioning: WanConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "WanConditioningOutput":
        return cls(conditioning=WanConditioningField(conditioning_name=conditioning_name))


@invocation_output("minimax_h3_conditioning_output")
class MiniMaxH3ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a MiniMax H3 conditioning tensor."""

    conditioning: MiniMaxH3ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "MiniMaxH3ConditioningOutput":
        return cls(conditioning=MiniMaxH3ConditioningField(conditioning_name=conditioning_name))


@invocation_output("minimax_h3_image_conditioning_output")
class MiniMaxH3ImageConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a MiniMax-H3-Image conditioning tensor."""

    conditioning: MiniMaxH3ImageConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "MiniMaxH3ImageConditioningOutput":
        return cls(conditioning=MiniMaxH3ImageConditioningField(conditioning_name=conditioning_name))


@invocation_output("moss_image_conditioning_output")
class MossImageConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a MOSS-Image conditioning tensor."""

    conditioning: MossImageConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "MossImageConditioningOutput":
        return cls(conditioning=MossImageConditioningField(conditioning_name=conditioning_name))


@invocation_output("wan_ref_image_output")
class WanRefImageOutput(BaseInvocationOutput):
    """Output of a Wan 2.2 reference-image VAE-encoder."""

    ref_image: WanRefImageConditioningField = OutputField(
        description="VAE-latent reference-image conditioning for Wan 2.2 I2V.",
        title="Reference Image",
    )

    @classmethod
    def build(
        cls,
        condition_tensor_name: str,
        width: int,
        height: int,
        num_frames: int = 1,
    ) -> "WanRefImageOutput":
        return cls(
            ref_image=WanRefImageConditioningField(
                condition_tensor_name=condition_tensor_name,
                width=width,
                height=height,
                num_frames=num_frames,
            )
        )


@invocation_output("krea2_style_reference_output")
class Krea2StyleReferenceOutput(BaseInvocationOutput):
    """Output of a Krea-2 style-reference encoder."""

    style_reference: Krea2StyleReferenceField = OutputField(
        description="Style-reference conditioning for Krea-2.",
        title="Style Reference",
    )

    @classmethod
    def build(cls, style_reference: Krea2StyleReferenceField) -> "Krea2StyleReferenceOutput":
        return cls(style_reference=style_reference)


@invocation_output("conditioning_output")
class ConditioningOutput(BaseInvocationOutput):
    """Base class for nodes that output a single conditioning tensor"""

    conditioning: ConditioningField = OutputField(description=FieldDescriptions.cond)

    @classmethod
    def build(cls, conditioning_name: str) -> "ConditioningOutput":
        return cls(conditioning=ConditioningField(conditioning_name=conditioning_name))


@invocation_output("video_output")
class VideoOutput(BaseInvocationOutput):
    """Output of a node that produces a video file (e.g. Wan 2.2 latents-to-video)."""

    video: VideoField = OutputField(description="The output video")
    width: int = OutputField(description="The width of the video in pixels")
    height: int = OutputField(description="The height of the video in pixels")
    num_frames: int = OutputField(description="The number of frames in the video")
    fps: float = OutputField(description="The frames-per-second of the video")
    duration: float = OutputField(description="The duration of the video in seconds")

    @classmethod
    def build(cls, video_dto: VideoDTO, num_frames: Optional[int] = None) -> "VideoOutput":
        # Frame count isn't stored on the DTO; derive it from duration * fps when fps is known.
        fps = video_dto.fps or 0.0
        if num_frames is None:
            num_frames = int(round(video_dto.duration * fps)) if fps > 0 else 0
        return cls(
            video=VideoField(video_name=video_dto.video_name),
            width=video_dto.width,
            height=video_dto.height,
            num_frames=num_frames,
            fps=fps,
            duration=video_dto.duration,
        )


@invocation(
    "video",
    title="Video Primitive",
    tags=["primitives", "video"],
    category="primitives",
    version="1.0.0",
)
class VideoInvocation(BaseInvocation):
    """A video primitive value. Drop a video onto the field to make it available as an input
    to downstream nodes (e.g. Frame from Video, Concatenate Videos)."""

    video: VideoField = InputField(description="The video to load")

    # Return annotation is a real class (not a forward-ref string) because a previous
    # `from __future__ import annotations` left wan_l2v with a stringified annotation
    # and crashed the output-class registry on startup (commit cac366229a).
    def invoke(self, context: InvocationContext) -> VideoOutput:
        from invokeai.app.util.video_thumbnails import decoder_frame_count

        video_dto = context.videos.get_dto(self.video.video_name)
        num_frames = decoder_frame_count(context.videos.get_path(self.video.video_name))
        return VideoOutput.build(video_dto=video_dto, num_frames=num_frames)


@invocation_output("conditioning_collection_output")
class ConditioningCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of conditioning tensors"""

    collection: list[ConditioningField] = OutputField(
        description="The output conditioning tensors",
    )


@invocation(
    "conditioning",
    title="Conditioning Primitive",
    tags=["primitives", "conditioning"],
    category="primitives",
    version="1.0.1",
)
class ConditioningInvocation(BaseInvocation):
    """A conditioning tensor primitive value"""

    conditioning: ConditioningField = InputField(description=FieldDescriptions.cond, input=Input.Connection)

    def invoke(self, context: InvocationContext) -> ConditioningOutput:
        return ConditioningOutput(conditioning=self.conditioning)


@invocation(
    "conditioning_collection",
    title="Conditioning Collection Primitive",
    tags=["primitives", "conditioning", "collection"],
    category="primitives",
    version="1.0.2",
)
class ConditioningCollectionInvocation(BaseInvocation):
    """A collection of conditioning tensor primitive values"""

    collection: list[ConditioningField] = InputField(
        default=[],
        description="The collection of conditioning tensors",
    )

    def invoke(self, context: InvocationContext) -> ConditioningCollectionOutput:
        return ConditioningCollectionOutput(collection=self.collection)


# endregion

# region BoundingBox


@invocation_output("bounding_box_output")
class BoundingBoxOutput(BaseInvocationOutput):
    """Base class for nodes that output a single bounding box"""

    bounding_box: BoundingBoxField = OutputField(description="The output bounding box.")


@invocation_output("bounding_box_collection_output")
class BoundingBoxCollectionOutput(BaseInvocationOutput):
    """Base class for nodes that output a collection of bounding boxes"""

    collection: list[BoundingBoxField] = OutputField(description="The output bounding boxes.", title="Bounding Boxes")


@invocation(
    "bounding_box",
    title="Bounding Box",
    tags=["primitives", "segmentation", "collection", "bounding box"],
    category="primitives",
    version="1.0.0",
)
class BoundingBoxInvocation(BaseInvocation):
    """Create a bounding box manually by supplying box coordinates"""

    x_min: int = InputField(default=0, description="x-coordinate of the bounding box's top left vertex")
    y_min: int = InputField(default=0, description="y-coordinate of the bounding box's top left vertex")
    x_max: int = InputField(default=0, description="x-coordinate of the bounding box's bottom right vertex")
    y_max: int = InputField(default=0, description="y-coordinate of the bounding box's bottom right vertex")

    def invoke(self, context: InvocationContext) -> BoundingBoxOutput:
        bounding_box = BoundingBoxField(x_min=self.x_min, y_min=self.y_min, x_max=self.x_max, y_max=self.y_max)
        return BoundingBoxOutput(bounding_box=bounding_box)


# endregion
