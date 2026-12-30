"""The clip or picture an LTX-2 IC-LoRA works from, encoded for the denoise."""

import numpy as np
import torch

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
    LTX2ReferenceConditioningField,
    OutputField,
    VideoField,
)
from invokeai.app.invocations.model import LTX2TransformerField, VAEField
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.ltx2.clip_frames import encode_canvas_clip, read_canvas_frames
from invokeai.backend.ltx2.constants import (
    LTX2_CANVAS_MULTIPLE,
    LTX2_DEFAULT_NUM_FRAMES,
    LTX2_DEFAULT_TEMPORAL_TILE,
    LTX2_DEFAULT_TILE_SIZE,
    LTX2_FRAME_MODULUS,
    LTX2_IMAGE_CRF,
    LTX2_NUM_FRAMES_MAX,
)
from invokeai.backend.ltx2.image_conditioning import fit_to_canvas, recompress_h264
from invokeai.backend.ltx2.packing import snap_num_frames_down, validate_num_frames
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType
from invokeai.backend.patches.lora_conversions.ltx2_lora_constants import read_reference_downscale_factor
from invokeai.backend.util.vae_working_memory import estimate_vae_working_memory_ltx2


@invocation_output("ltx2_reference_conditioning_output")
class LTX2ReferenceConditioningOutput(BaseInvocationOutput):
    """An encoded reference, and the frame count it gives the generation."""

    reference_conditioning: LTX2ReferenceConditioningField = OutputField(
        description=FieldDescriptions.ltx2_reference_conditioning, title="Reference Conditioning"
    )
    num_frames: int = OutputField(
        description="Frames the reference covers. A clip shorter than the frames asked for ends the generation "
        "with it when this is wired into Denoise."
    )


@invocation(
    "ltx2_reference_conditioning",
    title="Reference Conditioning - LTX-2",
    tags=["ltx", "ltx2", "video", "ic-lora", "reference", "conditioning"],
    category="conditioning",
    version="1.0.0",
    classification=Classification.Prototype,
)
class LTX2ReferenceConditioningInvocation(BaseInvocation):
    """Encodes the clip or picture an LTX-2 IC-LoRA works from.

    An IC-LoRA (in-context LoRA) turns one clip into another: day into night, a street into the same street without
    people. The model reads the reference beside the clip it generates, frame for frame, so generate at the
    reference's own frame rate. Some IC-LoRAs read a still picture instead, such as a sheet of characters and
    props; an image is held for the whole length.

    Wire the transformer from the Apply LoRA node: the IC-LoRA's file says how large its reference has to be.
    """

    transformer: LTX2TransformerField = InputField(
        description="The transformer with the IC-LoRA applied.", input=Input.Connection, title="Transformer"
    )
    vae: VAEField = InputField(description=FieldDescriptions.vae, input=Input.Connection, title="Video VAE")
    video: VideoField | None = InputField(
        default=None, description="The clip to work from, read from its first frame. Give a clip or an image."
    )
    image: ImageField | None = InputField(
        default=None, description="A picture to work from, held for the whole length. Give a clip or an image."
    )
    width: int = InputField(
        default=1248, gt=0, multiple_of=LTX2_CANVAS_MULTIPLE, description="Canvas width (must match Denoise)."
    )
    height: int = InputField(
        default=704, gt=0, multiple_of=LTX2_CANVAS_MULTIPLE, description="Canvas height (must match Denoise)."
    )
    num_frames: int = InputField(
        default=LTX2_DEFAULT_NUM_FRAMES,
        gt=0,
        le=LTX2_NUM_FRAMES_MAX,
        description="Frames to generate, 8n + 1. A longer clip is read up to here, a shorter one to its end.",
    )
    tile_size: int = InputField(
        default=LTX2_DEFAULT_TILE_SIZE,
        ge=64,
        description="Spatial encode tile, in source pixels. Smaller tiles need less VRAM and take longer.",
    )
    temporal_tile: int = InputField(
        default=LTX2_DEFAULT_TEMPORAL_TILE,
        ge=8,
        description="Temporal encode tile, in source frames. Smaller tiles need less VRAM and take longer.",
    )

    def _resolve_downscale_factor(self, context: InvocationContext) -> int:
        """The reference scale the applied IC-LoRA was trained at, from its file's header."""
        if not self.transformer.loras:
            raise ValueError(
                "Reference Conditioning - LTX-2 needs an IC-LoRA: the model does not read a reference without one. "
                "Wire its transformer from the Apply LoRA node, not from the model loader."
            )

        factors: dict[int, str] = {}
        for lora in self.transformer.loras:
            config = context.models.get_config(lora.lora)
            metadata = ModelOnDisk(context.models.get_absolute_path(config)).metadata()
            factor = read_reference_downscale_factor(metadata, config.name)
            # A LoRA that takes no reference says nothing about its size, and contradicts no IC-LoRA beside it.
            if factor is not None:
                factors[factor] = config.name
        if len(factors) > 1:
            named = ", ".join(f"'{name}' at 1/{factor}" for factor, name in factors.items())
            raise ValueError(f"These IC-LoRAs read references of different sizes and cannot share one: {named}.")
        if not factors:
            context.logger.warning(
                "No LoRA applied to this LTX-2 transformer says in its file that it reads a reference. If none of "
                "them is an IC-LoRA, the result will not follow the reference. Encoding it at the canvas size."
            )
        return next(iter(factors), 1)

    def _read_frames(self, context: InvocationContext, width: int, height: int) -> list[np.ndarray]:
        if self.image is not None:
            image = context.images.get_pil(self.image.image_name)
            # Re-compressed as Image Conditioning does it: every picture the model was trained on came out of a codec.
            still = np.asarray(fit_to_canvas(recompress_h264(image, LTX2_IMAGE_CRF), height, width), dtype=np.uint8)
            return [still] * self.num_frames

        assert self.video is not None
        context.util.signal_progress("Reading the LTX-2 reference clip")
        frames, _ = read_canvas_frames(
            context.videos.get_path(self.video.video_name),
            width=width,
            height=height,
            cap=self.num_frames,
            is_canceled=context.util.is_canceled,
            on_progress=lambda read: context.util.signal_progress(f"Reading the LTX-2 reference clip ({read} frames)"),
        )
        if len(frames) < 1 + LTX2_FRAME_MODULUS:
            raise ValueError(
                f"'{self.video.video_name}' decoded to {len(frames)} frame(s), which is under one frame group. "
                f"A reference clip needs at least {1 + LTX2_FRAME_MODULUS}."
            )
        del frames[snap_num_frames_down(len(frames)) :]
        return frames

    @torch.no_grad()
    def invoke(self, context: InvocationContext) -> LTX2ReferenceConditioningOutput:
        if (self.video is None) == (self.image is None):
            raise ValueError("Reference Conditioning - LTX-2 takes either a video or an image.")
        validate_num_frames(self.num_frames)

        factor = self._resolve_downscale_factor(context)
        multiple = LTX2_CANVAS_MULTIPLE * factor
        if self.width % multiple or self.height % multiple:
            raise ValueError(
                f"This IC-LoRA reads its reference at 1/{factor} of the canvas, so width and height must be "
                f"multiples of {multiple}; got {self.width}x{self.height}."
            )
        width, height = self.width // factor, self.height // factor

        vae_info = context.models.load(self.vae.vae)
        if vae_info.config.base is not BaseModelType.LTX2:
            raise ValueError(f"Expected an LTX-2 video VAE; got a {vae_info.config.base.value} one.")

        frames = self._read_frames(context, width, height)
        num_frames = len(frames)

        working_memory = estimate_vae_working_memory_ltx2(
            "encode",
            vae_info.model,
            pixel_height=height,
            pixel_width=width,
            pixel_frames=num_frames,
            tile_size=self.tile_size,
            temporal_tile=self.temporal_tile,
            tiled=True,
        )
        context.util.signal_progress("Encoding the LTX-2 reference")
        with vae_info.model_on_device(working_mem_bytes=working_memory) as (_, vae):
            latents = encode_canvas_clip(
                vae,
                frames,
                tile_size=self.tile_size,
                temporal_tile=self.temporal_tile,
                is_canceled=context.util.is_canceled,
            )

        return LTX2ReferenceConditioningOutput(
            reference_conditioning=LTX2ReferenceConditioningField(
                latents_name=context.tensors.save(tensor=latents.cpu()),
                width=self.width,
                height=self.height,
                num_frames=num_frames,
                fps=context.videos.get_dto(self.video.video_name).fps if self.video is not None else None,
                downscale_factor=factor,
            ),
            num_frames=num_frames,
        )
