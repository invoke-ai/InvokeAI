from pathlib import Path
from typing import Literal, cast

import cv2
import numpy as np
import torch
from PIL import Image
from pydantic import ConfigDict

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation
from invokeai.app.invocations.fields import ImageField, InputField, WithBoard, WithMetadata
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.model_load.checkpoint import load_torch_checkpoint
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.image_util.basicsr.rrdbnet_arch import RRDBNet
from invokeai.backend.image_util.realesrgan.realesrgan import RealESRGAN

# TODO: Populate this from disk?
ESRGAN_MODELS = Literal[
    "RealESRGAN_x4plus.pth",
    "RealESRGAN_x4plus_anime_6B.pth",
    "ESRGAN_SRx4_DF2KOST_official-ff704c30.pth",
    "RealESRGAN_x2plus.pth",
]

ESRGAN_MODEL_URLS: dict[str, str] = {
    "RealESRGAN_x4plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
    "RealESRGAN_x4plus_anime_6B.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
    "ESRGAN_SRx4_DF2KOST_official-ff704c30.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/ESRGAN_SRx4_DF2KOST_official-ff704c30.pth",
    "RealESRGAN_x2plus.pth": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
}


@invocation("esrgan", title="Upscale (RealESRGAN)", tags=["esrgan", "upscale"], category="upscale", version="1.3.2")
class ESRGANInvocation(BaseInvocation, WithMetadata, WithBoard):
    """Upscales an image using RealESRGAN."""

    image: ImageField = InputField(description="The input image")
    model_name: ESRGAN_MODELS = InputField(default="RealESRGAN_x4plus.pth", description="The Real-ESRGAN model to use")
    tile_size: int = InputField(
        default=400, ge=0, description="Tile size for tiled ESRGAN upscaling (0=tiling disabled)"
    )

    model_config = ConfigDict(protected_namespaces=())

    def invoke(self, context: InvocationContext) -> ImageOutput:
        image = context.images.get_pil(self.image.image_name)

        if self.model_name not in ESRGAN_MODEL_URLS:
            msg = f"Invalid RealESRGAN model: {self.model_name}"
            context.logger.error(msg)
            raise ValueError(msg)

        def load_network(checkpoint: Path) -> RRDBNet:
            weights = load_torch_checkpoint(checkpoint, context.config.get(), context.logger.warning)
            with torch.device("cpu"):
                model = RRDBNet(
                    num_in_ch=3,
                    num_out_ch=3,
                    num_block=6 if self.model_name == "RealESRGAN_x4plus_anime_6B.pth" else 23,
                    scale=2 if self.model_name == "RealESRGAN_x2plus.pth" else 4,
                )
            model.load_state_dict(weights["params_ema" if "params_ema" in weights else "params"], strict=True)
            return model.eval()

        path = context.models.download_and_cache_model(source=ESRGAN_MODEL_URLS[self.model_name])
        loaded = context.models.load_local_model(
            path,
            loader=load_network,
            part_of=(str(path), "rrdbnet"),
            # The published FP32 checkpoint and the network coexist until load_state_dict finishes.
            estimate_host_bytes=lambda checkpoint: 2 * checkpoint.stat().st_size,
        )

        # Real-ESRGAN uses cv2 internally, and cv2 uses BGR vs RGB for PIL.
        cv2_image = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)
        with loaded.model_on_device() as (_, model):
            upscaled_image = RealESRGAN(
                model=cast(RRDBNet, model), device=loaded.compute_device, tile=self.tile_size
            ).upscale(cv2_image)

        pil_image = Image.fromarray(cv2.cvtColor(upscaled_image, cv2.COLOR_BGR2RGB)).convert("RGBA")
        image_dto = context.images.save(image=pil_image)

        return ImageOutput.build(image_dto)
