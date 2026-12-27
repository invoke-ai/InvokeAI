"""Z-Image starter models."""

from invokeai.backend.model_manager.starter_models.common import (
    z_image_qwen3_encoder_fp4,
    z_image_qwen3_encoder_quantized,
)
from invokeai.backend.model_manager.starter_models.flux import flux_vae
from invokeai.backend.model_manager.starter_models.types import StarterModel
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
)

z_image_turbo = StarterModel(
    source_urls=["https://huggingface.co/Tongyi-MAI/Z-Image-Turbo"],
    name="Z-Image Turbo",
    base=BaseModelType.ZImage,
    source="Tongyi-MAI/Z-Image-Turbo",
    description="Z-Image Turbo - fast 6B parameter text-to-image model with 8 inference steps. Supports bilingual prompts (English & Chinese). ~33GB",
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
)

z_image_turbo_quantized = StarterModel(
    source_urls=["https://huggingface.co/leejet/Z-Image-Turbo-GGUF"],
    name="Z-Image Turbo (quantized)",
    base=BaseModelType.ZImage,
    source="https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q4_K.gguf",
    description="Z-Image Turbo quantized to GGUF Q4_K format. Requires standalone Qwen3 text encoder and Flux VAE. ~4GB",
    type=ModelType.Main,
    format=ModelFormat.GGUFQuantized,
    dependencies=[z_image_qwen3_encoder_quantized, flux_vae],
)

z_image_turbo_q8 = StarterModel(
    source_urls=["https://huggingface.co/leejet/Z-Image-Turbo-GGUF"],
    name="Z-Image Turbo (Q8)",
    base=BaseModelType.ZImage,
    source="https://huggingface.co/leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q8_0.gguf",
    description="Z-Image Turbo quantized to GGUF Q8_0 format. Higher quality, larger size. Requires standalone Qwen3 text encoder and Flux VAE. ~6.6GB",
    type=ModelType.Main,
    format=ModelFormat.GGUFQuantized,
    dependencies=[z_image_qwen3_encoder_quantized, flux_vae],
)

z_image_turbo_nvfp4 = StarterModel(
    source_urls=["https://huggingface.co/Comfy-Org/z_image_turbo"],
    name="Z-Image Turbo (NVFP4)",
    base=BaseModelType.ZImage,
    source="https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/diffusion_models/z_image_turbo_nvfp4.safetensors",
    description="Z-Image Turbo in Comfy-Org's nvfp4 build. Its quantized layers stay packed, so it needs about a third of the full-precision transformer's memory. Requires standalone Qwen3 text encoder and Flux VAE. ~4.5GB",
    type=ModelType.Main,
    format=ModelFormat.Checkpoint,
    dependencies=[z_image_qwen3_encoder_fp4, flux_vae],
)

z_image_turbo_int8 = StarterModel(
    source_urls=["https://huggingface.co/Comfy-Org/Z-Image-Turbo"],
    name="Z-Image Turbo (int8)",
    base=BaseModelType.ZImage,
    source="https://huggingface.co/Comfy-Org/Z-Image-Turbo/resolve/6fc90a3b1b653e935a0d175e260736de25b84df5/split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
    description="Z-Image Turbo in Comfy-Org's int8_convrot build. Its int8 layers stay int8 on every supported GPU, "
    "about 6.2GB once loaded; int8 Compute can run them on NVIDIA int8 tensor cores. Requires standalone Qwen3 text "
    "encoder and Flux VAE. ~6.2GB",
    type=ModelType.Main,
    format=ModelFormat.Checkpoint,
    dependencies=[z_image_qwen3_encoder_fp4, flux_vae],
)

z_image_turbo_fp8 = StarterModel(
    source_urls=["https://huggingface.co/Kijai/Z-Image_comfy_fp8_scaled"],
    name="Z-Image Turbo (fp8)",
    base=BaseModelType.ZImage,
    source="https://huggingface.co/Kijai/Z-Image_comfy_fp8_scaled/resolve/952c72754beb38038a35c87a03a6da85d8232278/"
    "z-image-turbo_fp8_scaled_e4m3fn_KJ.safetensors",
    description="Z-Image Turbo in Kijai's scaled fp8 build, about half the size of the bf16 transformer. Default weight "
    "storage keeps its published fp8 layers as-is. Requires standalone Qwen3 text encoder and Flux VAE. ~6.2GB",
    type=ModelType.Main,
    format=ModelFormat.Checkpoint,
    dependencies=[z_image_qwen3_encoder_fp4, flux_vae],
)

z_image_turbo_sdnq = StarterModel(
    source_urls=["https://huggingface.co/Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32"],
    name="Z-Image Turbo (SDNQ uint4 + SVD)",
    base=BaseModelType.ZImage,
    source="Disty0/Z-Image-Turbo-SDNQ-uint4-svd-r32",
    description="Z-Image Turbo quantized via SDNQ to uint4 + SVD rank 32. Full self-contained "
    "ZImagePipeline (transformer + Qwen3 + VAE). ~5GB",
    type=ModelType.Main,
    format=ModelFormat.SDNQQuantized,
)

z_image_controlnet_union = StarterModel(
    source_urls=["https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1"],
    name="Z-Image ControlNet Union",
    base=BaseModelType.ZImage,
    source="https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1/resolve/main/Z-Image-Turbo-Fun-Controlnet-Union-2.1-8steps.safetensors",
    description="Unified ControlNet for Z-Image Turbo supporting Canny, HED, Depth, Pose and MLSD control images.",
    type=ModelType.ControlNet,
    format=ModelFormat.Checkpoint,
)

z_image_controlnet_tile = StarterModel(
    source_urls=["https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1"],
    name="Z-Image ControlNet Tile",
    base=BaseModelType.ZImage,
    source="https://huggingface.co/alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1/resolve/main/Z-Image-Turbo-Fun-Controlnet-Tile-2.1-8steps.safetensors",
    description="Dedicated Tile ControlNet for Z-Image Turbo. Useful for upscaling and adding detail. ~6.7GB",
    type=ModelType.ControlNet,
    format=ModelFormat.Checkpoint,
)
