"""SenseNova starter models."""

from invokeai.backend.model_manager.starter_models.types import StarterModel
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType

sensenova_u16_8b_mot = StarterModel(
    source_urls=["https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT"],
    name="SenseNova-U1.6-8B-MoT (BF16)",
    base=BaseModelType.SenseNova,
    source="sensenova/SenseNova-U1.6-8B-MoT",
    description=(
        "SenseNova-U1.6-8B-MoT in BF16. Generates images directly in RGB without a separate VAE "
        "or text encoder. Supports text-to-image, reference image editing, native self-correction "
        "and native generation-expert LoRAs. "
        "Defaults to 50 steps, CFG 4 and timestep shift 3. "
        "Recommended: 24GB VRAM and 64GB system RAM. "
        "Partial model loading is supported. Apache-2.0. ~35GB"
    ),
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
)


sensenova_u16_lora_4step = StarterModel(
    source_urls=["https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs"],
    name="SenseNova U1.6 LoRA (4-step)",
    base=BaseModelType.SenseNova,
    source="https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs/resolve/main/"
    "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0.safetensors",
    description=(
        "Official acceleration LoRA for SenseNova-U1.6-8B-MoT. "
        "Enables generation in 4 denoising steps. "
        "Recommended settings: Steps=4, CFG=1, LoRA strength=1. "
        "Requires the SenseNova-U1.6-8B-MoT base model. ~777 MiB"
    ),
    type=ModelType.LoRA,
    format=ModelFormat.LyCORIS,
)


sensenova_u16_lora_8step = StarterModel(
    source_urls=["https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs"],
    name="SenseNova U1.6 LoRA (8-step)",
    base=BaseModelType.SenseNova,
    source="https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT-LoRAs/resolve/main/"
    "SenseNova-U1.6-8B-MoT-LoRA-8step-v1.0.safetensors",
    description=(
        "Official acceleration LoRA for SenseNova-U1.6-8B-MoT. "
        "Enables generation in 8 denoising steps. "
        "Recommended settings: Steps=8, CFG=1, LoRA strength=1. "
        "Requires the SenseNova-U1.6-8B-MoT base model. ~777 MiB"
    ),
    type=ModelType.LoRA,
    format=ModelFormat.LyCORIS,
)
