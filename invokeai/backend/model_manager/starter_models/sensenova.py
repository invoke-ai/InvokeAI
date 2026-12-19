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
        "or text encoder. Supports text-to-image generation in InvokeAI. "
        "Defaults to 50 steps, CFG 4 and timestep shift 3. "
        "Recommended: 24GB VRAM and 64GB system RAM. "
        "Partial model loading is supported. Apache-2.0. ~35GB"
    ),
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
)
