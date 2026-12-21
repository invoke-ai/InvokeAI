"""MiniMax-H3-Image starter models."""

from invokeai.backend.model_manager.starter_models.minimax_h3 import minimax_h3_int8_text_encoder
from invokeai.backend.model_manager.starter_models.types import StarterModel
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
)

_LICENSE_NOTE = (
    "NOTE: This model is distributed under the MiniMax-H3-Image Community License, which forbids its use in "
    "certain territories and requires MiniMax's written authorization above USD 1M annual revenue or for hosted "
    "services. Please see https://huggingface.co/MiniMaxAI/MiniMax-H3-Image for details."
)

# The repo's own transformer/ and vae/ are legacy remote-code copies; only the *_diffusers folders the modular index
# names are downloaded.
minimax_h3_image_components = StarterModel(
    source_urls=["https://huggingface.co/MiniMaxAI/MiniMax-H3-Image"],
    name="MiniMax-H3-Image Components",
    base=BaseModelType.MiniMaxH3Image,
    source="MiniMaxAI/MiniMax-H3-Image::modular_model_index.json+transformer_diffusers/config.json+vae_diffusers"
    "+scheduler+tokenizer+processor",
    description="MiniMax-H3-Image shared components: VAE, tokenizer and processor, without transformer or "
    "text-encoder weights (~2.4 GB). Pair with the MiniMax-H3-Image single-file transformer and the MiniMax H3 "
    f"text encoder. {_LICENSE_NOTE}",
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
)

minimax_h3_image_int8_transformer = StarterModel(
    source_urls=["https://huggingface.co/Comfy-Org/MiniMax-H3-Image"],
    name="MiniMax-H3-Image Transformer (int8, pruned)",
    base=BaseModelType.MiniMaxH3Image,
    source="Comfy-Org/MiniMax-H3-Image::diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors",
    description="MiniMax-H3-Image text-to-image and editing with up to 16 reference images, distilled to 6 steps. "
    "AdaLN-pruned int8 single-file transformer (~21 GB); select it in the MiniMax-H3-Image Model Loader. Total "
    f"size with dependencies: ~50 GB. {_LICENSE_NOTE}",
    type=ModelType.Main,
    format=ModelFormat.Checkpoint,
    dependencies=[minimax_h3_image_components, minimax_h3_int8_text_encoder],
)

minimax_h3_image_diffusers = StarterModel(
    source_urls=["https://huggingface.co/MiniMaxAI/MiniMax-H3-Image"],
    name="MiniMax-H3-Image (Diffusers, bf16)",
    base=BaseModelType.MiniMaxH3Image,
    source="MiniMaxAI/MiniMax-H3-Image::modular_model_index.json+transformer_diffusers+vae_diffusers+scheduler"
    "+tokenizer+processor",
    description="MiniMax-H3-Image at full bf16 precision (~69 GB, without the text encoder): the reference "
    "weights, for systems with ample RAM. Text-to-image and editing with up to 16 reference images, distilled to "
    f"6 steps. Total size with dependencies: ~96 GB. {_LICENSE_NOTE}",
    type=ModelType.Main,
    format=ModelFormat.Diffusers,
    dependencies=[minimax_h3_int8_text_encoder],
)
