"""Ideogram 4.6 dev starter models."""

from invokeai.backend.model_manager.starter_models.common import qwen3_vl_encoder_8b
from invokeai.backend.model_manager.starter_models.flux2 import flux2_vae
from invokeai.backend.model_manager.starter_models.types import StarterModel
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType

# region Ideogram 4.6 dev
# The three diffusers repositories are self-contained pipelines (transformer, Qwen3-VL 8B encoder with its tokenizer, and
# the VAE in one folder), so they need no dependencies. They are gated: the Ideogram 4.6 license (non-commercial, or commercial use below US$1M annual
# revenue) has to be accepted on the HuggingFace model page and a token configured before the download succeeds. The sources name the pipeline's folders: each repository also holds a `magic_prompt_lora/` (1.56 GiB) that
# nothing here uses. The nf4 and fp8 transformers are stored in Ideogram's original layout, which the loader converts.
ideogram_4_6_bf16 = StarterModel(
    source_urls=["https://huggingface.co/ideogram-ai/Ideogram-4.6-dev"],
    name="Ideogram 4.6 dev",
    base=BaseModelType.Ideogram46,
    source="ideogram-ai/Ideogram-4.6-dev::model_index.json+scheduler+text_encoder+tokenizer+transformer+vae",
    description="Ideogram 4.6 dev in bf16 Diffusers format: text-to-image and reference-image editing in 12 steps, "
    "without guidance. License (non-commercial, or commercial under US$1M annual revenue): accept it on HuggingFace first. ~33GB",
    type=ModelType.Main,
)

ideogram_4_6_fp8 = StarterModel(
    source_urls=["https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8"],
    name="Ideogram 4.6 dev (fp8)",
    base=BaseModelType.Ideogram46,
    source="ideogram-ai/Ideogram-4.6-dev-fp8::model_index.json+scheduler+text_encoder+tokenizer+transformer+vae",
    description="Ideogram 4.6 dev with its transformer and text encoder in weight-only fp8 (runs on any device). "
    "License (non-commercial, or commercial under US$1M annual revenue): accept it on HuggingFace first. ~17GB",
    type=ModelType.Main,
)

ideogram_4_6_nf4 = StarterModel(
    source_urls=["https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4"],
    name="Ideogram 4.6 dev (nf4)",
    base=BaseModelType.Ideogram46,
    source="ideogram-ai/Ideogram-4.6-dev-nf4::model_index.json+scheduler+text_encoder+tokenizer+transformer+vae",
    description="Ideogram 4.6 dev with its transformer and text encoder in bitsandbytes nf4 (NVIDIA and AMD GPUs, not macOS), the "
    "smallest build. License (non-commercial, or commercial under US$1M annual revenue): accept it on HuggingFace first. ~11GB",
    type=ModelType.Main,
)

# The ComfyUI repackage holds the transformer alone; the encoder and VAE install as dependencies.
ideogram_4_6_single_file = StarterModel(
    source_urls=["https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy"],
    name="Ideogram 4.6 dev (single file, bf16)",
    base=BaseModelType.Ideogram46,
    source="https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/resolve/main/diffusion_models/ideogram_4.6_bf16.safetensors",
    description="Ideogram 4.6 dev transformer from the ComfyUI repackage in bf16, with the Qwen3-VL 8B encoder and the "
    "VAE installed alongside. License (non-commercial, or commercial under US$1M annual revenue): accept it on HuggingFace first. ~27GB total",
    type=ModelType.Main,
    format=ModelFormat.Checkpoint,
    dependencies=[qwen3_vl_encoder_8b, flux2_vae],
)

ideogram_4_6_int8 = StarterModel(
    source_urls=["https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy"],
    name="Ideogram 4.6 dev (single file, int8)",
    base=BaseModelType.Ideogram46,
    source="https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy/resolve/main/diffusion_models/ideogram_4.6_int8_convrot.safetensors",
    description="Ideogram 4.6 dev transformer from the ComfyUI repackage in int8_tensorwise: it stays at its download "
    "size in memory on every device, because the weights are dequantized per forward. Installs the Qwen3-VL 8B encoder "
    "and the VAE with it. License (non-commercial, or commercial under US$1M annual revenue): accept it on HuggingFace first. ~19GB total",
    type=ModelType.Main,
    format=ModelFormat.Checkpoint,
    dependencies=[qwen3_vl_encoder_8b, flux2_vae],
)
# endregion
