# Z-Image LoRA prefix constants
# These prefixes are used for key mapping when applying LoRA patches to Z-Image models

# Prefix for Z-Image transformer (S3-DiT architecture) LoRA layers
Z_IMAGE_LORA_TRANSFORMER_PREFIX = "lora_transformer-"

# Prefix for Qwen3 text encoder LoRA layers
Z_IMAGE_LORA_QWEN3_PREFIX = "lora_qwen3-"

# Where Z-Image LoRAs keep the S3-DiT's blocks, dotted: ComfyUI, OneTrainer/diffusers and PEFT-wrapped.
Z_IMAGE_LORA_KEY_PREFIXES = (
    "diffusion_model.layers.",
    "diffusion_model.context_refiner.",
    "diffusion_model.noise_refiner.",
    "transformer.layers.",
    "base_model.model.transformer.layers.",
)
