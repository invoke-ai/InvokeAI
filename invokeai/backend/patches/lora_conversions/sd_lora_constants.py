"""Stable Diffusion 1, 2 and XL LoRA detection: the generic key spellings, and SDXL's UNet block structure."""

import re
from typing import Any

# Key prefixes and suffixes LoRA trainers write for the Stable Diffusion UNets and text encoders. They do not by
# themselves make a file a LoRA: some main models carry them, likely from a LoRA merged into them.
SD_LORA_KEY_PREFIXES = (
    "lora_te_",
    "lora_unet_",
    "lora_te1_",
    "lora_te2_",
    "lora_transformer_",
    # SimpleTuner's LyCORIS flattens the model's own module names behind this prefix (#10174).
    "lycoris_",
)
SD_LORA_KEY_SUFFIXES = (
    "to_k_lora.up.weight",
    "to_q_lora.down.weight",
    "lora_A.weight",
    "lora_B.weight",
    # LyCORIS LoKR suffixes
    "lokr_w1",
    "lokr_w2",
    # LyCORIS LoHA suffixes
    "hada_w1_a",
    "hada_w2_a",
)

# Matches an SDXL UNet attention key, capturing the transformer_blocks index.
#
# Anchored on the `lora_unet_` prefix because that is exactly the key set
# `convert_sdxl_keys_to_diffusers_format()` can convert at load time — keys outside it
# (e.g. diffusers/PEFT `unet.….lora_A.weight`) would be identified as SDXL here only to
# raise `ValueError: Unrecognized SDXL LoRA key prefix` mid-generation.
#
# Both kohya `sd-scripts` naming conventions are covered: Stability-AI block names
# (`input_blocks_8_1`, `middle_block_1`, `output_blocks_0_1`) and diffusers block names
# (`down_blocks_2_attentions_1`, `mid_block_attentions_0`). Requiring a UNet block name
# in addition to the prefix keeps DiT-style transformers (FLUX/Qwen/Z-Image), which also
# use `transformer_blocks`, from matching.
_SDXL_UNET_ATTENTION_RE = re.compile(
    r"^lora_unet_"
    r"(?:(?:down_blocks|up_blocks)_\d+_attentions_\d+"
    r"|mid_block_attentions_\d+"
    r"|(?:input_blocks|output_blocks)_\d+_\d+"
    r"|middle_block_\d+)"
    r"_transformer_blocks_(\d+)_"
)


def state_dict_looks_like_sdxl_unet_lora(state_dict: dict[str | int, Any]) -> bool:
    """Detect an SDXL UNet LoRA from its block structure alone.

    SDXL's UNet uses a deep transformer stack (up to 10 transformer blocks) in its
    lower-resolution attention blocks, so `transformer_blocks` indices reach >= 2.
    SD1.x/SD2.x UNets only ever have a single transformer block (index 0) per
    attention. This lets us identify SDXL from UNet-only LoRAs that lack the
    cross-attention / text-encoder keys `lora_token_vector_length()` relies on
    (e.g. self-attention-only "slider" LoRAs).

    Known limitation: the `>= 2` threshold is what separates SDXL from SD1.x/SD2.x, so an
    SDXL LoRA confined to the 2-transformer-block attention blocks (`down_blocks_1` /
    `up_blocks_1`, indices 0-1) is not detected. Such a LoRA is indistinguishable from
    SD1/SD2 by block structure alone.
    """
    for key in state_dict:
        if not isinstance(key, str):
            continue
        match = _SDXL_UNET_ATTENTION_RE.match(key)
        if match is not None and int(match.group(1)) >= 2:
            return True
    return False
