import re
from typing import Any

from invokeai.backend.patches.lora_conversions.sd3_lora_constants import group_sd3_lora_layers, layer_delta_shape

# Qwen Image Edit LoRA prefix constants
# These prefixes are used for key mapping when applying LoRA patches to Qwen Image Edit models

# Prefix for Qwen Image Edit transformer LoRA layers
QWEN_IMAGE_EDIT_LORA_TRANSFORMER_PREFIX = "lora_transformer-"

# Modules of Qwen Image's dual-stream blocks that no other family naming `transformer_blocks.N` has: its per-stream
# modulation and MLPs, dotted or Kohya-flattened. A LoRA naming one of them is Qwen Image's alone.
QWEN_IMAGE_ONLY_MODULE_RE = re.compile(r"transformer_blocks[._]\d+[._](?:img_mod|txt_mod|img_mlp[._]net|txt_mlp)[._]")

# Prefix for Qwen2.5-VL text encoder LoRA layers
QWEN_IMAGE_LORA_QWEN_VL_PREFIX = "lora_qwen_vl-"

# Where Qwen-Image LoRAs keep the transformer's blocks: diffusers, diffusers under `transformer.`, and Kohya.
QWEN_IMAGE_LORA_KEY_PREFIXES = (
    "transformer_blocks.",
    "transformer.transformer_blocks.",
    "lora_unet_transformer_blocks_",
)
# FLUX's block names, dotted or Kohya-flattened: Qwen-Image has no single-stream blocks and no `double_blocks`.
NON_QWEN_IMAGE_BLOCK_PREFIXES = (
    "double_blocks.",
    "single_blocks.",
    "single_transformer_blocks.",
    "transformer.single_transformer_blocks.",
    "lora_unet_double_blocks_",
    "lora_unet_single_blocks_",
    "lora_unet_single_transformer_blocks_",
)


# ComfyUI's `diffusion_model.` and raw PEFT's `base_model.model.` also prefix other families' LoRAs, some of them on
# `transformer_blocks.N` (LTX-2) or on Qwen-Image's attention names (FLUX in diffusers naming). Under these prefixes,
# only weights on modules that Qwen-Image's dual-stream blocks alone have identify a Qwen-Image LoRA:
# Qwen-Image-2.1 names its MLP `img_mlp.proj`.
_PREFIXED_QWEN_IMAGE_BLOCK_KEY_RE = re.compile(
    r"^(?:diffusion_model|base_model\.model)\.transformer_blocks\.\d+\.(?:img_mod|txt_mod|img_mlp\.net|txt_mlp)\."
    r".*\.(?:(?:lora_A|lora_B|lora_down|lora_up)\.weight|lokr_w[12](?:_[ab])?|hada_w[12]_[ab])$"
)


def has_prefixed_qwen_image_lora_keys(state_dict: dict[str | int, Any]) -> bool:
    return any(isinstance(key, str) and _PREFIXED_QWEN_IMAGE_BLOCK_KEY_RE.match(key) for key in state_dict)


# LyCORIS' own (`lycoris_`) and ai-toolkit's (`lora_transformer_`, also OneTrainer's FLUX spelling) flattened
# spellings of the transformer, also used by FLUX (`lora_transformer_transformer_blocks_`, diffusers naming) and
# others. Only a module of Qwen-Image's dual-stream blocks identifies a Qwen-Image LoRA under them.
_FLATTENED_QWEN_IMAGE_BLOCK_KEY_RE = re.compile(
    r"^(?:lycoris|lora_transformer)_transformer_blocks_\d+_(?:img_mod|txt_mod|img_mlp_net|txt_mlp)_"
)


def has_flattened_qwen_image_lora_keys(state_dict: dict[str | int, Any]) -> bool:
    return any(isinstance(key, str) and _FLATTENED_QWEN_IMAGE_BLOCK_KEY_RE.match(key) for key in state_dict)


# LoKr and LoHa parameters `any_lora_layer_from_state_dict` reads that were not identification suffixes before. Other
# families' LoRAs share the generic `transformer_blocks.` prefixes, so these count only beside a Qwen-Image-only module.
QWEN_IMAGE_LYCORIS_ONLY_SUFFIXES = (
    "lokr_w1_a",
    "lokr_w1_b",
    "lokr_w2_a",
    "lokr_w2_b",
    "lokr_t2",
    "hada_w1_a",
    "hada_w1_b",
    "hada_w2_a",
    "hada_w2_b",
    "hada_t1",
    "hada_t2",
)


# Qwen-Image's transformer width (24 heads of 128).
_QWEN_IMAGE_HIDDEN_SIZE = 3072
# Module names diffusers' SD 3 has and Qwen-Image does not (it names its MLPs `img_mlp`/`txt_mlp` and its modulation
# `img_mod`/`txt_mod`), dotted or flattened.
_SD3_ONLY_MODULE_RE = re.compile(r"(?:^|[._])(?:ff|ff_context)[._]net[._]|(?:^|[._])norm1(?:_context)?[._]linear$")
_ATTENTION_PROJECTION_RE = re.compile(
    r"(?:^|[._])attn[._](?:to_q|to_k|to_v|to_out(?:[._]0)?|add_q_proj|add_k_proj|add_v_proj|to_add_out)$"
)


def is_not_a_qwen_image_lora(state_dict: dict[str | int, Any]) -> str | None:
    """Why a state dict that uses Qwen-Image's attention names cannot be one: it names SD 3 modules, or an attention
    projection is not Qwen-Image's width (SD 3 is 1536 or 2432 wide) or lacks half of its pair.

    SD 3's recognizer needs a complete attention layer of its own, so a file with SD 3 module names but no such layer,
    or only half of one, would otherwise install as Qwen-Image and break at generation.
    """
    for layer_path, values in group_sd3_lora_layers(state_dict).items():
        if _SD3_ONLY_MODULE_RE.search(layer_path):
            return f"layer {layer_path!r} names a module Qwen-Image does not have"
        if _ATTENTION_PROJECTION_RE.search(layer_path):
            shape = layer_delta_shape(values)
            if shape is None:
                return f"layer {layer_path!r} is incomplete"
            # Only a low-rank pair states the module's own width; a Kronecker product's shape is its factors'.
            is_low_rank = "lora_B.weight" in values or "lora_up.weight" in values
            if is_low_rank and shape != (_QWEN_IMAGE_HIDDEN_SIZE, _QWEN_IMAGE_HIDDEN_SIZE):
                return f"layer {layer_path!r} is {shape}, not Qwen-Image's {_QWEN_IMAGE_HIDDEN_SIZE} wide"
    return None


_ATTN1_RE = re.compile(r"(?:^|[._])attn1[._]")


def has_attn1_keys(state_dict: dict[str | int, Any]) -> bool:
    """True if the state dict targets `transformer_blocks.N.attn1` in either spelling (CogView4, and the diffusers
    layouts of Wan, LTX-2 and Anima; Qwen-Image never names it so)."""
    return any(isinstance(k, str) and _ATTN1_RE.search(k) for k in state_dict)
