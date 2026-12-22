"""Key layout of a musubi-tuner Z-Image LoRA after its "convert to ComfyUI" step (`convert_z_image_lora_to_comfy.py`).

Captured (header only, `scripts/capture_state_dict_fixture.py`) from
`p4tr0p1tv-zimage-100steps-converted.safetensors` (metadata: `ss_network_module=networks.lora_zimage`). The full adapter
covers all 30 blocks at rank 16 and width 3840 (450 keys); this fixture keeps the first and the last block.

The conversion names modules by Z-Image's original (ComfyUI) names with one underscore after `lora_unet`, and fuses the
query, key and value LoRAs into one `attention_qkv`: `lora_down` the three stacked (rank 3 x 16), `lora_up`
block-diagonal (11520 rows) and `alpha` three times the trained one. The loader cuts `lora_up` in rows back into
three Linears.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "lora_unet_layers_0_attention_out.alpha": ([], "BF16"),
    "lora_unet_layers_0_attention_out.lora_down.weight": ([16, 3840], "BF16"),
    "lora_unet_layers_0_attention_out.lora_up.weight": ([3840, 16], "BF16"),
    "lora_unet_layers_0_attention_qkv.alpha": ([], "BF16"),
    "lora_unet_layers_0_attention_qkv.lora_down.weight": ([48, 3840], "BF16"),
    "lora_unet_layers_0_attention_qkv.lora_up.weight": ([11520, 48], "BF16"),
    "lora_unet_layers_0_feed_forward_w1.alpha": ([], "BF16"),
    "lora_unet_layers_0_feed_forward_w1.lora_down.weight": ([16, 3840], "BF16"),
    "lora_unet_layers_0_feed_forward_w1.lora_up.weight": ([10240, 16], "BF16"),
    "lora_unet_layers_0_feed_forward_w2.alpha": ([], "BF16"),
    "lora_unet_layers_0_feed_forward_w2.lora_down.weight": ([16, 10240], "BF16"),
    "lora_unet_layers_0_feed_forward_w2.lora_up.weight": ([3840, 16], "BF16"),
    "lora_unet_layers_0_feed_forward_w3.alpha": ([], "BF16"),
    "lora_unet_layers_0_feed_forward_w3.lora_down.weight": ([16, 3840], "BF16"),
    "lora_unet_layers_0_feed_forward_w3.lora_up.weight": ([10240, 16], "BF16"),
    "lora_unet_layers_29_attention_out.alpha": ([], "BF16"),
    "lora_unet_layers_29_attention_out.lora_down.weight": ([16, 3840], "BF16"),
    "lora_unet_layers_29_attention_out.lora_up.weight": ([3840, 16], "BF16"),
    "lora_unet_layers_29_attention_qkv.alpha": ([], "BF16"),
    "lora_unet_layers_29_attention_qkv.lora_down.weight": ([48, 3840], "BF16"),
    "lora_unet_layers_29_attention_qkv.lora_up.weight": ([11520, 48], "BF16"),
    "lora_unet_layers_29_feed_forward_w1.alpha": ([], "BF16"),
    "lora_unet_layers_29_feed_forward_w1.lora_down.weight": ([16, 3840], "BF16"),
    "lora_unet_layers_29_feed_forward_w1.lora_up.weight": ([10240, 16], "BF16"),
    "lora_unet_layers_29_feed_forward_w2.alpha": ([], "BF16"),
    "lora_unet_layers_29_feed_forward_w2.lora_down.weight": ([16, 10240], "BF16"),
    "lora_unet_layers_29_feed_forward_w2.lora_up.weight": ([3840, 16], "BF16"),
    "lora_unet_layers_29_feed_forward_w3.alpha": ([], "BF16"),
    "lora_unet_layers_29_feed_forward_w3.lora_down.weight": ([16, 3840], "BF16"),
    "lora_unet_layers_29_feed_forward_w3.lora_up.weight": ([10240, 16], "BF16"),
}

metadata: dict[str, str] = {
    "modelspec.architecture": "Z-Image/lora",
    "ss_base_model_version": "z_image",
    "ss_network_alpha": "1",
    "ss_network_dim": "16",
    "ss_network_module": "networks.lora_zimage",
}
