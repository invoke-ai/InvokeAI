"""Comfy's bf16 single file of Ideogram 4.6 dev: the original Ideogram layout, no key prefix.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev-Comfy/diffusion_models/ideogram_4.6_bf16.safetensors`.

Subsetting rule: `layers` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

Fused `attention.qkv` `[13824, 4608]` and `attention.o`, the layout `Main_Checkpoint_Ideogram46_Config` fingerprints
(`ref_latent_proj.weight` tells it from Ideogram 4, whose files have every other key) and
`convert_ideogram46_state_dict` splits into diffusers' to_q/to_k/to_v/to_out.0. A repack that added the ComfyUI
`model.diffusion_model.` prefix is read through by both.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "adaln_proj.bias": ([512], "BF16"),
    "adaln_proj.weight": ([512, 4608], "BF16"),
    "embed_image_indicator.weight": ([2, 4608], "BF16"),
    "final_layer.adaln_modulation.bias": ([4608], "BF16"),
    "final_layer.adaln_modulation.weight": ([4608, 512], "BF16"),
    "final_layer.linear.bias": ([128], "BF16"),
    "final_layer.linear.weight": ([128, 4608], "BF16"),
    "input_proj.bias": ([4608], "BF16"),
    "input_proj.weight": ([4608, 128], "BF16"),
    "layers.0.adaln_modulation.bias": ([18432], "BF16"),
    "layers.0.adaln_modulation.weight": ([18432, 512], "BF16"),
    "layers.0.attention.norm_k.weight": ([256], "BF16"),
    "layers.0.attention.norm_q.weight": ([256], "BF16"),
    "layers.0.attention.o.weight": ([4608, 4608], "BF16"),
    "layers.0.attention.qkv.weight": ([13824, 4608], "BF16"),
    "layers.0.attention_norm1.weight": ([4608], "BF16"),
    "layers.0.attention_norm2.weight": ([4608], "BF16"),
    "layers.0.feed_forward.w1.weight": ([12288, 4608], "BF16"),
    "layers.0.feed_forward.w2.weight": ([4608, 12288], "BF16"),
    "layers.0.feed_forward.w3.weight": ([12288, 4608], "BF16"),
    "layers.0.ffn_norm1.weight": ([4608], "BF16"),
    "layers.0.ffn_norm2.weight": ([4608], "BF16"),
    "llm_cond_norm.weight": ([53248], "BF16"),
    "llm_cond_proj.bias": ([4608], "BF16"),
    "llm_cond_proj.weight": ([4608, 53248], "BF16"),
    "ref_latent_proj.bias": ([4608], "BF16"),
    "ref_latent_proj.weight": ([4608, 512], "BF16"),
    "reference_latent_indicator.weight": ([2, 4608], "BF16"),
    "t_embedding.mlp_in.bias": ([4608], "BF16"),
    "t_embedding.mlp_in.weight": ([4608, 4608], "BF16"),
    "t_embedding.mlp_out.bias": ([4608], "BF16"),
    "t_embedding.mlp_out.weight": ([4608, 4608], "BF16"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
