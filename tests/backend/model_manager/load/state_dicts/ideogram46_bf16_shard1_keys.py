"""The Ideogram 4.6 dev bf16 diffusers folder's transformer, shard 1 of 2: diffusers' own layout.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev/transformer/diffusion_pytorch_model-00001-of-00002.safetensors`.

Subsetting rule: `layers` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

Split `attention.to_q` / `to_k` / `to_v` / `to_out.0`, the 4.6-only `ref_latent_proj` and
`reference_latent_indicator`, and no fused `qkv`. It is the one build that needs no key conversion, which is
what `convert_ideogram46_state_dict` must leave alone. A re-upload that re-fused the projections would turn
the folder into the nf4/fp8 layout (see `ideogram46_nf4_shard1_keys`) without a loader line moving.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "adaln_proj.bias": ([512], "BF16"),
    "adaln_proj.weight": ([512, 4608], "BF16"),
    "embed_image_indicator.weight": ([2, 4608], "BF16"),
    "input_proj.bias": ([4608], "BF16"),
    "input_proj.weight": ([4608, 128], "BF16"),
    "layers.0.adaln_modulation.bias": ([18432], "BF16"),
    "layers.0.adaln_modulation.weight": ([18432, 512], "BF16"),
    "layers.0.attention.norm_k.weight": ([256], "BF16"),
    "layers.0.attention.norm_q.weight": ([256], "BF16"),
    "layers.0.attention.to_k.weight": ([4608, 4608], "BF16"),
    "layers.0.attention.to_out.0.weight": ([4608, 4608], "BF16"),
    "layers.0.attention.to_q.weight": ([4608, 4608], "BF16"),
    "layers.0.attention.to_v.weight": ([4608, 4608], "BF16"),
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
