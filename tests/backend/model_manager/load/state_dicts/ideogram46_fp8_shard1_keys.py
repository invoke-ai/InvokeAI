"""The Ideogram 4.6 dev fp8 diffusers folder's transformer, shard 1 of 2: row-wise weight-only fp8, original layout.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev-fp8/transformer/diffusion_pytorch_model-00001-of-00002.safetensors`.

Subsetting rule: `layers` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

Every Linear, `input_proj` and `t_embedding` included, is float8_e4m3fn with a per-row float32 `weight_scale` `[out]`;
norms and biases stay bf16. Fused `attention.qkv` carries one scale per output row (`[13824]`), which splits at the
q/k/v boundaries. The loader's `Fp8Linear` swap is gated on the presence of `<module>.weight_scale`, so a scale left on
the fused name would leave the split projections as plain Linears holding raw fp8 codes.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "adaln_proj.bias": ([512], "BF16"),
    "adaln_proj.weight": ([512, 4608], "F8_E4M3"),
    "adaln_proj.weight_scale": ([512], "F32"),
    "embed_image_indicator.weight": ([2, 4608], "BF16"),
    "final_layer.adaln_modulation.bias": ([4608], "BF16"),
    "final_layer.adaln_modulation.weight": ([4608, 512], "F8_E4M3"),
    "final_layer.adaln_modulation.weight_scale": ([4608], "F32"),
    "final_layer.linear.bias": ([128], "BF16"),
    "final_layer.linear.weight": ([128, 4608], "F8_E4M3"),
    "final_layer.linear.weight_scale": ([128], "F32"),
    "input_proj.bias": ([4608], "BF16"),
    "input_proj.weight": ([4608, 128], "F8_E4M3"),
    "input_proj.weight_scale": ([4608], "F32"),
    "layers.0.adaln_modulation.bias": ([18432], "BF16"),
    "layers.0.adaln_modulation.weight": ([18432, 512], "F8_E4M3"),
    "layers.0.adaln_modulation.weight_scale": ([18432], "F32"),
    "layers.0.attention.norm_k.weight": ([256], "BF16"),
    "layers.0.attention.norm_q.weight": ([256], "BF16"),
    "layers.0.attention.o.weight": ([4608, 4608], "F8_E4M3"),
    "layers.0.attention.o.weight_scale": ([4608], "F32"),
    "layers.0.attention_norm1.weight": ([4608], "BF16"),
    "layers.0.attention_norm2.weight": ([4608], "BF16"),
    "layers.0.feed_forward.w1.weight": ([12288, 4608], "F8_E4M3"),
    "layers.0.feed_forward.w1.weight_scale": ([12288], "F32"),
    "layers.0.feed_forward.w2.weight": ([4608, 12288], "F8_E4M3"),
    "layers.0.feed_forward.w2.weight_scale": ([4608], "F32"),
    "layers.0.feed_forward.w3.weight": ([12288, 4608], "F8_E4M3"),
    "layers.0.feed_forward.w3.weight_scale": ([12288], "F32"),
    "layers.0.ffn_norm1.weight": ([4608], "BF16"),
    "layers.0.ffn_norm2.weight": ([4608], "BF16"),
    "llm_cond_norm.weight": ([53248], "BF16"),
    "llm_cond_proj.bias": ([4608], "BF16"),
    "llm_cond_proj.weight": ([4608, 53248], "F8_E4M3"),
    "llm_cond_proj.weight_scale": ([4608], "F32"),
    "ref_latent_proj.bias": ([4608], "BF16"),
    "ref_latent_proj.weight": ([4608, 512], "F8_E4M3"),
    "ref_latent_proj.weight_scale": ([4608], "F32"),
    "reference_latent_indicator.weight": ([2, 4608], "BF16"),
    "t_embedding.mlp_in.bias": ([4608], "BF16"),
    "t_embedding.mlp_in.weight": ([4608, 4608], "F8_E4M3"),
    "t_embedding.mlp_in.weight_scale": ([4608], "F32"),
    "t_embedding.mlp_out.bias": ([4608], "BF16"),
    "t_embedding.mlp_out.weight": ([4608, 4608], "F8_E4M3"),
    "t_embedding.mlp_out.weight_scale": ([4608], "F32"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
