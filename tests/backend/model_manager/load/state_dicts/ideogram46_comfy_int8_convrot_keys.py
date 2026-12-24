"""Comfy's `int8_tensorwise` + `convrot` build of Ideogram 4.6 dev.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev-Comfy/diffusion_models/ideogram_4.6_int8_convrot.safetensors`.

Subsetting rule: `layers` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

Every block Linear (adaln_modulation, attention.qkv/o, feed_forward.w1/2/3) is int8 with a per-row `weight_scale`
`[out, 1]` and a `.comfy_quant` marker; the non-block Linears stay bf16, and each layer carries a
`attention.comfy_attention.config` blob with no module behind it. The fused qkv's scale and marker are what the
converter has to carry onto q, k and v: left on `attention.qkv` they match no module of the split model, and its
three weights would load as unscaled int8 codes.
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
    "layers.0.adaln_modulation.comfy_quant": ([72], "U8"),
    "layers.0.adaln_modulation.weight": ([18432, 512], "I8"),
    "layers.0.adaln_modulation.weight_scale": ([18432, 1], "F32"),
    "layers.0.attention.comfy_attention.config": ([37], "U8"),
    "layers.0.attention.norm_k.weight": ([256], "BF16"),
    "layers.0.attention.norm_q.weight": ([256], "BF16"),
    "layers.0.attention.o.comfy_quant": ([72], "U8"),
    "layers.0.attention.o.weight": ([4608, 4608], "I8"),
    "layers.0.attention.o.weight_scale": ([4608, 1], "F32"),
    "layers.0.attention.qkv.comfy_quant": ([72], "U8"),
    "layers.0.attention.qkv.weight": ([13824, 4608], "I8"),
    "layers.0.attention.qkv.weight_scale": ([13824, 1], "F32"),
    "layers.0.attention_norm1.weight": ([4608], "BF16"),
    "layers.0.attention_norm2.weight": ([4608], "BF16"),
    "layers.0.feed_forward.w1.comfy_quant": ([72], "U8"),
    "layers.0.feed_forward.w1.weight": ([12288, 4608], "I8"),
    "layers.0.feed_forward.w1.weight_scale": ([12288, 1], "F32"),
    "layers.0.feed_forward.w2.comfy_quant": ([72], "U8"),
    "layers.0.feed_forward.w2.weight": ([4608, 12288], "I8"),
    "layers.0.feed_forward.w2.weight_scale": ([4608, 1], "F32"),
    "layers.0.feed_forward.w3.comfy_quant": ([72], "U8"),
    "layers.0.feed_forward.w3.weight": ([12288, 4608], "I8"),
    "layers.0.feed_forward.w3.weight_scale": ([12288, 1], "F32"),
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

# The per-layer `.comfy_quant` markers, decoded from the blobs themselves.
markers: dict[str, dict[str, object]] = {
    "layers.0.adaln_modulation": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
    "layers.0.attention.o": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
    "layers.0.attention.qkv": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
    "layers.0.feed_forward.w1": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
    "layers.0.feed_forward.w2": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
    "layers.0.feed_forward.w3": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256},
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
