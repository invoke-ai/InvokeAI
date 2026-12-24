"""The Ideogram 4.6 dev nf4 diffusers folder's transformer, shard 1 of 2: bitsandbytes nf4 in the original layout.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev-nf4/transformer/diffusion_pytorch_model-00001-of-00002.safetensors`.

Subsetting rule: `layers` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

Despite the diffusers `Ideogram46Transformer2DModel` class name in its config, the weights are Ideogram's original
layout (fused `attention.qkv`, `attention.o`). Each quantized weight is uint8 `[numel / 2, 1]` with `.absmax`
(blocksize 64), a shared `.quant_map` and a `.quant_state.bitsandbytes__nf4` JSON blob that names its shape, which the
qkv split must rewrite. `layers.N.adaln_modulation` stays bf16 (`transformer/nf4_keep_bf16.json`); every other Linear
is nf4, which is why the loader converts exactly the Linears that have an `absmax`.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "adaln_proj.bias": ([512], "BF16"),
    "adaln_proj.weight": ([1179648, 1], "U8"),
    "adaln_proj.weight.absmax": ([36864], "F32"),
    "adaln_proj.weight.quant_map": ([16], "F32"),
    "adaln_proj.weight.quant_state.bitsandbytes__nf4": ([80], "U8"),
    "embed_image_indicator.weight": ([2, 4608], "BF16"),
    "input_proj.bias": ([4608], "BF16"),
    "input_proj.weight": ([294912, 1], "U8"),
    "input_proj.weight.absmax": ([9216], "F32"),
    "input_proj.weight.quant_map": ([16], "F32"),
    "input_proj.weight.quant_state.bitsandbytes__nf4": ([80], "U8"),
    "layers.0.adaln_modulation.bias": ([18432], "BF16"),
    "layers.0.adaln_modulation.weight": ([18432, 512], "BF16"),
    "layers.0.attention.norm_k.weight": ([256], "BF16"),
    "layers.0.attention.norm_q.weight": ([256], "BF16"),
    "layers.0.attention.o.weight": ([10616832, 1], "U8"),
    "layers.0.attention.o.weight.absmax": ([331776], "F32"),
    "layers.0.attention.o.weight.quant_map": ([16], "F32"),
    "layers.0.attention.o.weight.quant_state.bitsandbytes__nf4": ([81], "U8"),
    "layers.0.attention.qkv.weight": ([31850496, 1], "U8"),
    "layers.0.attention.qkv.weight.absmax": ([995328], "F32"),
    "layers.0.attention.qkv.weight.quant_map": ([16], "F32"),
    "layers.0.attention.qkv.weight.quant_state.bitsandbytes__nf4": ([82], "U8"),
    "layers.0.attention_norm1.weight": ([4608], "BF16"),
    "layers.0.attention_norm2.weight": ([4608], "BF16"),
    "layers.0.feed_forward.w1.weight": ([28311552, 1], "U8"),
    "layers.0.feed_forward.w1.weight.absmax": ([884736], "F32"),
    "layers.0.feed_forward.w1.weight.quant_map": ([16], "F32"),
    "layers.0.feed_forward.w1.weight.quant_state.bitsandbytes__nf4": ([82], "U8"),
    "layers.0.feed_forward.w2.weight": ([28311552, 1], "U8"),
    "layers.0.feed_forward.w2.weight.absmax": ([884736], "F32"),
    "layers.0.feed_forward.w2.weight.quant_map": ([16], "F32"),
    "layers.0.feed_forward.w2.weight.quant_state.bitsandbytes__nf4": ([82], "U8"),
    "layers.0.feed_forward.w3.weight": ([28311552, 1], "U8"),
    "layers.0.feed_forward.w3.weight.absmax": ([884736], "F32"),
    "layers.0.feed_forward.w3.weight.quant_map": ([16], "F32"),
    "layers.0.feed_forward.w3.weight.quant_state.bitsandbytes__nf4": ([82], "U8"),
    "layers.0.ffn_norm1.weight": ([4608], "BF16"),
    "layers.0.ffn_norm2.weight": ([4608], "BF16"),
    "llm_cond_norm.weight": ([53248], "BF16"),
    "llm_cond_proj.bias": ([4608], "BF16"),
    "llm_cond_proj.weight": ([122683392, 1], "U8"),
    "llm_cond_proj.weight.absmax": ([3833856], "F32"),
    "llm_cond_proj.weight.quant_map": ([16], "F32"),
    "llm_cond_proj.weight.quant_state.bitsandbytes__nf4": ([82], "U8"),
    "ref_latent_proj.bias": ([4608], "BF16"),
    "ref_latent_proj.weight": ([1179648, 1], "U8"),
    "ref_latent_proj.weight.absmax": ([36864], "F32"),
    "ref_latent_proj.weight.quant_map": ([16], "F32"),
    "ref_latent_proj.weight.quant_state.bitsandbytes__nf4": ([80], "U8"),
    "reference_latent_indicator.weight": ([2, 4608], "BF16"),
    "t_embedding.mlp_in.bias": ([4608], "BF16"),
    "t_embedding.mlp_in.weight": ([10616832, 1], "U8"),
    "t_embedding.mlp_in.weight.absmax": ([331776], "F32"),
    "t_embedding.mlp_in.weight.quant_map": ([16], "F32"),
    "t_embedding.mlp_in.weight.quant_state.bitsandbytes__nf4": ([81], "U8"),
    "t_embedding.mlp_out.bias": ([4608], "BF16"),
    "t_embedding.mlp_out.weight": ([10616832, 1], "U8"),
    "t_embedding.mlp_out.weight.absmax": ([331776], "F32"),
    "t_embedding.mlp_out.weight.quant_map": ([16], "F32"),
    "t_embedding.mlp_out.weight.quant_state.bitsandbytes__nf4": ([81], "U8"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
