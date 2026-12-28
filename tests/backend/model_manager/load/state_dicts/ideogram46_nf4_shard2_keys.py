"""The Ideogram 4.6 dev nf4 diffusers folder's transformer, shard 2 of 2.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev-nf4/transformer/diffusion_pytorch_model-00002-of-00002.safetensors`.

Subsetting rule: `layers` index 29, plus every key outside a stack. Values are `(shape, dtype)`.

The tail of the block stack and the final layer: same scheme as shard 1. `final_layer.adaln_modulation` is nf4 here
while the per-block `adaln_modulation` is bf16, so the keep-bf16 rule is per block, not per module name.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "final_layer.adaln_modulation.bias": ([4608], "BF16"),
    "final_layer.adaln_modulation.weight": ([1179648, 1], "U8"),
    "final_layer.adaln_modulation.weight.absmax": ([36864], "F32"),
    "final_layer.adaln_modulation.weight.quant_map": ([16], "F32"),
    "final_layer.adaln_modulation.weight.quant_state.bitsandbytes__nf4": ([80], "U8"),
    "final_layer.linear.bias": ([128], "BF16"),
    "final_layer.linear.weight": ([294912, 1], "U8"),
    "final_layer.linear.weight.absmax": ([9216], "F32"),
    "final_layer.linear.weight.quant_map": ([16], "F32"),
    "final_layer.linear.weight.quant_state.bitsandbytes__nf4": ([80], "U8"),
    "layers.29.adaln_modulation.bias": ([18432], "BF16"),
    "layers.29.adaln_modulation.weight": ([18432, 512], "BF16"),
    "layers.29.attention_norm1.weight": ([4608], "BF16"),
    "layers.29.attention_norm2.weight": ([4608], "BF16"),
    "layers.29.feed_forward.w3.weight": ([28311552, 1], "U8"),
    "layers.29.feed_forward.w3.weight.absmax": ([884736], "F32"),
    "layers.29.feed_forward.w3.weight.quant_map": ([16], "F32"),
    "layers.29.feed_forward.w3.weight.quant_state.bitsandbytes__nf4": ([82], "U8"),
    "layers.29.ffn_norm1.weight": ([4608], "BF16"),
    "layers.29.ffn_norm2.weight": ([4608], "BF16"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
