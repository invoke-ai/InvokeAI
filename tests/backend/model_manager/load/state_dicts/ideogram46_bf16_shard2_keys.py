"""The Ideogram 4.6 dev bf16 diffusers folder's transformer, shard 2 of 2.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev/transformer/diffusion_pytorch_model-00002-of-00002.safetensors`.

Subsetting rule: `layers` index 17, plus every key outside a stack. Values are `(shape, dtype)`.

Pins which shard holds what: the shard-1 tensors outside the block stack are not repeated here, and the stack is
split between the two files, so a loader that read one shard would miss blocks without a key error until the
weights are applied.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "final_layer.adaln_modulation.bias": ([4608], "BF16"),
    "final_layer.adaln_modulation.weight": ([4608, 512], "BF16"),
    "final_layer.linear.bias": ([128], "BF16"),
    "final_layer.linear.weight": ([128, 4608], "BF16"),
    "layers.17.adaln_modulation.bias": ([18432], "BF16"),
    "layers.17.adaln_modulation.weight": ([18432, 512], "BF16"),
    "layers.17.attention_norm1.weight": ([4608], "BF16"),
    "layers.17.attention_norm2.weight": ([4608], "BF16"),
    "layers.17.feed_forward.w3.weight": ([12288, 4608], "BF16"),
    "layers.17.ffn_norm1.weight": ([4608], "BF16"),
    "layers.17.ffn_norm2.weight": ([4608], "BF16"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
