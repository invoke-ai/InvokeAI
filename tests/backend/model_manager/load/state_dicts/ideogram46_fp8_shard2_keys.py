"""The Ideogram 4.6 dev fp8 diffusers folder's transformer, shard 2 of 2: the fused qkv of block 0 lives here.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev-fp8/transformer/diffusion_pytorch_model-00002-of-00002.safetensors`.

Subsetting rule: `layers` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

All fused `attention.qkv` tensors are in shard 2 while `attention.o` is in shard 1, so the conversion must run over
the merged state dict, never per shard.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "layers.0.attention.qkv.weight": ([13824, 4608], "F8_E4M3"),
    "layers.0.attention.qkv.weight_scale": ([13824], "F32"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
