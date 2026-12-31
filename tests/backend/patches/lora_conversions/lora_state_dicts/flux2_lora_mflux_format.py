"""A FLUX.2 Klein 4B LoRA trained with mflux 0.24.0 (`itslenoid/flux2-klein-4b-comic-lora`,
`comic-illustration-lora.safetensors`).

Captured on 2026-12-31 with `scripts/capture_state_dict_fixture.py`,
which reads the header only.

Subsetting rule: block 0 of `transformer_blocks` and of `single_transformer_blocks`, plus every key outside a block
stack. Values are `(shape, dtype)`.

mflux writes the module paths of its own FLUX.2 port. They are diffusers' paths except for a double block's `to_out`: a
plain linear in mflux, a ModuleList in diffusers, so diffusers' name for it is `to_out.0`. A single block's `to_out` is
a linear in both. The file also trains the last layer (`norm_out.linear`, `proj_out`).
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "transformer.norm_out.linear.lora_A.weight": ([16, 3072], "F32"),
    "transformer.norm_out.linear.lora_B.weight": ([6144, 16], "F32"),
    "transformer.proj_out.lora_A.weight": ([16, 3072], "F32"),
    "transformer.proj_out.lora_B.weight": ([128, 16], "F32"),
    "transformer.single_transformer_blocks.0.attn.to_out.lora_A.weight": ([16, 12288], "F32"),
    "transformer.single_transformer_blocks.0.attn.to_out.lora_B.weight": ([3072, 16], "F32"),
    "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_A.weight": ([16, 3072], "F32"),
    "transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj.lora_B.weight": ([27648, 16], "F32"),
    "transformer.transformer_blocks.0.attn.add_k_proj.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.attn.add_k_proj.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.attn.add_q_proj.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.attn.add_q_proj.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.attn.add_v_proj.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.attn.add_v_proj.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.attn.to_add_out.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.attn.to_add_out.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.attn.to_k.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.attn.to_k.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.attn.to_out.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.attn.to_out.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.attn.to_v.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.attn.to_v.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.ff.linear_in.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.ff.linear_in.lora_B.weight": ([18432, 16], "F32"),
    "transformer.transformer_blocks.0.ff.linear_out.lora_A.weight": ([16, 9216], "F32"),
    "transformer.transformer_blocks.0.ff.linear_out.lora_B.weight": ([3072, 16], "F32"),
    "transformer.transformer_blocks.0.ff_context.linear_in.lora_A.weight": ([16, 3072], "F32"),
    "transformer.transformer_blocks.0.ff_context.linear_in.lora_B.weight": ([18432, 16], "F32"),
    "transformer.transformer_blocks.0.ff_context.linear_out.lora_A.weight": ([16, 9216], "F32"),
    "transformer.transformer_blocks.0.ff_context.linear_out.lora_B.weight": ([3072, 16], "F32"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "mflux_version": "0.24.0",
    "model": "flux2-klein-base-4b",
}
