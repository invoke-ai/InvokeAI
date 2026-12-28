"""Comfy's bf16 Qwen3-VL 8B encoder, as the Ideogram 4.6 Comfy repository ships it.

Captured on 2026-12-24 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`ideogram-ai/Ideogram-4.6-dev-Comfy/text_encoders/qwen3vl_8b_bf16.safetensors`.

Subsetting rule: `model.layers` index 0, `model.visual.blocks` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

`model.layers.*`, `model.visual.*`, `model.embed_tokens` and `lm_head`: one `model.` prefix for both towers, unlike
the 4B Comfy file's `model.language_model.*`. `qwen3vl_target_key` routes `model.<rest>` to `language_model.<rest>`
and `model.visual.*` to `visual.*`; `lm_head` is dropped by the loader. Hidden size 4096 is what makes it the 8B.
"""

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "lm_head.weight": ([151936, 4096], "BF16"),
    "model.embed_tokens.weight": ([151936, 4096], "BF16"),
    "model.layers.0.input_layernorm.weight": ([4096], "BF16"),
    "model.layers.0.mlp.down_proj.weight": ([4096, 12288], "BF16"),
    "model.layers.0.mlp.gate_proj.weight": ([12288, 4096], "BF16"),
    "model.layers.0.mlp.up_proj.weight": ([12288, 4096], "BF16"),
    "model.layers.0.post_attention_layernorm.weight": ([4096], "BF16"),
    "model.layers.0.self_attn.k_norm.weight": ([128], "BF16"),
    "model.layers.0.self_attn.k_proj.weight": ([1024, 4096], "BF16"),
    "model.layers.0.self_attn.o_proj.weight": ([4096, 4096], "BF16"),
    "model.layers.0.self_attn.q_norm.weight": ([128], "BF16"),
    "model.layers.0.self_attn.q_proj.weight": ([4096, 4096], "BF16"),
    "model.layers.0.self_attn.v_proj.weight": ([1024, 4096], "BF16"),
    "model.norm.weight": ([4096], "BF16"),
    "model.visual.blocks.0.attn.proj.bias": ([1152], "BF16"),
    "model.visual.blocks.0.attn.proj.weight": ([1152, 1152], "BF16"),
    "model.visual.blocks.0.attn.qkv.bias": ([3456], "BF16"),
    "model.visual.blocks.0.attn.qkv.weight": ([3456, 1152], "BF16"),
    "model.visual.blocks.0.mlp.linear_fc1.bias": ([4304], "BF16"),
    "model.visual.blocks.0.mlp.linear_fc1.weight": ([4304, 1152], "BF16"),
    "model.visual.blocks.0.mlp.linear_fc2.bias": ([1152], "BF16"),
    "model.visual.blocks.0.mlp.linear_fc2.weight": ([1152, 4304], "BF16"),
    "model.visual.blocks.0.norm1.bias": ([1152], "BF16"),
    "model.visual.blocks.0.norm1.weight": ([1152], "BF16"),
    "model.visual.blocks.0.norm2.bias": ([1152], "BF16"),
    "model.visual.blocks.0.norm2.weight": ([1152], "BF16"),
    "model.visual.deepstack_merger_list.0.linear_fc1.bias": ([4608], "BF16"),
    "model.visual.deepstack_merger_list.0.linear_fc1.weight": ([4608, 4608], "BF16"),
    "model.visual.deepstack_merger_list.0.linear_fc2.bias": ([4096], "BF16"),
    "model.visual.deepstack_merger_list.0.linear_fc2.weight": ([4096, 4608], "BF16"),
    "model.visual.deepstack_merger_list.0.norm.bias": ([4608], "BF16"),
    "model.visual.deepstack_merger_list.0.norm.weight": ([4608], "BF16"),
    "model.visual.deepstack_merger_list.1.linear_fc1.bias": ([4608], "BF16"),
    "model.visual.deepstack_merger_list.1.linear_fc1.weight": ([4608, 4608], "BF16"),
    "model.visual.deepstack_merger_list.1.linear_fc2.bias": ([4096], "BF16"),
    "model.visual.deepstack_merger_list.1.linear_fc2.weight": ([4096, 4608], "BF16"),
    "model.visual.deepstack_merger_list.1.norm.bias": ([4608], "BF16"),
    "model.visual.deepstack_merger_list.1.norm.weight": ([4608], "BF16"),
    "model.visual.deepstack_merger_list.2.linear_fc1.bias": ([4608], "BF16"),
    "model.visual.deepstack_merger_list.2.linear_fc1.weight": ([4608, 4608], "BF16"),
    "model.visual.deepstack_merger_list.2.linear_fc2.bias": ([4096], "BF16"),
    "model.visual.deepstack_merger_list.2.linear_fc2.weight": ([4096, 4608], "BF16"),
    "model.visual.deepstack_merger_list.2.norm.bias": ([4608], "BF16"),
    "model.visual.deepstack_merger_list.2.norm.weight": ([4608], "BF16"),
    "model.visual.merger.linear_fc1.bias": ([4608], "BF16"),
    "model.visual.merger.linear_fc1.weight": ([4608, 4608], "BF16"),
    "model.visual.merger.linear_fc2.bias": ([4096], "BF16"),
    "model.visual.merger.linear_fc2.weight": ([4096, 4608], "BF16"),
    "model.visual.merger.norm.bias": ([1152], "BF16"),
    "model.visual.merger.norm.weight": ([1152], "BF16"),
    "model.visual.patch_embed.proj.bias": ([1152], "BF16"),
    "model.visual.patch_embed.proj.weight": ([1152, 3, 2, 16, 16], "BF16"),
    "model.visual.pos_embed.weight": ([2304, 1152], "BF16"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
