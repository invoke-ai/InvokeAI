"""MiniMax-H3-Image outpaint LoRA (rank 16), 50 blocks and 2 refiner blocks.

Captured on 2026-12-10 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`E:/models-inbox/MiniMax-H3-Image-LoRAs/outpaint/minimax-h3-image-outpaint.safetensors`.

Subsetting rule: `diffusion_model.blocks` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

The native H3 layout (`diffusion_model.blocks.N.attn.qkv_proj`, `mlp.fc1`, `token_refiner.blocks.N`), the same
as the H3 video LoRAs: nothing in the keys or shapes separates it from them. These files train no output head and no
AdaLN layer. Its header says `ss_base_model_version:
minimax_h3_image`, which the character-swap LoRA (same layout) carries too.
"""

metadata = {"ss_base_model_version": "minimax_h3_image"}
file_name = "minimax-h3-image-outpaint.safetensors"

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "diffusion_model.blocks.0.attn.out_proj.lora_A.weight": ([16, 7168], "BF16"),
    "diffusion_model.blocks.0.attn.out_proj.lora_B.weight": ([5376, 16], "BF16"),
    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": ([16, 5376], "BF16"),
    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": ([21504, 16], "BF16"),
    "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": ([16, 5376], "BF16"),
    "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": ([28672, 16], "BF16"),
    "diffusion_model.blocks.0.mlp.fc2.lora_A.weight": ([16, 14336], "BF16"),
    "diffusion_model.blocks.0.mlp.fc2.lora_B.weight": ([5376, 16], "BF16"),
    "diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_A.weight": ([16, 7168], "BF16"),
    "diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_B.weight": ([5376, 16], "BF16"),
    "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_A.weight": ([16, 5376], "BF16"),
    "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_B.weight": ([21504, 16], "BF16"),
    "diffusion_model.token_refiner.blocks.0.mlp.fc1.lora_A.weight": ([16, 5376], "BF16"),
    "diffusion_model.token_refiner.blocks.0.mlp.fc1.lora_B.weight": ([28672, 16], "BF16"),
    "diffusion_model.token_refiner.blocks.0.mlp.fc2.lora_A.weight": ([16, 14336], "BF16"),
    "diffusion_model.token_refiner.blocks.0.mlp.fc2.lora_B.weight": ([5376, 16], "BF16"),
    "diffusion_model.token_refiner.blocks.1.attn.out_proj.lora_A.weight": ([16, 7168], "BF16"),
    "diffusion_model.token_refiner.blocks.1.attn.out_proj.lora_B.weight": ([5376, 16], "BF16"),
    "diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_A.weight": ([16, 5376], "BF16"),
    "diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_B.weight": ([21504, 16], "BF16"),
    "diffusion_model.token_refiner.blocks.1.mlp.fc1.lora_A.weight": ([16, 5376], "BF16"),
    "diffusion_model.token_refiner.blocks.1.mlp.fc1.lora_B.weight": ([28672, 16], "BF16"),
    "diffusion_model.token_refiner.blocks.1.mlp.fc2.lora_A.weight": ([16, 14336], "BF16"),
    "diffusion_model.token_refiner.blocks.1.mlp.fc2.lora_B.weight": ([5376, 16], "BF16"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "factory": "uncrop_dataset/factory",
    "format": "pt",
    "instruction": "Outpaint the image: replace the solid gray areas with a seamless continuation of the scene, keeping the existing picture unchanged.",
    "name": "h3_outpaint_v1",
    "software": '{"name": "ai-toolkit", "repo": "https://github.com/ostris/ai-toolkit", "version": "0.13.43"}',
    "ss_base_model_version": "minimax_h3_image",
    "ss_output_name": "h3_outpaint_v1",
    "sshs_legacy_hash": "0c753fe8",
    "sshs_model_hash": "c06f15ae522fe5a7243306279228a22479675431925eaff9c16f5718380f93d8",
    "training_info": '{"step": 1500, "epoch": 3}',
    "version": "1.0",
}
