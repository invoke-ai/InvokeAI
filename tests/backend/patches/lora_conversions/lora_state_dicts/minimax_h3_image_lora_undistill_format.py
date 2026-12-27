"""MiniMax-H3-Image undistill LoRA (rank 64), 50 blocks and 2 refiner blocks.

Captured on 2026-12-10 with `scripts/capture_state_dict_fixture.py`,
which reads the header only, from
`E:/models-inbox/MiniMax-H3-Image-LoRAs/undistill/minimax_h3_image_undistill_lora.safetensors`.

Subsetting rule: `diffusion_model.blocks` index 0, plus every key outside a stack. Values are `(shape, dtype)`.

The native H3 layout (`diffusion_model.blocks.N.attn.qkv_proj`, `mlp.fc1`, `token_refiner.blocks.N`), the same
as the H3 video LoRAs: nothing in the keys or shapes separates it from them. These files train no output head and no
AdaLN layer. Its header is only `{'format': 'pt'}`, so the file NAME
is the only sign that it is for H3-Image.
"""

file_name = "minimax_h3_image_undistill_lora.safetensors"

state_dict_keys: dict[str, tuple[list[int], str]] = {
    "diffusion_model.blocks.0.attn.out_proj.lora_A.weight": ([64, 7168], "BF16"),
    "diffusion_model.blocks.0.attn.out_proj.lora_B.weight": ([5376, 64], "BF16"),
    "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight": ([64, 5376], "BF16"),
    "diffusion_model.blocks.0.attn.qkv_proj.lora_B.weight": ([21504, 64], "BF16"),
    "diffusion_model.blocks.0.mlp.fc1.lora_A.weight": ([64, 5376], "BF16"),
    "diffusion_model.blocks.0.mlp.fc1.lora_B.weight": ([28672, 64], "BF16"),
    "diffusion_model.blocks.0.mlp.fc2.lora_A.weight": ([64, 14336], "BF16"),
    "diffusion_model.blocks.0.mlp.fc2.lora_B.weight": ([5376, 64], "BF16"),
    "diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_A.weight": ([64, 7168], "BF16"),
    "diffusion_model.token_refiner.blocks.0.attn.out_proj.lora_B.weight": ([5376, 64], "BF16"),
    "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_A.weight": ([64, 5376], "BF16"),
    "diffusion_model.token_refiner.blocks.0.attn.qkv_proj.lora_B.weight": ([21504, 64], "BF16"),
    "diffusion_model.token_refiner.blocks.0.mlp.fc1.lora_A.weight": ([64, 5376], "BF16"),
    "diffusion_model.token_refiner.blocks.0.mlp.fc1.lora_B.weight": ([28672, 64], "BF16"),
    "diffusion_model.token_refiner.blocks.0.mlp.fc2.lora_A.weight": ([64, 14336], "BF16"),
    "diffusion_model.token_refiner.blocks.0.mlp.fc2.lora_B.weight": ([5376, 64], "BF16"),
    "diffusion_model.token_refiner.blocks.1.attn.out_proj.lora_A.weight": ([64, 7168], "BF16"),
    "diffusion_model.token_refiner.blocks.1.attn.out_proj.lora_B.weight": ([5376, 64], "BF16"),
    "diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_A.weight": ([64, 5376], "BF16"),
    "diffusion_model.token_refiner.blocks.1.attn.qkv_proj.lora_B.weight": ([21504, 64], "BF16"),
    "diffusion_model.token_refiner.blocks.1.mlp.fc1.lora_A.weight": ([64, 5376], "BF16"),
    "diffusion_model.token_refiner.blocks.1.mlp.fc1.lora_B.weight": ([28672, 64], "BF16"),
    "diffusion_model.token_refiner.blocks.1.mlp.fc2.lora_A.weight": ([64, 14336], "BF16"),
    "diffusion_model.token_refiner.blocks.1.mlp.fc2.lora_B.weight": ([5376, 64], "BF16"),
}

# The rest of the header's `__metadata__`, as the producer wrote it. A producer that names its scheme
# only here -- NVIDIA ModelOpt's `quantization` -- is told apart by these alone.
metadata: dict[str, str] = {
    "format": "pt",
}
