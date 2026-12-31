"""MiniMax H3-Image LoRA conversion: the published LoRAs' real layouts, and the fused output-head bank."""

import importlib

import pytest
import torch

import tests.backend.patches.lora_conversions.lora_state_dicts as fixtures
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.lora_conversions.minimax_h3_lora_constants import MINIMAX_H3_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.lora_conversions.minimax_h3_lora_conversion_utils import (
    lora_model_from_minimax_h3_state_dict,
)

# `transformer_diffusers/config.json` of MiniMax-H3-Image, the values the module tree depends on.
H3_IMAGE_CONFIG = {
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "hidden_size": 5376,
    "num_layers": 50,
    "num_refiner_layers": 2,
    "ffn_dim": 14336,
    "in_channels": 24,
    "patch_size": [1, 2, 2],
    "text_dim": 5120,
    "freq_dim": 256,
    "time_embed_hidden_dim": 5376,
    "time_embed_dim": 2688,
    "rope_freq_dim": 16,
    "rope_theta": 10000.0,
    "norm_eps": 1e-05,
    "qk_norm_eps": 1e-05,
    "final_norm_eps": 1e-05,
    "num_pdd_heads": 6,
}


@pytest.fixture(scope="module")
def image_transformer() -> torch.nn.Module:
    from diffusers import MiniMaxH3ImageTransformer2DModel

    with torch.device("meta"):
        return MiniMaxH3ImageTransformer2DModel(**H3_IMAGE_CONFIG)


def _state_dict_of(fixture_name: str) -> dict[str, torch.Tensor]:
    module = importlib.import_module(f"{fixtures.__name__}.{fixture_name}")
    return {key: torch.zeros(shape) for key, (shape, _dtype) in module.state_dict_keys.items()}


@pytest.mark.parametrize(
    "fixture_name", ["minimax_h3_image_lora_undistill_format", "minimax_h3_image_lora_outpaint_format"]
)
def test_every_layer_of_a_published_h3_image_lora_lands_on_a_matching_linear(
    fixture_name: str, image_transformer: torch.nn.Module
) -> None:
    patch = lora_model_from_minimax_h3_state_dict(_state_dict_of(fixture_name), alpha=None, image=True)

    # q, k, v (from the fused qkv), out, fc1 and fc2 in block 0 and in each of the two refiner blocks.
    assert len(patch.layers) == 3 * 6
    for path, layer in patch.layers.items():
        assert isinstance(layer, LoRALayer)
        module = image_transformer.get_submodule(path.removeprefix(MINIMAX_H3_LORA_TRANSFORMER_PREFIX))
        assert isinstance(module, torch.nn.Linear), path
        assert (layer.up.shape[0], layer.down.shape[1]) == (module.out_features, module.in_features), path


def _head_bank_state_dict(rank: int = 4) -> dict[str, torch.Tensor]:
    # Row block k is filled with k + 1, so a wrong block order or offset rule shows in the values.
    up = torch.cat([torch.full((96, rank), float(k + 1)) for k in range(6)])
    return {
        "diffusion_model.final_layer.video_out.lora_A.weight": torch.randn(rank, 5376),
        "diffusion_model.final_layer.video_out.lora_B.weight": up,
    }


def test_the_fused_output_head_becomes_six_heads_with_offsets_folded_in(image_transformer: torch.nn.Module) -> None:
    state_dict = _head_bank_state_dict()
    patch = lora_model_from_minimax_h3_state_dict(state_dict, image=True)

    assert sorted(patch.layers) == sorted(f"{MINIMAX_H3_LORA_TRANSFORMER_PREFIX}pdd_proj_out.{k}" for k in range(6))
    for k in range(6):
        layer = patch.layers[f"{MINIMAX_H3_LORA_TRANSFORMER_PREFIX}pdd_proj_out.{k}"]
        assert isinstance(layer, LoRALayer)
        # head 0 is block 0 (1.0); head k is block 0 plus block k (1 + (k + 1)).
        expected = 1.0 if k == 0 else 1.0 + (k + 1)
        assert torch.all(layer.up == expected), k
        assert torch.equal(layer.down, state_dict["diffusion_model.final_layer.video_out.lora_A.weight"])
        module = image_transformer.get_submodule(f"pdd_proj_out.{k}")
        assert (layer.up.shape[0], layer.down.shape[1]) == (module.out_features, module.in_features)


def test_the_video_conversion_still_maps_the_output_head_onto_proj_out() -> None:
    patch = lora_model_from_minimax_h3_state_dict(
        {
            "final_layer.video_out.lora_A.weight": torch.zeros(4, 5376),
            "final_layer.video_out.lora_B.weight": torch.zeros(96, 4),
        }
    )
    assert list(patch.layers) == [f"{MINIMAX_H3_LORA_TRANSFORMER_PREFIX}proj_out"]


def test_an_output_head_with_the_wrong_row_count_is_refused() -> None:
    state_dict = {
        "final_layer.video_out.lora_A.weight": torch.zeros(4, 5376),
        "final_layer.video_out.lora_B.weight": torch.zeros(96, 4),
    }
    with pytest.raises(ValueError, match="expected 576"):
        lora_model_from_minimax_h3_state_dict(state_dict, image=True)


def test_audio_layers_are_refused_for_h3_image() -> None:
    state_dict = {
        "audio_patch_proj.lora_A.weight": torch.zeros(4, 64),
        "audio_patch_proj.lora_B.weight": torch.zeros(5376, 4),
    }
    with pytest.raises(ValueError, match="no audio path"):
        lora_model_from_minimax_h3_state_dict(state_dict, image=True)
    # The video transformer has them.
    assert (
        f"{MINIMAX_H3_LORA_TRANSFORMER_PREFIX}audio_proj_in" in lora_model_from_minimax_h3_state_dict(state_dict).layers
    )


class _TinyHeads(torch.nn.Module):
    """Six per-step output heads of the real width (96 rows), on a tiny hidden size, as the pruned transformer has."""

    def __init__(self, hidden: int, bank: torch.Tensor, bank_bias: torch.Tensor) -> None:
        super().__init__()
        self.pdd_proj_out = torch.nn.ModuleList(torch.nn.Linear(hidden, 96) for _ in range(6))
        # The head rule written out here, not taken from the converter: head 0 is block 0, head k is block 0 + block k.
        blocks, bias_blocks = bank.reshape(6, 96, hidden), bank_bias.reshape(6, 96)
        with torch.no_grad():
            for k, head in enumerate(self.pdd_proj_out):
                head.weight.copy_(blocks[0] if k == 0 else blocks[0] + blocks[k])
                head.bias.copy_(bias_blocks[0] if k == 0 else bias_blocks[0] + bias_blocks[k])


@pytest.mark.parametrize("sidecar", [False, True], ids=["direct", "sidecar"])
def test_an_output_head_lora_shifts_each_head_as_it_shifts_the_fused_bank(sidecar: bool) -> None:
    hidden, rank, weight = 8, 3, 0.7
    generator = torch.Generator().manual_seed(0)
    bank = torch.randn(576, hidden, generator=generator)
    bank_bias = torch.randn(576, generator=generator)
    down = torch.randn(rank, hidden, generator=generator)
    up = torch.randn(576, rank, generator=generator)
    x = torch.randn(5, hidden, generator=generator)

    model = _TinyHeads(hidden, bank, bank_bias)
    if sidecar:
        apply_custom_layers_to_model(model)
    patch = lora_model_from_minimax_h3_state_dict(
        {
            "diffusion_model.final_layer.video_out.lora_A.weight": down,
            "diffusion_model.final_layer.video_out.lora_B.weight": up,
        },
        image=True,
    )

    # What the fused 576-row bank gives with the LoRA merged into it, read back through the head rule.
    patched_bank = bank + weight * (up @ down)
    blocks, bias_blocks = patched_bank.reshape(6, 96, hidden), bank_bias.reshape(6, 96)
    expected = [
        x @ (blocks[0] if k == 0 else blocks[0] + blocks[k]).T
        + (bias_blocks[0] if k == 0 else bias_blocks[0] + bias_blocks[k])
        for k in range(6)
    ]

    with LayerPatcher.apply_smart_model_patches(
        model=model,
        patches=[(patch, weight)],
        prefix=MINIMAX_H3_LORA_TRANSFORMER_PREFIX,
        dtype=torch.float32,
        force_sidecar_patching=sidecar,
        force_direct_patching=not sidecar,
    ):
        patched = [head(x) for head in model.pdd_proj_out]
    for k in range(6):
        torch.testing.assert_close(patched[k], expected[k], rtol=1e-5, atol=1e-5, msg=f"head {k}")

    # The patch is undone on exit.
    unpatched_bank_heads = [
        x
        @ (
            bank.reshape(6, 96, hidden)[0]
            if k == 0
            else bank.reshape(6, 96, hidden)[0] + bank.reshape(6, 96, hidden)[k]
        ).T
        + (bank_bias.reshape(6, 96)[0] if k == 0 else bank_bias.reshape(6, 96)[0] + bank_bias.reshape(6, 96)[k])
        for k in range(6)
    ]
    for k in range(6):
        torch.testing.assert_close(model.pdd_proj_out[k](x), unpatched_bank_heads[k], rtol=1e-5, atol=1e-5)
