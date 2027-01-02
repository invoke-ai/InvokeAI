import pytest
import torch

from invokeai.backend.flux.extensions.regional_prompting_extension import RegionalPromptingExtension
from invokeai.backend.flux.regional_lora import flux_token_kind
from invokeai.backend.flux.sampling_utils import generate_img_ids
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.merged_layer_patch import MergedLayerPatch, Range
from invokeai.backend.patches.lora_conversions.flux_lora_constants import FLUX_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.region_mask import SequenceRegionalLoRAs, TokenKind
from tests.fixtures.flux_regional_lora import tiny_flux
from tests.fixtures.sequence_regional_lora import random_lora, random_lora_layer

_TEXT_LEN = 5

_EVERY_KIND = [
    "img_in",
    "txt_in",
    "double_blocks.0.img_attn.proj",
    "double_blocks.0.img_mlp.0",
    "double_blocks.0.img_mlp.2",
    "double_blocks.0.txt_attn.qkv",
    "double_blocks.0.txt_attn.proj",
    "double_blocks.0.txt_mlp.0",
    "double_blocks.0.txt_mlp.2",
    "single_blocks.0.linear2",
    "single_blocks.1.linear1",
    "final_layer.linear",
]


def _lora(transformer: torch.nn.Module) -> ModelPatchRaw:
    patch = random_lora(transformer, FLUX_LORA_TRANSFORMER_PREFIX, seed=3, names=_EVERY_KIND)
    # What diffusers-format LoRAs become: parts of the fused projections.
    generator = torch.Generator().manual_seed(4)
    for key, width in (("double_blocks.0.img_attn.qkv", 16), ("single_blocks.0.linear1", 16)):
        patch.layers[FLUX_LORA_TRANSFORMER_PREFIX + key] = MergedLayerPatch(
            [random_lora_layer(width, width, generator), random_lora_layer(width, width, generator)],
            [Range(0, width), Range(2 * width, 3 * width)],
        )
    return patch


def _forward(transformer: torch.nn.Module) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        return transformer(
            img=torch.randn((1, 16, 64), generator=generator),
            img_ids=generate_img_ids(8, 8, 1, torch.device("cpu"), torch.float32),
            txt=torch.randn((1, _TEXT_LEN, 8), generator=generator),
            txt_ids=torch.zeros(1, _TEXT_LEN, 3),
            y=torch.randn((1, 8), generator=generator),
            timesteps=torch.tensor([0.7]),
            guidance=None,
            timestep_index=0,
            total_num_timesteps=1,
            controlnet_double_block_residuals=None,
            controlnet_single_block_residuals=None,
            ip_adapter_extensions=[],
            regional_prompting_extension=RegionalPromptingExtension(None),  # type: ignore[arg-type]
        )


def _forward_with(transformer: torch.nn.Module, patch: ModelPatchRaw) -> torch.Tensor:
    with LayerPatcher.apply_smart_model_patches(
        model=transformer,
        patches=[(patch, 0.8)],
        prefix=FLUX_LORA_TRANSFORMER_PREFIX,
        dtype=torch.float32,
        force_sidecar_patching=True,
    ):
        return _forward(transformer)


def _regional(patch: ModelPatchRaw, region: torch.Tensor, text_weight: float) -> ModelPatchRaw:
    regional_loras = SequenceRegionalLoRAs(
        ["region"], lambda _name: region[None], grid_size=(4, 4), token_kind=flux_token_kind
    )
    regional_loras.set_pass([torch.full((_TEXT_LEN,), text_weight)])
    return regional_loras.mask_patch(0, patch, prefix=FLUX_LORA_TRANSFORMER_PREFIX, name="test")


@pytest.mark.parametrize(("region", "text_weight", "applies"), [(1.0, 1.0, True), (0.0, 0.0, False)])
def test_full_and_empty_regions(region: float, text_weight: float, applies: bool) -> None:
    transformer = tiny_flux()
    lora = _lora(transformer)
    plain = _forward(transformer)
    global_output = _forward_with(transformer, lora)

    masked = _regional(lora, torch.full((4, 4), region), text_weight)

    assert len(masked.layers) == len(lora.layers)
    assert not torch.allclose(global_output, plain, atol=1e-3)
    torch.testing.assert_close(_forward_with(transformer, masked), global_output if applies else plain)
    torch.testing.assert_close(_forward(transformer), plain)


@pytest.mark.parametrize(
    ("key", "kind"),
    [
        ("img_in", TokenKind.IMAGE),
        ("final_layer.linear", TokenKind.IMAGE),
        ("txt_in", TokenKind.TEXT),
        ("double_blocks.18.img_attn.qkv", TokenKind.IMAGE),
        ("double_blocks.0.img_mlp.2", TokenKind.IMAGE),
        ("double_blocks.0.txt_attn.proj", TokenKind.TEXT),
        ("double_blocks.0.txt_mlp.0", TokenKind.TEXT),
        ("single_blocks.37.linear1", TokenKind.JOINT),
        ("single_blocks.0.linear2", TokenKind.JOINT),
        ("vector_in.in_layer", None),
        ("time_in.out_layer", None),
        ("guidance_in.in_layer", None),
        ("double_blocks.0.img_mod.lin", None),
        ("double_blocks.0.txt_mod.lin", None),
        ("single_blocks.0.modulation.lin", None),
        ("final_layer.adaLN_modulation.1", None),
        ("double_blocks.0.img_attn.norm.key_norm", None),
    ],
)
def test_token_kind(key: str, kind: TokenKind | None) -> None:
    assert flux_token_kind(key) is kind


def test_every_linear_with_tokens_is_classified() -> None:
    transformer = tiny_flux()
    names = [name for name, module in transformer.named_modules() if isinstance(module, torch.nn.Linear)]

    unclassified = {name for name in names if flux_token_kind(name) is None}

    assert all(any(part in name for part in ("_in.", "mod")) for name in unclassified), unclassified
