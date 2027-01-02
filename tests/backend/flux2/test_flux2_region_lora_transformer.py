import pytest
import torch

from invokeai.backend.flux2.regional_lora import flux2_token_kind
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions.flux_lora_constants import FLUX_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.region_mask import SequenceRegionalLoRAs, TokenKind
from tests.fixtures.flux2_regional_lora import tiny_flux2
from tests.fixtures.sequence_regional_lora import random_lora

_TEXT_LEN = 5
_DOUBLE = [
    f"transformer_blocks.0.{name}"
    for name in (
        "attn.to_q",
        "attn.to_k",
        "attn.to_v",
        "attn.to_out.0",
        "attn.add_q_proj",
        "attn.add_k_proj",
        "attn.add_v_proj",
        "attn.to_add_out",
        "ff.linear_in",
        "ff.linear_out",
        "ff_context.linear_in",
        "ff_context.linear_out",
    )
]
_EVERY_KIND = [
    "x_embedder",
    "context_embedder",
    *_DOUBLE,
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
    "single_transformer_blocks.1.attn.to_out",
    "proj_out",
]


def _forward(transformer: torch.nn.Module) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        return transformer(
            hidden_states=torch.randn((1, 16, 128), generator=generator),
            encoder_hidden_states=torch.randn((1, _TEXT_LEN, 16), generator=generator),
            timestep=torch.tensor([0.7]),
            img_ids=torch.cartesian_prod(torch.arange(1), torch.arange(4), torch.arange(4), torch.arange(1)),
            txt_ids=torch.zeros(_TEXT_LEN, 4, dtype=torch.long),
            guidance=torch.tensor([1.0]),
            return_dict=False,
        )[0]


def _forward_with(transformer: torch.nn.Module, patch: ModelPatchRaw) -> torch.Tensor:
    with LayerPatcher.apply_smart_model_patches(
        model=transformer,
        patches=[(patch, 0.8)],
        prefix=FLUX_LORA_TRANSFORMER_PREFIX,
        dtype=torch.float32,
        force_sidecar_patching=True,
    ):
        return _forward(transformer)


@pytest.mark.parametrize(("region", "text_weight", "applies"), [(1.0, 1.0, True), (0.0, 0.0, False)])
def test_full_and_empty_regions(region: float, text_weight: float, applies: bool) -> None:
    transformer = tiny_flux2()
    lora = random_lora(transformer, FLUX_LORA_TRANSFORMER_PREFIX, seed=3, names=_EVERY_KIND)
    regional_loras = SequenceRegionalLoRAs(
        ["region"], lambda _name: torch.full((1, 4, 4), region), grid_size=(4, 4), token_kind=flux2_token_kind
    )
    regional_loras.set_pass([torch.full((_TEXT_LEN,), text_weight)])
    plain = _forward(transformer)
    global_output = _forward_with(transformer, lora)

    masked = regional_loras.mask_patch(0, lora, prefix=FLUX_LORA_TRANSFORMER_PREFIX, name="test")

    assert len(masked.layers) == len(lora.layers)
    assert not torch.allclose(global_output, plain, atol=1e-3)
    torch.testing.assert_close(_forward_with(transformer, masked), global_output if applies else plain)
    torch.testing.assert_close(_forward(transformer), plain)


@pytest.mark.parametrize(
    ("key", "kind"),
    [
        ("x_embedder", TokenKind.IMAGE),
        ("proj_out", TokenKind.IMAGE),
        ("context_embedder", TokenKind.TEXT),
        ("transformer_blocks.7.attn.to_out.0", TokenKind.IMAGE),
        ("transformer_blocks.0.ff.linear_in", TokenKind.IMAGE),
        ("transformer_blocks.0.attn.to_add_out", TokenKind.TEXT),
        ("transformer_blocks.0.attn.add_k_proj", TokenKind.TEXT),
        ("transformer_blocks.0.ff_context.linear_out", TokenKind.TEXT),
        ("single_transformer_blocks.47.attn.to_qkv_mlp_proj", TokenKind.JOINT),
        ("single_transformer_blocks.0.attn.to_out", TokenKind.JOINT),
        ("time_guidance_embed.timestep_embedder.linear_1", None),
        ("double_stream_modulation_img.linear", None),
        ("double_stream_modulation_txt.linear", None),
        ("single_stream_modulation.linear", None),
        ("norm_out.linear", None),
        ("transformer_blocks.0.attn.norm_q", None),
    ],
)
def test_token_kind(key: str, kind: TokenKind | None) -> None:
    assert flux2_token_kind(key) is kind


def test_every_linear_with_tokens_is_classified() -> None:
    transformer = tiny_flux2()
    names = [name for name, module in transformer.named_modules() if isinstance(module, torch.nn.Linear)]

    unclassified = {name for name in names if flux2_token_kind(name) is None}

    assert all(any(part in name for part in ("time_guidance", "modulation", "norm_out")) for name in unclassified)
