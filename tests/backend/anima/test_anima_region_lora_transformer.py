import re

import pytest
import torch

from invokeai.backend.anima.regional_lora import ImageGridMask, anima_token_kind
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions.anima_lora_constants import ANIMA_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.region_mask import SequenceRegion, SequenceRegionalLoRAs, TokenKind
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Range
from tests.fixtures.anima_regional_lora import (
    anima_linear_names,
    random_anima_lora,
    tiny_anima_transformer,
    tiny_lllite,
)

# A grid of 4 rows and 6 columns, so that rows and columns cannot be swapped unnoticed.
_HEIGHT, _WIDTH = 4, 6
_TOKENS = _HEIGHT * _WIDTH
_TEXT_LEN = 5
_TEXT_WEIGHTS = [1.0, 1.0, 0.0, 0.0, 0.5]


def _region() -> torch.Tensor:
    region = torch.zeros(_HEIGHT, _WIDTH)
    region[:3, :1] = 1.0
    region[0, 1:4] = 1.0
    region[3, 5] = 1.0
    return region


def _regions(region: torch.Tensor) -> SequenceRegionalLoRAs:
    return SequenceRegionalLoRAs(
        ["region"], lambda _name: region[None], grid_size=(_HEIGHT, _WIDTH), token_kind=anima_token_kind
    )


def _regional(patch: ModelPatchRaw, region: torch.Tensor, text_weights: list[float]) -> ModelPatchRaw:
    regional_loras = _regions(region)
    regional_loras.set_pass([torch.tensor(text_weights)])
    return regional_loras.mask_patch(0, patch, prefix=ANIMA_LORA_TRANSFORMER_PREFIX, name="test")


def _patched(transformer: torch.nn.Module, patches: list[tuple[ModelPatchRaw, float]]):
    return LayerPatcher.apply_smart_model_patches(
        model=transformer,
        patches=patches,
        prefix=ANIMA_LORA_TRANSFORMER_PREFIX,
        dtype=torch.float32,
        force_sidecar_patching=True,
    )


def _forward(transformer: torch.nn.Module, patches: list[tuple[ModelPatchRaw, float]]) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    # Latents of the grid, patch size 2.
    x = torch.randn((1, 16, 1, 2 * _HEIGHT, 2 * _WIDTH), generator=generator)
    context = torch.randn((1, _TEXT_LEN, 16), generator=generator)
    with torch.no_grad(), _patched(transformer, patches):
        return transformer(x=x, timesteps=torch.tensor([0.7]), context=context)


def _module_output(
    transformer: torch.nn.Module, name: str, x: torch.Tensor, patches: list[tuple[ModelPatchRaw, float]]
) -> torch.Tensor:
    with torch.no_grad(), _patched(transformer, patches):
        return transformer.get_submodule(name)(x)


_GRID_SHAPE = (1, 1, _HEIGHT, _WIDTH)
_SEQUENCE_SHAPE = (1, _TOKENS)


@pytest.mark.parametrize(
    ("name", "input_shape", "expected"),
    [
        ("blocks.0.self_attn.q_proj", (1, _TOKENS, 32), "image"),
        ("blocks.0.self_attn.k_proj", (1, _TOKENS, 32), "image"),
        ("blocks.0.self_attn.v_proj", (1, _TOKENS, 32), "image"),
        ("blocks.0.self_attn.output_proj", (1, _TOKENS, 32), "image"),
        ("blocks.0.cross_attn.q_proj", (1, _TOKENS, 32), "image"),
        ("blocks.0.cross_attn.k_proj", (1, _TEXT_LEN, 16), "text"),
        ("blocks.0.cross_attn.v_proj", (1, _TEXT_LEN, 16), "text"),
        ("blocks.0.cross_attn.output_proj", (1, _TOKENS, 32), "image"),
        ("blocks.0.mlp.layer1", (*_GRID_SHAPE, 32), "grid"),
        ("blocks.0.mlp.layer2", (*_GRID_SHAPE, 64), "grid"),
        ("x_embedder.proj.1", (*_GRID_SHAPE, 68), "grid"),
        ("final_layer.linear", (*_GRID_SHAPE, 32), "grid"),
        # As ControlNet-LLLite calls it.
        ("blocks.0.mlp.layer1", (1, _TOKENS, 32), "image"),
    ],
)
def test_residual_is_limited_to_the_region_tokens(name: str, input_shape: tuple[int, ...], expected: str) -> None:
    transformer = tiny_anima_transformer()
    lora = random_anima_lora(transformer, seed=4, names=[name])
    masked = _regional(lora, _region(), _TEXT_WEIGHTS)
    x = torch.randn(input_shape, generator=torch.Generator().manual_seed(2))
    weights = {
        "image": _region().reshape(*_SEQUENCE_SHAPE, 1),
        "text": torch.tensor(_TEXT_WEIGHTS).reshape(1, _TEXT_LEN, 1),
        "grid": _region().reshape(*_GRID_SHAPE, 1),
    }[expected]

    plain = _module_output(transformer, name, x, [])
    plain_residual = _module_output(transformer, name, x, [(lora, 1.0)]) - plain
    masked_output = _module_output(transformer, name, x, [(masked, 1.0)])

    assert plain_residual.abs().amax() > 1e-2
    torch.testing.assert_close(masked_output - plain, plain_residual * weights)
    # Outside the region the module's output is untouched.
    outside = (weights == 0).expand_as(plain)
    assert outside.any() and torch.equal(masked_output[outside], plain[outside])


def test_the_grid_mlp_is_limited_under_controlnet_lllite() -> None:
    name = "blocks.0.mlp.layer1"
    transformer = tiny_anima_transformer()
    lora = random_anima_lora(transformer, seed=4, names=[name])
    masked = _regional(lora, _region(), _TEXT_WEIGHTS)
    x = torch.randn((*_GRID_SHAPE, 32), generator=torch.Generator().manual_seed(2))
    lllite = tiny_lllite(["lllite_dit_blocks_0_mlp_layer1"])
    unbound = _module_output(transformer, name, x, [])
    lllite.apply_to(transformer)
    try:
        lllite.set_cond_image(
            torch.randn((1, 3, 16 * _HEIGHT, 16 * _WIDTH), generator=torch.Generator().manual_seed(3))
        )
        plain = _module_output(transformer, name, x, [])
        plain_residual = _module_output(transformer, name, x, [(lora, 1.0)]) - plain
        masked_residual = _module_output(transformer, name, x, [(masked, 1.0)]) - plain
    finally:
        lllite.restore()

    assert not torch.allclose(plain, unbound, atol=1e-3)
    assert plain_residual.abs().amax() > 1e-2
    torch.testing.assert_close(masked_residual, plain_residual * _region().reshape(*_GRID_SHAPE, 1))


def test_full_image_region_equals_global_lora() -> None:
    transformer = tiny_anima_transformer()
    lora = random_anima_lora(transformer, seed=3)
    region = torch.ones(_HEIGHT, _WIDTH)
    text_weights = _regions(region).text_weights([None], [Range(start=0, end=_TEXT_LEN)])[0]

    plain = _forward(transformer, [])
    global_output = _forward(transformer, [(lora, 0.8)])
    regional_output = _forward(transformer, [(_regional(lora, region, text_weights.tolist()), 0.8)])

    assert not torch.allclose(global_output, plain, atol=1e-2)
    assert torch.equal(regional_output, global_output)
    assert torch.equal(_forward(transformer, []), plain)


def test_empty_region_equals_no_lora() -> None:
    transformer = tiny_anima_transformer()
    lora = random_anima_lora(transformer, seed=3)

    masked = _regional(lora, torch.zeros(_HEIGHT, _WIDTH), [0.0] * _TEXT_LEN)

    assert len(masked.layers) == len(lora.layers)
    torch.testing.assert_close(_forward(transformer, [(masked, 1.0)]), _forward(transformer, []))


@pytest.mark.parametrize(
    ("name", "input_shape"),
    [("blocks.0.self_attn.q_proj", (1, _TOKENS, 32)), ("blocks.0.mlp.layer1", (*_GRID_SHAPE, 32))],
)
def test_two_regions_add_the_sum_of_their_own_residuals(name: str, input_shape: tuple[int, ...]) -> None:
    transformer = tiny_anima_transformer()
    loras = [random_anima_lora(transformer, seed=seed, names=[name]) for seed in (5, 6)]
    regions = {"a": _region(), "b": 1.0 - _region()}
    regional_loras = SequenceRegionalLoRAs(
        ["a", "b"], lambda n: regions[n][None], grid_size=(_HEIGHT, _WIDTH), token_kind=anima_token_kind
    )
    masked = [
        (regional_loras.mask_patch(i, lora, prefix=ANIMA_LORA_TRANSFORMER_PREFIX, name="test"), 1.0)
        for i, lora in enumerate(loras)
    ]
    x = torch.randn(input_shape, generator=torch.Generator().manual_seed(2))
    plain = _module_output(transformer, name, x, [])

    both = _module_output(transformer, name, x, masked) - plain
    single = [_module_output(transformer, name, x, [patch]) - plain for patch in masked]

    assert min(residual.abs().amax() for residual in single) > 1e-2
    torch.testing.assert_close(both, single[0] + single[1])


def test_token_count_mismatch_names_both_lengths() -> None:
    transformer = tiny_anima_transformer()
    lora = random_anima_lora(transformer, seed=4, names=["blocks.0.cross_attn.k_proj"])
    masked = _regional(lora, torch.ones(_HEIGHT, _WIDTH), [1.0] * (_TEXT_LEN - 1))

    with pytest.raises(ValueError, match=r"4 text tokens.*shape \(1, 5, 32\)"):
        _forward(transformer, [(masked, 1.0)])


# Of another size, and of two frames, which the mask would otherwise be broadcast over.
@pytest.mark.parametrize("shape", [(1, 1, 4, 5, 2), (1, 2, 4, 6, 2)])
def test_a_grid_that_the_region_does_not_cover_is_refused(shape: tuple[int, ...]) -> None:
    region = SequenceRegion(torch.ones(_TOKENS))

    with pytest.raises(ValueError, match=f"24 image tokens.*shape {re.escape(str(shape))}"):
        ImageGridMask(region).for_output(torch.zeros(shape))


def test_every_token_linear_of_the_transformer_is_classified() -> None:
    transformer = tiny_anima_transformer()

    assert all(anima_token_kind(name) is not None for name in anima_linear_names(transformer))
    rest = set(anima_linear_names(transformer, all_layers=True)) - set(anima_linear_names(transformer))
    assert {"t_embedder.1.linear_1", "blocks.0.adaln_modulation_mlp.1", "llm_adapter.blocks.0.cross_attn.k_proj"} < rest
    assert all(anima_token_kind(name) is None for name in rest)


@pytest.mark.parametrize(
    ("key", "kind"),
    [
        ("blocks.27.self_attn.k_proj", TokenKind.IMAGE),
        ("blocks.3.cross_attn.output_proj", TokenKind.IMAGE),
        ("blocks.3.cross_attn.k_proj", TokenKind.TEXT),
        ("blocks.3.mlp.layer2", ImageGridMask),
        ("x_embedder.proj.1", ImageGridMask),
        ("final_layer.linear", ImageGridMask),
        ("final_layer.adaln_modulation.1", None),
        ("blocks.3.adaln_modulation_self_attn.2", None),
        ("llm_adapter.blocks.0.self_attn.q_proj", None),
        ("llm_adapter.out_proj", None),
        ("anima_v2_connector.blocks.0.self_attn.q_proj", None),
        # What the converter leaves of a key the model has no module for.
        ("blocks.0.cross_attn.o_proj", None),
    ],
)
def test_token_kind(key: str, kind: object) -> None:
    assert anima_token_kind(key) is kind
