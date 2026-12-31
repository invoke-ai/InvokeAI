import pytest
import torch

from invokeai.backend.krea2.regional_lora import TextAsBatchMask, krea2_token_kind
from invokeai.backend.krea2.sampling_utils import prepare_position_ids
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions.krea2_lora_constants import KREA2_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.patches.region_mask import SequenceRegion, SequenceRegionalLoRAs, TokenKind
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import Range
from tests.fixtures.krea2_regional_lora import krea2_linear_names, random_krea2_lora, tiny_krea2_transformer

_TEXT_LEN = 5
_GRID = 4
# The left half of a 4x4 token grid, row by row.
_LEFT = [1.0, 1.0, 0.0, 0.0] * 4


def _inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return {
        "hidden_states": torch.randn((1, _GRID * _GRID, 64), generator=generator),
        "encoder_hidden_states": torch.randn((1, _TEXT_LEN, 12, 8), generator=generator),
        "timestep": torch.tensor([0.7]),
        "position_ids": prepare_position_ids(_TEXT_LEN, _GRID, _GRID, torch.device("cpu")),
    }


def _forward(transformer: torch.nn.Module) -> torch.Tensor:
    with torch.no_grad():
        return transformer(**_inputs(), return_dict=False)[0]


def _forward_with(transformer: torch.nn.Module, patch: ModelPatchRaw) -> torch.Tensor:
    with LayerPatcher.apply_smart_model_patches(
        model=transformer,
        patches=[(patch, 0.8)],
        prefix=KREA2_LORA_TRANSFORMER_PREFIX,
        dtype=torch.float32,
        force_sidecar_patching=True,
    ):
        return _forward(transformer)


def _regions(region: torch.Tensor) -> SequenceRegionalLoRAs:
    return SequenceRegionalLoRAs(
        ["region"], lambda _name: region[None], grid_size=(_GRID, _GRID), token_kind=krea2_token_kind
    )


def _regional(patch: ModelPatchRaw, region: torch.Tensor, text_weights: torch.Tensor) -> ModelPatchRaw:
    regional_loras = _regions(region)
    regional_loras.set_pass([text_weights])
    return regional_loras.mask_patch(0, patch, prefix=KREA2_LORA_TRANSFORMER_PREFIX, name="test")


def test_full_image_region_equals_global_lora() -> None:
    transformer = tiny_krea2_transformer()
    lora = random_krea2_lora(transformer, seed=3)
    region = torch.ones(_GRID, _GRID)
    text_weights = _regions(region).text_weights([None], [Range(start=0, end=_TEXT_LEN)])[0]

    plain = _forward(transformer)
    global_output = _forward_with(transformer, lora)
    regional_output = _forward_with(transformer, _regional(lora, region, text_weights))

    assert not torch.allclose(global_output, plain, atol=1e-3)
    torch.testing.assert_close(regional_output, global_output)
    torch.testing.assert_close(_forward(transformer), plain)


def test_empty_region_equals_no_lora() -> None:
    transformer = tiny_krea2_transformer()
    lora = random_krea2_lora(transformer, seed=3)

    masked = _regional(lora, torch.zeros(_GRID, _GRID), torch.zeros(_TEXT_LEN))

    assert len(masked.layers) == len(lora.layers)
    torch.testing.assert_close(_forward_with(transformer, masked), _forward(transformer))


@pytest.mark.parametrize(
    ("name", "input_shape", "weights_shape", "expected"),
    [
        ("img_in", (1, 16, 64), (1, 16, 1), _LEFT),
        ("final_layer.linear", (1, 16, 16), (1, 16, 1), _LEFT),
        ("txt_in.linear_1", (1, 5, 8), (1, 5, 1), [1.0, 1.0, 0.0, 0.0, 0.5]),
        ("text_fusion.refiner_blocks.0.attn.to_q", (1, 5, 8), (1, 5, 1), [1.0, 1.0, 0.0, 0.0, 0.5]),
        ("transformer_blocks.0.attn.to_q", (1, 21, 16), (1, 21, 1), [1.0, 1.0, 0.0, 0.0, 0.5, *_LEFT]),
        # Every text token is its own batch row, of 12 encoder layers.
        ("text_fusion.layerwise_blocks.0.attn.to_q", (5, 12, 8), (5, 1, 1), [1.0, 1.0, 0.0, 0.0, 0.5]),
        # The encoder layers are on the last axis, so the output is (B, L, C, 1).
        ("text_fusion.projector", (1, 5, 8, 12), (1, 5, 1, 1), [1.0, 1.0, 0.0, 0.0, 0.5]),
    ],
)
def test_residual_is_limited_to_the_region_tokens(
    name: str, input_shape: tuple[int, ...], weights_shape: tuple[int, ...], expected: list[float]
) -> None:
    transformer = tiny_krea2_transformer()
    lora = random_krea2_lora(transformer, seed=4, names=[name])
    masked = _regional(lora, torch.tensor(_LEFT).reshape(_GRID, _GRID), torch.tensor([1.0, 1.0, 0.0, 0.0, 0.5]))
    x = torch.randn(input_shape, generator=torch.Generator().manual_seed(2))
    module = transformer.get_submodule(name)

    def output(patch: ModelPatchRaw | None) -> torch.Tensor:
        with (
            torch.no_grad(),
            LayerPatcher.apply_smart_model_patches(
                model=transformer,
                patches=[(patch, 1.0)] if patch is not None else [],
                prefix=KREA2_LORA_TRANSFORMER_PREFIX,
                dtype=torch.float32,
                force_sidecar_patching=True,
            ),
        ):
            return module(x)

    plain_residual = output(lora) - output(None)
    masked_residual = output(masked) - output(None)

    assert plain_residual.abs().amax() > 1e-2
    torch.testing.assert_close(masked_residual, plain_residual * torch.tensor(expected).reshape(weights_shape))


def test_token_count_mismatch_names_both_lengths() -> None:
    transformer = tiny_krea2_transformer()
    lora = random_krea2_lora(transformer, seed=4, names=["transformer_blocks.0.attn.to_q"])
    masked = _regional(lora, torch.ones(_GRID, _GRID), torch.ones(_TEXT_LEN - 1))

    with pytest.raises(ValueError, match=r"20 joint tokens.*shape \(1, 21, 16\)"):
        _forward_with(transformer, masked)


def test_every_token_linear_of_the_transformer_is_classified() -> None:
    transformer = tiny_krea2_transformer()

    assert all(krea2_token_kind(name) is not None for name in krea2_linear_names(transformer))
    time_layers = set(krea2_linear_names(transformer, time_layers=True)) - set(krea2_linear_names(transformer))
    assert time_layers and all(krea2_token_kind(name) is None for name in time_layers)


@pytest.mark.parametrize(
    ("key", "kind"),
    [
        ("img_in", TokenKind.IMAGE),
        ("final_layer.linear", TokenKind.IMAGE),
        ("txt_in.linear_2", TokenKind.TEXT),
        ("text_fusion.projector", TokenKind.TEXT),
        ("text_fusion.layerwise_blocks.1.ff.up", TextAsBatchMask),
        ("transformer_blocks.3.ff.down", TokenKind.JOINT),
        ("transformer_blocks.3.scale_shift_table", None),
        ("transformer_blocks.3.norm1", None),
        ("transformer_blocks.3.attn.norm_q", None),
        ("final_layer.norm", None),
        ("final_layer.scale_shift_table", None),
        ("txt_in.norm", None),
        # What the converter leaves of a key it does not know.
        ("blocks.0.mod.lin", None),
    ],
)
def test_token_kind(key: str, kind: object) -> None:
    assert krea2_token_kind(key) is kind


def test_the_layerwise_mask_repeats_the_text_weights_for_each_sample_of_a_batch() -> None:
    region = SequenceRegion(torch.zeros(4))
    region.set_text_weights(torch.tensor([1.0, 0.0, 0.5]))

    # Two samples of three text tokens, each token a row.
    mask = TextAsBatchMask(region).for_output(torch.zeros(6, 2, 4))

    assert mask.flatten().tolist() == [1.0, 0.0, 0.5] * 2
