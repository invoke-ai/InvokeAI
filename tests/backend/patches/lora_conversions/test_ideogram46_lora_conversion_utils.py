"""Ideogram 4.6 LoRA conversion: every published layer lands on a module of diffusers' transformer, with its shape.

A layer key that resolves to nothing is not an error at runtime -- the patcher logs it and skips it, and the LoRA
quietly does less than it should. So each layout is converted and resolved against `Ideogram46Transformer2DModel` at the
released geometry on the meta device. The ai-toolkit layout fuses q, k and v into `attention.qkv`, which the model does
not have: that split is checked for exactness against the fused layer.
"""

import pytest
import torch
from diffusers import Ideogram46Transformer2DModel

from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.lora_conversions.ideogram46_lora_constants import IDEOGRAM46_LORA_TRANSFORMER_PREFIX
from invokeai.backend.patches.lora_conversions.ideogram46_lora_conversion_utils import (
    lora_model_from_ideogram46_state_dict,
)
from tests.backend.patches.lora_conversions.lora_state_dicts import (
    ideogram4_lokr_aitoolkit_format,
    ideogram4_lora_aitoolkit_format,
    ideogram4_lora_aitoolkit_unconditional_format,
    ideogram4_lora_diffusers_format,
)


@pytest.fixture(scope="module")
def released_transformer() -> torch.nn.Module:
    with torch.device("meta"):
        return Ideogram46Transformer2DModel()


def _state_dict(keys: dict) -> dict[str, torch.Tensor]:
    return {key: torch.zeros((), dtype=torch.float32).expand(shape) for key, (shape, _dtype) in keys.items()}


@pytest.mark.parametrize(
    "keys",
    [
        ideogram4_lora_aitoolkit_format.state_dict_keys,
        ideogram4_lora_aitoolkit_unconditional_format.state_dict_keys,
        ideogram4_lora_diffusers_format.state_dict_keys,
    ],
    ids=["ai-toolkit", "ai-toolkit-top-level", "diffusers-peft"],
)
def test_every_published_layer_lands_on_a_linear_of_the_transformer_at_its_shape(
    released_transformer: torch.nn.Module, keys: dict
) -> None:
    patch = lora_model_from_ideogram46_state_dict(_state_dict(keys))

    assert patch.layers
    for key, layer in patch.layers.items():
        assert key.startswith(IDEOGRAM46_LORA_TRANSFORMER_PREFIX)
        module = released_transformer.get_submodule(key.removeprefix(IDEOGRAM46_LORA_TRANSFORMER_PREFIX))
        assert isinstance(module, torch.nn.Linear), key
        assert isinstance(layer, LoRALayer)
        assert (layer.up.shape[0], layer.down.shape[1]) == (module.out_features, module.in_features), key


def test_a_fused_qkv_pair_becomes_three_pairs_that_add_exactly_what_it_added() -> None:
    rank, hidden = 4, 12
    generator = torch.Generator().manual_seed(0)
    down = torch.randn(rank, hidden, generator=generator)
    up = torch.randn(3 * hidden, rank, generator=generator)
    state_dict = {
        "diffusion_model.layers.0.attention.qkv.lora_A.weight": down,
        "diffusion_model.layers.0.attention.qkv.lora_B.weight": up,
        "diffusion_model.layers.0.attention.qkv.alpha": torch.tensor(2.0),
    }

    patch = lora_model_from_ideogram46_state_dict(state_dict)

    names = [f"{IDEOGRAM46_LORA_TRANSFORMER_PREFIX}layers.0.attention.{p}" for p in ("to_q", "to_k", "to_v")]
    assert list(patch.layers) == names
    x = torch.randn(5, hidden, generator=generator)
    fused = (x @ down.T @ up.T) * (2.0 / rank)
    for i, name in enumerate(names):
        layer = patch.layers[name]
        assert isinstance(layer, LoRALayer)
        part = (x @ layer.down.T @ layer.up.T) * layer.scale()
        torch.testing.assert_close(part, fused[:, i * hidden : (i + 1) * hidden], rtol=1e-5, atol=1e-5)


def test_the_attention_output_projection_takes_the_diffusers_name() -> None:
    state_dict = _state_dict(
        {
            "diffusion_model.layers.3.attention.o.lora_A.weight": ([8, 4608], "F32"),
            "diffusion_model.layers.3.attention.o.lora_B.weight": ([4608, 8], "F32"),
        }
    )

    assert list(lora_model_from_ideogram46_state_dict(state_dict).layers) == [
        f"{IDEOGRAM46_LORA_TRANSFORMER_PREFIX}layers.3.attention.to_out.0"
    ]


def test_a_lokr_over_the_fused_projection_is_refused_with_its_reason() -> None:
    with pytest.raises(ValueError, match="Kronecker product cannot be split"):
        lora_model_from_ideogram46_state_dict(_state_dict(ideogram4_lokr_aitoolkit_format.state_dict_keys))


def test_a_lokr_over_split_projections_converts() -> None:
    state_dict = {
        "transformer.layers.0.attention.to_q.lokr_w1": torch.zeros(8, 8),
        "transformer.layers.0.attention.to_q.lokr_w2": torch.zeros(576, 576),
    }

    assert list(lora_model_from_ideogram46_state_dict(state_dict).layers) == [
        f"{IDEOGRAM46_LORA_TRANSFORMER_PREFIX}layers.0.attention.to_q"
    ]


def test_the_reference_projection_converts() -> None:
    state_dict = _state_dict(
        {
            "transformer.ref_latent_proj.lora_A.weight": ([8, 512], "F32"),
            "transformer.ref_latent_proj.lora_B.weight": ([4608, 8], "F32"),
        }
    )

    assert list(lora_model_from_ideogram46_state_dict(state_dict).layers) == [
        f"{IDEOGRAM46_LORA_TRANSFORMER_PREFIX}ref_latent_proj"
    ]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"diffusion_model.layers.0.attention.o.lora_magnitude_vector.weight": torch.zeros(4608)}, "DoRA"),
        (
            {"diffusion_model.layers.0.not_a_module.lora_A.weight": torch.zeros(4, 4608)},
            "no Ideogram 4.6 transformer module",
        ),
    ],
)
def test_what_cannot_be_applied_is_refused_instead_of_half_applied(extra: dict, message: str) -> None:
    state_dict = _state_dict(ideogram4_lora_aitoolkit_format.state_dict_keys) | extra

    with pytest.raises(ValueError, match=message):
        lora_model_from_ideogram46_state_dict(state_dict)


def test_a_layer_trained_both_fused_and_split_is_refused() -> None:
    state_dict = {
        "diffusion_model.layers.0.attention.qkv.lora_A.weight": torch.zeros(4, 4608),
        "diffusion_model.layers.0.attention.qkv.lora_B.weight": torch.zeros(13824, 4),
        "diffusion_model.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 4608),
        "diffusion_model.layers.0.attention.to_q.lora_B.weight": torch.zeros(4608, 4),
    }

    with pytest.raises(ValueError, match="both fused and as split"):
        lora_model_from_ideogram46_state_dict(state_dict)


def test_a_diffusers_files_alpha_comes_from_its_header_and_the_file_wins_where_it_has_one() -> None:
    """diffusers' trainer writes `lora_alpha` into `lora_adapter_metadata`, not into the tensors; PEFT scales a layer by
    `lora_alpha / r`."""
    import json

    rank = 4
    down, up = torch.randn(rank, 8), torch.randn(8, rank)
    state_dict = {
        "transformer.layers.0.attention.to_q.lora_A.weight": down,
        "transformer.layers.0.attention.to_q.lora_B.weight": up,
        "transformer.layers.1.attention.to_q.lora_A.weight": down,
        "transformer.layers.1.attention.to_q.lora_B.weight": up,
        "transformer.layers.1.attention.to_q.alpha": torch.tensor(1.0),
    }
    metadata = {"lora_adapter_metadata": json.dumps({"r": rank, "lora_alpha": 16})}

    layers = lora_model_from_ideogram46_state_dict(state_dict, metadata).layers

    key = f"{IDEOGRAM46_LORA_TRANSFORMER_PREFIX}layers.%d.attention.to_q"
    assert layers[key % 0].scale() == pytest.approx(16 / rank)
    assert layers[key % 1].scale() == pytest.approx(1 / rank)
    # Without a header the alpha is the rank: scale 1, as before.
    assert lora_model_from_ideogram46_state_dict(state_dict).layers[key % 0].scale() == pytest.approx(1.0)


def test_a_header_this_cannot_scale_as_peft_would_is_refused() -> None:
    import json

    state_dict = {
        "transformer.layers.0.attention.to_q.lora_A.weight": torch.zeros(4, 4608),
        "transformer.layers.0.attention.to_q.lora_B.weight": torch.zeros(4608, 4),
    }

    with pytest.raises(ValueError, match="rank or alpha per module"):
        lora_model_from_ideogram46_state_dict(
            state_dict, {"lora_adapter_metadata": json.dumps({"r": 4, "rank_pattern": {"to_q": 8}})}
        )
