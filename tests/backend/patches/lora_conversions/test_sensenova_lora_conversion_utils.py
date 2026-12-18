import pytest
import torch

from invokeai.backend.patches.lora_conversions.sensenova_lora_conversion_utils import (
    SENSENOVA_LORA_TRANSFORMER_PREFIX,
    has_sensenova_lora_keys,
    lora_model_from_sensenova_state_dict,
    sensenova_lora_defect,
)

_PREFIX = "language_model.model.layers.0."
_TARGET = _PREFIX + "self_attn.k_proj_mot_gen"


def _adapter(device: str = "meta") -> dict[str, torch.Tensor]:
    return {
        f"{_TARGET}.lora_down.weight": torch.ones((4, 4096), device=device),
        f"{_TARGET}.lora_up.weight": torch.ones((1024, 4), device=device),
        f"{_TARGET}.alpha": torch.tensor(2.0, device=device),
    }


@pytest.mark.parametrize(
    "module,out_features,in_features",
    [
        ("mlp_mot_gen.down_proj", 4096, 12288),
        ("mlp_mot_gen.gate_proj", 12288, 4096),
        ("mlp_mot_gen.up_proj", 12288, 4096),
        ("self_attn.q_proj_mot_gen", 4096, 4096),
        ("self_attn.k_proj_mot_gen", 1024, 4096),
        ("self_attn.v_proj_mot_gen", 1024, 4096),
        ("self_attn.o_proj_mot_gen", 4096, 4096),
    ],
)
def test_recognizes_native_generation_projection(
    module: str,
    out_features: int,
    in_features: int,
):
    target = _PREFIX + module

    state_dict = {
        f"{target}.lora_down.weight": torch.empty((128, in_features), device="meta"),
        f"{target}.lora_up.weight": torch.empty((out_features, 128), device="meta"),
        f"{target}.alpha": torch.empty((), device="meta"),
    }

    assert has_sensenova_lora_keys(list(state_dict))
    assert sensenova_lora_defect(state_dict) is None


def test_conversion_preserves_native_target_and_scaling():
    state_dict = _adapter("cpu")
    patch = lora_model_from_sensenova_state_dict(state_dict)

    layer = patch.layers[SENSENOVA_LORA_TRANSFORMER_PREFIX + _TARGET]

    params = layer.get_parameters(
        {"weight": torch.zeros((1024, 4096))},
        weight=0.5,
    )

    # B @ A = 4. Alpha/rank = 2/4. Strength = 0.5.
    torch.testing.assert_close(
        params["weight"],
        torch.ones((1024, 4096)),
    )


def test_missing_alpha_uses_rank_scaling():
    state_dict = _adapter("cpu")
    del state_dict[f"{_TARGET}.alpha"]

    patch = lora_model_from_sensenova_state_dict(state_dict)
    layer = patch.layers[SENSENOVA_LORA_TRANSFORMER_PREFIX + _TARGET]

    params = layer.get_parameters(
        {"weight": torch.zeros((1024, 4096))},
        weight=0.5,
    )

    torch.testing.assert_close(
        params["weight"],
        torch.full((1024, 4096), 2.0),
    )


def test_rejects_incomplete_pair():
    state_dict = _adapter()
    del state_dict[f"{_TARGET}.lora_up.weight"]

    assert "Incomplete" in sensenova_lora_defect(state_dict)

    with pytest.raises(ValueError, match="Incomplete"):
        lora_model_from_sensenova_state_dict(state_dict)


def test_rejects_rank_mismatch():
    state_dict = _adapter()
    state_dict[f"{_TARGET}.lora_up.weight"] = torch.empty((1024, 5), device="meta")

    assert "rank mismatch" in sensenova_lora_defect(state_dict)


def test_rejects_incompatible_dimensions():
    state_dict = _adapter()
    state_dict[f"{_TARGET}.lora_up.weight"] = torch.empty((4096, 4), device="meta")

    assert "weight shape" in sensenova_lora_defect(state_dict)


def test_rejects_invalid_alpha_shape():
    state_dict = _adapter()
    state_dict[f"{_TARGET}.alpha"] = torch.empty((2,), device="meta")

    assert "alpha" in sensenova_lora_defect(state_dict)


def test_rejects_nonfinite_alpha():
    state_dict = _adapter("cpu")
    state_dict[f"{_TARGET}.alpha"] = torch.tensor(float("nan"))

    with pytest.raises(ValueError, match="Non-finite"):
        lora_model_from_sensenova_state_dict(state_dict)


@pytest.mark.parametrize(
    "target",
    [
        "language_model.model.layers.42.self_attn.k_proj_mot_gen",
        "language_model.model.layers.0.self_attn.k_proj",
        "language_model.model.layers.0.mlp.down_proj",
        "language_model.lm_head",
        "vision_model.proj",
    ],
)
def test_rejects_unsupported_target(target: str):
    state_dict = {key.replace(_TARGET, target): value for key, value in _adapter().items()}

    assert "Unsupported" in sensenova_lora_defect(state_dict)


def test_rejects_mixed_expert_adapter():
    state_dict = _adapter()
    state_dict.update({key.replace("_mot_gen", ""): value for key, value in _adapter().items()})

    assert "Unsupported" in sensenova_lora_defect(state_dict)


def test_empty_adapter_is_rejected():
    assert sensenova_lora_defect({}) is not None


def test_base_checkpoint_is_not_recognized_as_lora():
    assert not has_sensenova_lora_keys([f"{_TARGET}.weight"])
