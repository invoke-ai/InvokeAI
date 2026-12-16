import logging

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_linear import (
    linear_lora_forward,
)
from invokeai.backend.patches.layers.lokr_layer import LoKRLayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.layers.merged_layer_patch import MergedLayerPatch
from invokeai.backend.patches.layers.utils import any_lora_layer_from_state_dict
from invokeai.backend.patches.lora_conversions.sdxl_lora_conversion_utils import lora_model_from_sdxl_state_dict

# A single UNet attention projection, expressed under both naming conventions. Both map to the same diffusers module.
STABILITY_MODULE = "lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q"
DIFFUSERS_MODULE = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q"

IN_FEATURES = 640
OUT_FEATURES = 640
RANK = 4


def _lora_keys(
    module_key: str, seed: int, rank: int = RANK, alpha: float | None = None, bias: bool = False
) -> dict[str, torch.Tensor]:
    """Build the state_dict entries for one plain LoRA layer, with values that depend on `seed`.

    `alpha` defaults to the rank, i.e. a scale of 1.0.
    """
    generator = torch.Generator().manual_seed(seed)
    keys = {
        f"{module_key}.lora_down.weight": torch.randn(rank, IN_FEATURES, generator=generator),
        f"{module_key}.lora_up.weight": torch.randn(OUT_FEATURES, rank, generator=generator),
        f"{module_key}.alpha": torch.tensor(float(rank if alpha is None else alpha)),
    }
    if bias:
        keys |= _bias_keys(module_key, torch.randn(OUT_FEATURES, generator=generator))
    return keys


def _bias_keys(module_key: str, bias: torch.Tensor) -> dict[str, torch.Tensor]:
    """A LyCORIS-style sparse bias, stored as COO indices and values."""
    return {
        f"{module_key}.bias_indices": torch.arange(bias.numel()).unsqueeze(0),
        f"{module_key}.bias_values": bias,
        f"{module_key}.bias_size": torch.tensor(bias.shape),
    }


def _residual(state_dict: dict[str, torch.Tensor], weight: float = 1.0) -> dict[str, torch.Tensor]:
    """The residual that the converted DIFFUSERS_MODULE layer adds to a zero Linear."""
    layer = lora_model_from_sdxl_state_dict(state_dict, name="test-lora").layers[DIFFUSERS_MODULE]
    return layer.get_parameters(
        {"weight": torch.zeros(OUT_FEATURES, IN_FEATURES), "bias": torch.zeros(OUT_FEATURES)}, weight
    )


def _expected_lora_weight(state_dict: dict[str, torch.Tensor], module_key: str) -> torch.Tensor:
    """(alpha / rank) * up @ down, written out here rather than read back from LoRALayer."""
    up = state_dict[f"{module_key}.lora_up.weight"]
    down = state_dict[f"{module_key}.lora_down.weight"]
    return (
        state_dict[f"{module_key}.alpha"].item()
        / down.shape[0]
        * (up.reshape(up.shape[0], -1) @ down.reshape(down.shape[0], -1))
    )


def _text_encoder_keys() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    return {
        "lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight": torch.randn(
            RANK, 768, generator=generator
        ),
        "lora_te1_text_model_encoder_layers_0_self_attn_q_proj.lora_up.weight": torch.randn(
            768, RANK, generator=generator
        ),
        "lora_te1_text_model_encoder_layers_0_self_attn_q_proj.alpha": torch.tensor(float(RANK)),
    }


@pytest.mark.parametrize("module_key", [STABILITY_MODULE, DIFFUSERS_MODULE], ids=["stability", "diffusers"])
def test_single_format_state_dict_produces_diffusers_keyed_lora_layers(module_key: str):
    state_dict = _lora_keys(module_key, seed=1) | _text_encoder_keys()

    model = lora_model_from_sdxl_state_dict(state_dict, name="test-lora")

    # Both naming conventions must end up under the diffusers module key, and the text encoder passes through.
    assert set(model.layers) == {DIFFUSERS_MODULE, "lora_te1_text_model_encoder_layers_0_self_attn_q_proj"}
    assert isinstance(model.layers[DIFFUSERS_MODULE], LoRALayer)


def test_plain_halves_with_different_scales_become_one_rank_concatenated_lora():
    """Plain LoRA halves combine into a single LoRALayer, which is what selects the low-rank sidecar forward."""
    stability_sd = _lora_keys(STABILITY_MODULE, seed=1, rank=4, alpha=1.0)
    diffusers_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, rank=8, alpha=8.0)

    layer = lora_model_from_sdxl_state_dict(stability_sd | diffusers_sd, name="test-lora").layers[DIFFUSERS_MODULE]

    assert type(layer) is LoRALayer
    assert layer.up.shape[1] == 12
    expected = _expected_lora_weight(stability_sd, STABILITY_MODULE) + _expected_lora_weight(
        diffusers_sd, DIFFUSERS_MODULE
    )
    torch.testing.assert_close(_residual(stability_sd | diffusers_sd)["weight"], expected)


def test_non_plain_summed_halves_apply_the_patch_weight_once_to_weight_and_bias():
    generator = torch.Generator().manual_seed(7)
    lokr_sd = {
        f"{STABILITY_MODULE}.lokr_w1": torch.randn(8, 8, generator=generator),
        f"{STABILITY_MODULE}.lokr_w2": torch.randn(80, 80, generator=generator),
        f"{STABILITY_MODULE}.alpha": torch.tensor(1.0),
    }
    lora_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, rank=8, alpha=4.0, bias=True)
    state_dict = lokr_sd | lora_sd

    layer = lora_model_from_sdxl_state_dict(state_dict, name="test-lora").layers[DIFFUSERS_MODULE]
    assert isinstance(layer, MergedLayerPatch)
    residual = _residual(state_dict, 0.7)

    lokr_weight = torch.kron(lokr_sd[f"{STABILITY_MODULE}.lokr_w1"], lokr_sd[f"{STABILITY_MODULE}.lokr_w2"])
    torch.testing.assert_close(
        residual["weight"], 0.7 * (lokr_weight + _expected_lora_weight(lora_sd, DIFFUSERS_MODULE)), rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(residual["bias"], 0.7 * 0.5 * lora_sd[f"{DIFFUSERS_MODULE}.bias_values"])


def test_halves_that_share_a_scale_keep_their_stored_factors_bit_for_bit():
    stability_sd = _lora_keys(STABILITY_MODULE, seed=1, rank=4, alpha=1.0)
    diffusers_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, rank=8, alpha=2.0)  # both scale 0.25

    layer = lora_model_from_sdxl_state_dict(stability_sd | diffusers_sd, name="test-lora").layers[DIFFUSERS_MODULE]

    assert torch.equal(layer.up[:, :4], stability_sd[f"{STABILITY_MODULE}.lora_up.weight"])
    assert torch.equal(layer.up[:, 4:], diffusers_sd[f"{DIFFUSERS_MODULE}.lora_up.weight"])
    assert torch.equal(layer.down[:4], stability_sd[f"{STABILITY_MODULE}.lora_down.weight"])
    assert torch.equal(layer.down[4:], diffusers_sd[f"{DIFFUSERS_MODULE}.lora_down.weight"])
    assert layer.scale() == 0.25


def test_halves_with_zero_scale_add_nothing():
    state_dict = _lora_keys(STABILITY_MODULE, seed=1, alpha=0.0, bias=True) | _lora_keys(
        DIFFUSERS_MODULE, seed=2, alpha=0.0, bias=True
    )

    residual = _residual(state_dict)

    assert not residual["weight"].any()
    assert not residual["bias"].any()


@pytest.mark.parametrize("other_dtype", [torch.float8_e4m3fn, torch.float16], ids=["fp8+fp8", "fp8+fp16"])
def test_float8_halves_are_summed(other_dtype: torch.dtype):
    stability_sd = _lora_keys(STABILITY_MODULE, seed=1, rank=4, alpha=1.0)
    diffusers_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, rank=8, alpha=4.0)
    stability_sd = _as_dtype(stability_sd, torch.float8_e4m3fn)
    diffusers_sd = _as_dtype(diffusers_sd, other_dtype)

    residual = _residual(stability_sd | diffusers_sd)["weight"]

    float32_sd = {k: v.float() for k, v in (stability_sd | diffusers_sd).items()}
    expected = _expected_lora_weight(float32_sd, STABILITY_MODULE) + _expected_lora_weight(float32_sd, DIFFUSERS_MODULE)
    torch.testing.assert_close(residual, expected, rtol=1e-4, atol=1e-3)


def _as_dtype(state_dict: dict[str, torch.Tensor], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    return {k: v.to(dtype) if k.endswith((".weight", ".bias_values")) else v for k, v in state_dict.items()}


def test_float8_and_float16_halves_of_the_same_rank_are_summed():
    stability_sd = _as_dtype(_lora_keys(STABILITY_MODULE, seed=1, alpha=2.0), torch.float8_e4m3fn)
    diffusers_sd = _as_dtype(_lora_keys(DIFFUSERS_MODULE, seed=2, alpha=1.0), torch.float16)

    residual = _residual(stability_sd | diffusers_sd)["weight"]

    float32_sd = {k: v.float() for k, v in (stability_sd | diffusers_sd).items()}
    expected = _expected_lora_weight(float32_sd, STABILITY_MODULE) + _expected_lora_weight(float32_sd, DIFFUSERS_MODULE)
    torch.testing.assert_close(residual, expected, rtol=1e-4, atol=1e-3)


def test_float8_and_float16_copies_with_the_same_values_collapse_to_one(caplog: pytest.LogCaptureFixture):
    float8_sd = _as_dtype(_lora_keys(STABILITY_MODULE, seed=1), torch.float8_e4m3fn)
    # The float16 copy holds exactly the values that the float8 copy stores.
    float16_sd = {
        k.replace(STABILITY_MODULE, DIFFUSERS_MODULE): v.to(torch.float16) if "lora_" in k else v
        for k, v in float8_sd.items()
    }

    with caplog.at_level(logging.INFO):
        layer = lora_model_from_sdxl_state_dict(float8_sd | float16_sd, name="my-merged-lora").layers[DIFFUSERS_MODULE]

    assert type(layer) is LoRALayer and layer.up.shape[1] == RANK
    assert [r.levelno for r in caplog.records if "my-merged-lora" in r.getMessage()] == [logging.INFO]


def test_float8_half_with_a_sparse_bias_is_summed():
    stability_sd = _lora_keys(STABILITY_MODULE, seed=1, alpha=2.0, bias=True)
    stability_sd = _as_dtype(stability_sd, torch.float8_e4m3fn)
    diffusers_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, alpha=1.0)

    residual = _residual(stability_sd | diffusers_sd)

    torch.testing.assert_close(residual["bias"], 0.5 * stability_sd[f"{STABILITY_MODULE}.bias_values"].float())


def test_plain_halves_sum_their_biases_with_their_own_scales():
    stability_sd = _lora_keys(STABILITY_MODULE, seed=1, rank=4, alpha=1.0, bias=True)
    diffusers_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, rank=8, alpha=4.0, bias=True)
    state_dict = stability_sd | diffusers_sd

    residual = _residual(state_dict, 0.7)

    # LoRALayerBase scales the bias by alpha / rank, once per half.
    expected_bias = 0.7 * (
        0.25 * stability_sd[f"{STABILITY_MODULE}.bias_values"] + 0.5 * diffusers_sd[f"{DIFFUSERS_MODULE}.bias_values"]
    )
    torch.testing.assert_close(residual["bias"], expected_bias)


def test_plain_halves_where_only_one_has_a_bias():
    stability_sd = _lora_keys(STABILITY_MODULE, seed=1, rank=4, alpha=2.0, bias=True)
    diffusers_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, rank=8, alpha=8.0)

    residual = _residual(stability_sd | diffusers_sd)

    torch.testing.assert_close(residual["bias"], 0.5 * stability_sd[f"{STABILITY_MODULE}.bias_values"])


def _locon_keys(module_key: str, seed: int, up_is_2d: bool = False, down_is_2d: bool = False, kernel: int = 3):
    """A LoCon on a Conv2d(32 -> 64, kernel)."""
    generator = torch.Generator().manual_seed(seed)
    rank = 4
    down = (
        torch.randn(rank, 32, 1, 1, generator=generator)
        if down_is_2d
        else torch.randn(rank, 32, kernel, kernel, generator=generator)
    )
    up = torch.randn(64, rank, 1, 1, generator=generator)
    return {
        f"{module_key}.lora_down.weight": down.reshape(rank, 32) if down_is_2d else down,
        f"{module_key}.lora_up.weight": up.reshape(64, rank) if up_is_2d else up,
        f"{module_key}.alpha": torch.tensor(2.0),
    }


def _conv_weight(state_dict: dict[str, torch.Tensor], module_key: str, kernel: int) -> torch.Tensor:
    up = state_dict[f"{module_key}.lora_up.weight"].reshape(64, -1)
    down = state_dict[f"{module_key}.lora_down.weight"].reshape(4, -1)
    return (0.5 * up @ down).reshape(64, 32, kernel, kernel)


CONV_STABILITY = "lora_unet_input_blocks_1_0_in_layers_2"
CONV_DIFFUSERS = "lora_unet_down_blocks_0_resnets_0_conv1"


def _conv_parameters(
    state_dict: dict[str, torch.Tensor], kernel: int, module_key: str = CONV_DIFFUSERS
) -> torch.Tensor:
    layer = lora_model_from_sdxl_state_dict(state_dict, name="test-lora").layers[module_key]
    return layer.get_parameters({"weight": torch.zeros(64, 32, kernel, kernel)}, 1.0)["weight"]


def test_3x3_locon_halves_are_summed():
    stability_sd = _locon_keys(CONV_STABILITY, seed=1)
    diffusers_sd = _locon_keys(CONV_DIFFUSERS, seed=2)

    layer = lora_model_from_sdxl_state_dict(stability_sd | diffusers_sd, name="test-lora").layers[CONV_DIFFUSERS]

    assert type(layer) is LoRALayer
    expected = _conv_weight(stability_sd, CONV_STABILITY, 3) + _conv_weight(diffusers_sd, CONV_DIFFUSERS, 3)
    torch.testing.assert_close(_conv_parameters(stability_sd | diffusers_sd, 3), expected)


def test_1x1_conv_factors_stored_as_2d_and_4d_are_summed():
    """SDXL's skip connection is a real 1x1 conv; one half stores its factors flat, the other as 1x1 kernels."""
    stability_key = "lora_unet_input_blocks_4_0_skip_connection"
    diffusers_key = "lora_unet_down_blocks_1_resnets_0_conv_shortcut"
    stability_sd = _locon_keys(stability_key, seed=1, up_is_2d=True, down_is_2d=True, kernel=1)
    diffusers_sd = _locon_keys(diffusers_key, seed=2, kernel=1)

    expected = _conv_weight(stability_sd, stability_key, 1) + _conv_weight(diffusers_sd, diffusers_key, 1)
    torch.testing.assert_close(_conv_parameters(stability_sd | diffusers_sd, 1, diffusers_key), expected)


@pytest.mark.parametrize("flat_halves", [0, 1], ids=["both-4d", "one-4d-one-2d"])
def test_linear_halves_stored_as_4d_1x1_run_through_the_sidecar_forward(flat_halves: int):
    """The sidecar fast path feeds the factors to F.linear, which needs 2-D tensors."""
    stability_sd = _lora_keys(STABILITY_MODULE, seed=1, rank=4, alpha=1.0)
    diffusers_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, rank=8, alpha=4.0)
    for module_key, sd in [(DIFFUSERS_MODULE, diffusers_sd), (STABILITY_MODULE, stability_sd)][flat_halves:]:
        for key in (f"{module_key}.lora_down.weight", f"{module_key}.lora_up.weight"):
            sd[key] = sd[key].reshape(*sd[key].shape, 1, 1)

    layer = lora_model_from_sdxl_state_dict(stability_sd | diffusers_sd, name="test-lora").layers[DIFFUSERS_MODULE]

    assert type(layer) is LoRALayer
    input = torch.randn(3, IN_FEATURES, generator=torch.Generator().manual_seed(7))
    expected = (
        0.7
        * input
        @ (
            _expected_lora_weight(stability_sd, STABILITY_MODULE)
            + _expected_lora_weight(diffusers_sd, DIFFUSERS_MODULE)
        ).T
    )
    torch.testing.assert_close(linear_lora_forward(input, layer, 0.7), expected, rtol=1e-3, atol=1e-3)


def test_plain_locon_and_tucker_locon_halves_merge_on_a_3x3_conv():
    """Both halves produce a (64, 32, 3, 3) residual although their stored factors differ in shape."""
    plain_sd = _locon_keys(CONV_STABILITY, seed=1)
    generator = torch.Generator().manual_seed(5)
    tucker_sd = {
        f"{CONV_DIFFUSERS}.lora_down.weight": torch.randn(4, 32, 1, 1, generator=generator),
        f"{CONV_DIFFUSERS}.lora_mid.weight": torch.randn(4, 4, 3, 3, generator=generator),
        f"{CONV_DIFFUSERS}.lora_up.weight": torch.randn(64, 4, 1, 1, generator=generator),
        f"{CONV_DIFFUSERS}.alpha": torch.tensor(4.0),
    }

    layer = lora_model_from_sdxl_state_dict(plain_sd | tucker_sd, name="test-lora").layers[CONV_DIFFUSERS]

    assert isinstance(layer, MergedLayerPatch)
    tucker_weight = torch.einsum(
        "m n w h, i m, n j -> i j w h",
        tucker_sd[f"{CONV_DIFFUSERS}.lora_mid.weight"],
        tucker_sd[f"{CONV_DIFFUSERS}.lora_up.weight"].reshape(64, 4),
        tucker_sd[f"{CONV_DIFFUSERS}.lora_down.weight"].reshape(4, 32),
    )
    expected = _conv_weight(plain_sd, CONV_STABILITY, 3) + tucker_weight
    torch.testing.assert_close(_conv_parameters(plain_sd | tucker_sd, 3), expected)


def test_lokr_and_lora_halves_are_summed():
    generator = torch.Generator().manual_seed(7)
    lokr_sd = {
        f"{STABILITY_MODULE}.lokr_w1": torch.randn(8, 8, generator=generator),
        f"{STABILITY_MODULE}.lokr_w2": torch.randn(80, 80, generator=generator),
        f"{STABILITY_MODULE}.alpha": torch.tensor(1.0),
    }
    lora_sd = _lora_keys(DIFFUSERS_MODULE, seed=2, rank=8, alpha=4.0)

    layer = lora_model_from_sdxl_state_dict(lokr_sd | lora_sd, name="test-lora").layers[DIFFUSERS_MODULE]

    assert isinstance(layer, MergedLayerPatch)
    # LoKr without a decomposed w1/w2 has no rank, so its scale is 1.
    lokr_weight = torch.kron(lokr_sd[f"{STABILITY_MODULE}.lokr_w1"], lokr_sd[f"{STABILITY_MODULE}.lokr_w2"])
    expected = lokr_weight + _expected_lora_weight(lora_sd, DIFFUSERS_MODULE)
    torch.testing.assert_close(_residual(lokr_sd | lora_sd)["weight"], expected)


def test_halves_with_different_ranks_per_matrix_are_summed():
    """A LoRA whose up and down ranks differ is not plain: it is summed through a MergedLayerPatch."""
    generator = torch.Generator().manual_seed(9)
    fused_sd = {
        f"{STABILITY_MODULE}.lora_down.weight": torch.randn(8, IN_FEATURES, generator=generator),
        f"{STABILITY_MODULE}.lora_up.weight": torch.randn(OUT_FEATURES, 4, generator=generator),
        f"{STABILITY_MODULE}.alpha": torch.tensor(8.0),
    }
    plain_sd = _lora_keys(DIFFUSERS_MODULE, seed=2)

    layer = lora_model_from_sdxl_state_dict(fused_sd | plain_sd, name="test-lora").layers[DIFFUSERS_MODULE]

    assert isinstance(layer, MergedLayerPatch)
    fused_up, fused_down = (
        fused_sd[f"{STABILITY_MODULE}.lora_up.weight"],
        fused_sd[f"{STABILITY_MODULE}.lora_down.weight"],
    )
    fused_weight = sum(fused_up @ chunk for chunk in fused_down.chunk(2, dim=0))
    expected = fused_weight + _expected_lora_weight(plain_sd, DIFFUSERS_MODULE)
    torch.testing.assert_close(_residual(fused_sd | plain_sd)["weight"], expected)


@pytest.mark.parametrize(
    ("module", "other_shape", "shapes_in_message"),
    [
        ("transformer_blocks_0_attn2_to_k", (640, 2048), "640×768 vs 640×2048"),
        ("transformer_blocks_0_attn2_to_k", (1280, 768), "640×768 vs 1280×768"),
    ],
    ids=["in-dim", "out-dim"],
)
def test_plain_halves_with_incompatible_shapes_raise_naming_the_lora(
    module: str, other_shape: tuple[int, int], shapes_in_message: str
):
    stability_key = f"lora_unet_input_blocks_4_1_{module}"
    diffusers_key = f"lora_unet_down_blocks_1_attentions_0_{module}"
    state_dict = {
        f"{stability_key}.lora_down.weight": torch.randn(RANK, 768),
        f"{stability_key}.lora_up.weight": torch.randn(640, RANK),
        f"{diffusers_key}.lora_down.weight": torch.randn(RANK, other_shape[1]),
        f"{diffusers_key}.lora_up.weight": torch.randn(other_shape[0], RANK),
    }

    with pytest.raises(ValueError, match="my-merged-lora") as error:
        lora_model_from_sdxl_state_dict(state_dict, name="my-merged-lora")

    assert shapes_in_message in str(error.value)
    assert f"{diffusers_key}" in str(error.value)


def test_summed_copies_are_logged_as_a_warning_naming_the_lora(caplog: pytest.LogCaptureFixture):
    state_dict = _lora_keys(STABILITY_MODULE, seed=1) | _lora_keys(DIFFUSERS_MODULE, seed=2)

    with caplog.at_level(logging.INFO):
        lora_model_from_sdxl_state_dict(state_dict, name="my-merged-lora")

    records = [r for r in caplog.records if "my-merged-lora" in r.getMessage()]
    assert [r.levelno for r in records] == [logging.WARNING]
    assert "summed" in records[0].getMessage()


def _four_d(state_dict: dict[str, torch.Tensor], *factors: str) -> dict[str, torch.Tensor]:
    """Store the named LoRA factors (`up` and/or `down`) as 4-D 1x1 kernels."""
    return {
        k: v[..., None, None] if any(k.endswith(f"lora_{factor}.weight") for factor in factors) else v
        for k, v in state_dict.items()
    }


@pytest.mark.parametrize(
    "storage",
    ["same-layout", "4d-listed-second", "4d-listed-first", "both-4d", "mixed-per-key"],
)
def test_identical_duplicate_layer_is_applied_only_once(storage: str, caplog: pytest.LogCaptureFixture):
    """A key set that was copied rather than renamed must not be applied twice, however each copy stores its 1x1
    factors."""
    stability_sd = _lora_keys(STABILITY_MODULE, seed=1, alpha=2.0)
    diffusers_sd = {k.replace(STABILITY_MODULE, DIFFUSERS_MODULE): v for k, v in stability_sd.items()}
    if storage == "4d-listed-second":
        state_dict = stability_sd | _four_d(diffusers_sd, "up", "down")
    elif storage == "4d-listed-first":
        state_dict = _four_d(stability_sd, "up", "down") | diffusers_sd
    elif storage == "both-4d":
        state_dict = _four_d(stability_sd, "up", "down") | _four_d(diffusers_sd, "up", "down")
    elif storage == "mixed-per-key":
        # The stability copy has up and down 4-D, the diffusers copy only up, so the diffusers copy is kept, with a
        # 4-D up and a 2-D down that still need flattening.
        state_dict = _four_d(stability_sd, "up", "down") | _four_d(diffusers_sd, "up")
    else:
        state_dict = stability_sd | diffusers_sd

    with caplog.at_level(logging.INFO):
        layer = lora_model_from_sdxl_state_dict(state_dict, name="my-merged-lora").layers[DIFFUSERS_MODULE]

    assert type(layer) is LoRALayer and layer.up.shape[1] == RANK
    expected_weight = _expected_lora_weight(stability_sd, STABILITY_MODULE)
    # The sidecar's `F.linear` fast path takes 2-D factors only.
    input = torch.randn(3, IN_FEATURES, generator=torch.Generator().manual_seed(7))
    torch.testing.assert_close(
        linear_lora_forward(input, layer, 0.7), 0.7 * input @ expected_weight.T, rtol=1e-3, atol=1e-3
    )
    records = [r for r in caplog.records if "my-merged-lora" in r.getMessage()]
    assert [r.levelno for r in records] == [logging.INFO]


def test_identical_input_axis_dora_copies_keep_the_flat_copy_when_the_4d_copy_is_listed_first(
    caplog: pytest.LogCaptureFixture,
):
    """An input-axis DoRA magnitude stored `(1, in, 1, 1)` cannot be applied to a Linear, `(1, in)` can. The copies
    hold the same values, so the flat one must be kept even when the 4-D one comes first."""
    flat_sd = _lora_keys(STABILITY_MODULE, seed=1, alpha=2.0)
    magnitude = torch.rand(1, IN_FEATURES, generator=torch.Generator().manual_seed(3)) + 0.5
    flat_sd[f"{STABILITY_MODULE}.dora_scale"] = magnitude
    four_d_sd = _four_d({k.replace(STABILITY_MODULE, DIFFUSERS_MODULE): v for k, v in flat_sd.items()}, "up", "down")
    four_d_sd[f"{DIFFUSERS_MODULE}.dora_scale"] = magnitude[..., None, None]

    with caplog.at_level(logging.INFO):
        layer = lora_model_from_sdxl_state_dict(four_d_sd | flat_sd, name="my-merged-lora").layers[DIFFUSERS_MODULE]

    assert not isinstance(layer, MergedLayerPatch)
    weight = torch.randn(OUT_FEATURES, IN_FEATURES, generator=torch.Generator().manual_seed(4))
    expected_layer = any_lora_layer_from_state_dict(
        {k.removeprefix(f"{STABILITY_MODULE}."): v for k, v in flat_sd.items()}
    )
    torch.testing.assert_close(
        layer.get_parameters({"weight": weight}, 1.0)["weight"],
        expected_layer.get_parameters({"weight": weight}, 1.0)["weight"],
    )
    records = [r for r in caplog.records if "my-merged-lora" in r.getMessage()]
    assert [r.levelno for r in records] == [logging.INFO]


def test_identical_input_axis_dora_copies_stored_4d_on_a_1x1_conv_keep_their_4d_scale():
    """Only the LoRA factors are normalized: an input-axis magnitude `(1, in, 1, 1)` must stay 4-D to broadcast
    against a conv weight."""
    stability_key = "lora_unet_input_blocks_4_0_skip_connection"
    diffusers_key = "lora_unet_down_blocks_1_resnets_0_conv_shortcut"
    stability_sd = _locon_keys(stability_key, seed=1, kernel=1)
    stability_sd[f"{stability_key}.dora_scale"] = (
        torch.rand(1, 32, 1, 1, generator=torch.Generator().manual_seed(3)) + 0.5
    )
    diffusers_sd = {k.replace(stability_key, diffusers_key): v for k, v in stability_sd.items()}

    layer = lora_model_from_sdxl_state_dict(stability_sd | diffusers_sd, name="test-lora").layers[diffusers_key]

    weight = torch.randn(64, 32, 1, 1, generator=torch.Generator().manual_seed(4))
    expected_layer = any_lora_layer_from_state_dict(
        {k.removeprefix(f"{stability_key}."): v for k, v in stability_sd.items()}
    )
    torch.testing.assert_close(
        layer.get_parameters({"weight": weight}, 1.0)["weight"],
        expected_layer.get_parameters({"weight": weight}, 1.0)["weight"],
    )


def test_identical_copies_with_a_sparse_bias_collapse_to_a_dense_bias_the_sidecar_can_apply():
    """The sidecar's `F.linear` fast path cannot take a sparse bias, which LyCORIS files store."""
    flat_sd = _lora_keys(STABILITY_MODULE, seed=1, alpha=2.0, bias=True)
    four_d_sd = _four_d({k.replace(STABILITY_MODULE, DIFFUSERS_MODULE): v for k, v in flat_sd.items()}, "up", "down")

    layer = lora_model_from_sdxl_state_dict(four_d_sd | flat_sd, name="test-lora").layers[DIFFUSERS_MODULE]

    input = torch.randn(3, IN_FEATURES, generator=torch.Generator().manual_seed(7))
    up = flat_sd[f"{STABILITY_MODULE}.lora_up.weight"]
    down = flat_sd[f"{STABILITY_MODULE}.lora_down.weight"]
    dense_bias = flat_sd[f"{STABILITY_MODULE}.bias_values"]
    # alpha / rank = 0.5; the sidecar adds the (unscaled) bias to the low-rank output, then scales both.
    expected = 0.7 * 0.5 * (input @ (up @ down).T + dense_bias)
    torch.testing.assert_close(linear_lora_forward(input, layer, 0.7), expected, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize(
    ("small_first", "large_alpha"),
    [(True, 4000.0), (False, 4000.0), (True, -4000.0)],
    ids=["small-first", "large-first", "large-negative"],
)
def test_combined_fp16_halves_with_a_large_scale_gap_stay_finite_and_keep_both_halves(
    small_first: bool, large_alpha: float
):
    """The scale with the largest magnitude is the reference, so every folded ratio is within +-1. Referencing the
    small half (or a signed maximum) would multiply the large half's factors by 1e5 and overflow fp16 (max 65504)."""
    small_sd = _as_dtype(_lora_keys(STABILITY_MODULE, seed=1, alpha=0.04), torch.float16)  # scale 0.01
    large_sd = _as_dtype(_lora_keys(DIFFUSERS_MODULE, seed=2, alpha=large_alpha), torch.float16)  # scale +-1000
    state_dict = small_sd | large_sd if small_first else large_sd | small_sd

    layer = lora_model_from_sdxl_state_dict(state_dict, name="test-lora").layers[DIFFUSERS_MODULE]

    assert type(layer) is LoRALayer
    assert torch.isfinite(layer.up).all()
    layer.to(dtype=torch.float32)
    delta = layer.get_parameters({"weight": torch.zeros(OUT_FEATURES, IN_FEATURES)}, 1.0)["weight"]
    float32_sd = {k: v.float() for k, v in (small_sd | large_sd).items()}
    expected = _expected_lora_weight(float32_sd, STABILITY_MODULE) + _expected_lora_weight(float32_sd, DIFFUSERS_MODULE)
    torch.testing.assert_close(delta, expected, rtol=1e-4, atol=1e-2)


@pytest.mark.parametrize(
    ("stability_name", "diffusers_name"),
    [
        (
            "input_blocks_4_1_transformer_blocks_0_attn1_to_q",
            "down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q",
        ),
        ("middle_block_1_transformer_blocks_3_attn2_to_k", "mid_block_attentions_0_transformer_blocks_3_attn2_to_k"),
        ("output_blocks_0_1_transformer_blocks_9_ff_net_2", "up_blocks_0_attentions_0_transformer_blocks_9_ff_net_2"),
        ("input_blocks_1_0_in_layers_2", "down_blocks_0_resnets_0_conv1"),
    ],
)
def test_single_format_layers_get_their_known_diffusers_module_names(stability_name: str, diffusers_name: str):
    """The module names are written out by hand, from the SDXL UNet layouts, not read back from the converter."""
    stability_key = f"lora_unet_{stability_name}"
    diffusers_key = f"lora_unet_{diffusers_name}"

    from_stability = lora_model_from_sdxl_state_dict(_lora_keys(stability_key, seed=1), name="test-lora")
    from_diffusers = lora_model_from_sdxl_state_dict(_lora_keys(diffusers_key, seed=1), name="test-lora")

    assert set(from_stability.layers) == {diffusers_key}
    assert set(from_diffusers.layers) == {diffusers_key}
    orig_parameters = {"weight": torch.zeros(OUT_FEATURES, IN_FEATURES)}
    torch.testing.assert_close(
        from_stability.layers[diffusers_key].get_parameters(orig_parameters, 1.0)["weight"],
        from_diffusers.layers[diffusers_key].get_parameters(orig_parameters, 1.0)["weight"],
    )


def test_single_format_lycoris_layers_keep_their_layer_type():
    generator = torch.Generator().manual_seed(3)
    state_dict = {
        f"{STABILITY_MODULE}.lokr_w1": torch.randn(8, 8, generator=generator),
        f"{STABILITY_MODULE}.lokr_w2": torch.randn(80, 80, generator=generator),
        f"{STABILITY_MODULE}.alpha": torch.tensor(1.0),
    }

    layer = lora_model_from_sdxl_state_dict(state_dict, name="test-lora").layers[DIFFUSERS_MODULE]

    assert isinstance(layer, LoKRLayer)


def test_text_encoder_keys_pass_through_next_to_a_mixed_unet():
    te_keys = _text_encoder_keys()
    state_dict = _lora_keys(STABILITY_MODULE, seed=1) | _lora_keys(DIFFUSERS_MODULE, seed=2) | te_keys

    model = lora_model_from_sdxl_state_dict(state_dict, name="test-lora")

    te_module = "lora_te1_text_model_encoder_layers_0_self_attn_q_proj"
    assert set(model.layers) == {DIFFUSERS_MODULE, te_module}
    assert isinstance(model.layers[te_module], LoRALayer)
    assert type(model.layers[DIFFUSERS_MODULE]) is LoRALayer
