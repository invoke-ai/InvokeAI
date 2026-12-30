"""Which keys a Z-Image LoRA maps onto, held against the real models and through the conversion."""

import functools
import logging

import accelerate
import pytest
import torch
from diffusers import ZImageTransformer2DModel
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3Model

from invokeai.backend.model_manager.load.model_loaders.z_image import _convert_z_image_gguf_to_diffusers
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.utils import any_lora_layer_from_state_dict
from invokeai.backend.patches.lora_conversions import z_image_lora_constants as constants
from invokeai.backend.patches.lora_conversions import z_image_lora_conversion_utils as conversion_utils
from invokeai.backend.patches.lora_conversions.lora_families import LoRALoad, lora_family_for
from invokeai.backend.patches.lora_conversions.z_image_lora_conversion_utils import lora_model_from_z_image_state_dict
from invokeai.backend.util.logging import InvokeAILogger

conversion_logger = InvokeAILogger.get_logger(conversion_utils.__name__)

TRANSFORMER = constants.Z_IMAGE_LORA_TRANSFORMER_PREFIX
QWEN3 = constants.Z_IMAGE_LORA_QWEN3_PREFIX


def _linears(model: torch.nn.Module) -> dict[str, tuple[int, ...]]:
    return {name: tuple(m.weight.shape) for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)}


@functools.cache
def _transformer_on_meta() -> ZImageTransformer2DModel:
    # `model_loaders/z_image.py` builds the transformer with exactly this configuration.
    with accelerate.init_empty_weights():
        return ZImageTransformer2DModel(
            all_patch_size=(2,),
            all_f_patch_size=(1,),
            in_channels=16,
            dim=3840,
            n_layers=30,
            n_refiner_layers=2,
            n_heads=30,
            n_kv_heads=30,
            norm_eps=1e-05,
            qk_norm=True,
            cap_feat_dim=2560,
            rope_theta=256.0,
            t_scale=1000.0,
            axes_dims=[32, 48, 48],
            axes_lens=[1024, 512, 512],
        )


def test_the_transformer_table_is_the_released_transformers_linears() -> None:
    assert constants.Z_IMAGE_TRANSFORMER_LINEARS == _linears(_transformer_on_meta())


def test_the_text_encoder_table_is_qwen3_4bs_linears() -> None:
    with accelerate.init_empty_weights():
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=151936,
                hidden_size=2560,
                intermediate_size=9728,
                num_hidden_layers=36,
                num_attention_heads=32,
                num_key_value_heads=8,
                head_dim=128,
                tie_word_embeddings=True,
            )
        )

    # The output head is a vocabulary-wide Linear no LoRA trains.
    assert constants.Z_IMAGE_QWEN3_LINEARS == {k: v for k, v in _linears(model).items() if k != "lm_head"}


def _pair(layer: str, rows: int, cols: int, *, kind: tuple[str, str] = ("lora_A", "lora_B"), rank: int = 4) -> dict:
    down, up = kind
    return {f"{layer}.{down}.weight": torch.zeros(rank, cols), f"{layer}.{up}.weight": torch.zeros(rows, rank)}


def test_every_transformer_linear_is_reached_in_kohya_spelling() -> None:
    state_dict = {}
    for module, (rows, cols) in constants.Z_IMAGE_TRANSFORMER_LINEARS.items():
        state_dict |= _pair(f"lora_unet__{module.replace('.', '_')}", rows, cols, kind=("lora_down", "lora_up"))

    keys = constants.read_z_image_lora_keys(state_dict)

    assert not keys.refused
    assert set(keys.layers) == {f"{TRANSFORMER}{module}" for module in constants.Z_IMAGE_TRANSFORMER_LINEARS}


def test_every_key_of_a_mixed_file_lands_in_exactly_one_place() -> None:
    state_dict: dict = {
        **_pair("diffusion_model.layers.0.attention.to_q", 3840, 3840),
        "diffusion_model.layers.0.attention.to_q.alpha": torch.tensor(4.0),
        **_pair("diffusion_model.layers.1.attention.to_q", 3840, 3840, rank=2),
        "diffusion_model.layers.1.attention.to_q.lora_magnitude_vector.weight": torch.zeros(5),
        "diffusion_model.layers.2.attention.to_q.lora_A.weight": torch.zeros(4, 3840),
        "diffusion_model.layers.3.attention.qkv.lora_A.weight": torch.zeros(4, 3840),
        "diffusion_model.layers.5.attention.q_norm.lora_A.weight": torch.zeros(4, 128),
        "layers.4.attention.qkv.lora_A.weight": torch.zeros(4, 3840),
        "bundle_emb.emb_params.string_to_param.*": torch.zeros(1, 2560),
        7: torch.zeros(1),
    }

    keys = constants.read_z_image_lora_keys(state_dict)

    in_layers = [source for layer in keys.layers.values() for source in layer.values()]
    assert sorted([*in_layers, *keys.refused, *keys.ignored]) == sorted(str(key) for key in state_dict)
    assert set(keys.layers) == {f"{TRANSFORMER}layers.0.attention.to_q"}
    assert set(keys.ignored) == {"bundle_emb.emb_params.string_to_param.*"}
    assert keys.refused["diffusion_model.layers.1.attention.to_q.lora_magnitude_vector.weight"] == constants.WRONG_SHAPE
    assert keys.refused["diffusion_model.layers.2.attention.to_q.lora_A.weight"] == constants.NOT_ONE_LAYER
    assert keys.refused["diffusion_model.layers.3.attention.qkv.lora_A.weight"] == constants.NOT_ONE_LAYER
    assert keys.refused["diffusion_model.layers.5.attention.q_norm.lora_A.weight"] == constants.NO_Z_IMAGE_LINEAR
    assert keys.refused["layers.4.attention.qkv.lora_A.weight"] == constants.NO_KNOWN_PREFIX
    assert keys.refused["7"] == constants.NOT_A_LORA_PARAMETER


def test_a_layer_of_the_wrong_width_is_left_out_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    state_dict = {
        **_pair("transformer.layers.0.attention.to_q", 18, 20),
        **_pair("transformer.layers.0.attention.to_k", 3840, 3840),
    }

    assert constants.read_z_image_lora_keys(state_dict).refused
    with caplog.at_level(logging.WARNING, logger=conversion_logger.name):
        patch = lora_model_from_z_image_state_dict(state_dict, name="mine")

    assert set(patch.layers) == {f"{TRANSFORMER}layers.0.attention.to_k"}
    (record,) = caplog.records
    message = record.getMessage()
    assert record.levelno == logging.WARNING
    assert "'mine'" in message
    assert "do not update a weight of the shape" in message
    assert "transformer.layers.0.attention.to_q.lora_A.weight" in message
    assert "Only the 1 layer(s) that fit are applied" in message


@functools.cache
def _qwen3_encoders() -> dict[str, torch.nn.Module]:
    config = Qwen3Config(
        vocab_size=151936,
        hidden_size=2560,
        intermediate_size=9728,
        num_hidden_layers=36,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        tie_word_embeddings=True,
    )
    with accelerate.init_empty_weights():
        return {"Qwen3ForCausalLM": Qwen3ForCausalLM(config), "Qwen3Model": Qwen3Model(config)}


@pytest.mark.parametrize("prefix", ["text_encoder.", "text_encoder.model.", "base_model.model.text_encoder.model."])
@pytest.mark.parametrize("encoder", ["Qwen3ForCausalLM", "Qwen3Model"])
def test_text_encoder_keys_resolve_on_both_qwen3_encoders(prefix: str, encoder: str) -> None:
    state_dict = _pair(f"{prefix}layers.3.self_attn.q_proj", 4096, 2560)

    patch = lora_model_from_z_image_state_dict(state_dict)

    (layer_key,) = patch.layers
    assert layer_key == f"{QWEN3}model.layers.3.self_attn.q_proj"
    model = _qwen3_encoders()[encoder]
    module_key, module = LayerPatcher._get_submodule(model, layer_key.removeprefix(QWEN3), layer_key_is_flattened=False)
    assert isinstance(module, torch.nn.Linear)
    assert module is dict(model.named_modules())[module_key]


def test_a_file_installed_earlier_that_would_apply_only_in_part_loads_what_fits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Identification refuses the file at install; the converter is reached only by one installed before that, and
    # applies the layers it can map.
    state_dict = {
        **_pair("diffusion_model.layers.0.feed_forward.w1", 10240, 3840),
        **_pair("diffusion_model.layers.0.attention.q_norm", 128, 128),
    }
    family = lora_family_for(ModelType.LoRA, BaseModelType.ZImage)
    assert family is not None
    load = LoRALoad(name="installed-earlier", base=BaseModelType.ZImage, format=ModelFormat.LyCORIS, read_metadata=dict)

    with caplog.at_level(logging.WARNING, logger=conversion_logger.name):
        patch = family.convert(state_dict, load)

    assert set(patch.layers) == {f"{TRANSFORMER}layers.0.feed_forward.w1"}
    (record,) = caplog.records
    message = record.getMessage()
    assert "'installed-earlier'" in message
    assert "name no Linear layer" in message
    assert "diffusion_model.layers.0.attention.q_norm" in message


def test_a_file_with_no_fitting_layer_loads_empty_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=conversion_logger.name):
        patch = lora_model_from_z_image_state_dict(_pair("diffusion_model.layers.0.attention.q_norm", 128, 128))

    assert not patch.layers
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert "no effect" in record.getMessage()


def test_keys_with_no_prefix_apply_where_they_name_a_diffusers_module(caplog: pytest.LogCaptureFixture) -> None:
    # A file filed as a Z-Image LoRA by hand: identification does not recognize bare paths, the conversion applies them.
    state_dict = {
        **_pair("layers.0.attention.to_q", 3840, 3840),
        **_pair("noise_refiner.1.feed_forward.w2", 3840, 10240),
        **_pair("all_final_layer.2-1.linear", 64, 3840),
    }

    with caplog.at_level(logging.WARNING, logger=conversion_logger.name):
        patch = lora_model_from_z_image_state_dict(state_dict)

    assert not caplog.records
    assert set(patch.layers) == {
        f"{TRANSFORMER}layers.0.attention.to_q",
        f"{TRANSFORMER}noise_refiner.1.feed_forward.w2",
        f"{TRANSFORMER}all_final_layer.2-1.linear",
    }


def test_bare_keys_that_name_no_diffusers_module_stay_refused() -> None:
    keys = constants.read_z_image_lora_keys(
        {**_pair("layers.0.attention.qkv", 11520, 3840), **_pair("layers.30.attention.to_q", 3840, 3840)}
    )

    assert not keys.layers
    assert set(keys.refused.values()) == {constants.NO_KNOWN_PREFIX}


def test_one_layer_named_bare_and_prefixed_is_refused() -> None:
    state_dict = {
        **_pair("layers.0.attention.to_q", 3840, 3840),
        **_pair("diffusion_model.layers.0.attention.to_q", 3840, 3840),
    }

    keys = constants.read_z_image_lora_keys(state_dict)

    assert not keys.layers
    assert set(keys.refused) == set(state_dict)
    assert set(keys.refused.values()) == {constants.NAMED_TWICE}


# --- Z-Image's original (ComfyUI) names ----------------------------------------------------------------------------

# The checkpoint's own module names, written out here and not derived from the table under test.
_ORIGINAL_MODULES = [
    *(
        f"{stack}.{index}.attention.{leaf}"
        for stack, depth in (("layers", 30), ("noise_refiner", 2), ("context_refiner", 2))
        for index in range(depth)
        for leaf in ("qkv", "out")
    ),
    "x_embedder",
    "final_layer.linear",
    "final_layer.adaLN_modulation.1",
]


@pytest.mark.parametrize("spelling", ["dotted", "kohya", "musubi"])
def test_every_original_name_resolves_to_the_linears_the_checkpoint_loader_maps_it_to(spelling: str) -> None:
    """Held against the loader that reads Z-Image's original checkpoints (`_convert_z_image_gguf_to_diffusers`) and the
    released transformer's weights: each original name updates exactly the Linears the loader moves its weight to, and
    the layer is as wide as their rows stacked."""
    shapes = _linears(_transformer_on_meta())
    state_dict: dict = {}
    expected: set[str] = set()
    for module in _ORIGINAL_MODULES:
        targets = [
            k.removesuffix(".weight")
            for k in _convert_z_image_gguf_to_diffusers({f"{module}.weight": torch.empty(3, 1)})
        ]
        rows = sum(shapes[target][0] for target in targets)
        (columns,) = {shapes[target][1] for target in targets}
        name = {
            "dotted": f"diffusion_model.{module}",
            "kohya": f"lora_unet__{module.replace('.', '_')}",
            "musubi": f"lora_unet_{module.replace('.', '_')}",
        }[spelling]
        state_dict |= _pair(name, rows, columns, kind=("lora_down", "lora_up"))
        expected |= {f"{TRANSFORMER}{target}" for target in targets}

    keys = constants.read_z_image_lora_keys(state_dict)

    assert not keys.refused
    assert len(keys.layers) == len(_ORIGINAL_MODULES)
    patch = lora_model_from_z_image_state_dict(state_dict)
    assert set(patch.layers) == expected


def _delta(layer, rows: int, columns: int) -> torch.Tensor:
    return layer.get_parameters({"weight": torch.zeros(rows, columns)}, 1.0)["weight"]


def _projections(rank: int, alpha: float, seed: int = 0) -> dict[str, dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(seed)
    return {
        leaf: {
            "down": torch.randn(rank, 3840, generator=generator),
            "up": torch.randn(3840, rank, generator=generator),
            "alpha": torch.tensor(alpha),
        }
        for leaf in ("to_q", "to_k", "to_v")
    }


def _raw_musubi_file(projections: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """musubi-tuner's trained q/k/v LoRAs, one underscore and the diffusers names."""
    return {
        f"lora_unet_layers_0_attention_{leaf}.{param}": value
        for leaf, parts in projections.items()
        for param, value in (
            ("lora_down.weight", parts["down"]),
            ("lora_up.weight", parts["up"]),
            ("alpha", parts["alpha"]),
        )
    }


def _converted_musubi_file(projections: dict[str, dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """What musubi-tuner's "convert to ComfyUI" writes for them (`convert_z_image_lora_to_comfy.py`): down stacked, up
    block-diagonal, alpha three times (sd-scripts #2204)."""
    parts = list(projections.values())
    return {
        "lora_unet_layers_0_attention_qkv.lora_down.weight": torch.cat([p["down"] for p in parts]),
        "lora_unet_layers_0_attention_qkv.lora_up.weight": torch.block_diag(*(p["up"] for p in parts)),
        "lora_unet_layers_0_attention_qkv.alpha": parts[0]["alpha"] * 3,
    }


def test_musubi_converted_and_raw_files_make_the_same_updates() -> None:
    projections = _projections(rank=4, alpha=2.0)

    raw = lora_model_from_z_image_state_dict(_raw_musubi_file(projections))
    converted = lora_model_from_z_image_state_dict(_converted_musubi_file(projections))

    assert set(raw.layers) == set(converted.layers) == {f"{TRANSFORMER}layers.0.attention.to_{leaf}" for leaf in "qkv"}
    for key, layer in raw.layers.items():
        torch.testing.assert_close(_delta(converted.layers[key], 3840, 3840), _delta(layer, 3840, 3840))
    # Not trivially the same: the update is the trained q/k/v one, scaled by alpha / rank.
    q = projections["to_q"]
    torch.testing.assert_close(
        _delta(raw.layers[f"{TRANSFORMER}layers.0.attention.to_q"], 3840, 3840), 0.5 * q["up"] @ q["down"]
    )


def test_a_fused_qkv_that_is_not_block_diagonal_updates_each_third_by_its_rows() -> None:
    generator = torch.Generator().manual_seed(1)
    rank, alpha = 6, 3.0
    up, down = torch.randn(11520, rank, generator=generator), torch.randn(rank, 3840, generator=generator)
    state_dict = {
        "diffusion_model.layers.2.attention.qkv.lora_A.weight": down,
        "diffusion_model.layers.2.attention.qkv.lora_B.weight": up,
        "diffusion_model.layers.2.attention.qkv.alpha": torch.tensor(alpha),
    }

    patch = lora_model_from_z_image_state_dict(state_dict)

    for third, leaf in enumerate(("to_q", "to_k", "to_v")):
        expected = alpha / rank * up[third * 3840 : (third + 1) * 3840] @ down
        torch.testing.assert_close(
            _delta(patch.layers[f"{TRANSFORMER}layers.2.attention.{leaf}"], 3840, 3840), expected
        )


@pytest.mark.parametrize(
    ("magnitude_key", "magnitude_shape"),
    [("lora_magnitude_vector.weight", (11520,)), ("dora_scale", (11520, 1)), ("dora_scale", (11520,))],
)
def test_a_fused_qkv_dora_with_a_magnitude_per_row_updates_the_weight_as_one_layer(
    magnitude_key: str, magnitude_shape: tuple[int, ...]
) -> None:
    generator = torch.Generator().manual_seed(2)
    weight = torch.randn(11520, 3840, generator=generator)
    down = 0.01 * torch.randn(4, 3840, generator=generator)
    up = 0.01 * torch.randn(11520, 4, generator=generator)
    magnitude = torch.rand(magnitude_shape, generator=generator) + 0.5
    down_key, up_key = ("lora_down", "lora_up") if magnitude_key == "dora_scale" else ("lora_A", "lora_B")
    state_dict = {
        f"diffusion_model.layers.0.attention.qkv.{down_key}.weight": down,
        f"diffusion_model.layers.0.attention.qkv.{up_key}.weight": up,
        f"diffusion_model.layers.0.attention.qkv.{magnitude_key}": magnitude,
    }

    patch = lora_model_from_z_image_state_dict(state_dict)

    # The oracle: the same values as one layer on the whole fused weight.
    whole = any_lora_layer_from_state_dict(
        {
            "lora_down.weight": down,
            "lora_up.weight": up,
            ("dora_scale" if magnitude_key == "dora_scale" else "dora_magnitude"): magnitude,
        }
    )
    expected = whole.get_parameters({"weight": weight}, 1.0)["weight"]
    got = torch.cat(
        [
            patch.layers[f"{TRANSFORMER}layers.0.attention.{leaf}"].get_parameters(
                {"weight": weight[third * 3840 : (third + 1) * 3840]}, 1.0
            )["weight"]
            for third, leaf in enumerate(("to_q", "to_k", "to_v"))
        ]
    )
    torch.testing.assert_close(got, expected)


@pytest.mark.parametrize("scale_shape", [(1, 3840), (3840,)])
def test_a_fused_qkv_dora_scale_per_input_column_is_refused_with_its_reason(
    scale_shape: tuple, caplog: pytest.LogCaptureFixture
) -> None:
    state_dict = {
        **_pair("diffusion_model.layers.0.attention.qkv", 11520, 3840, kind=("lora_down", "lora_up")),
        "diffusion_model.layers.0.attention.qkv.dora_scale": torch.zeros(scale_shape),
        **_pair("diffusion_model.layers.0.feed_forward.w1", 10240, 3840, kind=("lora_down", "lora_up")),
    }

    keys = constants.read_z_image_lora_keys(state_dict)

    assert {key for key, reason in keys.refused.items() if reason == constants.FUSED_COLUMN_MAGNITUDE} == {
        "diffusion_model.layers.0.attention.qkv.lora_down.weight",
        "diffusion_model.layers.0.attention.qkv.lora_up.weight",
        "diffusion_model.layers.0.attention.qkv.dora_scale",
    }
    with caplog.at_level(logging.WARNING, logger=conversion_logger.name):
        patch = lora_model_from_z_image_state_dict(state_dict)
    assert set(patch.layers) == {f"{TRANSFORMER}layers.0.feed_forward.w1"}
    (record,) = caplog.records
    assert "one entry per input column" in record.getMessage()


@pytest.mark.parametrize("module", ["layers.0.attention.qkv", "layers.0.attention.to_q"])
def test_the_alpha_of_a_lokr_or_loha_layer_is_refused_with_the_layer(module: str) -> None:
    state_dict = {
        f"lora_unet_{module.replace('.', '_')}.hada_w1_a": torch.zeros(3840, 4),
        f"lora_unet_{module.replace('.', '_')}.alpha": torch.tensor(1.0),
        **_pair("diffusion_model.layers.0.feed_forward.w1", 10240, 3840),
    }

    refused = constants.read_z_image_lora_keys(state_dict).refused

    assert refused == dict.fromkeys(
        [f"lora_unet_{module.replace('.', '_')}.hada_w1_a", f"lora_unet_{module.replace('.', '_')}.alpha"],
        constants.OTHER_LAYER_KIND,
    )
