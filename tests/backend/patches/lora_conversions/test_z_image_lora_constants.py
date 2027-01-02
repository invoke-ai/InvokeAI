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


def test_the_transformer_table_is_the_released_transformers_linears() -> None:
    # `model_loaders/z_image.py` builds the transformer with exactly this configuration.
    with accelerate.init_empty_weights():
        model = ZImageTransformer2DModel(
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

    assert constants.Z_IMAGE_TRANSFORMER_LINEARS == _linears(model)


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
    assert keys.refused["diffusion_model.layers.3.attention.qkv.lora_A.weight"] == constants.NATIVE_NAMES
    assert keys.refused["layers.4.attention.qkv.lora_A.weight"] == constants.NO_KNOWN_PREFIX
    assert keys.refused["7"] == constants.NOT_A_LORA_PARAMETER


def test_the_original_names_table_is_what_the_converter_maps_to_the_diffusers_linears() -> None:
    for module, shape in constants.Z_IMAGE_ORIGINAL_LINEARS.items():
        converted = _convert_z_image_gguf_to_diffusers({f"{module}.weight": torch.empty(shape, device="meta")})

        assert converted, module
        # A fused qkv is cut into the q, k and v thirds, each a Linear of the diffusers table.
        for target, value in converted.items():
            assert constants.Z_IMAGE_TRANSFORMER_LINEARS[target.removesuffix(".weight")] == tuple(value.shape), module
        assert sum(value.shape[0] for value in converted.values()) == shape[0], module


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
        **_pair("diffusion_model.layers.0.attention.qkv", 11520, 3840),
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
    assert "original (ComfyUI) names" in message
    assert "diffusion_model.layers.0.attention.qkv" in message


def test_a_file_with_no_fitting_layer_loads_empty_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=conversion_logger.name):
        patch = lora_model_from_z_image_state_dict(_pair("diffusion_model.layers.0.attention.qkv", 11520, 3840))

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


@pytest.mark.parametrize(
    ("name", "shape", "expected"),
    [
        ("diffusion_model.layers.0.attention.qkv", (11520, 3840), True),
        ("transformer.noise_refiner.1.attention.out", (3840, 3840), True),
        ("base_model.model.transformer.x_embedder", (3840, 64), True),
        ("diffusion_model.final_layer.adaLN_modulation.1", (3840, 256), True),
        ("lora_unet__layers_3_attention_qkv", (11520, 3840), True),
        ("lora_unet__final_layer_linear", (64, 3840), True),
        # Lumina 2 names its modules the same at width 2304 (fused qkv (3840, 2304)).
        ("diffusion_model.layers.0.attention.qkv", (3840, 2304), False),
        ("diffusion_model.layers.0.attention.out", (2304, 2304), False),
        ("lora_unet__layers_0_attention_qkv", (3840, 2304), False),
        # Not an original name, or not a layer of the transformer's depth.
        ("diffusion_model.layers.0.attention.to_q", (3840, 3840), False),
        ("diffusion_model.context_refiner.2.attention.out", (3840, 3840), False),
        ("layers.0.attention.qkv", (11520, 3840), False),
    ],
)
def test_original_names_at_z_images_width_are_told_by_their_shapes(
    name: str, shape: tuple[int, int], expected: bool
) -> None:
    assert constants.names_original_z_image_layer(_pair(name, *shape)) is expected


def test_half_a_layer_in_original_names_is_not_a_layer() -> None:
    state_dict = {"diffusion_model.layers.0.attention.qkv.lora_A.weight": torch.zeros(4, 3840)}

    assert not constants.names_original_z_image_layer(state_dict)
