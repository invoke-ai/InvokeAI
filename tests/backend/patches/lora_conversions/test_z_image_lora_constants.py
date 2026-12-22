"""Which keys a Z-Image LoRA maps onto, held against the real models and through the conversion."""

import functools

import accelerate
import pytest
import torch
from diffusers import ZImageTransformer2DModel
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3Model

from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.lora_conversions import z_image_lora_constants as constants
from invokeai.backend.patches.lora_conversions.z_image_lora_conversion_utils import lora_model_from_z_image_state_dict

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
        "layers.4.attention.to_q.lora_A.weight": torch.zeros(4, 3840),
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
    assert keys.refused["layers.4.attention.to_q.lora_A.weight"] == constants.NO_KNOWN_PREFIX
    assert keys.refused["7"] == constants.NOT_A_LORA_PARAMETER


def test_a_layer_of_the_wrong_width_is_not_converted() -> None:
    state_dict = _pair("transformer.layers.0.attention.to_q", 18, 20)

    assert constants.read_z_image_lora_keys(state_dict).refused
    with pytest.raises(ValueError, match=r"^LoRA 'mine': .*do not update a weight of the shape"):
        lora_model_from_z_image_state_dict(state_dict, name="mine")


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


def test_a_file_that_would_apply_only_in_part_is_not_converted() -> None:
    state_dict = {
        **_pair("diffusion_model.layers.0.feed_forward.w1", 10240, 3840),
        **_pair("diffusion_model.layers.0.attention.qkv", 11520, 3840),
    }

    with pytest.raises(ValueError, match=r"does not apply in full.*original \(ComfyUI\) names.*attention\.qkv"):
        lora_model_from_z_image_state_dict(state_dict)
