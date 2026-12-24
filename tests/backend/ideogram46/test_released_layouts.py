"""What the released Ideogram 4.6 files look like, and what the conversion makes of each.

The numerical tests beside this one run on a tiny model, which can say whether the conversion is right and not whether
the real files still have the layout it assumes. These read the captured headers (`state_dicts/ideogram46_*`) and pin
the properties each loader decision depends on. Each is something a re-upload could change without a line of loader
code moving.
"""

import pytest
import torch

from invokeai.backend.ideogram46.state_dict import (
    convert_ideogram46_layer_paths,
    convert_ideogram46_state_dict,
    ideogram46_config_from_state_dict,
)
from invokeai.backend.model_manager.configs.main import _has_ideogram4_keys, _has_ideogram46_keys
from tests.backend.ideogram46 import header_fixtures as headers
from tests.backend.ideogram46.header_fixtures import HIDDEN, block_indices, model_keys_for, state_dict_of

PROJECTIONS = ("to_q", "to_k", "to_v")


@pytest.mark.parametrize(
    "fixtures", [headers.COMFY_BF16, headers.COMFY_INT8, headers.BF16_FOLDER, headers.NF4_FOLDER, headers.FP8_FOLDER]
)
def test_the_4_6_marker_is_in_every_build_and_ideogram_4_never_claims_it(fixtures: list) -> None:
    sd = state_dict_of(fixtures)

    assert _has_ideogram46_keys(sd)
    assert not _has_ideogram4_keys(sd)


def test_ideogram_4_files_are_not_4_6() -> None:
    """Everything but the reference-image path: Ideogram 4's single-file keys."""
    sd = {
        key: value
        for key, value in state_dict_of(headers.COMFY_BF16).items()
        if not key.startswith(("ref_latent_proj", "reference_latent_indicator"))
    }

    assert _has_ideogram4_keys(sd)
    assert not _has_ideogram46_keys(sd)


def test_the_comfy_prefix_is_read_through() -> None:
    sd = {f"model.diffusion_model.{key}": value for key, value in state_dict_of(headers.COMFY_BF16).items()}

    assert _has_ideogram46_keys(sd)


def test_only_the_bf16_folder_is_in_diffusers_layout() -> None:
    folders = {
        "bf16": state_dict_of(headers.BF16_FOLDER),
        "nf4": state_dict_of(headers.NF4_FOLDER),
        "fp8": state_dict_of(headers.FP8_FOLDER),
        "comfy": state_dict_of(headers.COMFY_BF16),
    }
    fused = {name: any(".attention.qkv." in key for key in sd) for name, sd in folders.items()}

    assert fused == {"bf16": False, "nf4": True, "fp8": True, "comfy": True}


@pytest.mark.parametrize("fixtures", [headers.COMFY_BF16, headers.BF16_FOLDER], ids=["comfy", "bf16-folder"])
def test_a_dense_file_converts_to_exactly_the_models_keys_and_shapes(fixtures: list) -> None:
    sd = state_dict_of(fixtures)
    converted = convert_ideogram46_state_dict(dict(sd))

    expected = headers.released_model().state_dict()
    # A folder's later shards were captured at one other block each, whose remaining tensors sit in files this
    # fixture does not cover: block 0 and everything outside the stack are complete, the rest only partial.
    assert model_keys_for({0}) <= set(converted) <= model_keys_for(block_indices(sd))
    for key, tensor in converted.items():
        assert tensor.shape == expected[key].shape, key


def test_a_quantized_split_gives_each_projection_its_own_side_channel() -> None:
    """The int8 build: one scale `[13824, 1]` and one marker on the fused `qkv`, three of each after the split."""
    sd = state_dict_of(headers.COMFY_INT8)
    converted = convert_ideogram46_state_dict(dict(sd))

    assert "layers.0.attention.comfy_attention.config" not in converted
    for projection in PROJECTIONS:
        path = f"layers.0.attention.{projection}"
        assert converted[f"{path}.weight"].shape == (HIDDEN, HIDDEN)
        assert converted[f"{path}.weight"].dtype is torch.int8
        assert converted[f"{path}.weight_scale"].shape == (HIDDEN, 1)
        assert converted[f"{path}.comfy_quant"].shape == sd["layers.0.attention.qkv.comfy_quant"].shape
    assert "layers.0.attention.qkv.weight_scale" not in converted
    # `attention.o` is renamed with everything attached to it.
    assert {k for k in converted if k.startswith("layers.0.attention.to_out.0.")} == {
        f"layers.0.attention.to_out.0.{suffix}" for suffix in ("weight", "weight_scale", "comfy_quant")
    }


def test_the_fp8_split_takes_a_third_of_the_row_scales_each() -> None:
    sd = state_dict_of(headers.FP8_FOLDER)
    converted = convert_ideogram46_state_dict(dict(sd))

    for projection in PROJECTIONS:
        path = f"layers.0.attention.{projection}"
        assert converted[f"{path}.weight"].shape == (HIDDEN, HIDDEN)
        assert converted[f"{path}.weight"].dtype is torch.float8_e4m3fn
        assert converted[f"{path}.weight_scale"].shape == (HIDDEN,)


def test_the_nf4_split_takes_a_third_of_the_blocks_and_rewrites_the_shape() -> None:
    import json

    sd = state_dict_of(headers.NF4_FOLDER)
    converted = convert_ideogram46_state_dict(dict(sd))

    fused_weight = sd["layers.0.attention.qkv.weight"]
    assert fused_weight.shape == (3 * HIDDEN * HIDDEN // 2, 1)
    for projection in PROJECTIONS:
        path = f"layers.0.attention.{projection}"
        assert converted[f"{path}.weight"].shape == (HIDDEN * HIDDEN // 2, 1)
        assert converted[f"{path}.weight.absmax"].shape == (HIDDEN * HIDDEN // 64,)
        assert converted[f"{path}.weight.quant_map"].shape == (16,)
        blob = converted[f"{path}.weight.quant_state.bitsandbytes__nf4"]
        assert json.loads(bytes(blob.tolist()))["shape"] == [HIDDEN, HIDDEN]
    # One block's whole adaln_modulation is dense bf16 in this build, and nothing was invented for it.
    assert converted["layers.0.adaln_modulation.weight"].dtype is torch.bfloat16
    assert "layers.0.adaln_modulation.weight.absmax" not in converted
    assert "layers.29.adaln_modulation.weight.absmax" not in converted


def test_nf4_quantizes_every_linear_the_build_quantized_and_no_other() -> None:
    """The loader converts exactly the Linears with an `absmax`: the model's Linears minus the bf16 ones."""
    sd = convert_ideogram46_state_dict(dict(state_dict_of(headers.NF4_FOLDER)))
    model = headers.released_model()
    present = {0}  # the only block both shards capture whole
    linears = {
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and (not name.startswith("layers.") or int(name.split(".")[1]) in present)
    }
    quantized = {key.removesuffix(".weight.absmax") for key in sd if key.endswith(".weight.absmax")}

    assert linears - quantized == {f"layers.{i}.adaln_modulation" for i in present}


@pytest.mark.parametrize("fixtures", [headers.COMFY_BF16, headers.COMFY_INT8])
def test_the_geometry_is_read_from_the_weights(fixtures: list) -> None:
    config = ideogram46_config_from_state_dict(convert_ideogram46_state_dict(dict(state_dict_of(fixtures))))
    released = headers.released_model().config

    assert config.pop("num_layers") == 1  # the captured subset holds block 0
    assert config == {
        "in_channels": released.in_channels,
        "ref_in_channels": released.ref_in_channels,
        "attention_head_dim": released.attention_head_dim,
        "num_attention_heads": released.num_attention_heads,
        "intermediate_size": released.intermediate_size,
        "adaln_dim": released.adaln_dim,
        "llm_features_dim": released.llm_features_dim,
    }


def test_header_entries_follow_the_split_and_the_rename() -> None:
    entries = {
        "layers.0.attention.qkv": {"format": "int8_tensorwise"},
        "layers.0.attention.o": {"format": "int8_tensorwise"},
        "layers.0.attention.comfy_attention": {"x": 1},
        "layers.0.feed_forward.w1": {"format": "int8_tensorwise"},
    }

    assert sorted(convert_ideogram46_layer_paths(entries)) == [
        "layers.0.attention.to_k",
        "layers.0.attention.to_out.0",
        "layers.0.attention.to_q",
        "layers.0.attention.to_v",
        "layers.0.feed_forward.w1",
    ]


# --- the components the Comfy repository ships beside the transformer --------------------------------------------------


def test_the_comfy_qwen3_vl_8b_encoder_maps_onto_the_model_it_conditions_with() -> None:
    """`model.layers.*` / `model.visual.*` under one prefix, unlike the 4B Comfy file: the existing key mapping routes
    each to its tower, and every key but the LM head (dropped at load) lands on a module of the 8B architecture."""
    from transformers import Qwen3VLConfig, Qwen3VLModel

    from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
        _is_qwen3_vl_encoder_state_dict,
        _variant_from_checkpoint_shape,
    )
    from invokeai.backend.model_manager.taxonomy import Qwen3VLVariantType
    from invokeai.backend.model_manager.util.qwen3_vl import drop_qwen3vl_unloaded_keys, qwen3vl_target_key
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_config_dict
    from tests.backend.model_manager.load.state_dicts import ideogram46_comfy_qwen3vl_8b_bf16_keys as fixture

    sd = {
        k: torch.empty(shape, dtype=headers.DTYPES[dtype], device="meta")
        for k, (shape, dtype) in fixture.state_dict_keys.items()
    }
    assert _is_qwen3_vl_encoder_state_dict(sd)
    # The captured subset holds block 0 only, and identification wants the last layer to be there.
    assert _variant_from_checkpoint_shape(
        {**sd, "model.layers.35.mlp.up_proj.weight": sd["model.layers.0.mlp.up_proj.weight"]}
    ) is (Qwen3VLVariantType.Qwen3VL_8B)

    with torch.device("meta"):
        model = Qwen3VLModel(Qwen3VLConfig(**load_bundled_qwen3_vl_config_dict(Qwen3VLVariantType.Qwen3VL_8B)))
    model_keys = model.state_dict().keys()
    kept = drop_qwen3vl_unloaded_keys(sd) | {k: v for k, v in sd.items() if k.startswith("model.visual")}
    mapped = {qwen3vl_target_key(key) for key in kept}

    assert "lm_head.weight" in sd and "language_model.lm_head.weight" not in model_keys
    assert mapped <= set(model_keys)
    for key in ("language_model.layers.0.self_attn.q_proj.weight", "language_model.embed_tokens.weight"):
        assert key in mapped


def test_the_comfy_vae_identifies_as_the_flux2_vae() -> None:
    """Ideogram 4.6 has no VAE config of its own: the released file is a FLUX.2 VAE and installs as one."""
    from pathlib import Path
    from unittest.mock import MagicMock, patch

    from invokeai.backend.model_manager.configs.vae import VAE_Checkpoint_Flux2_Config
    from invokeai.backend.model_manager.taxonomy import BaseModelType
    from tests.backend.model_manager.load.state_dicts import ideogram46_comfy_flux2_vae_keys as fixture

    mod = MagicMock()
    mod.path = Path("/fake/flux2-vae.safetensors")
    mod.load_state_dict.return_value = {
        k: torch.empty(shape, dtype=headers.DTYPES[dtype], device="meta")
        for k, (shape, dtype) in fixture.state_dict_keys.items()
    }
    fields = {
        "hash": "h",
        "path": "/fake/flux2-vae.safetensors",
        "file_size": 1,
        "name": "n",
        "source": "s",
        "source_type": "path",
        "key": "k",
    }
    with (
        patch("invokeai.backend.model_manager.configs.vae.raise_if_not_file"),
        patch("invokeai.backend.model_manager.configs.vae.raise_for_override_fields"),
    ):
        config = VAE_Checkpoint_Flux2_Config.from_model_on_disk(mod, fields)

    assert config.base is BaseModelType.Flux2
