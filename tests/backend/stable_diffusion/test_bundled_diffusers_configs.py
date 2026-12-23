import json
from contextlib import nullcontext
from pathlib import Path

import diffusers
import pytest
import torch
import transformers
from transformers import CLIPImageProcessor, CLIPTokenizer

from invokeai.backend.stable_diffusion.bundled_diffusers_configs import bundled_diffusers_config
from tests.backend.model_manager.load.state_dicts.utils import write_header_only_safetensors

_V_KEY = "model.diffusion_model.input_blocks.2.1.transformer_blocks.0.attn2.to_k.weight"
_IN_KEY = "model.diffusion_model.input_blocks.0.0.weight"
_XL_BASE_KEY = "conditioner.embedders.1.model.transformer.resblocks.9.mlp.c_proj.bias"
_XL_REFINER_KEY = "conditioner.embedders.0.model.transformer.resblocks.9.mlp.c_proj.bias"


def _header(in_channels: int, cross_attention_dim: int | None = None, *extra: str) -> dict:
    keys = {_IN_KEY: ([320, in_channels, 3, 3], "F16")}
    if cross_attention_dim is not None:
        keys[_V_KEY] = ([320, cross_attention_dim], "F16")
    keys.update({key: ([1280], "F16") for key in extra})
    return keys


# model type -> (checkpoint header, pipeline class, unet in_channels, cross_attention_dim)
_TYPES = {
    "v1": (_header(4, 768), "StableDiffusionPipeline", 4, 768),
    "inpainting": (_header(9, 768), "StableDiffusionInpaintPipeline", 9, 768),
    "v2": (_header(4, 1024), "StableDiffusionPipeline", 4, 1024),
    "inpainting_v2": (_header(9, 1024), "StableDiffusionInpaintPipeline", 9, 1024),
    "xl_base": (_header(4, 2048, _XL_BASE_KEY), "StableDiffusionXLPipeline", 4, 2048),
    "xl_inpaint": (_header(9, 2048, _XL_BASE_KEY), "StableDiffusionXLInpaintPipeline", 9, 2048),
    "xl_refiner": (_header(4, 1280, _XL_REFINER_KEY), "StableDiffusionXLImg2ImgPipeline", 4, 1280),
}

_CONTROLNET_SD_KEYS = ("control_model.time_embed.0.weight", "controlnet_cond_embedding.conv_in.weight")
_XL_CONTROLNET_KEY = "add_embedding.linear_1.weight"
_XL_LARGE_KEY = "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_k.weight"
_XL_MID_KEY = "down_blocks.1.attentions.0.norm.weight"

# ControlNet header keys -> (cross_attention_dim, transformer_layers_per_block); the SDXL variants differ in depth.
_CONTROLNETS = {
    "sd1_original_layout": ((_CONTROLNET_SD_KEYS[0],), 768, None),
    "sd1_diffusers_layout": ((_CONTROLNET_SD_KEYS[1],), 768, None),
    "xl_large": ((_CONTROLNET_SD_KEYS[1], _XL_CONTROLNET_KEY, _XL_LARGE_KEY), 2048, [1, 2, 10]),
    "xl_mid": ((_CONTROLNET_SD_KEYS[1], _XL_CONTROLNET_KEY, _XL_MID_KEY), 2048, [0, 0, 1]),
    "xl_small": ((_CONTROLNET_SD_KEYS[1], _XL_CONTROLNET_KEY), 2048, [0, 0, 0]),
}


def _controlnet_header(keys: tuple[str, ...]) -> dict:
    return {key: ([4], "F16") for key in keys}


def _checkpoint(tmp_path: Path, header: dict) -> Path:
    return write_header_only_safetensors(tmp_path / "model.safetensors", header)


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("header", "pipeline", "in_channels", "cross_attention_dim"), _TYPES.values(), ids=_TYPES)
def test_stages_the_config_of_the_detected_checkpoint_type(
    tmp_path, header, pipeline, in_channels, cross_attention_dim
):
    with bundled_diffusers_config(_checkpoint(tmp_path, header)) as staged:
        assert staged is not None
        assert _json(staged / "model_index.json")["_class_name"] == pipeline
        unet = _json(staged / "unet" / "config.json")
    assert unet["in_channels"] == in_channels
    assert unet["cross_attention_dim"] == cross_attention_dim


def test_sd2_scheduler_predicts_velocity(tmp_path):
    with bundled_diffusers_config(_checkpoint(tmp_path, _TYPES["v2"][0])) as staged:
        assert _json(staged / "scheduler" / "scheduler_config.json")["prediction_type"] == "v_prediction"


def test_playground_checkpoints_have_no_bundled_config(tmp_path):
    header = _header(4, 2048, _XL_BASE_KEY) | {"edm_mean": ([4], "F32")}
    with bundled_diffusers_config(_checkpoint(tmp_path, header)) as staged:
        assert staged is None


@pytest.mark.parametrize(("keys", "cross_attention_dim", "layers_per_block"), _CONTROLNETS.values(), ids=_CONTROLNETS)
def test_stages_the_config_of_the_detected_controlnet_type(tmp_path, keys, cross_attention_dim, layers_per_block):
    with bundled_diffusers_config(_checkpoint(tmp_path, _controlnet_header(keys))) as staged:
        assert staged is not None
        config = _json(staged / "config.json")
        assert not (staged / "model_index.json").exists()
        assert config["cross_attention_dim"] == cross_attention_dim
        assert config.get("transformer_layers_per_block") == layers_per_block
        with torch.device("meta"):
            assert diffusers.ControlNetModel.from_config(diffusers.ControlNetModel.load_config(staged)) is not None


def _build_components(staged: Path) -> None:
    for component, entry in _json(staged / "model_index.json").items():
        if not isinstance(entry, list) or entry[0] is None or component == "safety_checker":
            continue
        library, class_name = entry
        if class_name == "CLIPTokenizer":
            tokenizer = CLIPTokenizer.from_pretrained(staged, subfolder=component, local_files_only=True)
            assert tokenizer("a photo of a cat").input_ids == [49406, 320, 1125, 539, 320, 2368, 49407]
            assert tokenizer("<|ENDOFTEXT|>").input_ids == [49406, 49407, 49407]
            # As the Hub copies pad: <|endoftext|> for SD 1.x and SDXL `tokenizer`,
            # token 0 ("!") for SD 2.x and every `tokenizer_2`.
            pads_with_endoftext = component == "tokenizer" and not _is_sd2(staged)
            assert tokenizer.pad_token_id == (49407 if pads_with_endoftext else 0)
        elif library == "diffusers" and class_name.endswith("Scheduler"):
            getattr(diffusers, class_name).from_pretrained(staged, subfolder=component, local_files_only=True)
        elif library == "diffusers":
            model_class = getattr(diffusers, class_name)
            with torch.device("meta"):
                model_class.from_config(model_class.load_config(staged, subfolder=component, local_files_only=True))
        elif class_name == "CLIPImageProcessor":
            CLIPImageProcessor.from_pretrained(staged, subfolder=component, local_files_only=True)
        else:
            config_class = getattr(transformers, class_name.replace("Model", "Config").replace("WithProjection", ""))
            config = config_class.from_pretrained(staged, subfolder=component, local_files_only=True)
            assert config.hidden_size > 0


def _is_sd2(staged: Path) -> bool:
    return _json(staged / "unet" / "config.json")["cross_attention_dim"] == 1024


@pytest.mark.parametrize("header", [t[0] for t in _TYPES.values()], ids=_TYPES)
def test_staged_config_builds_every_component_offline(tmp_path, header):
    with bundled_diffusers_config(_checkpoint(tmp_path, header)) as staged:
        assert staged is not None
        _build_components(staged)


@pytest.mark.parametrize("fail", [False, True])
def test_staged_directory_is_removed_on_exit(tmp_path, fail):
    checkpoint = _checkpoint(tmp_path, _TYPES["xl_base"][0])
    with pytest.raises(RuntimeError) if fail else nullcontext():
        with bundled_diffusers_config(checkpoint) as staged:
            assert staged is not None and staged.is_dir()
            if fail:
                raise RuntimeError("load failed")
    assert not staged.exists()
