"""Identification of MiniMax-H3-Image main models: the Modular Diffusers folder and Comfy-Org's pruned single file.

The refusals are `InvalidMatchError` on purpose: the file *is* this model, so the installer shows the reason instead of
registering an unknown model (or one that installs, pulls in its dependencies and fails at the first render).
"""

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.minimax_h3_image.constants import SAMPLE_SIGMAS
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_MiniMaxH3_Config,
    Main_Checkpoint_MiniMaxH3Image_Config,
    Main_Diffusers_MiniMaxH3_Config,
    Main_Diffusers_MiniMaxH3Image_Config,
    _has_minimax_h3_image_keys,
    _has_minimax_h3_keys,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP

_INT8_MARKER = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}


def _fields(path: Path) -> dict[str, Any]:
    return {
        "hash": "blake3:fake",
        "file_size": 1,
        "name": path.stem,
        "path": str(path),
        "source": str(path),
        "source_type": "path",
    }


def _marker_blob(marker: dict[str, Any]) -> torch.Tensor:
    return torch.frombuffer(bytearray(json.dumps(marker).encode()), dtype=torch.uint8).clone()


def _checkpoint(
    tmp_path: Path, *, drop: tuple[str, ...] = (), metadata: dict[str, str] | None = None, **extra: torch.Tensor
) -> Path:
    """The tensors identification reads from a pruned image file, at one element wide: the fingerprint keys, the
    curve table and a 6 x 96 row head bank."""
    tensors: dict[str, torch.Tensor] = {
        "video_patch_proj.weight": torch.zeros(1, 1),
        "blocks.0.attn.qkv_proj.weight": torch.zeros(1, 1),
        "adaln_t_table": torch.zeros(5, 3),
        "final_layer.video_out.weight": torch.zeros(576, 1),
    }
    tensors.update(extra)
    for key in drop:
        del tensors[key]
    path = tmp_path / "minimax_h3_image_pruned.safetensors"
    save_file(tensors, str(path), metadata=metadata)
    return path


def _probe_checkpoint(path: Path) -> Main_Checkpoint_MiniMaxH3Image_Config:
    return Main_Checkpoint_MiniMaxH3Image_Config.from_model_on_disk(ModelOnDisk(path), _fields(path))


def test_a_pruned_image_file_is_identified(tmp_path: Path) -> None:
    config = _probe_checkpoint(_checkpoint(tmp_path))
    assert (config.base, config.type) == (BaseModelType.MiniMaxH3Image, ModelType.Main)


@pytest.mark.parametrize(
    "declared",
    [
        "{not json",
        JSON_NESTED_TOO_DEEP,
        # A foreign grid stays refused when something else in the same object makes it undecodable.
        '{"transformer": {"pdd_sigmas": [1.0, 0.5]}, "unrelated": ' + JSON_NESTED_TOO_DEEP + "}",
        "[]",
        '{"transformer": 4}',
        "",
        " ",
    ],
    ids=["text", "too-deep", "foreign-grid-beside-too-deep", "array", "transformer-not-an-object", "empty", "blank"],
)
def test_a_header_config_that_cannot_be_read_is_refused(tmp_path: Path, declared: str) -> None:
    with pytest.raises(InvalidMatchError, match="sampling grid cannot be checked"):
        _probe_checkpoint(_checkpoint(tmp_path, metadata={"config": declared}))


def test_a_header_config_without_a_transformer_entry_declares_no_grid(tmp_path: Path) -> None:
    assert _probe_checkpoint(_checkpoint(tmp_path, metadata={"config": '{"vae": {}}'}))


def test_a_decodable_int8_layer_and_the_matching_header_grid_are_accepted(tmp_path: Path) -> None:
    path = _checkpoint(
        tmp_path,
        metadata={"config": json.dumps({"transformer": {"pdd_steps": 6, "pdd_sigmas": list(SAMPLE_SIGMAS)}})},
        **{
            "blocks.0.mlp.fc1.weight": torch.zeros(4, 4, dtype=torch.int8),
            "blocks.0.mlp.fc1.weight_scale": torch.zeros(4, 1),
            "blocks.0.mlp.fc1.comfy_quant": _marker_blob(_INT8_MARKER),
        },
    )
    assert _probe_checkpoint(path).base is BaseModelType.MiniMaxH3Image


def test_the_video_and_image_fingerprints_exclude_each_other(tmp_path: Path) -> None:
    image = ModelOnDisk(_checkpoint(tmp_path)).load_state_dict()
    video = {**image, "audio_patch_proj.weight": torch.zeros(1, 1)}
    assert (_has_minimax_h3_image_keys(image), _has_minimax_h3_keys(image)) == (True, False)
    assert (_has_minimax_h3_image_keys(video), _has_minimax_h3_keys(video)) == (False, True)


def test_a_video_file_is_not_an_image_file_and_the_reverse(tmp_path: Path) -> None:
    video_path = _checkpoint(tmp_path, **{"audio_patch_proj.weight": torch.zeros(1, 1)})
    with pytest.raises(NotAMatchError):
        _probe_checkpoint(video_path)
    image_path = tmp_path / "image" / video_path.name
    image_path.parent.mkdir()
    save_file(
        {"video_patch_proj.weight": torch.zeros(1, 1), "blocks.0.attn.qkv_proj.weight": torch.zeros(1, 1)},
        str(image_path),
    )
    with pytest.raises(NotAMatchError):
        Main_Checkpoint_MiniMaxH3_Config.from_model_on_disk(ModelOnDisk(image_path), _fields(image_path))


@pytest.mark.parametrize(
    ("build", "message"),
    [
        (lambda p: _checkpoint(p, drop=("adaln_t_table",)), "not AdaLN-pruned"),
        (lambda p: _checkpoint(p, **{"final_layer.video_out.weight": torch.zeros(575, 1)}), "575 rows"),
        (lambda p: _checkpoint(p, **{"final_layer.video_out.weight": torch.zeros(1152, 1)}), "1152 rows"),
        (lambda p: _checkpoint(p, drop=("final_layer.video_out.weight",)), "no rows"),
        (
            lambda p: _checkpoint(p, metadata={"config": json.dumps({"transformer": {"pdd_steps": 8}})}),
            "declares 8 PDD steps",
        ),
        (
            lambda p: _checkpoint(
                p,
                metadata={
                    "config": json.dumps(
                        {"transformer": {"pdd_steps": 6, "pdd_sigmas": [1.0, 0.9, 0.8, 0.6, 0.4, 0.2, 0.0]}}
                    )
                },
            ),
            "PDD sigmas",
        ),
        (lambda p: _checkpoint(p, **{"blocks.0.attn.qkv_proj.weight_scale_2": torch.zeros(1)}), "nvfp4"),
        # int8 codes with no marker beside them: the loader would derotate nothing and render noise.
        (
            lambda p: _checkpoint(
                p,
                **{
                    "blocks.0.mlp.fc1.weight": torch.zeros(4, 4, dtype=torch.int8),
                    "blocks.0.mlp.fc1.weight_scale": torch.zeros(4, 1),
                },
            ),
            "carry no readable marker",
        ),
        # A W4A8 build marks its int8-stored layers with a 4-bit format this loader does not decode.
        (
            lambda p: _checkpoint(
                p,
                **{
                    "blocks.0.mlp.fc1.weight": torch.zeros(4, 4, dtype=torch.int8),
                    "blocks.0.mlp.fc1.weight_scale": torch.zeros(4, 1),
                    "blocks.0.mlp.fc1.comfy_quant": _marker_blob(
                        {"format": "convrot_w4a4", "convrot": True, "convrot_groupsize": 256}
                    ),
                },
            ),
            "convrot_w4a4",
        ),
        # The loader refuses float8 weights and any non-int8 format a marker names; both refuse at install time.
        (
            lambda p: _checkpoint(
                p,
                **{
                    "blocks.0.mlp.fc1.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
                    "blocks.0.mlp.fc1.weight_scale": torch.zeros(1),
                },
            ),
            "float8 weight",
        ),
        (
            lambda p: _checkpoint(
                p,
                **{
                    "blocks.0.mlp.fc1.weight": torch.zeros(4, 4),
                    "blocks.0.mlp.fc1.comfy_quant": _marker_blob({"format": "float8_e4m3fn"}),
                },
            ),
            "float8_e4m3fn",
        ),
    ],
    ids=[
        "unpruned",
        "head-bank-too-short",
        "head-bank-too-long",
        "no-head-bank",
        "foreign-step-count",
        "foreign-sigmas",
        "nvfp4",
        "unmarked-int8",
        "w4a8",
        "float8-weight",
        "float8-marker",
    ],
)
def test_an_unloadable_image_file_is_refused_with_the_reason(tmp_path: Path, build, message: str) -> None:
    with pytest.raises(InvalidMatchError, match=message):
        _probe_checkpoint(build(tmp_path))


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content))


def _component(subfolder: str, class_name: str) -> list[Any]:
    return ["diffusers", class_name, {"subfolder": subfolder}]


def _folder(
    tmp_path: Path,
    *,
    text_encoder_weights: bool = True,
    transformer_weights: bool = True,
    vae_config: bool = True,
    vae_weights: bool = True,
) -> Path:
    root = tmp_path / "MiniMax-H3-Image"
    _write_json(
        root / "modular_model_index.json",
        {
            "_class_name": "MiniMaxH3ImageModularPipeline",
            "sample_sigmas": list(SAMPLE_SIGMAS),
            "transformer": _component("transformer_diffusers", "MiniMaxH3ImageTransformer2DModel"),
            "vae": _component("vae_diffusers", "AutoencoderKLMiniMaxH3Image"),
            "text_encoder": _component("text_encoder", "Qwen3VLForConditionalGeneration"),
            "tokenizer": _component("tokenizer", "Qwen2TokenizerFast"),
            "processor": _component("processor", "Qwen3VLProcessor"),
            "scheduler": _component("scheduler", "MiniMaxH3Scheduler"),
        },
    )
    _write_json(root / "transformer_diffusers" / "config.json", {"_class_name": "MiniMaxH3ImageTransformer2DModel"})
    if vae_config:
        _write_json(root / "vae_diffusers" / "config.json", {"_class_name": "AutoencoderKLMiniMaxH3Image"})
    (root / "text_encoder").mkdir()
    _write_json(root / "text_encoder" / "config.json", {"model_type": "qwen3_vl"})
    for subfolder in ("tokenizer", "processor", "scheduler"):
        _write_json(root / subfolder / "config.json", {})
    if vae_weights:
        (root / "vae_diffusers").mkdir(exist_ok=True)
        save_file({"w": torch.zeros(1)}, str(root / "vae_diffusers" / "diffusion_pytorch_model.safetensors"))
    if transformer_weights:
        save_file({"w": torch.zeros(1)}, str(root / "transformer_diffusers" / "diffusion_pytorch_model.safetensors"))
    if text_encoder_weights:
        save_file({"w": torch.zeros(1)}, str(root / "text_encoder" / "model.safetensors"))
    return root


def _probe_folder(root: Path) -> Main_Diffusers_MiniMaxH3Image_Config:
    return Main_Diffusers_MiniMaxH3Image_Config.from_model_on_disk(ModelOnDisk(root), _fields(root))


def test_the_folder_records_the_subfolders_the_modular_index_names(tmp_path: Path) -> None:
    config = _probe_folder(_folder(tmp_path))
    assert config.base is BaseModelType.MiniMaxH3Image
    assert config.components_only is False
    assert config.submodels is not None
    assert {submodel_type: definition.path_or_prefix for submodel_type, definition in config.submodels.items()} == {
        SubModelType.Transformer: "transformer_diffusers",
        SubModelType.VAE: "vae_diffusers",
        SubModelType.TextEncoder: "text_encoder",
        SubModelType.Tokenizer: "tokenizer",
        SubModelType.Processor: "processor",
    }


def test_a_folder_without_transformer_weights_is_components_only(tmp_path: Path) -> None:
    config = _probe_folder(_folder(tmp_path, transformer_weights=False, text_encoder_weights=False))
    assert config.components_only is True
    # The slim install must not advertise an encoder it does not carry; the transformer stays recorded for paths.
    assert config.submodels is not None
    assert SubModelType.TextEncoder not in config.submodels
    assert SubModelType.Transformer in config.submodels


def test_a_partial_folder_is_refused_naming_the_missing_subfolder(tmp_path: Path) -> None:
    with pytest.raises(InvalidMatchError, match=r"vae_diffusers/config\.json.*are needed"):
        _probe_folder(_folder(tmp_path, vae_config=False))


def test_a_folder_without_vae_weights_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidMatchError, match="no VAE weights in 'vae_diffusers'"):
        _probe_folder(_folder(tmp_path, vae_weights=False))


@pytest.mark.parametrize("subfolder", ["tokenizer", "processor"])
def test_a_folder_without_tokenizer_or_processor_is_refused(tmp_path: Path, subfolder: str) -> None:
    root = _folder(tmp_path)
    shutil.rmtree(root / subfolder)
    with pytest.raises(InvalidMatchError, match=f"no '{subfolder}' files"):
        _probe_folder(root)


@pytest.mark.parametrize("subfolder", ["transformer_diffusers", "text_encoder"])
def test_a_folder_with_only_some_shards_is_refused(tmp_path: Path, subfolder: str) -> None:
    root = _folder(tmp_path)
    present = next((root / subfolder).glob("*.safetensors")).name
    _write_json(
        root / subfolder / "weights.safetensors.index.json",
        {"weight_map": {"a": present, "b": "model-00002-of-00002.safetensors"}},
    )
    with pytest.raises(InvalidMatchError, match=rf"missing 1 weight file\(s\) in '{subfolder}'.*00002-of-00002"):
        _probe_folder(root)


def test_shards_without_their_index_are_refused_when_some_are_missing(tmp_path: Path) -> None:
    root = _folder(tmp_path, transformer_weights=False)
    save_file({"w": torch.zeros(1)}, str(root / "transformer_diffusers" / "model-00001-of-00003.safetensors"))
    with pytest.raises(InvalidMatchError, match="missing 2 weight file"):
        _probe_folder(root)


def test_a_truncated_shard_index_is_refused(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    (root / "transformer_diffusers" / "weights.safetensors.index.json").write_text('{"weight_map": {')
    with pytest.raises(InvalidMatchError, match="cannot be read"):
        _probe_folder(root)


def test_a_shard_index_naming_a_file_outside_the_folder_is_refused_even_when_it_exists(tmp_path: Path) -> None:
    root = _folder(tmp_path)
    (tmp_path / "outside.safetensors").touch()
    _write_json(
        root / "transformer_diffusers" / "weights.safetensors.index.json",
        {"weight_map": {"a": "../../outside.safetensors"}},
    )
    with pytest.raises(InvalidMatchError, match="cannot be read.*outside.safetensors"):
        _probe_folder(root)


def test_a_shard_index_without_any_shards_is_a_slim_install(tmp_path: Path) -> None:
    root = _folder(tmp_path, transformer_weights=False, text_encoder_weights=False)
    for subfolder in ("transformer_diffusers", "text_encoder"):
        _write_json(root / subfolder / "weights.safetensors.index.json", {"weight_map": {"a": "a.safetensors"}})
    assert _probe_folder(root).components_only is True


def test_the_video_and_image_folders_exclude_each_other(tmp_path: Path) -> None:
    image = _folder(tmp_path)
    with pytest.raises(NotAMatchError):
        Main_Diffusers_MiniMaxH3_Config.from_model_on_disk(ModelOnDisk(image), _fields(image))

    video = tmp_path / "MiniMax-H3"
    _write_json(video / "modular_model_index.json", {"_class_name": "MiniMaxH3ModularPipeline"})
    _write_json(video / "audio_vae" / "config.json", {"_class_name": "AutoencoderKLMiniMaxH3Audio"})
    _write_json(video / "transformer" / "config.json", {"_class_name": "MiniMaxH3Transformer3DModel"})
    with pytest.raises(NotAMatchError):
        _probe_folder(video)


def test_the_declaration_carries_the_checkpoint_constants() -> None:
    from invokeai.backend.architectures import require
    from invokeai.backend.architectures.facets.features import FeaturesFacet
    from invokeai.backend.minimax_h3_image import constants

    facet = require(BaseModelType.MiniMaxH3Image, FeaturesFacet)
    assert (facet.dimension_grid, facet.max_dimension, facet.max_reference_images) == (
        constants.DIMENSION_GRID,
        constants.MAX_DIMENSION,
        constants.MAX_REFERENCES,
    )
