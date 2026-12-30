import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs import factory
from invokeai.backend.model_manager.configs.factory import _MAX_FILES_IN_MODEL_DIR, ModelConfigFactory
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP
from tests.fixtures.unreadable_json import INVALID_JSON_FILES


def _fill_directory(path: Path) -> None:
    for index in range(_MAX_FILES_IN_MODEL_DIR + 1):
        (path / f"asset-{index}.txt").touch()


def test_large_directory_with_generic_config_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"application": "not-a-model"}))
    _fill_directory(tmp_path)

    with pytest.raises(ValueError, match="general-purpose directory"):
        ModelConfigFactory._validate_path_looks_like_model(tmp_path)


@pytest.mark.parametrize("config", INVALID_JSON_FILES)
def test_large_directory_with_an_unusable_config_is_rejected(tmp_path: Path, config: bytes) -> None:
    (tmp_path / "config.json").write_bytes(config)
    _fill_directory(tmp_path)

    with pytest.raises(ValueError, match="general-purpose directory"):
        ModelConfigFactory._validate_path_looks_like_model(tmp_path)


def test_large_directory_with_a_config_nested_too_deep_is_refused_naming_it(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(JSON_NESTED_TOO_DEEP)
    _fill_directory(tmp_path)

    with pytest.raises(ValueError, match=r"config\.json is not valid JSON: it is nested too deeply"):
        ModelConfigFactory._validate_path_looks_like_model(tmp_path)


def _component(folder: Path, config: dict, tensors: dict[str, torch.Tensor] | None = None) -> None:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps(config))
    save_file(tensors or {"a.weight": torch.zeros(4, 4)}, str(folder / "model.safetensors"))


def _tokenizer(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / "tokenizer_config.json").write_text("{}")


_CLIP = {"architectures": ["CLIPTextModel"], "hidden_size": 768}
_T5 = {"architectures": ["T5EncoderModel"]}


def _sd3_pipeline(root: Path) -> None:
    clip_g = {"architectures": ["CLIPTextModelWithProjection"], "hidden_size": 1280}
    _component(root / "transformer", {"_class_name": "SD3Transformer2DModel"})
    _component(root / "text_encoder", _CLIP)
    _component(root / "text_encoder_2", clip_g)
    _component(root / "text_encoder_3", _T5)
    _component(root / "vae", {"_class_name": "AutoencoderKL"})
    _tokenizer(root / "tokenizer")


def _flux1_sdnq_pipeline(root: Path) -> None:
    packed = {"a.weight": torch.zeros(4, 4, dtype=torch.uint8), "a.scale": torch.zeros(4, 1)}
    _component(root / "transformer", {"_class_name": "FluxTransformer2DModel"}, packed)
    _component(root / "text_encoder", _CLIP)
    _component(root / "text_encoder_2", _T5, packed)
    _component(root / "vae", {"_class_name": "AutoencoderKL"})
    _tokenizer(root / "tokenizer")
    _tokenizer(root / "tokenizer_2")


def _vae_folder(root: Path) -> None:
    _component(root, {"_class_name": "AutoencoderKL"})


@pytest.mark.parametrize("allow_unknown", [False, True])
@pytest.mark.parametrize(
    ("build", "root_config"),
    [(_sd3_pipeline, "model_index.json"), (_flux1_sdnq_pipeline, "model_index.json"), (_vae_folder, "config.json")],
    ids=["sd3-pipeline", "flux1-sdnq-pipeline", "vae-folder"],
)
def test_a_folder_with_a_root_config_nested_too_deep_is_not_identified(
    tmp_path: Path, build, root_config: str, allow_unknown: bool
) -> None:
    """Skipping the file would leave a pipeline to its components, and install it as one of them."""
    root = tmp_path / "model"
    build(root)
    (root / root_config).write_text(JSON_NESTED_TOO_DEEP)

    with pytest.raises(ValueError, match=f"{root_config} is not valid JSON: it is nested too deeply"):
        ModelConfigFactory.from_model_on_disk(root, allow_unknown=allow_unknown)


@pytest.mark.parametrize("order", [("model_index.json", "config.json"), ("config.json", "model_index.json")])
def test_a_recognized_root_config_does_not_hide_one_nested_too_deep(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, str]
) -> None:
    monkeypatch.setattr(factory, "_CONFIG_FILES", order)
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusion3Pipeline"}))
    (tmp_path / "config.json").write_text(JSON_NESTED_TOO_DEEP)

    with pytest.raises(ValueError, match="config.json is not valid JSON"):
        ModelConfigFactory._validate_path_looks_like_model(tmp_path)


@pytest.mark.parametrize("order", [("model_index.json", "config.json"), ("config.json", "model_index.json")])
def test_an_unrecognized_root_config_does_not_undo_a_recognized_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, str]
) -> None:
    monkeypatch.setattr(factory, "_CONFIG_FILES", order)
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "StableDiffusion3Pipeline"}))
    (tmp_path / "config.json").write_text(json.dumps({"application": "not-a-model"}))
    _fill_directory(tmp_path)

    ModelConfigFactory._validate_path_looks_like_model(tmp_path)


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "application"},
        {"architectures": ["ApplicationService"]},
        {"_class_name": "ApplicationPipeline"},
    ],
)
def test_large_directory_with_unrecognized_model_markers_is_rejected(tmp_path: Path, config: dict) -> None:
    (tmp_path / "config.json").write_text(json.dumps(config))
    _fill_directory(tmp_path)

    with pytest.raises(ValueError, match="general-purpose directory"):
        ModelConfigFactory._validate_path_looks_like_model(tmp_path)


@pytest.mark.parametrize(
    "config",
    [
        {"_class_name": "set_seed"},
        {"_class_name": "AutoTokenizer"},
        {"_class_name": "ModelMixin"},
        {"_class_name": "DiffusionPipeline"},
        {"_class_name": "PretrainedConfig"},
        {"architectures": ["set_seed"]},
        {"architectures": ["PreTrainedModel"]},
    ],
)
def test_large_directory_with_non_model_library_export_is_rejected(tmp_path: Path, config: dict) -> None:
    (tmp_path / "config.json").write_text(json.dumps(config))
    _fill_directory(tmp_path)

    with pytest.raises(ValueError, match="general-purpose directory"):
        ModelConfigFactory._validate_path_looks_like_model(tmp_path)


def test_large_directory_with_transformers_config_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen3VLModel"]}))
    _fill_directory(tmp_path)

    ModelConfigFactory._validate_path_looks_like_model(tmp_path)


def test_large_directory_with_diffusers_model_config_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"_class_name": "AutoencoderKL"}))
    _fill_directory(tmp_path)

    ModelConfigFactory._validate_path_looks_like_model(tmp_path)


def test_large_directory_with_model_index_is_accepted(tmp_path: Path) -> None:
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "Krea2Pipeline"}))
    _fill_directory(tmp_path)

    ModelConfigFactory._validate_path_looks_like_model(tmp_path)


def test_large_moss_image_pipeline_is_accepted(tmp_path: Path) -> None:
    # MOSS-Image's pipeline class is remote code upstream (vendored here), so no installed library exports it, and
    # its Hugging Face repo ships 20 example `assets/` beside the components.
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": "MOSSImagePipeline"}))
    _fill_directory(tmp_path)

    ModelConfigFactory._validate_path_looks_like_model(tmp_path)


@pytest.mark.parametrize("class_name", ["Flux3ModularPipeline", "Flux3DistilledModularPipeline"])
def test_large_flux3_folder_is_accepted_by_the_installed_diffusers_exports(tmp_path: Path, class_name: str) -> None:
    # No pinned marker names these; diffusers exports them. A modular pipeline is no DiffusionPipeline subclass.
    (tmp_path / "modular_model_index.json").write_text(json.dumps({"_class_name": class_name}))
    _fill_directory(tmp_path)

    ModelConfigFactory._validate_path_looks_like_model(tmp_path)


def test_large_directory_with_bare_modular_pipeline_index_is_rejected(tmp_path: Path) -> None:
    (tmp_path / "modular_model_index.json").write_text(json.dumps({"_class_name": "ModularPipeline"}))
    _fill_directory(tmp_path)

    with pytest.raises(ValueError, match="general-purpose directory"):
        ModelConfigFactory._validate_path_looks_like_model(tmp_path)


def test_directory_with_utf8_non_ascii_config_is_accepted(tmp_path: Path) -> None:
    # config.json files are UTF-8. Reading them with the platform default encoding (cp1252 on Windows)
    # raises UnicodeDecodeError on non-ASCII bytes, which gets swallowed as "unrecognized" and wrongly
    # rejects a valid model directory. The config must be read explicitly as UTF-8.
    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["Qwen3VLModel"], "description": "café — ünïcödé 模型"}, ensure_ascii=False),
        encoding="utf-8",
    )

    ModelConfigFactory._validate_path_looks_like_model(tmp_path)
