import json
import shutil
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.object_detector import ObjectDetector_Diffusers_Config
from invokeai.backend.model_manager.model_on_disk import read_safetensors_header
from tests.backend.image_util.object_detection.fixtures import write_d_fine, write_grounding_dino, write_rf_detr

_WRITERS = {
    "d_fine": write_d_fine,
    "rf_detr": write_rf_detr,
    "rf_detr_seg": lambda folder: write_rf_detr(folder, segmentation=True),
    "grounding_dino": write_grounding_dino,
}


@pytest.fixture(scope="module")
def detector_folders(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("detectors")
    for name, write in _WRITERS.items():
        write(root / name)
    return {name: root / name for name in _WRITERS}


@pytest.fixture
def folder_of(detector_folders, tmp_path):
    """A copy of one of the tiny folders, for a test to change."""
    return lambda name: Path(shutil.copytree(detector_folders[name], tmp_path / name))


def _identify(folder: Path, **overrides):
    return ModelConfigFactory.from_model_on_disk(folder, overrides, allow_unknown=False)


def _edit_config(folder: Path, **changes) -> None:
    config = json.loads((folder / "config.json").read_text())
    for key, value in changes.items():
        if value is None:
            config.pop(key, None)
        else:
            config[key] = value
    (folder / "config.json").write_text(json.dumps(config))


@pytest.mark.parametrize(
    ("name", "detector", "labels", "description"),
    [
        ("d_fine", "d_fine", ["face", "hand", "person"], "Detects face, hand, person."),
        ("rf_detr", "rf_detr", ["person", "bicycle", "traffic light"], "Detects person, bicycle, traffic light."),
        ("rf_detr_seg", "rf_detr", ["person", "bicycle", "traffic light"], "Detects person, bicycle, traffic light."),
        ("grounding_dino", "grounding_dino", None, "Detects what a text prompt describes."),
    ],
)
def test_each_architecture_is_identified(detector_folders, name, detector, labels, description):
    config = _identify(detector_folders[name]).config

    assert isinstance(config, ObjectDetector_Diffusers_Config)
    assert (config.detector, config.labels, config.description) == (detector, labels, description)


def test_labels_follow_the_class_numbers_and_long_lists_are_shortened(folder_of):
    folder = folder_of("d_fine")
    # Written out of order: class 10 sorts before class 2 as a string.
    _edit_config(folder, id2label={str(index): f"class{index}" for index in reversed(range(11))})

    config = _identify(folder).config

    assert config.labels == [f"class{index}" for index in range(11)]
    assert config.description == "Detects class0, class1, class2, class3, class4 and 6 more."


def test_class_names_are_read_as_utf8_and_stripped(folder_of):
    folder = folder_of("d_fine")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["id2label"] = {"0": " Bär ", "1": "Hand\n", "2": "person"}
    (folder / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

    assert _identify(folder).config.labels == ["Bär", "Hand", "person"]


def test_a_given_description_is_kept(detector_folders):
    assert _identify(detector_folders["d_fine"], description="Mine").config.description == "Mine"


def test_sharded_weights_are_accepted_when_every_shard_is_there(folder_of):
    folder = folder_of("d_fine")
    weight_map = dict.fromkeys(read_safetensors_header(folder / "model.safetensors"), "model-00001.safetensors")
    weight_map.pop("__metadata__", None)
    (folder / "model.safetensors").rename(folder / "model-00001.safetensors")
    index = {"metadata": {}, "weight_map": weight_map}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))

    assert isinstance(_identify(folder).config, ObjectDetector_Diffusers_Config)

    index["weight_map"]["another.weight"] = "model-00002.safetensors"
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    result = _identify(folder)
    assert result.config is None
    assert "lacks the shard model-00002.safetensors" in str(result.invalid_matches[0])


def _store_as_int8(folder: Path) -> None:
    weights = load_file(folder / "model.safetensors")
    key = next(key for key in weights if key.endswith(".weight") and weights[key].ndim == 2)
    weights[key] = weights[key].to(torch.int8)
    save_file(weights, folder / "model.safetensors")


def _pickle_only(folder: Path) -> None:
    (folder / "model.safetensors").unlink()
    (folder / "pytorch_model.bin").write_bytes(b"pickle")


def _remove(*names: str):
    def remove(folder: Path) -> None:
        for name in names:
            (folder / name).unlink(missing_ok=True)

    return remove


@pytest.mark.parametrize(
    ("name", "damage", "reason"),
    [
        ("d_fine", _remove("preprocessor_config.json"), "without its preprocessor_config.json"),
        ("grounding_dino", _remove("processor_config.json"), "without its preprocessor_config.json"),
        ("grounding_dino", _remove("tokenizer.json", "vocab.txt"), "without its tokenizer"),
        ("rf_detr", _pickle_only, "Pickled weights"),
        (
            "rf_detr",
            lambda f: (f / "model.safetensors").rename(f / "model.fp16.safetensors"),
            "holds model.fp16.safetensors, but only model.safetensors",
        ),
        ("d_fine", lambda f: _edit_config(f, id2label={"0": "a", "2": "b"}), "does not name its classes"),
        ("d_fine", lambda f: _edit_config(f, id2label={"1": "a", "2": "b"}), "does not name its classes"),
        ("d_fine", lambda f: _edit_config(f, id2label={"-1": "a", "0": "b"}), "does not name its classes"),
        ("d_fine", lambda f: _edit_config(f, id2label={"0": "a", "1": 1}), "does not name its classes"),
        ("d_fine", lambda f: _edit_config(f, id2label={"0": "a", "1": None}), "does not name its classes"),
        ("d_fine", lambda f: _edit_config(f, id2label={"0": "a", "1": " "}), "does not name its classes"),
        ("rf_detr", _store_as_int8, "as int8: quantized weights are not supported"),
        ("rf_detr", lambda f: _edit_config(f, quantization_config={"bits": 8}), "quantized object detector"),
        ("rf_detr", lambda f: _edit_config(f, id2label={}), "does not name its classes"),
        ("d_fine", lambda f: _edit_config(f, id2label=None), "does not name its classes"),
        ("d_fine", lambda f: (f / "model.safetensors").write_bytes(b"cut"), "cannot be read"),
    ],
)
def test_a_detector_that_cannot_be_used_is_refused(folder_of, name, damage, reason):
    folder = folder_of(name)
    damage(folder)

    result = _identify(folder)

    assert result.config is None
    assert [reason in str(error) for error in result.invalid_matches] == [True]


@pytest.mark.parametrize(
    "changes",
    [
        {"model_type": "detr", "architectures": ["DetrForObjectDetection"]},
        {"model_type": "d_fine", "architectures": ["RfDetrForObjectDetection"]},
        {"architectures": None},
    ],
)
def test_other_folders_are_not_claimed(folder_of, changes):
    folder = folder_of("d_fine")
    _edit_config(folder, **changes)

    result = _identify(folder)

    assert not isinstance(result.config, ObjectDetector_Diffusers_Config)
    assert result.invalid_matches == []
