import copy
import json
import logging
import shutil
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from transformers import DFineForObjectDetection

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.backend.image_util.grounding_dino.grounding_dino_pipeline import GroundingDinoPipeline
from invokeai.backend.image_util.object_detection.detr_object_detector import DetrObjectDetector
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders.object_detector import (
    ObjectDetectorLoader,
    freeze_batch_norms,
)
from invokeai.backend.model_manager.load.model_util import calc_model_size_by_data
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
        # Raw non-ASCII in the config, which the system encoding of Windows cannot read.
        config = json.loads((root / name / "config.json").read_text(encoding="utf-8"))
        config["_name_or_path"] = "Łódź"
        (root / name / "config.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return {name: root / name for name in _WRITERS}


def _identify(folder: Path):
    config = ModelConfigFactory.from_model_on_disk(folder, {}, allow_unknown=False).config
    assert config is not None
    return config


@pytest.fixture
def loader(tmp_path):
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        shared_cpu_weights=None,
    )
    yield ObjectDetectorLoader(InvokeAIAppConfig(models_dir=tmp_path), logging.getLogger("test"), cache)
    cache.shutdown()


@pytest.fixture
def load(loader):
    def load(folder: Path):
        with loader.load_model(_identify(folder)) as model:
            return model

    return load


def _drop_tensor(folder: Path, suffix: str) -> str:
    weights = load_file(folder / "model.safetensors")
    key = next(key for key in weights if key.endswith(suffix))
    del weights[key]
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
    return key


@pytest.mark.parametrize("name", ["d_fine", "rf_detr", "rf_detr_seg"])
def test_a_detr_detector_loads_and_detects(detector_folders, load, name):
    detector = load(detector_folders[name])

    assert isinstance(detector, DetrObjectDetector)
    # Not a Module, so that the model cache never loads it in parts.
    assert not isinstance(detector, torch.nn.Module)
    detections = detector.detect(Image.new("RGB", (80, 48), "gray"), None, 0.0)
    assert detections
    assert all(0 <= d.box[0] < d.box[2] <= 80 and 0 <= d.box[1] < d.box[3] <= 48 for d in detections)
    assert all((d.mask_logits is not None) == (name == "rf_detr_seg") for d in detections)


def test_grounding_dino_loads_and_detects(detector_folders, load):
    detector = load(detector_folders["grounding_dino"])

    assert isinstance(detector, GroundingDinoPipeline)
    detections = detector.detect_objects(Image.new("RGB", (80, 48), "gray"), ["cat", "dog"], 0.0)
    assert {d.label for d in detections} == {"cat", "dog"}


def _half_precision_copy(source: Path, folder: Path) -> Path:
    shutil.copytree(source, folder)
    weights = {key: value.half() for key, value in load_file(source / "model.safetensors").items()}
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["dtype"] = "float16"
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return folder


def test_weights_stored_in_half_precision_run_in_float32(detector_folders, load, tmp_path):
    detector = load(_half_precision_copy(detector_folders["rf_detr"], tmp_path / "half"))

    assert {parameter.dtype for parameter in detector._model.parameters()} == {torch.float32}
    assert detector.detect(Image.new("RGB", (64, 64)), None, 0.0)


def test_the_size_estimate_is_of_the_float32_model(detector_folders, loader, load, tmp_path):
    folder = _half_precision_copy(detector_folders["rf_detr"], tmp_path / "half")
    # A second variant beside the weights, which is not loaded.
    shutil.copy(folder / "model.safetensors", folder / "model.fp16.safetensors")

    estimate = loader.get_size_fs(_identify(folder), folder)

    loaded = calc_model_size_by_data(logging.getLogger("test"), load(folder))
    assert estimate == pytest.approx(loaded, rel=0.05)


def test_a_missing_batch_norm_counter_is_not_a_missing_weight(detector_folders, load, tmp_path):
    folder = Path(shutil.copytree(detector_folders["d_fine"], tmp_path / "no_counters"))
    weights = load_file(folder / "model.safetensors")
    kept = {key: value.clone() for key, value in weights.items() if not key.endswith("num_batches_tracked")}
    assert len(kept) < len(weights)
    del weights
    save_file(kept, folder / "model.safetensors", metadata={"format": "pt"})

    assert isinstance(load(folder), DetrObjectDetector)


def test_on_mps_the_detector_runs_on_the_cpu(detector_folders, loader):
    loader._torch_device = torch.device("mps")

    assert loader._get_execution_device(_identify(detector_folders["d_fine"])) == torch.device("cpu")


@pytest.mark.parametrize(
    ("name", "suffix"),
    [("d_fine", "enc_score_head.weight"), ("rf_detr", "query_feat.weight"), ("grounding_dino", "level_embed")],
)
def test_a_missing_weight_is_an_error(detector_folders, load, tmp_path, name, suffix):
    folder = Path(shutil.copytree(detector_folders[name], tmp_path / "damaged"))
    _drop_tensor(folder, suffix)

    with pytest.raises(ValueError, match=f"lacks 1 weight.*{suffix.split('.')[0]}"):
        load(folder)


def test_a_weight_of_another_shape_is_an_error(detector_folders, load, tmp_path):
    folder = Path(shutil.copytree(detector_folders["rf_detr"], tmp_path / "damaged"))
    weights = load_file(folder / "model.safetensors")
    key = next(key for key in weights if key.endswith("query_feat.weight"))
    weights[key] = weights[key][:-1].clone()
    save_file(weights, folder / "model.safetensors", metadata={"format": "pt"})

    with pytest.raises(ValueError, match="query_feat"):
        load(folder)


def test_d_fine_loads_without_trainable_batch_norms(detector_folders, load):
    detector = load(detector_folders["d_fine"])

    assert not any(isinstance(module, torch.nn.BatchNorm2d) for module in detector._model.modules())


def test_freezing_the_batch_norms_does_not_change_the_output(detector_folders):
    model = DFineForObjectDetection.from_pretrained(detector_folders["d_fine"], local_files_only=True).eval()
    norms = [module for module in model.modules() if isinstance(module, torch.nn.BatchNorm2d)]
    assert norms
    generator = torch.Generator().manual_seed(0)
    for norm in norms:
        # Statistics that a freshly built layer does not have, so that a dropped one would show.
        norm.running_mean.copy_(torch.randn(norm.num_features, generator=generator) * 0.1)
        norm.running_var.copy_(torch.rand(norm.num_features, generator=generator) * 0.1 + 0.01)
    # An eps other than the frozen layer's built-in one.
    norms[0].eps = 1e-2
    frozen = copy.deepcopy(model)
    freeze_batch_norms(frozen)
    pixels = torch.rand(1, 3, 64, 64, generator=generator)

    with torch.no_grad():
        expected, actual = model(pixel_values=pixels), frozen(pixel_values=pixels)

    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.pred_boxes, expected.pred_boxes)
