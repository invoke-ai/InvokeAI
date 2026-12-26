"""Identification of SAM 3 folders: claimed by their config, then held to what the loader needs."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file, save_file

from invokeai.backend.model_manager.configs import sam3 as sam3_config
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.configs.sam3 import SAM3_Diffusers_Config
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelSourceType, ModelType
from tests.backend.sam3.fixtures import write_sam3_folder
from tests.model_identification.stripped_model_on_disk import StrippedModelOnDisk

STRIPPED_MODELS = Path(__file__).parents[3] / "model_identification" / "stripped_models"
# A hash is not what is under test, and hashing reads the whole file.
OVERRIDES = {"hash": "blake3:test"}


def match(path: Path) -> SAM3_Diffusers_Config:
    overrides = {
        **OVERRIDES,
        "path": str(path),
        "file_size": 1,
        "name": path.name,
        "source": str(path),
        "source_type": ModelSourceType.Path,
    }
    config = SAM3_Diffusers_Config.from_model_on_disk(ModelOnDisk(path), overrides)
    assert isinstance(config, SAM3_Diffusers_Config)
    return config


@pytest.mark.parametrize("video", [True, False], ids=["sam3_video", "sam3"])
def test_a_folder_with_every_detector_tensor_is_claimed(tmp_path: Path, video: bool) -> None:
    config = match(write_sam3_folder(tmp_path / "sam3", video=video))
    assert (config.type, config.base, config.format) == (ModelType.SAM3, BaseModelType.Any, ModelFormat.Diffusers)


def test_a_sharded_folder_is_claimed(tmp_path: Path) -> None:
    match(write_sam3_folder(tmp_path / "sam3", shards=True))


def test_the_factory_identifies_the_folder_as_the_only_match(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3")
    result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(folder), dict(OVERRIDES), allow_unknown=False)
    assert [type(m) for m in result.all_matches] == [SAM3_Diffusers_Config]


@pytest.mark.parametrize(
    ("damage", "kwargs", "message"),
    [
        ("no weights", {"weights": False}, "install facebook/sam3"),
        ("no processor config", {"processor_config": False}, "processor_config.json"),
        ("no tokenizer", {"tokenizer": False}, "tokenizer"),
        ("tokenizer without its padding token", {"tokenizer_config": False}, "tokenizer_config.json"),
        ("missing detector tensor", {"drop_tensor": "text_projection.bias"}, "missing"),
        ("wrong tensor shape", {"reshape_tensor": "text_projection.bias"}, "text_projection.bias"),
    ],
)
def test_a_sam3_folder_the_loader_cannot_use_is_refused(
    tmp_path: Path, damage: str, kwargs: dict, message: str
) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", **kwargs)
    with pytest.raises(InvalidMatchError, match=message):
        match(folder)


def test_a_folder_missing_a_shard_is_refused(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", shards=True)
    (folder / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(InvalidMatchError, match="shard"):
        match(folder)


@pytest.mark.parametrize("name", ["model.fp16.safetensors", "sam3.safetensors"])
def test_weights_under_a_name_the_loader_does_not_open_are_refused(tmp_path: Path, name: str) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", weight_name=name)
    with pytest.raises(InvalidMatchError, match="neither model.safetensors"):
        match(folder)


def test_shards_without_their_index_are_refused(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", shards=True)
    (folder / "model.safetensors.index.json").unlink()
    with pytest.raises(InvalidMatchError, match="neither model.safetensors"):
        match(folder)


def test_model_safetensors_is_checked_before_an_index_as_the_loader_opens_it_first(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", shards=True)
    save_file({"detector_model.w": torch.zeros(1)}, folder / "model.safetensors")
    with pytest.raises(InvalidMatchError, match="missing"):
        match(folder)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=["fp16", "bf16"])
def test_half_precision_weights_are_claimed(tmp_path: Path, dtype: torch.dtype) -> None:
    match(write_sam3_folder(tmp_path / "sam3", dtype=dtype))


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8, torch.float8_e4m3fn], ids=["int8", "uint8", "fp8"])
def test_quantized_weights_are_refused(tmp_path: Path, dtype: torch.dtype) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", dtype=dtype)
    with pytest.raises(InvalidMatchError, match="quantized"):
        match(folder)


def test_int8_weights_with_scales_beside_them_are_refused(tmp_path: Path) -> None:
    """A weight with a scale beside it is read as SDNQ, another path than a plain integer tensor takes."""
    folder = write_sam3_folder(tmp_path / "sam3")
    tensors = load_file(folder / "model.safetensors")
    key = "detector_model.text_projection.weight"
    tensors[key] = tensors[key].to(torch.int8)
    tensors[key.removesuffix("weight") + "scale"] = torch.ones(tensors[key].shape[0], 1)
    save_file(tensors, folder / "model.safetensors")
    with pytest.raises(InvalidMatchError, match="quantized"):
        match(folder)


def test_a_folder_whose_config_names_a_quantization_is_refused(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_8bit": True}
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(InvalidMatchError, match="quantized"):
        match(folder)


def test_a_folder_with_a_quantization_config_file_is_refused(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3")
    (folder / "quantization_config.json").write_text('{"quant_method": "sdnq"}', encoding="utf-8")
    with pytest.raises(InvalidMatchError, match="quantized"):
        match(folder)


def test_a_shard_index_naming_a_file_outside_the_folder_is_refused(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", shards=True)
    index_path = folder / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shard = "model-00002-of-00002.safetensors"
    # The shard is there to be read, one level up.
    (folder / shard).rename(tmp_path / shard)
    index["weight_map"] = {key: f"../{name}" if name == shard else name for key, name in index["weight_map"].items()}
    index_path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(InvalidMatchError, match="shard index"):
        match(folder)


def test_a_config_that_cannot_be_built_is_refused(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    config["detector_config"]["text_config"]["hidden_size"] = "wide"
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(InvalidMatchError, match="config"):
        match(folder)


def test_a_folder_holding_only_the_trackers_tensors_lacks_the_detector(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3")
    save_file({"tracker_model.w": torch.zeros(1)}, folder / "model.safetensors")
    with pytest.raises(InvalidMatchError, match="missing"):
        match(folder)


@pytest.mark.parametrize(
    "files",
    [
        ["tokenizer.json", "tokenizer_config.json"],
        ["tokenizer.json", "special_tokens_map.json"],
        ["vocab.json", "merges.txt", "tokenizer_config.json"],
    ],
)
def test_the_tokenizer_layouts_the_processor_loads_are_accepted(tmp_path: Path, files: list[str]) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", tokenizer=False, tokenizer_config=False)
    for file in files:
        (folder / file).write_text("{}", encoding="utf-8")
    match(folder)


@pytest.mark.parametrize(
    "files", [["tokenizer.json"], ["vocab.json", "merges.txt"], ["vocab.json", "tokenizer_config.json"]]
)
def test_the_tokenizer_layouts_the_processor_cannot_load_are_refused(tmp_path: Path, files: list[str]) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", tokenizer=False, tokenizer_config=False)
    for file in files:
        (folder / file).write_text("{}", encoding="utf-8")
    with pytest.raises(InvalidMatchError, match="tokenizer"):
        match(folder)


def test_identification_patches_nothing_process_wide(tmp_path: Path) -> None:
    """`accelerate.init_empty_weights` replaces `nn.Module.register_parameter` for every thread until it exits. A model
    moved to the GPU on another thread meanwhile (`load_state_dict(assign=True)`) would have its weights assigned to
    `meta`, and identification does not hold the lock that serializes such builds."""
    folder = write_sam3_folder(tmp_path / "sam3")
    register_parameter = torch.nn.Module.register_parameter
    seen: list[bool] = []
    real_build = sam3_config.Sam3Model

    class Spy(real_build):  # type: ignore[misc, valid-type]
        def __init__(self, config):
            seen.append(torch.nn.Module.register_parameter is register_parameter)
            super().__init__(config)

    with patch.object(sam3_config, "Sam3Model", Spy):
        match(folder)
    assert seen == [True]


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "sam3_lite_text", "architectures": ["Sam3LiteTextModel"]},
        {"model_type": "sam2", "architectures": ["Sam2Model"]},
        {"model_type": "sam3_video", "architectures": ["Sam3TrackerVideoModel"]},
        {"model_type": "siglip", "architectures": ["SiglipModel"]},
        {"model_type": "sam3_video"},
    ],
)
def test_other_configs_are_not_claimed(tmp_path: Path, config: dict) -> None:
    folder = tmp_path / "other"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(NotAMatchError):
        match(folder)


def test_a_single_file_is_not_claimed(tmp_path: Path) -> None:
    path = tmp_path / "sam3.safetensors"
    path.write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    with pytest.raises(NotAMatchError):
        match(path)


def test_the_released_folder_is_claimed_by_this_config_alone() -> None:
    fixtures = [p for p in STRIPPED_MODELS.iterdir() if _is_sam3(p)]
    assert len(fixtures) == 1
    result = ModelConfigFactory.from_model_on_disk(
        StrippedModelOnDisk(fixtures[0]), dict(OVERRIDES), allow_unknown=False
    )
    assert [type(m) for m in result.all_matches] == [SAM3_Diffusers_Config]


def test_no_other_model_is_claimed_by_the_sam3_config() -> None:
    claimed = []
    for path in sorted(p for p in STRIPPED_MODELS.iterdir() if p.is_dir()):
        metadata = json.loads((path / "__test_metadata__.json").read_text(encoding="utf-8"))
        if _is_sam3(path):
            continue
        target = path / metadata["file_name"] if metadata.get("file_name") else path
        mod = StrippedModelOnDisk(target) if _is_stripped(target) else ModelOnDisk(target)
        try:
            SAM3_Diffusers_Config.from_model_on_disk(mod, dict(OVERRIDES))
        except NotAMatchError:
            continue
        except Exception as e:
            claimed.append(f"{path.name}: raised {type(e).__name__}: {e}")
        else:
            claimed.append(path.name)
    assert claimed == []


def _is_sam3(path: Path) -> bool:
    metadata = json.loads((path / "__test_metadata__.json").read_text(encoding="utf-8"))
    return metadata.get("expected_config_attrs", {}).get("type") == ModelType.SAM3.value


def _is_stripped(path: Path) -> bool:
    """Whether a fixture is stored stripped (JSON) rather than whole, as a model identification cannot strip is."""
    if path.is_dir():
        return True
    with open(path, "rb") as file:
        return file.read(1) == b"{"
