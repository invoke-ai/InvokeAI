"""The SAM 3 loader on tiny real folders: what it builds, what it refuses, and its dtype and device policy."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import load_file
from transformers import Sam3Model

from invokeai.backend.model_manager.configs.sam3 import SAM3_Diffusers_Config
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.load.model_loaders.sam3 import SAM3Loader
from invokeai.backend.model_manager.taxonomy import SubModelType
from tests.backend.sam3.fixtures import write_sam3_folder


def loader(device: str = "cpu") -> SAM3Loader:
    instance = SAM3Loader.__new__(SAM3Loader)
    instance._torch_dtype = torch.float16
    instance._torch_device = torch.device(device)
    instance._load_decision = None
    return instance


def config(path: Path) -> SAM3_Diffusers_Config:
    return SAM3_Diffusers_Config.model_construct(path=str(path), name="sam3", key="k")


@pytest.mark.parametrize("video", [True, False], ids=["sam3_video", "sam3"])
def test_a_folder_the_config_accepts_loads_with_every_tensor_from_the_file(tmp_path: Path, video: bool) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", video=video)
    model = loader()._load_model(config(folder))
    assert isinstance(model, Sam3Model)
    assert not any(p.is_meta for p in model.parameters())
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    # The file holds zeros, where a model initialized at random would not.
    assert all(not p.any() for p in model.parameters())


@pytest.mark.parametrize("video", [True, False], ids=["sam3_video", "sam3"])
def test_a_folder_that_lacks_a_tensor_is_not_loaded(tmp_path: Path, video: bool) -> None:
    folder = write_sam3_folder(tmp_path / "sam3", video=video, drop_tensor="text_projection.bias")
    with pytest.raises(ValueError, match="text_projection.bias"):
        loader()._load_model(config(folder))


def test_only_safetensors_weights_are_loaded(tmp_path: Path) -> None:
    """Without this, `from_pretrained` would fall back to unpickling a `pytorch_model.bin`."""
    weights = load_file(write_sam3_folder(tmp_path / "source") / "model.safetensors")
    folder = write_sam3_folder(tmp_path / "sam3", weights=False)
    torch.save(weights, folder / "pytorch_model.bin")
    with pytest.raises(OSError, match="model.safetensors"):
        loader()._load_model(config(folder))


def test_the_processor_costs_no_cache_space_and_other_submodels_are_refused(tmp_path: Path) -> None:
    sentinel = object()
    with patch("invokeai.backend.model_manager.load.model_loaders.sam3.Sam3Processor") as processor:
        processor.from_pretrained.return_value = sentinel
        assert loader()._load_model(config(tmp_path), SubModelType.Processor) is sentinel
    processor.from_pretrained.assert_called_once_with(tmp_path, local_files_only=True)
    assert loader().get_size_fs(config(tmp_path), tmp_path, SubModelType.Processor) == 0
    with pytest.raises(ValueError, match="Processor"):
        loader()._load_model(config(tmp_path), SubModelType.Tokenizer)


def test_the_model_is_sized_as_the_detector_in_its_loaded_dtype(tmp_path: Path) -> None:
    folder = write_sam3_folder(tmp_path / "sam3")
    size = loader().get_size_fs(config(folder), folder, None)
    model = loader()._load_model(config(folder))
    # Not the file, which also holds the tracker's tensors.
    assert size == sum(p.numel() for p in model.parameters()) * 4
    assert size < (folder / "model.safetensors").stat().st_size


@pytest.mark.parametrize(
    ("device", "executes_on", "dtype"),
    [
        ("cpu", None, torch.float32),
        ("cuda", None, torch.bfloat16),
        ("mps", torch.device("cpu"), torch.float32),
    ],
)
def test_dtype_and_device_follow_the_device(
    tmp_path: Path, device: str, executes_on: torch.device | None, dtype: torch.dtype
) -> None:
    sam3 = loader(device)
    # No accelerator is needed to ask: a bfloat16-capable device is stood in for.
    with patch("invokeai.backend.model_manager.load.model_loaders.sam3.TorchDevice.choose_bfloat16_safe_dtype") as ask:
        ask.return_value = torch.bfloat16
        assert sam3._get_execution_device(config(tmp_path)) == executes_on
        assert sam3._decision(config(tmp_path), None).dtype is dtype


def test_the_cache_key_separates_the_dtypes_a_device_can_load_and_not_the_processor(tmp_path: Path) -> None:
    keys = {}
    for device, dtype in (("cpu", torch.float32), ("cuda", torch.bfloat16)):
        with patch(
            "invokeai.backend.model_manager.load.model_loaders.sam3.TorchDevice.choose_bfloat16_safe_dtype",
            return_value=torch.bfloat16,
        ):
            sam3 = loader(device)
            keys[dtype] = sam3._cache_key_variant(config(tmp_path), None)
            assert sam3._cache_key_variant(config(tmp_path), SubModelType.Processor) == ""
    assert keys == {torch.float32: "float32", torch.bfloat16: "bfloat16"}


def test_the_embeddings_the_model_reads_directly_stay_on_the_compute_device_when_the_model_is_only_partly_there(
    tmp_path: Path,
) -> None:
    """The cache streams the weights of the layers it wraps during their own forward. SAM 3 reads these four weights
    itself, so they have to be among the weights that are always on the compute device."""
    model = loader()._load_model(config(write_sam3_folder(tmp_path / "sam3")))
    apply_custom_layers_to_model(model, device_autocasting_enabled=True)
    cached = CachedModelWithPartialLoad(model, compute_device=torch.device("cpu"), keep_ram_copy=False)
    required = cached._keys_in_modules_that_do_not_support_autocast
    assert {
        "geometry_encoder.cls_embed.weight",
        "detr_decoder.query_embed.weight",
        "detr_decoder.reference_points.weight",
        "detr_decoder.presence_token.weight",
    } <= required
    # Other embeddings, which the model calls, are still streamed.
    assert "geometry_encoder.label_embed.weight" not in required

    # The wrapped model still runs.
    outputs = model(pixel_values=torch.zeros(1, 3, 56, 56), input_ids=torch.ones(1, 32, dtype=torch.int64))
    assert outputs.pred_masks.shape[:2] == (1, 4)
