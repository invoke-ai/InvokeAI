"""Spandrel upscaler configs record the model's native scale from the model the probe already loads.

The fixtures are tiny real upscalers of a few architectures, so identification runs through the whole config factory
and Spandrel's own architecture detection, as an install or a re-identify does.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from pydantic import TypeAdapter
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.factory import AnyModelConfig, ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import NotAMatchError
from invokeai.backend.model_manager.configs.spandrel import Spandrel_Checkpoint_Config
from invokeai.backend.model_manager.model_on_disk import (
    SAFETENSORS_DTYPES,
    ModelOnDisk,
    read_safetensors_header,
)
from invokeai.backend.spandrel_image_to_image_model import SpandrelImageToImageModel
from tests.fixtures.spandrel_models import (
    write_compact_upscaler,
    write_dat_upscaler,
    write_esrgan_upscaler,
    write_real_esrgan_upscaler,
    write_swinir_upscaler,
)

_OVERRIDE_FIELDS: dict[str, object] = {
    "hash": "blake3:fakehash",
    "path": "/fake/models/upscaler.safetensors",
    "file_size": 1000,
    "name": "upscaler",
    "description": "test",
    "source": "test",
    "source_type": "path",
    "key": "test-key",
}


def _identify(path: Path, overrides: dict[str, Any] | None = None) -> Any:
    return ModelConfigFactory.from_model_on_disk(path, {**_OVERRIDE_FIELDS, **(overrides or {})}, allow_unknown=False)


@pytest.mark.parametrize("scale", [1, 2, 4])
def test_identification_records_the_upscalers_native_scale(tmp_path: Path, scale: int) -> None:
    path = write_compact_upscaler(tmp_path / f"{scale}x.safetensors", scale)

    result = _identify(path)

    assert type(result.config) is Spandrel_Checkpoint_Config
    assert result.config.scale == scale


@pytest.mark.parametrize(
    ("write_upscaler", "scale"),
    [(write_swinir_upscaler, 2), (write_dat_upscaler, 3), (write_esrgan_upscaler, 4)],
    ids=["swinir", "dat", "esrgan"],
)
def test_other_architectures_identify_as_upscalers(
    tmp_path: Path, write_upscaler: Callable[[Path], Path], scale: int
) -> None:
    result = _identify(write_upscaler(tmp_path / "upscaler.safetensors"))

    assert type(result.config) is Spandrel_Checkpoint_Config
    assert result.config.scale == scale


@pytest.mark.parametrize("with_unread_entry", [False, True], ids=["plain", "unread-f4-entry"])
def test_an_unread_entry_in_an_unmapped_dtype_keeps_the_upscaler_identified(
    tmp_path: Path, with_unread_entry: bool
) -> None:
    extra_tensors: dict[str, torch.Tensor] = {}
    if with_unread_entry:
        if getattr(torch, "float4_e2m1fn_x2", None) is None:
            pytest.skip("this torch build has no float4_e2m1fn_x2 dtype to write the entry in")
        extra_tensors["auxiliary"] = torch.zeros(8, dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    path = write_real_esrgan_upscaler(tmp_path / "4x.safetensors", extra_tensors)
    if with_unread_entry:
        assert read_safetensors_header(path)["auxiliary"]["dtype"] not in SAFETENSORS_DTYPES

    result = _identify(path)

    assert type(result.config) is Spandrel_Checkpoint_Config
    assert result.config.scale == 4


def _write_header_entries_as_lists(path: Path) -> None:
    """Rewrite each tensor entry of a safetensors header as `[dtype, shape, data_offsets]`, keeping the payload."""
    raw = path.read_bytes()
    length = int.from_bytes(raw[:8], "little")
    header = {
        key: entry if key == "__metadata__" else [entry["dtype"], entry["shape"], entry["data_offsets"]]
        for key, entry in json.loads(raw[8 : 8 + length]).items()
    }
    body = json.dumps(header, separators=(",", ":")).encode()
    body += b" " * (-len(body) % 8)
    path.write_bytes(len(body).to_bytes(8, "little") + body + raw[8 + length :])


def test_an_upscaler_whose_header_the_reader_refuses_is_still_identified(tmp_path: Path) -> None:
    path = write_real_esrgan_upscaler(tmp_path / "4x.safetensors")
    _write_header_entries_as_lists(path)
    with pytest.raises(ValueError):
        read_safetensors_header(path)

    result = _identify(path)

    assert type(result.config) is Spandrel_Checkpoint_Config
    assert result.config.scale == 4


def test_keys_under_nested_wrapper_prefixes_identify_as_an_upscaler(tmp_path: Path) -> None:
    path = write_compact_upscaler(tmp_path / "4x.safetensors", 4, key_prefix="netG.module.")

    result = _identify(path)

    assert type(result.config) is Spandrel_Checkpoint_Config
    assert result.config.scale == 4


def test_a_pickled_upscaler_identifies(tmp_path: Path) -> None:
    result = _identify(write_compact_upscaler(tmp_path / "2x.pth", 2))

    assert type(result.config) is Spandrel_Checkpoint_Config
    assert result.config.scale == 2


def test_a_record_stored_before_scale_was_recorded_reads_back_with_no_scale(tmp_path: Path) -> None:
    stored = _identify(write_compact_upscaler(tmp_path / "4x.safetensors", 4)).config.model_dump(mode="json")
    del stored["scale"]

    restored = TypeAdapter(AnyModelConfig).validate_python(stored)

    assert type(restored) is Spandrel_Checkpoint_Config
    assert restored.scale is None


def test_a_file_spandrel_cannot_load_is_not_an_upscaler(tmp_path: Path) -> None:
    path = tmp_path / "not-an-upscaler.safetensors"
    save_file({"some.weight": torch.zeros(8, 3, 3, 3)}, path)

    with pytest.raises(NotAMatchError):
        Spandrel_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(_OVERRIDE_FIELDS))


def test_a_file_no_architecture_claims_is_rejected_without_reading_its_tensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "text-encoder.safetensors"
    save_file({"model.layers.0.self_attn.q_proj.weight": torch.zeros(4, 4)}, path)
    loaded: list[Path] = []

    def record_load(file_path: Path) -> None:
        loaded.append(file_path)
        raise ValueError("not a Spandrel model")

    monkeypatch.setattr(SpandrelImageToImageModel, "load_from_file", record_load)

    with pytest.raises(NotAMatchError):
        Spandrel_Checkpoint_Config.from_model_on_disk(ModelOnDisk(path), dict(_OVERRIDE_FIELDS))

    assert loaded == []
