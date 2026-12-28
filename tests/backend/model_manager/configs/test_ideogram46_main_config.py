"""Identification of Ideogram 4.6 dev: the diffusers folder and the single-file transformers.

4.6 is Ideogram 4's transformer plus a reference-image path, so their single files share every tensor name but two
(`ref_latent_proj`, `reference_latent_indicator`). The identification has to tell them apart in both directions: a 4.6
file read as Ideogram 4 would be paired with a second branch it does not have, and an Ideogram 4 file read as 4.6
would fail at its first denoise for want of the reference projection.

The layouts are the captured ones (`state_dicts/ideogram46_*`), on the meta device as identification sees them.
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Ideogram4_Config,
    Main_Checkpoint_Ideogram46_Config,
    Main_Diffusers_Ideogram4_Config,
    Main_Diffusers_Ideogram46_Config,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from tests.backend.ideogram46 import header_fixtures as headers
from tests.backend.model_manager.load.state_dicts import ideogram46_comfy_int8_convrot_keys as int8_fixture

_REQUIRED_FIELDS = {
    "hash": "blake3:fakehash",
    "path": "/fake/models/ideogram_4.6_bf16.safetensors",
    "file_size": 1000,
    "name": "ideogram46",
    "description": "test",
    "source": "test",
    "source_type": "path",
    "key": "test-key",
}


def _mod(state_dict: dict[str, Any], *, markers: dict | None = None, name: str = "ideogram_4.6_bf16.safetensors"):
    mod = MagicMock()
    mod.path = Path(f"/fake/{name}")
    mod.load_state_dict.return_value = state_dict
    mod.metadata.return_value = {"format": "pt"}
    mod.comfy_quant_markers.return_value = markers or {}
    return mod


def _identify(cls, mod: MagicMock, **override_fields: Any):
    with (
        patch("invokeai.backend.model_manager.configs.main.raise_if_not_file"),
        patch("invokeai.backend.model_manager.configs.main.raise_for_override_fields"),
    ):
        return cls.from_model_on_disk(mod, {**_REQUIRED_FIELDS, **override_fields})


def _ideogram4_state_dict() -> dict[str, Any]:
    return {
        key: value
        for key, value in headers.state_dict_of(headers.COMFY_BF16).items()
        if not key.startswith(("ref_latent_proj", "reference_latent_indicator"))
    }


class TestSingleFile:
    def test_the_comfy_bf16_file_is_ideogram_4_6(self) -> None:
        config = _identify(Main_Checkpoint_Ideogram46_Config, _mod(headers.state_dict_of(headers.COMFY_BF16)))

        assert config.base is BaseModelType.Ideogram46
        assert config.type is ModelType.Main
        assert config.format is ModelFormat.Checkpoint

    def test_the_comfy_int8_convrot_file_is_ideogram_4_6(self) -> None:
        """int8 weights with their markers pass the refusal that stops an undecodable build."""
        mod = _mod(headers.state_dict_of(headers.COMFY_INT8), markers=int8_fixture.markers)

        config = _identify(Main_Checkpoint_Ideogram46_Config, mod, name="ideogram_4.6_int8_convrot.safetensors")

        assert config.base is BaseModelType.Ideogram46

    def test_int8_weights_without_a_marker_are_refused_not_registered(self) -> None:
        sd = headers.state_dict_of(headers.COMFY_INT8)

        with pytest.raises(InvalidMatchError, match="no readable marker"):
            _identify(Main_Checkpoint_Ideogram46_Config, _mod(sd, markers={}))

    def test_the_comfy_prefix_does_not_hide_the_model(self) -> None:
        sd = {f"model.diffusion_model.{k}": v for k, v in headers.state_dict_of(headers.COMFY_BF16).items()}

        assert _identify(Main_Checkpoint_Ideogram46_Config, _mod(sd)).base is BaseModelType.Ideogram46

    def test_nvfp4_is_refused_with_its_reason(self) -> None:
        sd = headers.state_dict_of(headers.COMFY_BF16)
        sd["layers.0.attention.qkv.weight_scale_2"] = torch.zeros((), dtype=torch.float32)

        with pytest.raises(InvalidMatchError, match="nvfp4"):
            _identify(Main_Checkpoint_Ideogram46_Config, _mod(sd))

    @pytest.mark.parametrize("scheme", ["nvfp4", "torchao", "int8-unmarked"])
    def test_a_refused_quantization_offers_only_builds_4_6_has(self, scheme: str) -> None:
        """The shared refusals suggest a GGUF and an fp8_scaled file; neither exists for 4.6."""
        sd = headers.state_dict_of(headers.COMFY_BF16)
        markers = None
        if scheme == "nvfp4":
            sd["layers.0.attention.qkv.weight_scale_2"] = torch.zeros((), dtype=torch.float32)
        elif scheme == "torchao":
            sd["layers.0.attention.qkv._weight_qdata"] = torch.zeros(1, dtype=torch.float8_e4m3fn)
        else:
            sd, markers = headers.state_dict_of(headers.COMFY_INT8), {}

        with pytest.raises(InvalidMatchError) as refusal:
            _identify(Main_Checkpoint_Ideogram46_Config, _mod(sd, markers=markers) if markers is not None else _mod(sd))

        message = str(refusal.value)
        assert "Diffusers pipeline folder (bf16, fp8 or nf4)" in message
        assert "GGUF" not in message and "fp8_scaled" not in message

    def test_another_architecture_is_not_a_match(self) -> None:
        with pytest.raises(NotAMatchError, match="Ideogram 4.6 transformer"):
            _identify(Main_Checkpoint_Ideogram46_Config, _mod({"double_blocks.0.img_attn.qkv.weight": torch.zeros(1)}))

    def test_a_gguf_is_refused_not_registered_as_unknown(self) -> None:
        """No 4.6 GGUF loader exists; `NotAMatchError` would register the file as an unknown model nothing can load."""
        sd = headers.state_dict_of(headers.COMFY_BF16)

        with patch("invokeai.backend.model_manager.configs.main._has_ggml_tensors", return_value=True):
            with pytest.raises(InvalidMatchError, match="GGUF build of Ideogram 4.6"):
                _identify(Main_Checkpoint_Ideogram46_Config, _mod(sd))

    def test_the_factory_refuses_a_gguf_file_with_4_6_keys(self, tmp_path: Path) -> None:
        import gguf
        import numpy as np
        from gguf.quants import quantize

        path = tmp_path / "ideogram_4.6-Q8_0.gguf"
        writer = gguf.GGUFWriter(str(path), "ideogram")
        for key in headers.state_dict_of(headers.COMFY_BF16):
            if key.endswith(".weight"):
                data = (
                    np.zeros((2, 32), dtype=np.float32)
                    if key.endswith("indicator.weight")
                    else np.zeros((32, 32), dtype=np.float32)
                )
                writer.add_tensor(
                    key, quantize(data, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0
                )
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(path), {}, allow_unknown=True)

        assert result.config is None, "an unsupported GGUF must not be registered as an unknown model"
        reasons = [str(detail) for detail in result.details.values() if isinstance(detail, InvalidMatchError)]
        assert any("GGUF build of Ideogram 4.6" in reason for reason in reasons), reasons


class TestNeitherModelIsTheOther:
    def test_ideogram_4_does_not_claim_a_4_6_file(self) -> None:
        for fixtures in (headers.COMFY_BF16,):
            with pytest.raises(NotAMatchError, match="Ideogram 4 transformer"):
                _identify(Main_Checkpoint_Ideogram4_Config, _mod(headers.state_dict_of(fixtures)))

    def test_4_6_does_not_claim_an_ideogram_4_file(self) -> None:
        with pytest.raises(NotAMatchError, match="Ideogram 4.6 transformer"):
            _identify(Main_Checkpoint_Ideogram46_Config, _mod(_ideogram4_state_dict()))

    def test_ideogram_4_still_claims_its_own_file(self) -> None:
        config = _identify(Main_Checkpoint_Ideogram4_Config, _mod(_ideogram4_state_dict()))

        assert config.base is BaseModelType.Ideogram4


def _pipeline_folder(tmp_path: Path, class_name: str) -> Path:
    (tmp_path / "transformer").mkdir()
    (tmp_path / "model_index.json").write_text(json.dumps({"_class_name": class_name}))
    return tmp_path


class TestDiffusersFolder:
    def test_the_pipeline_class_makes_it_ideogram_4_6(self, tmp_path: Path) -> None:
        mod = ModelOnDisk(_pipeline_folder(tmp_path, "Ideogram46Pipeline"))

        config = Main_Diffusers_Ideogram46_Config.from_model_on_disk(mod, dict(_REQUIRED_FIELDS))

        assert config.base is BaseModelType.Ideogram46
        assert config.format is ModelFormat.Diffusers

    def test_an_ideogram_4_pipeline_is_not_4_6_and_the_reverse(self, tmp_path: Path) -> None:
        four = ModelOnDisk(_pipeline_folder(tmp_path, "Ideogram4Pipeline"))

        with pytest.raises(NotAMatchError):
            Main_Diffusers_Ideogram46_Config.from_model_on_disk(four, dict(_REQUIRED_FIELDS))
        assert (
            Main_Diffusers_Ideogram4_Config.from_model_on_disk(four, dict(_REQUIRED_FIELDS)).base
            is BaseModelType.Ideogram4
        )

        folder = tmp_path / "other"
        folder.mkdir()
        four_six = ModelOnDisk(_pipeline_folder(folder, "Ideogram46Pipeline"))
        with pytest.raises(NotAMatchError):
            Main_Diffusers_Ideogram4_Config.from_model_on_disk(four_six, dict(_REQUIRED_FIELDS))

    def test_the_factory_identifies_the_released_folder_as_4_6_and_nothing_else(self, tmp_path: Path) -> None:
        folder = _pipeline_folder(tmp_path, "Ideogram46Pipeline")

        result = ModelConfigFactory.from_model_on_disk(folder, {})

        assert isinstance(result.config, Main_Diffusers_Ideogram46_Config)
        assert [type(match) for match in result.all_matches] == [Main_Diffusers_Ideogram46_Config]


class TestNoOtherConfigClaimsIt:
    """The whole factory over a file with the captured key names: exactly one candidate, 4.6's, matches.

    Tensors are one element wide -- identification here reads names and dtypes -- so a detector that keys on a shape
    would not be exercised; the real shapes are covered by the fingerprint tests against the captured layouts.
    """

    @pytest.mark.parametrize("fixtures", [headers.COMFY_BF16, headers.COMFY_INT8], ids=["bf16", "int8_convrot"])
    def test_the_comfy_files_match_only_ideogram_4_6(self, tmp_path: Path, fixtures: list) -> None:
        from safetensors.torch import save_file

        meta = headers.state_dict_of(fixtures)
        tensors = {k: torch.zeros(1, dtype=v.dtype) for k, v in meta.items()}
        if fixtures is headers.COMFY_INT8:
            # Real markers are what the int8 refusal reads from the file.
            for path, marker in int8_fixture.markers.items():
                tensors[f"{path}.comfy_quant"] = torch.frombuffer(
                    bytearray(json.dumps(marker).encode()), dtype=torch.uint8
                ).clone()
        path = tmp_path / "ideogram_4.6.safetensors"
        save_file(tensors, str(path), metadata={"format": "pt"})

        result = ModelConfigFactory.from_model_on_disk(path, {})

        assert [type(match) for match in result.all_matches] == [Main_Checkpoint_Ideogram46_Config]
