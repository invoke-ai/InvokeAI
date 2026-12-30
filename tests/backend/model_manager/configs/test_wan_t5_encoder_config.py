"""Tests for the WanT5Encoder config probe (UMT5-XXL diffusers folder)."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock

import pytest

from invokeai.app.services.model_manager.model_manager_default import ModelManagerService
from invokeai.app.services.model_records.model_records_base import InvalidModelException
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import NotAMatchError
from invokeai.backend.model_manager.configs.wan_t5_encoder import (
    WanT5Encoder_WanT5Encoder_Config,
    resolve_wan_t5_encoder_dir,
)
from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP


def _build_overrides(model_path: Path, name: str) -> dict:
    return {
        "hash": "test-hash",
        "path": str(model_path),
        "file_size": 0,
        "name": name,
        "source": str(model_path),
        "source_type": "path",
    }


def _make_mod(model_path: Path) -> MagicMock:
    mod = MagicMock()
    mod.path = model_path
    return mod


def _write_encoder_config(target: Path, model_type: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as f:
        json.dump({"model_type": model_type, "architectures": ["UMT5EncoderModel"]}, f)


UNREADABLE = [b"{not json", JSON_NESTED_TOO_DEEP.encode(), '{"name": "M\u00fcller"}'.encode("cp1252")]
UNREADABLE_IDS = ["text", "nested-too-deep", "not-utf8"]


def _make_encoder_folder(root: Path, nested_config: bytes | None) -> Path:
    """A UMT5 root config and weights, with a `text_encoder/` folder whose `config.json` is `nested_config`."""
    _write_encoder_config(root / "config.json", "umt5")
    (root / "text_encoder").mkdir()
    (root / "text_encoder" / "model.safetensors").write_bytes(b"\x02\x00\x00\x00\x00\x00\x00\x00{}")
    if nested_config is not None:
        (root / "text_encoder" / "config.json").write_bytes(nested_config)
    return root


class TestWanT5EncoderProbe:
    def test_accepts_nested_text_encoder_layout(self):
        """Standard layout: <root>/text_encoder/config.json with model_type=umt5."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "wan-encoder-bundle"
            root.mkdir()
            _write_encoder_config(root / "text_encoder" / "config.json", "umt5")

            cfg = WanT5Encoder_WanT5Encoder_Config.from_model_on_disk(
                _make_mod(root), _build_overrides(root, "wan-encoder")
            )

            assert cfg.base == BaseModelType.Any
            assert cfg.type == ModelType.WanT5Encoder
            assert cfg.format == ModelFormat.WanT5Encoder

    def test_accepts_flat_encoder_layout(self):
        """Flat layout: <root>/config.json directly (just the encoder folder)."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "umt5-xxl"
            root.mkdir()
            _write_encoder_config(root / "config.json", "umt5")

            cfg = WanT5Encoder_WanT5Encoder_Config.from_model_on_disk(
                _make_mod(root), _build_overrides(root, "umt5-xxl")
            )
            assert cfg.format == ModelFormat.WanT5Encoder

    @pytest.mark.parametrize("content", UNREADABLE, ids=UNREADABLE_IDS)
    def test_a_umt5_folder_the_loader_cannot_read_is_refused_with_the_file(self, tmp_path: Path, content: bytes):
        """The root config says what the folder is, so the install says why it fails instead of "unidentified"."""
        root = _make_encoder_folder(tmp_path / "umt5", content)

        with pytest.raises((ValueError, RecursionError)):
            WanT5EncoderLoader._encoder_config(resolve_wan_t5_encoder_dir(root))
        result = ModelConfigFactory.from_model_on_disk(root)

        assert result.config is None
        assert str(root / "text_encoder" / "config.json") in str(result.invalid_matches[0])

    def test_a_umt5_folder_whose_config_is_not_an_object_is_refused_with_the_file(self, tmp_path: Path):
        root = _make_encoder_folder(tmp_path / "umt5", b"[]")

        result = ModelConfigFactory.from_model_on_disk(root)

        assert result.config is None
        assert str(root / "text_encoder" / "config.json") in str(result.invalid_matches[0])

    def test_a_text_encoder_folder_without_config_or_adapter_is_refused(self, tmp_path: Path):
        root = _make_encoder_folder(tmp_path / "umt5", None)

        assert WanT5EncoderLoader._encoder_config(resolve_wan_t5_encoder_dir(root)) is None
        result = ModelConfigFactory.from_model_on_disk(root)

        assert result.config is None
        assert "config.json is missing" in str(result.invalid_matches[0])

    def test_a_nested_config_without_a_model_type_goes_by_the_root_config(self, tmp_path: Path):
        root = _make_encoder_folder(tmp_path / "umt5", b"{}")

        config = ModelConfigFactory.from_model_on_disk(root, allow_unknown=False).config

        assert isinstance(config, WanT5Encoder_WanT5Encoder_Config)

    def test_a_truncated_root_config_beside_a_readable_nested_one_is_tolerated(self, tmp_path: Path):
        root = _make_encoder_folder(tmp_path / "umt5", b'{"model_type": "umt5"}')
        (root / "config.json").write_text("{not json")

        config = ModelConfigFactory.from_model_on_disk(root, allow_unknown=False).config

        assert isinstance(config, WanT5Encoder_WanT5Encoder_Config)

    def test_two_unreadable_configs_are_only_a_non_match(self, tmp_path: Path):
        root = _make_encoder_folder(tmp_path / "umt5", b"{not json")
        (root / "config.json").write_text("{not json")

        with pytest.raises(NotAMatchError, match="cannot be read"):
            WanT5Encoder_WanT5Encoder_Config.from_model_on_disk(_make_mod(root), _build_overrides(root, "umt5"))

    def test_an_adapter_only_text_encoder_folder_goes_by_the_root_config(self, tmp_path: Path):
        """transformers loads such a folder through the base model its adapter names, and the loader keeps that path."""
        root = _make_encoder_folder(tmp_path / "umt5", None)
        (root / "text_encoder" / "adapter_config.json").write_text("{}")

        config = ModelConfigFactory.from_model_on_disk(root, allow_unknown=False).config

        assert isinstance(config, WanT5Encoder_WanT5Encoder_Config)

    @pytest.mark.parametrize("content", UNREADABLE, ids=UNREADABLE_IDS)
    def test_an_unreadable_config_of_a_folder_nothing_else_names_is_only_a_non_match(
        self, tmp_path: Path, content: bytes
    ):
        root = _make_encoder_folder(tmp_path / "encoder", content)
        (root / "config.json").unlink()

        with pytest.raises(NotAMatchError, match="cannot be read"):
            WanT5Encoder_WanT5Encoder_Config.from_model_on_disk(_make_mod(root), _build_overrides(root, "encoder"))

    @pytest.mark.parametrize("content", UNREADABLE, ids=UNREADABLE_IDS)
    def test_reidentifying_an_installed_encoder_keeps_its_record(self, tmp_path: Path, content: bytes):
        root = _make_encoder_folder(tmp_path / "umt5", b'{"model_type": "umt5"}')
        stored = ModelConfigFactory.from_model_on_disk(root, allow_unknown=False).config
        assert isinstance(stored, WanT5Encoder_WanT5Encoder_Config)
        (root / "text_encoder" / "config.json").write_bytes(content)
        store = MagicMock()
        store.get_model.return_value = stored
        install = MagicMock()
        install.app_config.models_path = tmp_path
        service = ModelManagerService(store=store, install=install, load=MagicMock())

        with pytest.raises(InvalidModelException, match="config.json"):
            service.reidentify_model(stored.key)

        store.replace_model.assert_not_called()

    def test_rejects_t5(self):
        """A regular T5-XXL encoder must not match (different vocabulary)."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "t5-xxl"
            root.mkdir()
            _write_encoder_config(root / "config.json", "t5")

            with pytest.raises(NotAMatchError, match="not 'umt5'"):
                WanT5Encoder_WanT5Encoder_Config.from_model_on_disk(_make_mod(root), _build_overrides(root, "t5-xxl"))

    def test_rejects_full_pipeline(self):
        """A folder with model_index.json or transformer/ is a full pipeline, not an encoder."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "full-pipeline"
            root.mkdir()
            _write_encoder_config(root / "text_encoder" / "config.json", "umt5")
            (root / "model_index.json").touch()

            with pytest.raises(NotAMatchError, match="full Wan pipeline"):
                WanT5Encoder_WanT5Encoder_Config.from_model_on_disk(
                    _make_mod(root), _build_overrides(root, "full-pipeline")
                )

    def test_rejects_missing_config(self):
        """Empty directory has no encoder config to read."""
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "empty"
            root.mkdir()

            with pytest.raises(NotAMatchError, match="no encoder config"):
                WanT5Encoder_WanT5Encoder_Config.from_model_on_disk(_make_mod(root), _build_overrides(root, "empty"))


class TestWanT5EncoderCpuOnly:
    """The standalone UMT5 encoder must support the cpu_only placement setting like every
    other standalone text-encoder config (the loader honors any config with the field)."""

    def test_cpu_only_defaults_to_unset(self):
        config = WanT5Encoder_WanT5Encoder_Config(**_build_overrides(Path("/tmp/x"), "wan-encoder"))
        assert config.cpu_only is None

    def test_cpu_only_round_trips_through_serialization(self):
        config = WanT5Encoder_WanT5Encoder_Config(**_build_overrides(Path("/tmp/x"), "wan-encoder"), cpu_only=True)
        assert WanT5Encoder_WanT5Encoder_Config.model_validate(config.model_dump()).cpu_only is True
