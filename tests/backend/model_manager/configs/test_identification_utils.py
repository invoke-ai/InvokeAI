from collections.abc import Iterator
from pathlib import Path

import pytest

from invokeai.backend.model_manager.configs.identification_utils import (
    NotAMatchError,
    get_config_dict_or_raise,
)
from tests.fixtures.unreadable_json import UNREADABLE_JSON_FILES


class _PathsInOrder(set[Path]):
    """A set that yields its paths in the given order. A plain set's order changes from process to process."""

    def __init__(self, *paths: Path) -> None:
        super().__init__(paths)
        self._paths = paths

    def __iter__(self) -> Iterator[Path]:
        return iter(self._paths)


@pytest.mark.parametrize("content", UNREADABLE_JSON_FILES)
def test_an_unreadable_config_is_not_a_match(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "config.json").write_bytes(content)

    with pytest.raises(NotAMatchError, match="unable to load config file"):
        get_config_dict_or_raise(tmp_path / "config.json")


@pytest.mark.parametrize("content", UNREADABLE_JSON_FILES)
def test_an_unreadable_config_does_not_hide_a_valid_model_index(tmp_path: Path, content: bytes) -> None:
    config, model_index = tmp_path / "config.json", tmp_path / "model_index.json"
    config.write_bytes(content)
    model_index.write_bytes(b'{"_class_name": "FluxPipeline"}')

    assert get_config_dict_or_raise(_PathsInOrder(config, model_index)) == {"_class_name": "FluxPipeline"}
