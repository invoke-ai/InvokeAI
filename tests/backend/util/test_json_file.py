import json
import re
from pathlib import Path

import pytest

from invokeai.backend.util.json_file import read_json_object
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP
from tests.fixtures.unreadable_json import INVALID_JSON_FILES


@pytest.mark.parametrize("content", INVALID_JSON_FILES)
def test_a_file_without_a_json_object_is_a_value_error_naming_it(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "config.json"
    path.write_bytes(content)

    with pytest.raises(ValueError, match=re.escape(str(path))):
        read_json_object(path)


def test_json_nested_too_deep_is_left_to_the_caller(tmp_path: Path) -> None:
    path = tmp_path / "config.json"
    path.write_text(JSON_NESTED_TOO_DEEP)

    with pytest.raises(RecursionError):
        read_json_object(path)


def test_a_file_is_read_as_utf8(tmp_path: Path) -> None:
    """Neither character exists in cp1252, the default encoding of a Western Windows."""
    path = tmp_path / "config.json"
    value = {"author": "\u00dd", "description": "\u6a21\u578b"}
    path.write_bytes(json.dumps(value, ensure_ascii=False).encode("utf-8"))

    assert read_json_object(path) == value
