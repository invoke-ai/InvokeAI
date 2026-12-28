import json
from pathlib import Path
from typing import Any


def read_json_object(path: Path) -> dict[str, Any]:
    """Read a JSON file holding an object, such as a model's `config.json`.

    UTF-8 is explicit because the platform default on Windows is not what diffusers and transformers read these files
    with.

    Raises:
        OSError: The file could not be read.
        ValueError: The file's content is not a JSON object: it is not UTF-8, not JSON or another kind of JSON value.
        RecursionError: The JSON is nested past the interpreter's limit. It is not turned into a `ValueError`, because
            whether such a file may be passed over differs between callers.
    """
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as e:  # bad JSON or UTF-8
        raise ValueError(f"{path} is not valid JSON ({e})") from e
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value
