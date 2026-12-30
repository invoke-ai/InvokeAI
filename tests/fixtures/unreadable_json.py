"""Contents of a JSON file that does not yield the object its reader expects."""

import pytest

from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP

# What every reader takes for a file it cannot read.
INVALID_JSON_FILES = [
    pytest.param(b"{not json", id="text"),
    pytest.param('{"name": "M\u00fcller"}'.encode("cp1252"), id="not-utf8"),
    pytest.param(b"[]", id="not-an-object"),
]
# With JSON nested too deep, for the readers that take that the same way. Others let its `RecursionError` through.
UNREADABLE_JSON_FILES = [*INVALID_JSON_FILES, pytest.param(JSON_NESTED_TOO_DEEP.encode(), id="nested-too-deep")]
