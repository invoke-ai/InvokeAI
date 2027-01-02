"""What Invoke keeps beside the catalog files about the online catalog: the index format and the cache of the last check.

`index.json` of the online catalog lists every file with its revision, schema version and SHA-256. The result of a check
is stored in the folder as `.invoke-online-index.json`, so the status shows available updates across restarts. This
module also owns the atomic file write that the folder's files and that cache share.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import stat
from datetime import datetime
from pathlib import Path
from threading import Lock

from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

INDEX_NAME = "index.json"
CACHE_NAME = ".invoke-online-index.json"
SUPPORTED_INDEX_VERSION = 1
MAX_FILES = 256
_CACHE_VERSION = 1
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]*\.json")
# Names Windows opens as devices, whatever the extension.
_DEVICE_STEMS = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{n}" for n in range(10)), *(f"lpt{n}" for n in range(10))}
)

# Orders concurrent writers of the cache (a check never holds the catalog operation lock while it fetches).
_CACHE_LOCK = Lock()


class CatalogFetchError(Exception):
    """The online catalog could not be read; the message is for the admin."""


def write_atomically(path: Path, data: bytes) -> None:
    """Replace `path`. The file keeps its mode; a new one gets the mode of any new file (these files hold no secret,
    so not the owner-only mode of `tempfile`)."""
    temp_path = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
    try:
        with open(temp_path, "xb") as temp:
            temp.write(data)
            temp.flush()
            os.fsync(temp.fileno())
        if path.is_file():
            temp_path.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(temp_path, path)
    except BaseException:
        # Windows refuses to delete a read-only file, and the copied mode can have made this one read-only.
        if temp_path.is_file():
            temp_path.chmod(stat.S_IREAD | stat.S_IWRITE)
        temp_path.unlink(missing_ok=True)
        raise


class OnlineFile(BaseModel):
    name: str = Field(description="File name, as in the catalog's `providers/` folder")
    revision: int = Field(ge=1)
    schema_version: int = Field(ge=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="SHA-256 of the file's bytes, lower case hex")
    min_invoke_version: str | None = Field(default=None, description="Oldest Invoke that can use this file")

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _NAME.fullmatch(value) or value.removesuffix(".json") in _DEVICE_STEMS:
            raise ValueError("must be a plain file name like 'gemini.json'")
        return value

    @field_validator("min_invoke_version")
    @classmethod
    def _check_version(cls, value: str | None) -> str | None:
        if value is not None:
            try:
                Version(value)
            except InvalidVersion as exc:
                raise ValueError("not a valid version") from exc
        return value


class OnlineIndex(BaseModel):
    """`index.json` of the online catalog. Keys this Invoke does not know are ignored."""

    index_version: int = Field(ge=1)
    files: list[OnlineFile] = Field(max_length=MAX_FILES, description="The entries Invoke can read")
    broken: dict[str, str] = Field(
        default={}, description="Entries that name a file but are not valid (or are listed twice): the reason, by name"
    )

    def get(self, name: str) -> OnlineFile | None:
        return next((file for file in self.files if file.name == name), None)


def parse_index(data: bytes) -> OnlineIndex:
    """Read `index.json`. An entry that is not valid does not spoil the others: it is recorded in `broken` under its
    name (an entry without a usable name is dropped). Raises `CatalogFetchError` when the index as a whole is unusable."""
    try:
        raw = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise CatalogFetchError("the online catalog's index is not valid JSON") from exc
    if not isinstance(raw, dict):
        raise CatalogFetchError("the online catalog's index is not valid (expected an object)")
    version, entries = raw.get("index_version"), raw.get("files")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise CatalogFetchError("the online catalog's index is not valid (index_version)")
    if version > SUPPORTED_INDEX_VERSION:
        raise CatalogFetchError(f"the online catalog's index (version {version}) needs a newer Invoke")
    if not isinstance(entries, list) or len(entries) > MAX_FILES:
        raise CatalogFetchError(f"the online catalog's index is not valid (files: a list of at most {MAX_FILES})")
    files: dict[str, OnlineFile] = {}
    broken: dict[str, str] = {}
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        try:
            parsed = OnlineFile.model_validate(entry)
        except ValidationError as exc:
            if isinstance(name, str) and _NAME.fullmatch(name) and name.removesuffix(".json") not in _DEVICE_STEMS:
                first = exc.errors()[0]
                broken[name] = f"index entry: {'.'.join(str(p) for p in first['loc'])}: {first['msg']}"
            continue
        if parsed.name in files or parsed.name in broken:
            broken[parsed.name] = "index entry: listed twice"
            files.pop(parsed.name, None)
        else:
            files[parsed.name] = parsed
    return OnlineIndex(index_version=version, files=list(files.values()), broken=broken)


class OnlineCatalogCache(BaseModel):
    """What the last checks found; the content of `.invoke-online-index.json`."""

    version: int = _CACHE_VERSION
    url: str = Field(description="The catalog URL the index came from")
    attempted_at: datetime | None = Field(default=None, description="When the latest check ran, successful or not")
    checked_at: datetime | None = Field(default=None, description="When the index was last fetched successfully")
    error: str | None = Field(default=None, description="Why the latest check failed; None after a successful one")
    index: OnlineIndex | None = Field(default=None, description="The index of the last successful check")

    model_config = ConfigDict(extra="ignore")


def read_online_cache(folder: Path, url: str) -> OnlineCatalogCache | None:
    """The stored result of the last check of `url`. A cache of another URL or of an unknown format counts as none."""
    try:
        cache = OnlineCatalogCache.model_validate_json((folder / CACHE_NAME).read_bytes())
    except (OSError, ValueError):
        return None
    if cache.version != _CACHE_VERSION or cache.url != url:
        return None
    if cache.index is not None and cache.index.index_version > SUPPORTED_INDEX_VERSION:
        return None
    return cache


def write_online_cache(folder: Path, cache: OnlineCatalogCache) -> None:
    """Store a check's result. Raises `OSError`."""
    with _CACHE_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        write_atomically(folder / CACHE_NAME, cache.model_dump_json(indent=2).encode("utf-8"))
