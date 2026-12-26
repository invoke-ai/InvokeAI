"""The external models folder: the one place the catalog is read from.

`<root>/external_models/` holds the official files that ship with Invoke next to the admin's own. A manifest
(`.invoke-manifest.json`) records the hash of every official file as Invoke last wrote it, which is how an admin's edit
or deletion is told from an untouched file:

- an official file the admin never touched follows the bundled one (updated when Invoke ships a new version);
- one the admin edited is left alone, and reported as modified (with an update available when the bundled file changed);
- one the admin deleted stays deleted until the admin restores it;
- one Invoke no longer ships is removed when untouched, and kept as the admin's own file when edited.

Every other `*.json` file is the admin's own and is never written.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from threading import Lock
from typing import Literal

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_catalog import BUNDLED_CATALOG_DIR, ExternalCatalog
from invokeai.version import __version__

MANIFEST_NAME = ".invoke-manifest.json"
_MANIFEST_VERSION = 1
# Hash of an official file whose last-written state is unknown (the manifest was lost, and the file differs from the
# bundled one): it never equals a real hash, so the file counts as modified and is never overwritten.
_UNKNOWN_HASH = ""

CatalogFileKind = Literal["official", "official_modified", "official_removed", "user"]

# Held while the folder or its manifest is read to be changed.
_FOLDER_LOCK = Lock()


@dataclass(frozen=True)
class CatalogFileState:
    name: str
    kind: CatalogFileKind
    # Only for an `official_modified` file: the bundled file differs from the one the admin started from.
    update_available: bool = False


@dataclass
class _ManifestEntry:
    sha256: str
    removed: bool = False


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_UNREADABLE = "unreadable"


def _file_hash(path: Path) -> str | None:
    """The hash of a file, None when it does not exist. Other errors (a locked file, a directory) are raised."""
    try:
        return _hash(path.read_bytes())
    except FileNotFoundError:
        return None


def _state_hash(path: Path) -> str | None:
    """Like `_file_hash`, but a file that cannot be read has the hash `_UNREADABLE`, which matches nothing."""
    try:
        return _file_hash(path)
    except OSError:
        return _UNREADABLE


def _bundled_files(bundled_dir: Path) -> dict[str, Path]:
    return {path.name: path for path in sorted(bundled_dir.glob("*.json")) if not path.name.startswith(".")}


def bundled_providers(bundled_dir: Path) -> dict[str, str]:
    """The ID of the provider each shipped file defines, by file name."""
    providers: dict[str, str] = {}
    for name, path in _bundled_files(bundled_dir).items():
        try:
            provider_id = json.loads(path.read_text(encoding="utf-8-sig"))["provider"]["id"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(provider_id, str):
            providers[name] = provider_id
    return providers


def _read_manifest(folder: Path, logger: Logger) -> dict[str, _ManifestEntry] | None:
    """The manifest's entries, or None when it is missing or unusable."""
    path = folder / MANIFEST_NAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if raw["version"] != _MANIFEST_VERSION:
            raise ValueError(f"unknown manifest version {raw['version']!r}")
        entries = {
            name: _ManifestEntry(sha256=entry["sha256"], removed=entry.get("removed", False))
            for name, entry in raw["files"].items()
        }
        if not all(isinstance(e.sha256, str) and isinstance(e.removed, bool) for e in entries.values()):
            raise ValueError("an entry has the wrong type")
        return entries
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("External models folder: ignoring the unusable manifest %s (%s)", path, exc)
        return None


def _write_atomically(path: Path, data: bytes) -> None:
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


def _write_manifest(folder: Path, entries: dict[str, _ManifestEntry]) -> None:
    data = {
        "version": _MANIFEST_VERSION,
        "files": {name: {"sha256": e.sha256, "removed": e.removed} for name, e in sorted(entries.items())},
    }
    _write_atomically(folder / MANIFEST_NAME, (json.dumps(data, indent=2) + "\n").encode("utf-8"))


def _sync_file(name: str, source: Path, folder: Path, entries: dict[str, _ManifestEntry]) -> None:
    data = source.read_bytes()
    bundled_hash = _hash(data)
    target = folder / name
    current = _file_hash(target)
    entry = entries.get(name)
    if current == bundled_hash:
        # The file is the shipped one, whatever the manifest says: an interrupted sync wrote it before recording it,
        # or the admin's edit happens to equal the new version. It is official and unchanged.
        entries[name] = _ManifestEntry(bundled_hash)
    elif entry is None or (entry.removed and current is not None):
        # Not tracked yet. A file of that name that is already there is the admin's, or a lost manifest's: it counts
        # as official but modified, and is never overwritten.
        if current is None:
            _write_atomically(target, data)
            entries[name] = _ManifestEntry(bundled_hash)
        else:
            entries[name] = _ManifestEntry(_UNKNOWN_HASH)
    elif current is None:
        entry.removed = True
    elif current == entry.sha256:
        _write_atomically(target, data)
        entries[name] = _ManifestEntry(bundled_hash)


def sync_official_catalog_files(bundled_dir: Path, folder: Path, logger: Logger) -> list[str]:
    """Bring the folder's official files up to date with the bundled ones, as the module docstring describes.

    A file that cannot be handled (locked, unreadable, a directory in its place, a folder that cannot be written) is
    logged and left alone; the others are still synced and the manifest is written. Returns what failed, one text per
    file ("name: reason"). Raises `OSError` only when the folder itself cannot be created.
    """
    failures: list[str] = []
    with _FOLDER_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        bundled = _bundled_files(bundled_dir)
        had_files = any(path.is_file() for path in folder.glob("*.json"))
        manifest = _read_manifest(folder, logger)
        entries = manifest or {}
        if manifest is None and had_files:
            logger.info("External models folder: no usable manifest; edited official files count as modified")

        for name, source in bundled.items():
            try:
                _sync_file(name, source, folder, entries)
            except OSError as exc:
                logger.warning("External models folder: cannot sync %s: %s", name, exc)
                failures.append(f"{name}: {exc.strerror or exc}")

        for name in sorted(set(entries) - set(bundled)):
            entry = entries.pop(name)
            target = folder / name
            try:
                if not entry.removed and _file_hash(target) == entry.sha256:
                    target.unlink(missing_ok=True)
                    logger.info("External models folder: removed %s, which Invoke no longer ships", name)
            except OSError as exc:
                logger.warning("External models folder: cannot remove %s: %s", name, exc)

        try:
            _write_manifest(folder, entries)
        except OSError as exc:
            logger.warning("External models folder: cannot write the manifest: %s", exc)
            failures.append(f"{MANIFEST_NAME}: {exc.strerror or exc}")
        return failures


def catalog_file_states(bundled_dir: Path, folder: Path, logger: Logger) -> list[CatalogFileState]:
    """What each file of the folder is, and the official files the admin removed.

    A file with the name of a shipped file is the shipped one when its bytes equal it, as in the sync, even where the
    manifest does not say so. Never raises: a file that cannot be read counts as edited."""
    with _FOLDER_LOCK:
        bundled = _bundled_files(bundled_dir)
        entries = _read_manifest(folder, logger) or {}
        states: list[CatalogFileState] = []
        try:
            present = {path.name for path in folder.glob("*.json") if not path.name.startswith(".") and path.is_file()}
        except OSError:
            present = set()
        for name in sorted(present | {n for n, e in entries.items() if e.removed and n in bundled}):
            if name not in bundled:
                states.append(CatalogFileState(name, "user"))
                continue
            current = _state_hash(folder / name) if name in present else None
            try:
                bundled_hash = _hash(bundled[name].read_bytes())
            except OSError:
                bundled_hash = ""
            entry = entries.get(name)
            if current is None:
                states.append(CatalogFileState(name, "official_removed"))
            elif current == bundled_hash or (entry is not None and current == entry.sha256):
                states.append(CatalogFileState(name, "official"))
            else:
                known = entry.sha256 if entry is not None else _UNKNOWN_HASH
                states.append(CatalogFileState(name, "official_modified", update_available=bundled_hash != known))
        return states


def restore_official_file(bundled_dir: Path, folder: Path, name: str, logger: Logger) -> None:
    """Write the bundled file into the folder: brings back a removed official file, or overwrites an edited one.

    Raises `KeyError` when Invoke ships no file of that name, and `OSError` when the file cannot be written.
    """
    with _FOLDER_LOCK:
        source = _bundled_files(bundled_dir)[name]
        folder.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        entries = _read_manifest(folder, logger) or {}
        _write_atomically(folder / name, data)
        entries[name] = _ManifestEntry(_hash(data))
        _write_manifest(folder, entries)


def load_external_catalog(
    app_config: InvokeAIAppConfig, logger: Logger, bundled_dir: Path = BUNDLED_CATALOG_DIR
) -> ExternalCatalog:
    """Sync the official files into the external models folder, then load the catalog from the folder.

    Never raises. A file that cannot be handled is an error of that file. If the folder itself cannot be used (it
    cannot be created, or is not a folder), the shipped catalog is loaded read-only instead, and the catalog's
    `folder_error` says so, as before external models had a folder.
    """
    folder = app_config.external_models_path
    shipped = bundled_providers(bundled_dir)
    folder_error: str | None = None
    failures: list[str] = []
    try:
        failures = sync_official_catalog_files(bundled_dir, folder, logger)
    except OSError as exc:
        folder_error = f"cannot create or use the external models folder {folder}: {exc}"
    if folder_error is None and not folder.is_dir():
        folder_error = f"{folder} is not a folder"
    if folder_error is not None:
        logger.error("External models folder: %s; loading the shipped catalog read-only", folder_error)
        catalog = ExternalCatalog.load(
            bundled_dir, logger, __version__, official=shipped, reserved=shipped.values(), provider_of_file=shipped
        )
        catalog.folder_error = f"{folder_error}; the shipped catalog is loaded read-only"
        return catalog
    # An edited official file keeps its official rank: the admin's own files override it.
    states = catalog_file_states(bundled_dir, folder, logger)
    official = {state.name for state in states if state.kind in ("official", "official_modified")}
    removed = {state.name for state in states if state.kind == "official_removed"}
    present = {state.name for state in states}
    # A shipped file that is neither in the folder nor deleted on purpose (the sync could not write it) is loaded from
    # the shipped copy, read-only, so the providers do not vanish from a folder that cannot be written.
    bundled = _bundled_files(bundled_dir)
    missing = sorted(set(bundled) - present - removed)
    catalog = ExternalCatalog.load(
        folder,
        logger,
        __version__,
        official=official | set(missing),
        reserved=shipped.values(),
        provider_of_file=shipped,
        extra_files=[bundled[name] for name in missing],
    )
    if failures or missing:
        parts = [f"the external models folder could not be updated ({'; '.join(failures)})" if failures else ""]
        if missing:
            parts.append(f"{', '.join(missing)} loaded from the shipped copy, read-only")
        catalog.folder_error = "; ".join(part for part in parts if part)
        logger.error("External models folder: %s", catalog.folder_error)
    return catalog
