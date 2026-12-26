"""The external models folder: the one place the catalog is read from.

`<root>/external_models/` holds the official files that ship with Invoke next to the admin's own. A manifest
(`.invoke-manifest.json`) records the hash of every official file as Invoke last wrote it, which is how an admin's edit
or deletion is told from an untouched file:

- an official file the admin never touched follows the bundled one (updated when Invoke ships a new version);
- one the admin edited is left alone, and reported as modified (with an update available when the bundled file changed);
- one the admin deleted stays deleted until the admin restores it;
- one Invoke no longer ships is removed when untouched, and kept as the admin's own file when edited.

An official file carries a `revision`. Invoke replaces an untouched official file only with one of a higher revision,
whether the new one is bundled or comes from the online catalog (`external_catalog_online.py`), so a file updated online
is never taken back by an older bundled one. A file the online catalog added that Invoke does not ship is official too
(`online` in the manifest); it is never removed because it is not bundled.

Every other `*.json` file is the admin's own and is never written.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from logging import Logger
from pathlib import Path
from threading import Lock
from typing import Literal

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_catalog import BUNDLED_CATALOG_DIR, ExternalCatalog
from invokeai.app.services.external_generation.external_catalog_index import (
    OnlineIndex,
    read_online_cache,
    write_atomically,
)
from invokeai.version import __version__

MANIFEST_NAME = ".invoke-manifest.json"
_MANIFEST_VERSION = 1
# Hash of an official file whose last-written state is unknown (the manifest was lost, and the file differs from the
# bundled one): it never equals a real hash, so the file counts as modified and is never overwritten.
_UNKNOWN_HASH = ""
# The hash of an online file's entry that is recorded before the file is written.
_PENDING = "pending"

CatalogFileKind = Literal["official", "official_modified", "official_removed", "user"]

# Held while the folder or its manifest is read to be changed.
_FOLDER_LOCK = Lock()


@dataclass(frozen=True)
class CatalogFileState:
    name: str
    kind: CatalogFileKind
    # An official file whose bundled version has a higher revision than the one Invoke last wrote.
    update_available: bool = False
    # The revision of the file in the folder, if it has one.
    local_revision: int | None = None
    # The revision of the official file Invoke last wrote (0 when unknown).
    recorded_revision: int = 0
    # The revision of the shipped file of this name, if Invoke ships one.
    bundled_revision: int | None = None
    # An official file Invoke does not ship: the online catalog added it.
    online_origin: bool = False
    # The hash of the file as it was read for this state (None when it does not exist, `_UNREADABLE` when it cannot be
    # read). An install that is based on this state passes it back, and is refused if the file is no longer that.
    sha256: str | None = None
    # The hash of the shipped file of this name, if Invoke ships one.
    bundled_sha256: str | None = None
    # The catalog URL the file was installed from; None for a shipped file. Revisions are only comparable within one
    # catalog, so a file from another URL than the configured one is not compared by its recorded revision.
    catalog_url: str | None = None
    # A shipped file that is not in the folder and that the manifest does not know: the sync never wrote it.
    untracked: bool = False


class ManifestNotWritten(OSError):
    """An official file was written, but the manifest could not be updated to say so."""


class ManifestUnreadable(OSError):
    """The manifest exists but cannot be read (permissions, a lock). Nothing that rewrites it may go on: it would
    replace what it could not read."""

    def __init__(self, error: OSError) -> None:
        super().__init__(error.errno, f"cannot read {MANIFEST_NAME}: {error.strerror or error}")


class CatalogFileChanged(Exception):
    """The file is not what the caller decided on: an install is refused when the file changed since it was read, or,
    for a new file, when a file of that name (in any letter case) exists."""

    def __init__(self, name: str, existing: str | None = None, *, unreadable: bool = False) -> None:
        self.name = name
        # With a new file: the name of the file that is in the way, when it differs from `name` only in letter case.
        self.existing = existing if existing is not None and existing != name else None
        # The file cannot be read, so nobody can say whether it is what the caller saw.
        self.unreadable = unreadable
        super().__init__(f"{name} changed while it was being updated")


@dataclass
class _ManifestEntry:
    sha256: str
    removed: bool = False
    # The revision of the official file as Invoke last wrote it.
    revision: int = 0
    # Written from the online catalog and not shipped with Invoke, and the provider it defines.
    online: bool = False
    provider: str | None = None
    # The catalog URL an online file came from; None for a shipped file.
    catalog_url: str | None = None


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_revision(data: bytes) -> int | None:
    """The `revision` of a provider file's content, None when it has none or the content is not a provider file."""
    try:
        revision = json.loads(data).get("revision")
    except (ValueError, AttributeError, RecursionError):
        return None
    return revision if isinstance(revision, int) and not isinstance(revision, bool) and revision >= 1 else None


_UNREADABLE = "unreadable"


def _file_hash(path: Path) -> str | None:
    """The hash of a file, None when it does not exist. Other errors (a locked file, a directory) are raised."""
    try:
        return _hash(path.read_bytes())
    except FileNotFoundError:
        return None


def _state_of(path: Path) -> tuple[str | None, int | None]:
    """The hash and the revision of a file; (None, None) when it does not exist. A file that cannot be read has the
    hash `_UNREADABLE`, which matches nothing."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None, None
    except OSError:
        return _UNREADABLE, None
    return _hash(data), file_revision(data)


def bundled_files(bundled_dir: Path) -> dict[str, Path]:
    return {path.name: path for path in sorted(bundled_dir.glob("*.json")) if not path.name.startswith(".")}


def bundled_providers(bundled_dir: Path) -> dict[str, str]:
    """The ID of the provider each shipped file defines, by file name."""
    providers: dict[str, str] = {}
    for name, path in bundled_files(bundled_dir).items():
        try:
            provider_id = json.loads(path.read_text(encoding="utf-8-sig"))["provider"]["id"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if isinstance(provider_id, str):
            providers[name] = provider_id
    return providers


def _read_manifest(folder: Path, logger: Logger) -> dict[str, _ManifestEntry] | None:
    """The manifest's entries, or None when it is missing or its content is unusable (a lost manifest: what is written
    next replaces it). Raises `ManifestUnreadable` when it exists but cannot be read."""
    path = folder / MANIFEST_NAME
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    except UnicodeDecodeError as exc:
        logger.warning("External models folder: ignoring the unusable manifest %s (%s)", path, exc)
        return None
    except OSError as exc:
        raise ManifestUnreadable(exc) from exc
    try:
        raw = json.loads(text)
        if raw["version"] != _MANIFEST_VERSION:
            raise ValueError(f"unknown manifest version {raw['version']!r}")
        entries = {
            name: _ManifestEntry(
                sha256=entry["sha256"],
                removed=entry.get("removed", False),
                revision=entry.get("revision", -1),
                online=entry.get("online", False),
                provider=entry.get("provider"),
                catalog_url=entry.get("catalog_url"),
            )
            for name, entry in raw["files"].items()
        }
        if not all(
            isinstance(e.sha256, str)
            and isinstance(e.removed, bool)
            and isinstance(e.revision, int)
            and isinstance(e.online, bool)
            and (e.provider is None or isinstance(e.provider, str))
            and (e.catalog_url is None or isinstance(e.catalog_url, str))
            for e in entries.values()
        ):
            raise ValueError("an entry has the wrong type")
        for name, entry in entries.items():
            if entry.revision < 0:
                # Written before revisions existed: an untouched file is at the revision it carries, else unknown.
                current, revision = _state_of(folder / name)
                entry.revision = (revision or 0) if current == entry.sha256 else 0
        return entries
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("External models folder: ignoring the unusable manifest %s (%s)", path, exc)
        return None


def _write_manifest(folder: Path, entries: dict[str, _ManifestEntry]) -> None:
    data = {
        "version": _MANIFEST_VERSION,
        "files": {
            name: {
                "sha256": e.sha256,
                "removed": e.removed,
                "revision": e.revision,
                **({"online": True, "provider": e.provider} if e.online else {}),
                **({"catalog_url": e.catalog_url} if e.catalog_url else {}),
            }
            for name, e in sorted(entries.items())
        },
    }
    write_atomically(folder / MANIFEST_NAME, (json.dumps(data, indent=2) + "\n").encode("utf-8"))


def raw_provider_id(data: bytes) -> str | None:
    """The `provider.id` a provider file states, without validating the file (None if it states none)."""
    try:
        provider_id = json.loads(data)["provider"]["id"]
    except (ValueError, KeyError, TypeError, RecursionError):
        return None
    return provider_id if isinstance(provider_id, str) else None


def _manifest_for_reading(folder: Path, logger: Logger, strict: bool = False) -> tuple[dict[str, _ManifestEntry], bool]:
    """The manifest's entries for a caller that only reads, and whether it could not be read. One that cannot be read
    counts as empty here, which no caller may write back; with `strict` it raises `ManifestUnreadable` instead, for a
    caller that plans a write."""
    try:
        return _read_manifest(folder, logger) or {}, False
    except ManifestUnreadable as exc:
        if strict:
            raise
        logger.warning("External models folder: %s", exc.strerror)
        return {}, True


def _record(entries: dict[str, _ManifestEntry], name: str, sha256: str, revision: int) -> None:
    """Record a shipped file as Invoke last wrote it; an online file's provider stays, the catalog it came from does not
    (the file is the shipped one now)."""
    old = entries.get(name)
    entries[name] = _ManifestEntry(
        sha256, revision=revision, online=old.online if old else False, provider=old.provider if old else None
    )


def _sync_file(
    name: str,
    source: Path,
    folder: Path,
    entries: dict[str, _ManifestEntry],
    logger: Logger,
    online_url: str,
) -> None:
    data = source.read_bytes()
    bundled_hash = _hash(data)
    bundled_revision = file_revision(data) or 0
    target = folder / name
    current = _file_hash(target)
    entry = entries.get(name)
    if current == bundled_hash:
        # The file is the shipped one, whatever the manifest says: an interrupted sync wrote it before recording it,
        # or the admin's edit happens to equal the new version. It is official and unchanged.
        _record(entries, name, bundled_hash, bundled_revision)
    elif entry is None or (entry.removed and current is not None):
        # Not tracked yet. A file of that name that is already there is the admin's, or a lost manifest's: it counts
        # as official but modified, and is never overwritten.
        if current is None:
            write_atomically(target, data)
            _record(entries, name, bundled_hash, bundled_revision)
        else:
            entries[name] = _ManifestEntry(_UNKNOWN_HASH)
    elif current is None:
        entry.removed = True
    elif current == entry.sha256:
        # Only a higher revision replaces the file: one updated online is not taken back by an older bundled one. A
        # file from another catalog than the configured one is not compared at all: switching it is the admin's call.
        if entry.catalog_url is not None and entry.catalog_url != online_url:
            logger.debug("External models folder: %s came from another online catalog; kept", name)
        elif bundled_revision > entry.revision:
            write_atomically(target, data)
            _record(entries, name, bundled_hash, bundled_revision)
        elif bundled_revision == entry.revision:
            logger.debug("External models folder: %s differs from the bundled file of the same revision; kept", name)


def _adopt_online_files(
    folder: Path,
    entries: dict[str, _ManifestEntry],
    bundled: dict[str, Path],
    index: OnlineIndex,
    online_url: str,
) -> None:
    """Record the files whose bytes are the ones the last online check lists, as official at that revision, for names the
    manifest tracks: an update that wrote the file but not its final manifest entry (a crash, a locked manifest) is
    healed the way a shipped file is. A new online file has a pending entry from before its write, so it heals too."""
    for listed in index.files:
        name = listed.name
        try:
            data = (folder / name).read_bytes()
        except OSError:
            continue
        old = entries.get(name)
        # Only names Invoke tracks (a shipped name always is, even when the manifest was lost): a file the admin put
        # there by hand is never taken over. The bytes must also carry the revision the index lists, as a download
        # must.
        if old is None and name in bundled:
            old = _ManifestEntry(_UNKNOWN_HASH)
        if old is None or _hash(data) != listed.sha256 or file_revision(data) != listed.revision:
            continue
        # Bytes the entry already holds are recorded again only to move them to this catalog: one that came from
        # another URL (or a mirror) must follow the configured one, or a later shipped revision would be held back.
        if old.sha256 == listed.sha256 and not old.removed and old.catalog_url in (None, online_url):
            continue
        online = name not in bundled or old.online
        provider = (raw_provider_id(data) or old.provider) if online else None
        if online and provider is None:
            continue
        entries[name] = _ManifestEntry(
            listed.sha256, revision=listed.revision, online=online, provider=provider, catalog_url=online_url
        )


def sync_official_catalog_files(
    bundled_dir: Path,
    folder: Path,
    logger: Logger,
    online_index: OnlineIndex | None = None,
    *,
    online_url: str,
) -> list[str]:
    """Bring the folder's official files up to date with the bundled ones, as the module docstring describes.

    `online_index` is the last online check's index, if any: a file whose bytes are the ones it lists is official at
    that revision (so an interrupted online update heals), and an untouched file Invoke no longer ships is kept while the
    index still lists it, as a file the online catalog added. `online_url` is the configured catalog, the one the index
    came from; an untouched file that came from another catalog is never replaced by a higher shipped revision.

    A file that cannot be handled (locked, unreadable, a directory in its place, a folder that cannot be written) is
    logged and left alone; the others are still synced and the manifest is written. Returns what failed, one text per
    file ("name: reason"). A manifest that exists but cannot be read stops the sync before anything is written (that is
    the failure it returns): writing would replace what could not be read. Raises `OSError` only when the folder itself
    cannot be created.
    """
    failures: list[str] = []
    with _FOLDER_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        bundled = bundled_files(bundled_dir)
        had_files = any(path.is_file() for path in folder.glob("*.json"))
        try:
            manifest = _read_manifest(folder, logger)
        except ManifestUnreadable as exc:
            logger.warning("External models folder: not syncing: %s", exc.strerror)
            return [f"{MANIFEST_NAME}: {exc.strerror}"]
        entries = manifest or {}
        if manifest is None and had_files:
            logger.info("External models folder: no usable manifest; edited official files count as modified")

        # Before the shipped files: a file that holds the bytes the configured catalog lists belongs to it, and the sync
        # compares a higher shipped revision against the recorded one only for the catalog it came from.
        if online_index is not None:
            _adopt_online_files(folder, entries, bundled, online_index, online_url)
        for name, source in bundled.items():
            try:
                _sync_file(name, source, folder, entries, logger, online_url)
            except OSError as exc:
                logger.warning("External models folder: cannot sync %s: %s", name, exc)
                failures.append(f"{name}: {exc.strerror or exc}")
        # A pending entry whose file was never written is dropped.
        for name in [n for n, e in entries.items() if e.online and e.sha256 == _PENDING and not (folder / n).exists()]:
            del entries[name]

        for name in sorted(n for n in set(entries) - set(bundled) if not entries[n].online):
            entry = entries.pop(name)
            target = folder / name
            try:
                if not entry.removed and _file_hash(target) == entry.sha256:
                    provider = raw_provider_id(target.read_bytes())
                    if online_index is not None and online_index.get(name) is not None and provider is not None:
                        entries[name] = _ManifestEntry(
                            entry.sha256,
                            revision=entry.revision,
                            online=True,
                            provider=provider,
                            catalog_url=entry.catalog_url,
                        )
                        logger.info("External models folder: keeping %s, which the online catalog still lists", name)
                        continue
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


def catalog_file_states(
    bundled_dir: Path, folder: Path, logger: Logger, *, strict: bool = False
) -> list[CatalogFileState]:
    """What each file of the folder is, and the shipped files that are not in it (`official_removed`).

    A file with the name of a shipped file is the shipped one when its bytes equal it, as in the sync, even where the
    manifest does not say so. A file that cannot be read counts as edited. A manifest that cannot be read counts as empty, so
    files only it knows (those the online catalog added) show as the admin's own until it can be read; with `strict` it
    raises `ManifestUnreadable` instead, for a caller that plans a write."""
    return _file_states(bundled_dir, folder, logger, strict)[0]


def _file_states(bundled_dir: Path, folder: Path, logger: Logger, strict: bool) -> tuple[list[CatalogFileState], bool]:
    """The states, and whether the manifest they were read with could not be read."""
    with _FOLDER_LOCK:
        bundled = bundled_files(bundled_dir)
        entries, manifest_unreadable = _manifest_for_reading(folder, logger, strict)
        states: list[CatalogFileState] = []
        try:
            present = {path.name for path in folder.glob("*.json") if not path.name.startswith(".") and path.is_file()}
        except OSError:
            present = set()
        online_tracked = {name for name, entry in entries.items() if entry.online and name not in bundled}
        # A shipped file that is not in the folder is removed: deleted by the admin, or never written (`untracked`).
        deleted = {n for n in bundled if n not in present} | {
            n for n, e in entries.items() if e.removed and n in bundled
        }
        for name in sorted(present | online_tracked | deleted):
            current, local_revision = _state_of(folder / name) if name in present else (None, None)
            if name not in bundled and name not in online_tracked:
                states.append(CatalogFileState(name, "user", local_revision=local_revision, sha256=current))
                continue
            entry = entries.get(name)
            bundled_hash = bundled_revision = None
            if name in bundled:
                try:
                    data = bundled[name].read_bytes()
                    bundled_hash, bundled_revision = _hash(data), file_revision(data) or 0
                except OSError:
                    pass
            kind: CatalogFileKind
            if current is None:
                kind, recorded = "official_removed", entry.revision if entry else 0
            elif current == bundled_hash or (entry is not None and current == entry.sha256):
                kind = "official"
                recorded = (bundled_revision or 0) if current == bundled_hash or entry is None else entry.revision
            else:
                kind, recorded = "official_modified", entry.revision if entry is not None else 0
            states.append(
                CatalogFileState(
                    name,
                    kind,
                    update_available=kind != "official_removed" and (bundled_revision or 0) > recorded,
                    local_revision=local_revision,
                    recorded_revision=recorded,
                    bundled_revision=bundled_revision,
                    online_origin=name in online_tracked,
                    sha256=current,
                    bundled_sha256=bundled_hash,
                    untracked=current is None and name in bundled and entry is None,
                    # A file that equals the shipped one is the shipped one, whatever the manifest recorded.
                    catalog_url=(
                        None
                        if current is not None and current == bundled_hash
                        else entry.catalog_url
                        if entry is not None
                        else None
                    ),
                )
            )
        return states, manifest_unreadable


def official_providers(bundled_dir: Path, folder: Path, logger: Logger, *, strict: bool = False) -> dict[str, str]:
    """The provider ID of each official file, by file name: the files Invoke ships, and those the online catalog added.
    Their IDs belong to the official files."""
    with _FOLDER_LOCK:
        online = {
            name: entry.provider
            for name, entry in _manifest_for_reading(folder, logger, strict)[0].items()
            if entry.online and entry.provider
        }
    return {**online, **bundled_providers(bundled_dir)}


def _require_unchanged(folder: Path, name: str, expected_sha256: str | None) -> None:
    """Raises `CatalogFileChanged` unless the folder is as the caller decided on: the file has the hash it was read
    with, or, for a new file (None), no file of that name exists in any letter case (the disk may not tell them apart)."""
    if expected_sha256 is None:
        existing = next((path.name for path in folder.iterdir() if path.name.casefold() == name.casefold()), None)
        if existing is not None:
            raise CatalogFileChanged(name, existing)
    else:
        current = _state_of(folder / name)[0]
        if _UNREADABLE in (current, expected_sha256):
            # A file nobody could read is not one the admin agreed to replace.
            raise CatalogFileChanged(name, unreadable=True)
        if current != expected_sha256:
            raise CatalogFileChanged(name)


def install_official_file(
    folder: Path,
    name: str,
    data: bytes,
    *,
    expected_sha256: str | None,
    revision: int,
    online_provider: str | None,
    catalog_url: str | None,
    logger: Logger,
) -> None:
    """Write an official file into the folder and record it as Invoke's: its hash, its revision, the catalog it came
    from (None for a shipped file) and, for a file Invoke does not ship (`online_provider` set), the provider it defines.

    `expected_sha256` is the state the caller decided on: the hash of the file it replaces, or None for a new file. It is
    checked under the folder lock right before the write; if the file is not that (the admin saved an edit meanwhile, or
    a file of the name appeared) nothing is written and `CatalogFileChanged` is raised.

    Raises `OSError` when it cannot be written; the folder keeps the old file then. `ManifestUnreadable` (an `OSError`)
    stops it before anything is written. Raises `ManifestNotWritten` when the file was written but the manifest could
    not be."""
    with _FOLDER_LOCK:
        folder.mkdir(parents=True, exist_ok=True)
        entries = _read_manifest(folder, logger) or {}
        _require_unchanged(folder, name, expected_sha256)
        if online_provider is not None and name not in entries:
            # Record the file before it exists, so a crash or a failing manifest write after the file write can still
            # be healed (only names the manifest tracks are).
            entries[name] = _ManifestEntry(_PENDING, online=True, provider=online_provider, catalog_url=catalog_url)
            _write_manifest(folder, entries)
        try:
            write_atomically(folder / name, data)
        except OSError:
            if entries.get(name, _ManifestEntry("")).sha256 == _PENDING:
                del entries[name]
                try:
                    _write_manifest(folder, entries)
                except OSError:
                    pass
            raise
        entries[name] = _ManifestEntry(
            _hash(data),
            revision=revision,
            online=online_provider is not None,
            provider=online_provider,
            catalog_url=catalog_url,
        )
        try:
            _write_manifest(folder, entries)
        except OSError as exc:
            # The file is in place; the next sync records it when an online check lists these bytes (and a bundled
            # file when they are the shipped ones).
            raise ManifestNotWritten(exc.errno, exc.strerror or str(exc)) from exc


def restore_official_file(
    bundled_dir: Path, folder: Path, name: str, logger: Logger, *, expected_sha256: str | None
) -> None:
    """Write the bundled file into the folder: brings back a removed official file, or overwrites an edited one. See
    `install_official_file` for `expected_sha256` and the errors.

    Raises `KeyError` when Invoke ships no file of that name."""
    data = bundled_files(bundled_dir)[name].read_bytes()
    install_official_file(
        folder,
        name,
        data,
        expected_sha256=expected_sha256,
        revision=file_revision(data) or 0,
        online_provider=None,
        catalog_url=None,
        logger=logger,
    )


def forget_online_file(bundled_dir: Path, folder: Path, name: str, logger: Logger) -> None:
    """Take a file the online catalog added out of the official files: an untouched one is deleted; an edited one
    stays as the admin's own file. Raises `KeyError` when `name` is not such a file. Raises `OSError` when the manifest
    cannot be read or written, or the file cannot be deleted; nothing has changed then.

    The manifest is written first: if that fails the file is untouched. The file is deleted only if it is still the
    untouched one (an edit saved meanwhile keeps it, as the admin's own). If the delete fails, the entry is put back so
    the file stays an official online file and the removal can be retried; if that fails too, the file stays as the
    admin's own."""
    with _FOLDER_LOCK:
        entries = _read_manifest(folder, logger) or {}
        entry = entries.get(name)
        if entry is None or not entry.online or name in bundled_files(bundled_dir):
            raise KeyError(name)
        untouched = not entry.removed and _file_hash(folder / name) == entry.sha256
        del entries[name]
        _write_manifest(folder, entries)
        if untouched:
            try:
                # The admin may have saved an edit since the hash was read: that file is theirs now.
                if _file_hash(folder / name) == entry.sha256:
                    (folder / name).unlink(missing_ok=True)
            except OSError:
                entries[name] = entry
                try:
                    _write_manifest(folder, entries)
                except OSError:
                    pass
                raise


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
        cache = read_online_cache(folder, app_config.external_models_catalog_url)
        failures = sync_official_catalog_files(
            bundled_dir,
            folder,
            logger,
            cache.index if cache else None,
            online_url=app_config.external_models_catalog_url,
        )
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
    shipped = official_providers(bundled_dir, folder, logger)
    # An edited official file keeps its official rank: the admin's own files override it.
    states, manifest_unreadable = _file_states(bundled_dir, folder, logger, False)
    official = {state.name for state in states if state.kind in ("official", "official_modified")}
    # A shipped file that is neither in the folder nor deleted on purpose (the sync could not write it) is loaded from
    # the shipped copy, read-only, so the providers do not vanish from a folder that cannot be written. With a manifest
    # that cannot be read nobody can tell, so such a file is not loaded (it may have been deleted on purpose).
    bundled = bundled_files(bundled_dir)
    unrecorded = sorted(state.name for state in states if state.untracked)
    missing, unknown = ([], unrecorded) if manifest_unreadable else (unrecorded, [])
    catalog = ExternalCatalog.load(
        folder,
        logger,
        __version__,
        official=official | set(missing),
        reserved=shipped.values(),
        provider_of_file=shipped,
        extra_files=[bundled[name] for name in missing],
    )
    if failures or missing or unknown:
        parts = [f"the external models folder could not be updated ({'; '.join(failures)})" if failures else ""]
        if missing:
            parts.append(f"{', '.join(missing)} loaded from the shipped copy, read-only")
        if unknown:
            parts.append(f"{', '.join(unknown)} not loaded: they may have been deleted on purpose")
        catalog.folder_error = "; ".join(part for part in parts if part)
        logger.error("External models folder: %s", catalog.folder_error)
    return catalog
