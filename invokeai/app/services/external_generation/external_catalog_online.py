"""The online catalog of external models: check it for newer files, and apply updates to the external models folder.

The catalog is a repository of provider files (see `external_catalog_schema.py`) with an `index.json` that names every
file with its `revision`, `schema_version` and SHA-256 (`external_catalog_index.py`): `<catalog url>index.json` and
`<catalog url>providers/<name>`. Nothing is fetched unless an admin asks (or `external_models_check_on_startup` is set,
which only checks).

A check stores the index next to the folder's manifest, so the status can show which files have an update across
restarts. An update takes each requested file from the newest source: the shipped file when its revision is the higher,
else the online file. An online file is downloaded, verified against the stored index and loaded once in isolation with
the loader the catalog uses, before it replaces anything; one invalid file never blocks the others.

An official file is only replaced by a higher revision, and never one the admin edited unless the admin names it. Naming
an edited or broken file also re-applies it at the same revision (restore). A file Invoke does not ship is added only
when the admin names it, and is then tracked as official (`online` in the manifest).

Within one catalog no update, startup sync or restore installs a revision lower than the one recorded, and a lower
online revision (one the catalog withdrew) is never installed at all. Only a restore that names the file in
`allow_older` may write the file this Invoke ships when that is lower than the recorded revision; the result says which
revision replaced which, and the manifest records the revision written, so a later higher one is offered as usual.

Revisions are only comparable within one catalog. The manifest records which catalog URL an online file came from (none
for a shipped file); when that is not the configured URL (a fork was tried, the URL was changed), the recorded revision
does not count: the newest source that applies is offered whatever its revision, unless the file already holds its bytes.

What an update writes is what the admin saw: the hash of the file as it was read is checked again right before the
write, and a file that changed meanwhile (or a new file whose name was taken, in any letter case) is left alone.
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from logging import Logger
from pathlib import Path
from threading import Lock, Thread
from typing import Literal
from urllib.parse import urljoin, urlsplit

import requests
import urllib3

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.config.config_default import API_KEYS_FILE
from invokeai.app.services.config.external_api_keys import normalize_provider_id
from invokeai.app.services.external_generation.external_catalog import ExternalCatalog, needs_newer_invoke
from invokeai.app.services.external_generation.external_catalog_folder import (
    CatalogFileChanged,
    CatalogFileKind,
    CatalogFileState,
    ManifestNotWritten,
    ManifestUnreadable,
    bundled_files,
    catalog_file_states,
    file_revision,
    install_official_file,
    official_providers,
    raw_provider_id,
    restore_official_file,
)
from invokeai.app.services.external_generation.external_catalog_index import (
    INDEX_NAME,
    CatalogFetchError,
    OnlineCatalogCache,
    OnlineFile,
    OnlineIndex,
    parse_index,
    read_online_cache,
    write_online_cache,
)
from invokeai.app.services.external_generation.external_catalog_schema import SUPPORTED_SCHEMA_VERSION
from invokeai.version import __version__

PROVIDERS_PATH = "providers/"
MAX_FILE_BYTES = 1024 * 1024
# The longest one fetch may take, however slowly the server answers. A single read can overrun it by `_TIMEOUT[1]`.
FETCH_DEADLINE_SECONDS = 30.0
_TIMEOUT = (5, 10)  # connect, read
_MAX_REDIRECTS = 3

# Held by every operation that changes the folder or reloads the catalog and its providers (restore, update, remove).
# The routes refuse a second operation while one runs (409). A check does not take it: it fetches without any lock and
# only writes its result, atomically, to the cache that an update reads once when it starts.
CATALOG_OPERATION_LOCK = Lock()

CatalogFileStatus = Literal[
    "current",
    "update_available",
    "modified",
    "modified_update_available",
    "needs_newer_invoke",
    "new",
    "removed",
    "removed_online",
    "broken",
    "own",
]
# Where an available update comes from: the file Invoke ships, or the online catalog.
UpdateSource = Literal["bundled", "online"]
# `online`: a file of the online catalog that is not in the folder.
CatalogFileRowKind = CatalogFileKind | Literal["online"]


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    return parts.scheme, (parts.hostname or "").lower(), parts.port


def _no_auth(request: requests.PreparedRequest) -> requests.PreparedRequest:
    # An explicit `auth` keeps requests from adding credentials of its own (`~/.netrc`) to the request.
    return request


def _fetch(url: str, limit: int, deadline: float) -> bytes:
    origin = _origin(url)
    too_slow = CatalogFetchError("the online catalog answered too slowly")
    try:
        with requests.Session() as session:
            for _ in range(_MAX_REDIRECTS + 1):
                with session.get(
                    url,
                    stream=True,
                    timeout=_TIMEOUT,
                    allow_redirects=False,
                    auth=_no_auth,
                    headers={"User-Agent": f"InvokeAI/{__version__}"},
                ) as response:
                    if response.is_redirect:
                        url = urljoin(url, response.headers.get("Location", ""))
                        if _origin(url) != origin:
                            raise CatalogFetchError("the online catalog redirected to another host; refused")
                        continue
                    if response.status_code != 200:
                        raise CatalogFetchError(f"the online catalog answered HTTP {response.status_code}")
                    declared = response.headers.get("Content-Length", "")
                    if declared.isdigit() and int(declared) > limit:
                        raise CatalogFetchError(f"a file of the online catalog is larger than {limit // 1024} KiB")
                    body = bytearray()
                    # `read1` returns what has arrived, so the deadline is checked between the pieces of a slow answer.
                    while chunk := response.raw.read1(64 * 1024, decode_content=True):
                        body += chunk
                        if len(body) > limit:
                            raise CatalogFetchError(f"a file of the online catalog is larger than {limit // 1024} KiB")
                        if time.monotonic() > deadline:
                            raise too_slow
                    return bytes(body)
    except (requests.RequestException, urllib3.exceptions.HTTPError) as exc:
        raise CatalogFetchError(f"cannot reach the online catalog ({type(exc).__name__})") from exc
    raise CatalogFetchError("the online catalog redirected too often")


def fetch_bytes(url: str, limit: int) -> bytes:
    """GET a URL: no credentials, timeouts, at most `limit` bytes within `FETCH_DEADLINE_SECONDS`, and redirects only
    within the same origin.

    The request runs on a worker thread that the caller waits for at most the deadline. A server that dribbles out its
    status line or headers cannot be cut off from inside `requests`, so the caller stops waiting and the worker is left
    to end on its own (its socket timeouts and the header limits of `http.client` bound it); it holds nothing of the
    caller's."""
    outcome: dict[str, bytes | BaseException] = {}

    def run() -> None:
        try:
            outcome["data"] = _fetch(url, limit, deadline)
        except BaseException as exc:  # handed to the caller
            outcome["error"] = exc

    deadline = time.monotonic() + FETCH_DEADLINE_SECONDS
    worker = Thread(target=run, name="external-models-catalog-fetch", daemon=True)
    worker.start()
    worker.join(FETCH_DEADLINE_SECONDS)
    if worker.is_alive():
        raise CatalogFetchError("the online catalog answered too slowly")
    error = outcome.get("error")
    if error is not None:
        raise error  # type: ignore[misc]
    return outcome["data"]  # type: ignore[return-value]


def fetch_index(base_url: str) -> OnlineIndex:
    return parse_index(fetch_bytes(base_url + INDEX_NAME, MAX_FILE_BYTES))


def fetch_file(base_url: str, entry: OnlineFile) -> bytes:
    """A file of the online catalog, verified against the hash its index lists."""
    data = fetch_bytes(base_url + PROVIDERS_PATH + entry.name, MAX_FILE_BYTES)
    if hashlib.sha256(data).hexdigest() != entry.sha256:
        raise CatalogFetchError("the file does not match the hash in the index (the catalog changed; check again)")
    return data


def _refused_entries(index: OnlineIndex) -> str | None:
    """A one-line note for the entries of the index that Invoke could not read, None when there are none."""
    if not index.broken:
        return None
    shown = [f"{name} ({reason.removeprefix('index entry: ')})" for name, reason in list(index.broken.items())[:3]]
    more = f", and {len(index.broken) - 3} more" if len(index.broken) > 3 else ""
    noun = "entry" if len(index.broken) == 1 else "entries"
    return f"{len(index.broken)} index {noun} refused: {', '.join(shown)}{more}"


def check_online_catalog(folder: Path, base_url: str, logger: Logger) -> OnlineCatalogCache:
    """Fetch the index and store the result. A failed check keeps the last index and records why it failed. Never
    raises; the result is stored when the folder allows it."""
    now = datetime.now(timezone.utc)
    try:
        index = fetch_index(base_url)
        cache = OnlineCatalogCache(
            url=base_url, attempted_at=now, checked_at=now, index=index, error=_refused_entries(index)
        )
    except Exception as exc:  # a check must answer, whatever the catalog served
        message = str(exc) if isinstance(exc, CatalogFetchError) else f"unexpected {type(exc).__name__}"
        logger.warning("External models catalog: %s", message)
        previous = read_online_cache(folder, base_url) or OnlineCatalogCache(url=base_url)
        cache = previous.model_copy(update={"attempted_at": now, "error": message})
    try:
        write_online_cache(folder, cache)
    except OSError as exc:
        logger.warning("External models catalog: cannot store the result of the check: %s", exc)
    return cache


def check_online_catalog_in_background(app_config: InvokeAIAppConfig, logger: Logger) -> Thread:
    """Check the online catalog on a thread of its own, so a slow or unreachable catalog never delays startup."""
    thread = Thread(
        target=check_online_catalog,
        args=(app_config.external_models_path, app_config.external_models_catalog_url, logger),
        name="external-models-catalog-check",
        daemon=True,
    )
    thread.start()
    return thread


@dataclass(frozen=True)
class CatalogFileRow:
    name: str
    kind: CatalogFileRowKind
    status: CatalogFileStatus
    local_revision: int | None
    online_revision: int | None
    # With `needs_newer_invoke`: the Invoke version the online file asks for, when the index says.
    required_version: str | None
    # A newer revision exists that this Invoke can apply (bundled or online).
    update_available: bool
    # Where that revision comes from: the higher of the two; the shipped file when they are equal.
    update_source: UpdateSource | None
    # The revision that applying `update_source` would install; None when there is no such action.
    update_revision: int | None = None
    # The revision a restore of this file would install, whatever the recorded one: None when no route can restore it
    # (no usable source, the index it needs is missing, only a withdrawn online revision, or its own file is not broken).
    restore_revision: int | None = None
    # The revision the file is recorded at, within the configured catalog; a restore that installs a lower
    # `restore_revision` replaces it with an older one.
    installed_revision: int | None = None


def online_applicability(
    entry: OnlineFile | None, recorded_revision: int, invoke_version: str = __version__
) -> Literal["applicable", "blocked", "none"]:
    """Whether an online file is newer than `recorded_revision` and this Invoke can use it."""
    if entry is None or entry.revision <= recorded_revision:
        return "none"
    if entry.schema_version > SUPPORTED_SCHEMA_VERSION or (
        entry.min_invoke_version is not None and needs_newer_invoke(entry.min_invoke_version, invoke_version)
    ):
        return "blocked"
    return "applicable"


def _newest_source(
    state: CatalogFileState, entry: OnlineFile | None, base: int, invoke_version: str
) -> UpdateSource | None:
    """The source of the newest revision above `base` that this Invoke can apply."""
    bundled = state.bundled_revision if state.bundled_revision is not None and state.bundled_revision > base else None
    online = entry.revision if online_applicability(entry, base, invoke_version) == "applicable" and entry else None
    if bundled is not None and (online is None or bundled >= online):
        return "bundled"
    return "online" if online is not None else None


def _from_other_catalog(state: CatalogFileState, catalog_url: str, index_known: bool) -> bool:
    """Whether the file's recorded revision is of another catalog than the configured one and so does not count. Until
    the configured catalog has been checked there is nothing to compare it with: a file that is in the folder keeps its
    recorded revision (no lower one is offered), and only a file that is gone can be restored from the shipped file."""
    return (
        state.catalog_url is not None
        and state.catalog_url != catalog_url
        and (index_known or state.kind == "official_removed")
    )


def _unchecked_other_catalog(state: CatalogFileState, catalog_url: str, index_known: bool) -> bool:
    """A file that is in the folder, came from another catalog than the configured one, and the configured one has not
    been checked: nothing is offered for it, since there is nothing to compare it with."""
    return (
        state.catalog_url is not None
        and state.catalog_url != catalog_url
        and not index_known
        and state.kind != "official_removed"
    )


def _source_revision(state: CatalogFileState, entry: OnlineFile | None, source: UpdateSource) -> int:
    return (state.bundled_revision or 0) if source == "bundled" else (entry.revision if entry is not None else 0)


def _offered_source(
    state: CatalogFileState,
    entry: OnlineFile | None,
    base: int,
    catalog_url: str,
    index_known: bool,
    invoke_version: str,
) -> UpdateSource | None:
    """The source of the update to offer for a file, above the revision `base`. A file from another catalog is offered
    the newest source at any revision, except one whose bytes it already holds."""
    source = _newest_source(state, entry, base, invoke_version)
    if _unchecked_other_catalog(state, catalog_url, index_known):
        return None
    if source is not None and _from_other_catalog(state, catalog_url, index_known):
        if (state.bundled_sha256 if source == "bundled" else entry.sha256 if entry else None) == state.sha256:
            return None
    return source


def _restore_source(
    state: CatalogFileState,
    entry: OnlineFile | None,
    recorded: int,
    catalog_url: str,
    index_known: bool,
    invoke_version: str,
) -> UpdateSource | None:
    """The source a restore (an overwrite, or a file that is gone) would use: the newest at any revision. An online
    revision below the recorded one was withdrawn and is never installed; the shipped file stands in for it."""
    source = _offered_source(state, entry, 0, catalog_url, index_known, invoke_version)
    if source == "online" and entry is not None and entry.revision < recorded:
        return "bundled" if state.bundled_revision is not None else None
    return source


def file_rows(
    states: Collection[CatalogFileState],
    index: OnlineIndex | None,
    files_with_errors: Collection[str],
    invoke_version: str = __version__,
    *,
    catalog_url: str,
) -> list[CatalogFileRow]:
    """The status of every file of the folder and, with an index, of every file the online catalog lists. `catalog_url`
    is the configured catalog: the revision of a file that came from another one is not compared."""
    rows: list[CatalogFileRow] = []
    for state in states:
        entry = index.get(state.name) if index is not None else None
        online_revision = entry.revision if entry is not None else None
        if state.kind == "user":
            rows.append(CatalogFileRow(state.name, "user", "own", state.local_revision, None, None, False, None))
            continue
        recorded = 0 if _from_other_catalog(state, catalog_url, index is not None) else state.recorded_revision
        blocked = online_applicability(entry, recorded, invoke_version) == "blocked"
        source = _offered_source(state, entry, recorded, catalog_url, index is not None, invoke_version)
        gone = state.online_origin and index is not None and entry is None and state.name not in index.broken
        status: CatalogFileStatus
        if state.kind == "official_removed":
            status, source = ("removed_online" if gone else "removed"), None
        elif gone:
            status, source = "removed_online", None
        elif state.name in files_with_errors:
            status = "broken"
        elif blocked and source is None:
            status = "needs_newer_invoke"
        elif source is not None:
            status = "update_available" if state.kind == "official" else "modified_update_available"
        elif index is not None and state.name in index.broken:
            # The catalog lists this file, but Invoke cannot read the entry: nothing is known against it.
            status = "broken"
        elif state.kind == "official_modified":
            status = "modified"
        else:
            status = "current"
        required = entry.min_invoke_version if blocked and entry is not None else None
        restore_revision = None
        # An untouched file whose own bytes load, only its entry in the index is unreadable, has nothing to restore.
        # An edited one can be restored (that discards the edits).
        index_entry_only = status == "broken" and state.name not in files_with_errors and state.kind == "official"
        if status not in ("removed_online",) and not index_entry_only:
            restorable = _restore_source(state, entry, recorded, catalog_url, index is not None, invoke_version)
            if restorable is not None:
                restore_revision = _source_revision(state, entry, restorable)
                # A shipped file below the recorded revision is only installed knowing the online one (which may be
                # higher), so a restore needs the index for it.
                if restorable == "bundled" and restore_revision < recorded and index is None:
                    restore_revision = None
        rows.append(
            CatalogFileRow(
                state.name,
                state.kind,
                status,
                state.local_revision,
                online_revision,
                required,
                source is not None,
                source,
                _source_revision(state, entry, source) if source is not None else None,
                restore_revision,
                recorded,
            )
        )
    if index is not None:
        known = {state.name for state in states}
        for entry in index.files:
            if entry.name in known:
                continue
            blocked = online_applicability(entry, 0, invoke_version) == "blocked"
            rows.append(
                CatalogFileRow(
                    entry.name,
                    "online",
                    "needs_newer_invoke" if blocked else "new",
                    None,
                    entry.revision,
                    entry.min_invoke_version if blocked else None,
                    False,
                    None if blocked else "online",
                    None if blocked else entry.revision,
                )
            )
        for name in index.broken:
            if name not in known:
                rows.append(CatalogFileRow(name, "online", "broken", None, None, None, False, None))
    return sorted(rows, key=lambda row: row.name)


class OnlineFileInvalid(Exception):
    """A downloaded file that must not reach the folder; the message says why."""


def validate_online_file(
    data: bytes,
    entry: OnlineFile,
    official: dict[str, str],
    live_catalog: ExternalCatalog | None,
    logger: Logger,
    invoke_version: str = __version__,
    taken_providers: Mapping[str, str] | None = None,
    has_credentials: Callable[[str], bool] | None = None,
) -> str:
    """Check a downloaded file the way the folder's loader would read it, and return the ID of the provider it defines.

    `official` maps the file names Invoke owns (shipped, or added online) to the provider each defines. The file must
    state the revision and schema version the index lists; define a provider; keep the provider ID its file name had;
    and, as a new file, take neither the ID of an official provider nor one that another file of `live_catalog` defines.
    `taken_providers` (normalized provider ID to file name, from every file of the folder, loadable or not) and
    `has_credentials` apply to a new file only: it may not take an ID a file already states, or one that has a stored key
    or base URL, because the key would then go to the new file's base URL. Raises `OnlineFileInvalid`.
    """
    try:
        raw = json.loads(data)
    except (ValueError, RecursionError) as exc:
        raise OnlineFileInvalid("not valid JSON") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("provider"), dict):
        raise OnlineFileInvalid("an official file must define a provider")
    if raw.get("schema_version") != entry.schema_version or file_revision(data) != entry.revision:
        raise OnlineFileInvalid("its schema_version or revision differs from the index")
    provider_id = raw["provider"].get("id")
    if not isinstance(provider_id, str):
        raise OnlineFileInvalid("the provider has no ID")
    expected = official.get(entry.name)
    if expected is not None and normalize_provider_id(expected) != normalize_provider_id(provider_id):
        raise OnlineFileInvalid(f"it would change the provider of {entry.name} from '{expected}' to '{provider_id}'")
    if live_catalog is not None:
        other = live_catalog.provider_file(provider_id)
        if other is not None and other != entry.name:
            raise OnlineFileInvalid(f"the provider '{provider_id}' is already defined in {other}")
    if expected is None:
        holder = (taken_providers or {}).get(normalize_provider_id(provider_id))
        if holder is not None and holder != entry.name:
            raise OnlineFileInvalid(f"the provider '{provider_id}' is already defined in {holder}")
        if has_credentials is not None and has_credentials(provider_id):
            raise OnlineFileInvalid(
                f"a key or base URL is already stored for the provider '{provider_id}' ({API_KEYS_FILE.name}, "
                "invokeai.yaml or the environment); adding it would send them to the new file's base URL. Remove "
                "them there first"
            )
    with tempfile.TemporaryDirectory() as scratch:
        (Path(scratch) / entry.name).write_bytes(data)
        loaded = ExternalCatalog.load(
            Path(scratch),
            logger,
            invoke_version,
            official={entry.name},
            reserved=official.values(),
            provider_of_file={entry.name: expected} if expected is not None else {},
        )
    if loaded.errors:
        more = f" (and {len(loaded.errors) - 1} more)" if len(loaded.errors) > 1 else ""
        raise OnlineFileInvalid(f"{loaded.errors[0]}{more}")
    if provider_id not in loaded.providers:
        raise OnlineFileInvalid(f"the provider '{provider_id}' needs a newer Invoke")
    return provider_id


class NoOnlineIndex(Exception):
    """An update needs the online index, but no check has found one yet."""


@dataclass(frozen=True)
class UpdateResult:
    name: str
    outcome: Literal["updated", "added", "skipped", "failed"]
    message: str
    # The revision written, with `updated` and `added`.
    revision: int | None = None
    # With a refusal because only the shipped file is usable and it is older than the installed revision.
    installed_revision: int | None = None
    available_revision: int | None = None
    # With a restore that wrote an older revision (`allow_older`): the revision it replaced.
    replaced_revision: int | None = None


class OlderRevisionOnly(Exception):
    """A restore found only the file this Invoke ships, and it is older than the installed revision. Repeating it with
    `allow_older` installs that one. `reason` says why nothing newer could be used."""

    def __init__(self, name: str, installed_revision: int, available_revision: int, reason: str) -> None:
        self.name = name
        self.installed_revision = installed_revision
        self.available_revision = available_revision
        self.reason = reason
        super().__init__(reason)


_NOT_LISTED = "not in the online catalog"


@dataclass(frozen=True)
class _Plan:
    source: UpdateSource | None
    # With no source: why, and whether that is a skip or a failure.
    outcome: Literal["skipped", "failed"] = "skipped"
    message: str = ""
    # The file cannot be settled without the online index.
    needs_index: bool = False
    # A refusal because the newest usable source is older than the file was: (installed, available).
    older_only: tuple[int, int] | None = None


def _plan(
    name: str,
    state: CatalogFileState | None,
    entry: OnlineFile | None,
    overwrite: bool,
    invoke_version: str,
    catalog_url: str,
    index_known: bool = True,
    allow_older: bool = False,
) -> _Plan:
    if state is not None and state.kind == "user":
        return _Plan(None, "skipped", "your own file is never replaced")
    if state is None:
        if entry is None:
            return _Plan(None, "failed", _NOT_LISTED)
        if online_applicability(entry, 0, invoke_version) == "blocked":
            return _Plan(None, "skipped", "needs a newer Invoke")
        return _Plan("online")
    if _unchecked_other_catalog(state, catalog_url, index_known):
        return _Plan(None, "failed", "check the online catalog first", needs_index=True)
    # The revision the file is at, within the configured catalog: one that came from another catalog has none to keep.
    recorded = 0 if _from_other_catalog(state, catalog_url, index_known) else state.recorded_revision
    # An explicit overwrite, and a file the admin deleted, are restores: they apply the newest source whatever the
    # revision the file is at (but see the refusal below).
    base = 0 if overwrite or state.kind == "official_removed" else recorded
    if base == 0:
        source = _restore_source(state, entry, recorded, catalog_url, index_known, invoke_version)
    else:
        source = _offered_source(state, entry, base, catalog_url, index_known, invoke_version)
    if source is None:
        if online_applicability(entry, base, invoke_version) == "blocked":
            return _Plan(None, "skipped", "needs a newer Invoke")
        if entry is None and state.bundled_revision is None:
            return _Plan(None, "failed", _NOT_LISTED)
        return _Plan(None, "skipped", "already up to date")
    if state.kind == "official_modified" and not overwrite:
        return _Plan(None, "skipped", "edited locally; overwrite it to replace your changes")
    available = _source_revision(state, entry, source)
    if available < recorded:
        # Never a quiet downgrade: only a restore that names the file in `allow_older` installs an older revision.
        if not index_known:
            return _Plan(None, "failed", "check the online catalog first", needs_index=True)
        if allow_older:
            return _Plan(source)
        return _Plan(
            None,
            "failed",
            f"only revision {available}, shipped with Invoke, is usable, and it is older than the installed revision {recorded}. "
            "Check the online catalog for a newer one, or restore the older revision explicitly",
            older_only=(recorded, available),
        )
    return _Plan(source)


def _names_in(folder: Path) -> list[str]:
    try:
        return [path.name for path in folder.iterdir()]
    except OSError:
        return []


def _provider_ids_in_folder(folder: Path) -> dict[str, str]:
    """The provider ID each `*.json` file of the folder states (normalized, to file name), loadable or not."""
    found: dict[str, str] = {}
    for path in sorted(folder.glob("*.json")):
        if path.name.startswith("."):
            continue
        try:
            provider_id = raw_provider_id(path.read_bytes())
        except OSError:
            continue
        if provider_id is not None:
            found.setdefault(normalize_provider_id(provider_id), path.name)
    return found


def apply_catalog_updates(
    folder: Path,
    bundled_dir: Path,
    base_url: str,
    logger: Logger,
    live_catalog: ExternalCatalog,
    files: Collection[str] | None,
    overwrite_modified: Collection[str],
    invoke_version: str = __version__,
    has_credentials: Callable[[str], bool] | None = None,
    shipped_fallback: bool = False,
    allow_older: str | None = None,
) -> list[UpdateResult]:
    """Apply updates to the folder, each file from its newest source (the shipped file or the last check's index).

    `files` names what to apply; None applies every untouched official file that has an update, and the files in
    `overwrite_modified`. Naming a file also adds a new one and restores a removed one. An edited official file is
    replaced only when it is in `overwrite_modified`, which re-applies a file even at the revision it already has.
    Files that come from the online catalog are downloaded, verified and validated before anything is written; each
    file fails on its own. Raises `NoOnlineIndex` before any write when a requested file needs the online index and no
    check has found one, and `ManifestUnreadable` before any write when the manifest cannot be read; never another
    `OSError`.

    With `shipped_fallback` (a restore), a file whose online source cannot be used (unreachable, a stale index, refused
    by validation) is restored from the shipped file instead, when that is not older than the revision the file was at.

    `allow_older` names the one file an explicit, confirmed restore may bring back at a lower revision than the one
    recorded, from the file this Invoke ships (never from the online catalog); the result says so. Without it a file is
    never given a lower revision: the refusal carries `installed_revision` and `available_revision`.
    """
    cache = read_online_cache(folder, base_url)
    index = cache.index if cache is not None else None
    states = {state.name: state for state in catalog_file_states(bundled_dir, folder, logger, strict=True)}
    official = official_providers(bundled_dir, folder, logger, strict=True)

    def entry_of(name: str) -> OnlineFile | None:
        return index.get(name) if index is not None else None

    if files is None:
        official_states = {n: s for n, s in states.items() if s.kind in ("official", "official_modified")}
        names = [
            name
            for name, state in official_states.items()
            if name in overwrite_modified
            or (
                state.kind == "official"
                and _plan(name, state, entry_of(name), False, invoke_version, base_url, index is not None).source
            )
        ]
    else:
        names = list(dict.fromkeys(files))
    plans = {
        name: _plan(
            name,
            states.get(name),
            entry_of(name),
            name in overwrite_modified,
            invoke_version,
            base_url,
            index is not None,
            name == allow_older,
        )
        for name in names
    }
    # A file planned as new: one of that name in another letter case is in the way on a disk that does not tell them
    # apart, and must not be written over. Better reported now than after the download.
    as_new = [
        n for n, p in plans.items() if p.source is not None and (states.get(n) is None or states[n].sha256 is None)
    ]
    if as_new:
        in_folder = _names_in(folder)
        for name in as_new:
            clash = next((other for other in in_folder if other.casefold() == name.casefold()), None)
            if clash is not None:
                plans[name] = _Plan(None, "skipped", f"a file named {clash} is already in the folder")
    if index is None:
        if files is None:
            names = [name for name in names if plans[name].source == "bundled"]
        elif any(plan.source == "online" or plan.needs_index or plan.message == _NOT_LISTED for plan in plans.values()):
            raise NoOnlineIndex()

    results: list[UpdateResult] = []
    for name in names:
        plan, state = plans[name], states.get(name)
        recorded = (
            0 if state is None or _from_other_catalog(state, base_url, index is not None) else state.recorded_revision
        )
        if plan.source is None:
            installed, available = plan.older_only or (None, None)
            results.append(
                UpdateResult(
                    name, plan.outcome, plan.message, installed_revision=installed, available_revision=available
                )
            )
            continue
        try:
            # The shipped file stands in for an online one that fails; when it is older than the file was, that needs
            # the opt-in.
            fallback = shipped_fallback and plan.source == "online" and state is not None
            result = _apply_file(
                name, state, plan.source, entry_of(name), folder, bundled_dir, base_url, official, live_catalog,
                logger, invoke_version, has_credentials, fallback, recorded, name == allow_older,
            )  # fmt: skip
        except Exception as exc:  # one file must never stop the others
            logger.warning("External models catalog: not applying %s: %s: %s", name, type(exc).__name__, exc)
            result = UpdateResult(name, "failed", f"unexpected {type(exc).__name__}")
        if result.outcome in ("updated", "added") and result.revision is not None and result.revision < recorded:
            result = replace(
                result,
                message=f"{result.message}; older than revision {recorded}, which was installed",
                replaced_revision=recorded,
            )
        results.append(result)
    return results


def _apply_file(
    name: str,
    state: CatalogFileState | None,
    source: UpdateSource,
    entry: OnlineFile | None,
    folder: Path,
    bundled_dir: Path,
    base_url: str,
    official: dict[str, str],
    live_catalog: ExternalCatalog,
    logger: Logger,
    invoke_version: str,
    has_credentials: Callable[[str], bool] | None,
    shipped_fallback: bool = False,
    recorded: int = 0,
    allow_older: bool = False,
) -> UpdateResult:
    added = state is None or state.kind == "official_removed"
    outcome: Literal["updated", "added"] = "added" if added else "updated"
    note = ""
    try:
        if source == "bundled":
            return _install_shipped(name, state, folder, bundled_dir, logger, outcome)
        assert entry is not None
        try:
            data = fetch_file(base_url, entry)
            provider_id = validate_online_file(
                data,
                entry,
                official,
                live_catalog,
                logger,
                invoke_version,
                taken_providers=_provider_ids_in_folder(folder) if state is None else None,
                has_credentials=has_credentials if state is None else None,
            )
        except (CatalogFetchError, OnlineFileInvalid) as exc:
            if not shipped_fallback:
                raise
            # A restore does not need the network: the shipped file is installed as before the online catalog existed.
            logger.warning("External models catalog: restoring %s from the shipped file: %s", name, exc)
            shipped = (state.bundled_revision if state is not None else None) or 0
            if shipped < recorded and not allow_older:
                return UpdateResult(
                    name,
                    "failed",
                    f"the online version could not be used ({exc}); only revision {shipped}, shipped with Invoke, "
                    f"is left, and it is older than the installed revision {recorded}",
                    installed_revision=recorded,
                    available_revision=shipped,
                )
            result = _install_shipped(name, state, folder, bundled_dir, logger, outcome)
            return replace(result, message=f"{result.message} (the online version could not be used: {exc})")
        try:
            install_official_file(
                folder,
                name,
                data,
                expected_sha256=state.sha256 if state is not None else None,
                revision=entry.revision,
                online_provider=provider_id if not (bundled_dir / name).is_file() else None,
                catalog_url=base_url,
                logger=logger,
            )
        except ManifestNotWritten as exc:
            note = f"; written, but the manifest could not be updated ({exc.strerror}): it is recorded when the folder is next synced"
        official[name] = provider_id
        return UpdateResult(name, outcome, f"revision {entry.revision}{note}", entry.revision)
    except (CatalogFetchError, OnlineFileInvalid) as exc:
        logger.warning("External models catalog: not applying %s: %s", name, exc)
        return UpdateResult(name, "failed", str(exc))
    except CatalogFileChanged as exc:
        logger.warning("External models catalog: %s was changed while the update ran; left alone", name)
        message = (
            "the file cannot be read, so it is not replaced"
            if exc.unreadable
            else f"a file named {exc.existing} appeared in the folder"
            if exc.existing
            else "changed while the update ran"
        )
        return UpdateResult(name, "skipped", f"{message}; left alone")
    except ManifestUnreadable as exc:
        logger.warning("External models catalog: not applying %s: %s", name, exc.strerror)
        return UpdateResult(name, "failed", f"{exc.strerror}; nothing was changed (close any program that has it open)")
    except OSError as exc:
        logger.warning("External models catalog: cannot write %s: %s", name, exc)
        return UpdateResult(
            name, "failed", f"cannot write the file: {exc.strerror or exc} (close any program that has it open)"
        )


def _install_shipped(
    name: str,
    state: CatalogFileState | None,
    folder: Path,
    bundled_dir: Path,
    logger: Logger,
    outcome: Literal["updated", "added"],
) -> UpdateResult:
    """Write the shipped file of that name, as the state decided on it was read."""
    revision = (state.bundled_revision if state is not None else None) or 0
    note = ""
    try:
        restore_official_file(
            bundled_dir, folder, name, logger, expected_sha256=state.sha256 if state is not None else None
        )
    except ManifestNotWritten as exc:
        note = f"; written, but the manifest could not be updated ({exc.strerror}): it is recorded when the folder is next synced"
    return UpdateResult(name, outcome, f"revision {revision}, shipped with Invoke{note}", revision)


def restore_catalog_file(
    folder: Path,
    bundled_dir: Path,
    base_url: str,
    logger: Logger,
    live_catalog: ExternalCatalog,
    name: str,
    invoke_version: str = __version__,
    has_credentials: Callable[[str], bool] | None = None,
    allow_older: bool = False,
) -> UpdateResult:
    """Bring back a shipped file the admin deleted, or overwrite one the admin edited or that cannot be loaded, from the
    newest source at hand. It is the update of that one file with an explicit overwrite, so it follows the same rules,
    except that the shipped file stands in for an online version that cannot be used (offline, a stale index, refused
    by validation) when it is not older than the file was.

    Without `allow_older` it never installs an older revision than the file was at. With it, when only the file this
    Invoke ships is usable and it is older, that one is installed, and the result names both revisions.

    Raises `KeyError` when Invoke ships no file of that name, `OlderRevisionOnly` when only an older revision is usable
    and `allow_older` is not set, and what `apply_catalog_updates` raises (`NoOnlineIndex`: the available version is
    older than the file was and there is no online index to compare it with; check the online catalog first)."""
    if name not in bundled_files(bundled_dir):
        raise KeyError(name)
    [result] = apply_catalog_updates(
        folder,
        bundled_dir,
        base_url,
        logger,
        live_catalog,
        [name],
        [name],
        invoke_version,
        has_credentials,
        True,
        name if allow_older else None,
    )
    if result.installed_revision is not None and result.available_revision is not None:
        raise OlderRevisionOnly(name, result.installed_revision, result.available_revision, result.message)
    return result
