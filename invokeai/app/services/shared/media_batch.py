"""Batch operations on media, shared by the image and video services.

Every batch here follows the same outcome rules:

- Names are deduplicated, keeping request order.
- Every distinct name lands in exactly one of ``done``, ``vanished``, ``failed`` or ``starred_skipped``, and each list
  keeps request order.
- A name with no record when the service reaches it is ``vanished``: a skip, never an error.
- No per-name problem raises; it is classified instead.

Batch delete writes one durable purge journal per unit of ``DELETE_UNIT_SIZE`` names. Each unit holds the kind's
deletion lock across the journal, one record transaction, and the purge. Files stay in place until the records
are gone:

- A name whose record or file paths cannot be read is ``failed``; its record and files stay untouched.
- A failed journal write or record transaction fails the unit's prepared names; later units still run.
- When a record transaction may have committed despite an error, startup recovery resolves its journal.
- A failed purge leaves the unit's journal for startup recovery. Its names are ``done`` because their records are gone.
- A name another process deleted after this batch read it is ``done``: the postcondition holds, and its board is
  reported as read before the delete.
- With ``delete_starred=False``, the record transaction itself refuses starred rows, so a star that lands after the read
  still wins. Those names are ``starred_skipped``; only the files of removed records are purged.
"""

from collections.abc import Callable, Collection, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from invokeai.app.services.shared.database.errors import IntegrityViolation, TransientDatabaseError

# Image saves and subfolder moves share the delete lock. Bound the work they can wait behind while amortizing
# the cost of a durable journal and a record transaction.
DELETE_UNIT_SIZE = 16


@dataclass(frozen=True)
class MediaBatchOutcome:
    done: list[str]
    """The operation holds for the name."""
    vanished: list[str]
    """No record when the service reached the name."""
    failed: list[str]
    """The operation could not confirm success. A delete leaves files in place for surviving records or for
    recovery. An update may already have been written before a later step failed."""
    affected_boards: list[str]
    """The board of each done name, ``"none"`` for uncategorized, each listed once."""
    starred_skipped: list[str] = field(default_factory=list)
    """A delete that keeps starred media found the name starred and left its record and files in place."""


def update_by_names(
    names: Iterable[str],
    update: Callable[[str], Optional[str]],
    not_found: type[Exception],
) -> MediaBatchOutcome:
    """Apply ``update`` to each name; it returns the name's board id and raises ``not_found`` for a missing record."""
    done: list[str] = []
    vanished: list[str] = []
    failed: list[str] = []
    boards: dict[str, None] = {}
    for name in dict.fromkeys(names):
        try:
            board_id = update(name)
        except not_found:
            vanished.append(name)
            continue
        except Exception:
            failed.append(name)
            continue
        done.append(name)
        boards[board_id or "none"] = None
    return MediaBatchOutcome(done=done, vanished=vanished, failed=failed, affected_boards=list(boards))


class _CommitDelete(Protocol):
    def __call__(self, token: object, names: Optional[Collection[str]] = None, /) -> None:
        """Purges the journal's files; ``names`` narrows the purge to the records actually deleted."""
        ...


@dataclass(frozen=True)
class BatchDeleteAdapter:
    """One media kind's stores, as `delete_by_names` uses them."""

    kind: str
    not_found: type[Exception]
    lock: Callable[[], AbstractContextManager[Any]]
    read: Callable[[str], tuple[str, Optional[str]]]
    """Reads the name's subfolder and board id and validates its file paths; raises ``not_found`` for no record."""
    begin: Callable[[list[tuple[str, str]]], object]
    delete_records: Callable[[list[str]], None]
    delete_unstarred_records: Callable[[list[str]], list[str]]
    """Deletes the records that are not starred, checking the star in the same transaction; returns the kept names."""
    abandon: Callable[[object], None]
    commit: _CommitDelete
    notify_deleted: Callable[[str], None]
    log_error: Callable[[str], None]


def delete_by_names(
    names: Iterable[str], adapter: BatchDeleteAdapter, delete_starred: bool = True
) -> MediaBatchOutcome:
    """Delete each name's record and files, unit by unit (see the module docstring)."""
    unique = list(dict.fromkeys(names))
    status: dict[str, str] = {}
    boards: dict[str, str] = {}
    for start in range(0, len(unique), DELETE_UNIT_SIZE):
        with adapter.lock():
            _delete_unit(unique[start : start + DELETE_UNIT_SIZE], adapter, delete_starred, status, boards)
    done = [name for name in unique if status[name] == "done"]
    return MediaBatchOutcome(
        done=done,
        vanished=[name for name in unique if status[name] == "vanished"],
        failed=[name for name in unique if status[name] == "failed"],
        affected_boards=list(dict.fromkeys(boards[name] for name in done)),
        starred_skipped=[name for name in unique if status[name] == "starred_skipped"],
    )


def _delete_unit(
    unit: list[str], adapter: BatchDeleteAdapter, delete_starred: bool, status: dict[str, str], boards: dict[str, str]
) -> None:
    entries: list[tuple[str, str]] = []
    for name in unit:
        try:
            subfolder, board_id = adapter.read(name)
        except adapter.not_found:
            status[name] = "vanished"
            continue
        except Exception as error:
            status[name] = "failed"
            adapter.log_error(f"Failed to prepare {adapter.kind} {name} for deletion; keeping it: {error}")
            continue
        entries.append((name, subfolder))
        boards[name] = board_id or "none"

    if not entries:
        return
    names = [name for name, _ in entries]
    try:
        token = adapter.begin(entries)
    except Exception as error:
        status.update(dict.fromkeys(names, "failed"))
        adapter.log_error(f"Failed to journal {len(names)} {adapter.kind} deletions; keeping records: {error}")
        return
    kept: set[str] = set()
    try:
        if not delete_starred:
            kept = set(adapter.delete_unstarred_records(names))
        else:
            adapter.delete_records(names)
    except Exception as error:
        status.update(dict.fromkeys(names, "failed"))
        adapter.log_error(f"Failed to delete {len(names)} {adapter.kind} records; keeping files: {error}")
        # A lost connection can hide a successful commit. Only discard the journal after a known rollback.
        if isinstance(error, (IntegrityViolation, TransientDatabaseError)):
            try:
                adapter.abandon(token)
            except Exception as cleanup_error:
                adapter.log_error(f"Failed to discard the {adapter.kind} delete journal: {cleanup_error}")
        return

    deleted = [name for name in names if name not in kept]
    status.update(dict.fromkeys(deleted, "done"))
    status.update(dict.fromkeys(kept, "starred_skipped"))
    try:
        # The journal still lists the kept names, which is harmless: recovery skips every name whose record survives.
        if kept:
            adapter.commit(token, deleted)
        else:
            adapter.commit(token)
    except Exception as cleanup_error:
        adapter.log_error(f"Failed to purge deleted {adapter.kind} files: {cleanup_error}")

    for name in deleted:
        try:
            adapter.notify_deleted(name)
        except Exception as listener_error:
            adapter.log_error(f"A deletion listener failed for {adapter.kind} {name}: {listener_error}")
