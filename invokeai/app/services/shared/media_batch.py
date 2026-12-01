"""Batch operations on media, shared by the image and video services.

Every batch here follows the same outcome rules:

- Names are deduplicated, keeping request order.
- Every distinct name lands in exactly one of ``done``, ``vanished`` or ``failed``, and each list keeps request order.
- A name with no record when the service reaches it is ``vanished``: a skip, never an error.
- No per-name problem raises; it is classified instead.

Batch delete stages files before deleting records, so a record never outlives its files and a failed record delete
restores them. It works in units of ``DELETE_UNIT_SIZE`` names, each under the kind's deletion lock and in one record
transaction, so a huge batch neither holds the lock for minutes nor needs one unbounded transaction:

- A name whose record or files cannot be read or staged is ``failed``; its record and files stay untouched.
- A failed record transaction restores the unit's files and fails the unit's staged names; later units still run.
- A name another process deleted after this batch read it is ``done``: the postcondition holds, and its board is
  reported as read before the delete.
"""

from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Optional

DELETE_UNIT_SIZE = 100


@dataclass(frozen=True)
class MediaBatchOutcome:
    done: list[str]
    """The operation holds for the name."""
    vanished: list[str]
    """No record when the service reached the name."""
    failed: list[str]
    """The record is still there and the operation did not complete: a delete left record and files in place; an
    update may already have been written before a later step failed."""
    affected_boards: list[str]
    """The board of each done name, ``"none"`` for uncategorized, each listed once."""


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


@dataclass(frozen=True)
class StagedDeleteAdapter:
    """One media kind's stores, as `delete_by_names` uses them."""

    kind: str
    not_found: type[Exception]
    lock: Callable[[], AbstractContextManager[Any]]
    read: Callable[[str], tuple[str, Optional[str]]]
    """The name's subfolder and board id; raises ``not_found`` when it has no record."""
    stage: Callable[[str, str], object]
    delete_records: Callable[[list[str]], None]
    rollback: Callable[[object], None]
    commit: Callable[[object], None]
    notify_deleted: Callable[[str], None]
    log_error: Callable[[str], None]


def delete_by_names(names: Iterable[str], adapter: StagedDeleteAdapter) -> MediaBatchOutcome:
    """Delete each name's record and files, unit by unit (see the module docstring)."""
    unique = list(dict.fromkeys(names))
    status: dict[str, str] = {}
    boards: dict[str, str] = {}
    for start in range(0, len(unique), DELETE_UNIT_SIZE):
        with adapter.lock():
            _delete_unit(unique[start : start + DELETE_UNIT_SIZE], adapter, status, boards)
    done = [name for name in unique if status[name] == "done"]
    return MediaBatchOutcome(
        done=done,
        vanished=[name for name in unique if status[name] == "vanished"],
        failed=[name for name in unique if status[name] == "failed"],
        affected_boards=list(dict.fromkeys(boards[name] for name in done)),
    )


def _delete_unit(unit: list[str], adapter: StagedDeleteAdapter, status: dict[str, str], boards: dict[str, str]) -> None:
    staged: list[tuple[str, object]] = []
    for name in unit:
        try:
            subfolder, board_id = adapter.read(name)
        except adapter.not_found:
            status[name] = "vanished"
            continue
        except Exception as error:
            status[name] = "failed"
            adapter.log_error(f"Failed to read {adapter.kind} record {name}; keeping it: {error}")
            continue
        try:
            token = adapter.stage(name, subfolder)
        except Exception as error:
            status[name] = "failed"
            adapter.log_error(f"Failed to delete {adapter.kind} file {name}; keeping record: {error}")
            continue
        staged.append((name, token))
        boards[name] = board_id or "none"

    if not staged:
        return
    try:
        adapter.delete_records([name for name, _ in staged])
    except Exception as error:
        adapter.log_error(f"Failed to delete {len(staged)} {adapter.kind} records; restoring their files: {error}")
        for name, token in staged:
            status[name] = "failed"
            try:
                adapter.rollback(token)
            except Exception as rollback_error:
                adapter.log_error(f"Failed to restore staged {adapter.kind} files for {name}: {rollback_error}")
        return

    for name, _ in staged:
        status[name] = "done"
    for _, token in staged:
        try:
            adapter.commit(token)
        except Exception as cleanup_error:
            adapter.log_error(f"Failed to purge staged {adapter.kind} files: {cleanup_error}")
    for name, _ in staged:
        try:
            adapter.notify_deleted(name)
        except Exception as listener_error:
            adapter.log_error(f"A deletion listener failed for {adapter.kind} {name}: {listener_error}")
