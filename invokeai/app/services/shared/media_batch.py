"""Batch operations on media, shared by the image and video services.

Every batch here follows the same outcome rules:

- Names are deduplicated, keeping request order.
- Every distinct name lands in exactly one of ``done``, ``vanished`` or ``failed``, and each list keeps request order.
- A name with no record when the service reaches it is ``vanished``: a skip, never an error.
- No per-name problem raises; it is classified instead.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class MediaBatchOutcome:
    done: list[str]
    """The operation holds for the name."""
    vanished: list[str]
    """No record when the service reached the name."""
    failed: list[str]
    """The record is still there and the operation did not apply."""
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
