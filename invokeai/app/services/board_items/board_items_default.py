"""Which images and videos are on which board: who may change that, and the change itself.

Every name is decided and written in one transaction of its own, so the item and the board that were checked are
the ones written to, whatever other requests do meanwhile. Reads that decide nothing go to `board_image_records`
and `board_video_records`.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Optional

from invokeai.app.services.board_access.board_access_common import (
    BoardAccessDeniedError,
    BoardAction,
    BoardViewer,
    ItemAccessDeniedError,
    ItemAction,
)
from invokeai.app.services.board_access.board_access_default import BoardAccessService
from invokeai.app.services.board_records.board_records_common import BoardRecordNotFoundException
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.media_references import MediaKind


@dataclass(frozen=True)
class BoardItemsOutcome:
    """What became of each name. Every distinct name is in exactly one of `done`, `vanished`, `failed` and
    `refused`, each in request order."""

    done: list[str]
    """The item is where it was asked to be."""
    vanished: list[str]
    """There is no such item."""
    failed: dict[str, Exception]
    """The storage error that left the name undecided or unwritten."""
    refused: dict[str, Exception]
    """Why the caller may not: `BoardRecordNotFoundException` or `BoardAccessDeniedError` for the destination
    board, `ItemAccessDeniedError` for the item."""
    affected_boards: list[str]
    """The boards each done name is now on or has left, ``"none"`` for uncategorized, each listed once."""


class BoardItemsService:
    def __init__(self, database: Database, board_access: BoardAccessService) -> None:
        self._database = database
        self._board_access = board_access

    def add(
        self,
        kind: MediaKind,
        names: Iterable[str],
        board_id: str,
        viewer: BoardViewer,
        *,
        check_only: bool = False,
    ) -> BoardItemsOutcome:
        """Puts each item on the board, taking it off the board it was on. The caller must be allowed to add to the
        board and must own the item (or be an admin), whatever their role on the board: adding someone else's item
        to a board they manage would let them remove and star it there.

        With `check_only` nothing is written: the outcome says what would be refused.
        """

        def add_one(q: Queries, name: str) -> Optional[list[str]]:
            items, memberships = (q.images, q.board_images) if kind == "image" else (q.videos, q.board_videos)
            exists, owner_id = items.lock(name)
            q.boards.lock(board_id)
            access = self._board_access.get(board_id, viewer.user_id, viewer.is_admin, q=q)
            for action in (BoardAction.Read, BoardAction.AddMedia):
                if not access.allows(action):
                    raise BoardAccessDeniedError(board_id, action)
            # A missing item has no owner, so only an admin learns that it is missing.
            self._board_access.require_item(
                name,
                board_id=None,
                user_id=viewer.user_id,
                is_admin=viewer.is_admin,
                is_owner=owner_id == viewer.user_id,
                action=ItemAction.Edit,
                q=q,
            )
            if not exists:
                return None
            old_board_id = memberships.board_of(name) or "none"
            if not check_only:
                memberships.add(board_id, name)
            return [board_id, old_board_id]

        return self._each(names, add_one)

    def remove(
        self, kind: MediaKind, names: Iterable[str], viewer: BoardViewer, *, check_only: bool = False
    ) -> BoardItemsOutcome:
        """Takes each item off the board it is on. The item's owner and admins may, and whoever manages the items of
        that board. An item on no board is done already; for an image any caller is told so.

        With `check_only` nothing is written: the outcome says what would be refused.
        """

        def remove_one(q: Queries, name: str) -> Optional[list[str]]:
            items, memberships = (q.images, q.board_images) if kind == "image" else (q.videos, q.board_videos)
            exists, owner_id = items.lock(name)
            if not exists:
                return None
            board_id = memberships.board_of(name)
            is_owner = owner_id == viewer.user_id
            # Only a right that comes from the board needs its lock. A board that is gone once the lock is granted
            # was deleted meanwhile, which took the item off it.
            if board_id is not None and not (is_owner or viewer.is_admin) and q.boards.lock(board_id) is None:
                board_id = None
            # An image on no board answers any caller as removed, a video only one who may remove it.
            if board_id is None and kind == "image":
                return ["none"]
            self._board_access.require_item(
                name,
                board_id=board_id,
                user_id=viewer.user_id,
                is_admin=viewer.is_admin,
                is_owner=is_owner,
                action=ItemAction.RemoveFromBoard,
                q=q,
            )
            if board_id is None:
                return ["none"]
            if not check_only:
                memberships.remove(name, board_id)
            return ["none", board_id]

        return self._each(names, remove_one)

    def _each(self, names: Iterable[str], work: Callable[[Queries, str], Optional[list[str]]]) -> BoardItemsOutcome:
        """Runs `work` for each name in a transaction of its own, which a lost race repeats. It returns the boards
        the name affected, or None when there is no such item."""
        done: list[str] = []
        vanished: list[str] = []
        failed: dict[str, Exception] = {}
        refused: dict[str, Exception] = {}
        affected: dict[str, None] = {}
        for name in dict.fromkeys(names):
            try:
                boards = self._database.queries.run(lambda q, name=name: work(q, name))
            except (BoardRecordNotFoundException, BoardAccessDeniedError, ItemAccessDeniedError) as error:
                refused[name] = error
                continue
            except Exception as error:
                failed[name] = error
                continue
            if boards is None:
                vanished.append(name)
                continue
            done.append(name)
            affected.update(dict.fromkeys(boards))
        return BoardItemsOutcome(
            done=done, vanished=vanished, failed=failed, refused=refused, affected_boards=list(affected)
        )
