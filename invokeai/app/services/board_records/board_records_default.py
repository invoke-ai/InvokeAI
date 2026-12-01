from typing import Optional

from invokeai.app.services.board_access.board_access_common import (
    BoardAccess,
    BoardAction,
    BoardRole,
    BoardViewer,
    MemberRole,
    access_from_facts,
)
from invokeai.app.services.board_records.board_records_base import BoardRecordStorageBase
from invokeai.app.services.board_records.board_records_common import (
    BoardChanges,
    BoardMemberIsOwnerException,
    BoardMemberRecord,
    BoardMemberUserInactiveException,
    BoardMemberUserNotFoundException,
    BoardRecord,
    BoardRecordInboxException,
    BoardRecordNotFoundException,
    BoardRecordOrderBy,
    BoardRecordProjectNotFoundException,
    BoardRecordSaveException,
)
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.types import now_text
from invokeai.app.services.shared.pagination import OffsetPaginatedResults, SQLiteDirection
from invokeai.app.services.users.users_common import SYSTEM_USER_ID
from invokeai.app.util.misc import uuid_string


def _lock(q: Queries, board_id: str) -> tuple[str, str]:
    """Locks the board's row: its owner and general access. Raises `BoardRecordNotFoundException` when it is gone."""
    locked = q.boards.lock(board_id)
    if locked is None:
        raise BoardRecordNotFoundException
    return locked


def _require(q: Queries, board_id: str, actor: BoardViewer, actions: list[BoardAction]) -> BoardAccess:
    """The actor's access under the board's lock, when it allows the actions; raises `BoardAccessDeniedError`
    otherwise. Routers check access before calling, but outside the transaction: deciding again here keeps a
    concurrent transfer or member change from letting a caller act on a role they have just lost. What a project's
    inbox refuses is left to the caller."""
    facts = q.boards.access_facts(board_id, actor.user_id)
    assert facts is not None
    access = access_from_facts(facts, actor.user_id, actor.is_admin)
    access.require(board_id, actions, inbox_left_to_storage=True)
    return access


def _require_target(q: Queries, user_id: str, owner_id: str) -> None:
    """Raises unless the account may be given a role on the board, or the board itself."""
    is_active = q.users.is_active(user_id) if user_id != SYSTEM_USER_ID else None
    if is_active is None:
        raise BoardMemberUserNotFoundException
    if user_id == owner_id:
        raise BoardMemberIsOwnerException
    if not is_active:
        raise BoardMemberUserInactiveException


class BoardRecordStorage(BoardRecordStorageBase):
    def __init__(self, database: Database) -> None:
        super().__init__()
        self._queries = database.queries

    def delete_if_unclaimed(self, board_id: str, actor: BoardViewer) -> bool:
        def apply(q: Queries) -> bool:
            if q.boards.lock(board_id) is None:
                return False
            _require(q, board_id, actor, [BoardAction.Delete])
            return q.boards.delete_if_unclaimed(board_id)

        return self._queries.run(apply)

    def get_inbox_board_ids(self, board_ids: list[str]) -> set[str]:
        if not board_ids:
            return set()
        # The caller is a board *listing*: an admin's `GET /boards/?all=true` passes every board on the install.
        return set(self._queries.boards.project_ids(board_ids))

    def get_with_inbox_project(self, board_id: str) -> tuple[BoardRecord, Optional[str]]:
        """The board and the project that claims it, in one query: `get_dto` needs both, for every board the
        API returns."""
        found = self._queries.boards.get_with_inbox_project(board_id)
        if found is None:
            raise BoardRecordNotFoundException
        return found

    def save(
        self,
        board_name: str,
        user_id: str,
        project_id: Optional[str] = None,
    ) -> BoardRecord:
        board_id = uuid_string()

        def insert(q: Queries) -> Optional[BoardRecord]:
            if project_id is not None and q.projects.lock(user_id, project_id) is None:
                raise BoardRecordProjectNotFoundException
            q.boards.insert(board_id=board_id, board_name=board_name, user_id=user_id, project_id=project_id)
            return q.boards.get(board_id)

        board = self._queries.run(insert)
        if board is None:
            raise BoardRecordSaveException
        return board

    def get(
        self,
        board_id: str,
    ) -> BoardRecord:
        # A database error is deliberately NOT translated into BoardRecordNotFoundException.
        # Translating it made the exception mean "no such board, OR the database is
        # locked/corrupt/unreadable", and callers cannot tell those apart: the batch routes
        # decide board write access off this read once per name, and a not-found answer there is
        # a benign skip. A disk error would therefore drop names out of the response silently,
        # reported neither as moved nor as failed. Mirrors ImageRecordStorage.get.
        board = self._queries.boards.get(board_id)
        if board is None:
            raise BoardRecordNotFoundException
        return board

    def update(self, board_id: str, changes: BoardChanges, actor: BoardViewer) -> tuple[BoardRecord, bool]:
        def apply(q: Queries) -> tuple[Optional[BoardRecord], bool]:
            # A destination project is locked before its board, as in project deletion. A move or
            # creation cannot land in a project whose deletion has already committed.
            destination_exists = True
            current = None
            if changes.moves_board and changes.project_id is not None:
                current = q.boards.get(board_id)
                if current is None:
                    raise BoardRecordNotFoundException
                destination_exists = q.projects.lock(current.user_id, changes.project_id) is not None
            owner_id, previous_general_access = _lock(q, board_id)
            _require(q, board_id, actor, changes.required_actions())
            # A transfer committed meanwhile: the project locked above was the previous owner's.
            if current is not None and current.user_id != owner_id:
                destination_exists = False
            found = q.boards.get_with_inbox_project(board_id)
            assert found is not None
            current, inbox_project = found
            if inbox_project is not None and (
                changes.board_name is not None
                or changes.archived is not None
                or changes.general_access is not None
                or changes.moves_board
            ):
                raise BoardRecordInboxException
            if not destination_exists:
                raise BoardRecordProjectNotFoundException
            if not q.boards.update(board_id, changes):
                raise BoardRecordInboxException
            general_access_changed = (
                changes.general_access is not None and changes.general_access.value != previous_general_access
            )
            return q.boards.get(board_id), general_access_changed

        board, general_access_changed = self._queries.run(apply)
        if board is None:
            raise BoardRecordNotFoundException
        return board, general_access_changed

    def get_many(
        self,
        user_id: str,
        is_admin: bool,
        order_by: BoardRecordOrderBy,
        direction: SQLiteDirection,
        offset: int = 0,
        limit: int = 10,
        include_archived: bool = False,
    ) -> OffsetPaginatedResults[BoardRecord]:
        # Admins see every board; other users their own, those shared with them, and shared or public ones.
        boards, total = self._queries.boards.page(
            user_id=user_id,
            is_admin=is_admin,
            order_by=order_by,
            direction=direction,
            offset=offset,
            limit=limit,
            include_archived=include_archived,
        )
        return OffsetPaginatedResults[BoardRecord](items=boards, offset=offset, limit=limit, total=total)

    def get_all(
        self,
        user_id: str,
        is_admin: bool,
        order_by: BoardRecordOrderBy,
        direction: SQLiteDirection,
        include_archived: bool = False,
    ) -> list[BoardRecord]:
        return self._queries.boards.all(
            user_id=user_id,
            is_admin=is_admin,
            order_by=order_by,
            direction=direction,
            include_archived=include_archived,
        )

    def get_members(self, board_id: str) -> list[BoardMemberRecord]:
        return self._queries.boards.members(board_id)

    def set_member(self, board_id: str, user_id: str, role: MemberRole, actor: BoardViewer) -> BoardMemberRecord:
        def apply(q: Queries) -> tuple[str, Optional[str], str]:
            owner_id, _ = _lock(q, board_id)
            if _require(q, board_id, actor, [BoardAction.ManageMembers]).is_inbox:
                raise BoardRecordInboxException
            _require_target(q, user_id, owner_id)
            current = q.boards.member(board_id, user_id)
            if current is not None and current[0] == role.value:
                return current
            granted_at = now_text()
            write = q.boards.insert_member if current is None else q.boards.set_member_role
            write(board_id, user_id, role=role.value, granted_by=actor.user_id, granted_at=granted_at)
            return role.value, actor.user_id, granted_at

        role_value, granted_by, granted_at = self._queries.run(apply)
        return BoardMemberRecord(
            user_id=user_id, role=MemberRole(role_value), granted_by=granted_by, granted_at=granted_at
        )

    def remove_member(self, board_id: str, user_id: str, actor: BoardViewer) -> bool:
        def apply(q: Queries) -> bool:
            _lock(q, board_id)
            # Anyone may leave a board, whether or not they can still read it, so that leaving twice is harmless.
            if user_id != actor.user_id:
                _require(q, board_id, actor, [BoardAction.ManageMembers])
            return q.boards.delete_member(board_id, user_id)

        return self._queries.run(apply)

    def transfer(self, board_id: str, user_id: str, actor: BoardViewer) -> str:
        def apply(q: Queries) -> str:
            previous_owner_id, _ = _lock(q, board_id)
            if _require(q, board_id, actor, [BoardAction.Transfer]).is_inbox:
                raise BoardRecordInboxException
            _require_target(q, user_id, previous_owner_id)
            q.boards.transfer(board_id, user_id)
            q.boards.delete_member(board_id, user_id)
            # `boards.user_id` has no foreign key, so the previous owner's account may be gone. `system` cannot sign
            # in, so it is never made a member either.
            if previous_owner_id != SYSTEM_USER_ID and q.users.is_active(previous_owner_id) is not None:
                q.boards.insert_member(
                    board_id,
                    previous_owner_id,
                    role=BoardRole.Editor.value,
                    granted_by=actor.user_id,
                    granted_at=now_text(),
                )
            return previous_owner_id

        return self._queries.run(apply)
