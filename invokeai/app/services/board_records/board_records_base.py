from abc import ABC, abstractmethod
from typing import Optional

from invokeai.app.services.board_access.board_access_common import BoardViewer, MemberRole
from invokeai.app.services.board_records.board_records_common import (
    BoardChanges,
    BoardMemberRecord,
    BoardRecord,
    BoardRecordOrderBy,
)
from invokeai.app.services.shared.pagination import OffsetPaginatedResults, SQLiteDirection


class BoardRecordStorageBase(ABC):
    """Low-level service responsible for interfacing with the board record store."""

    @abstractmethod
    def delete_if_unclaimed(self, board_id: str, actor: BoardViewer) -> bool:
        """Delete a board unless it is a project's inbox, when the actor may delete it. Returns whether it was
        deleted.

        The board is locked first and the decision made in the same transaction as the delete, whose check and
        delete are one statement, so that a project claiming the board concurrently either commits first and this
        returns False, or loses and finds the board already gone. Callers must not destroy the board's media until
        this has returned True.

        Raises:
            BoardAccessDeniedError: The actor may not delete the board (for `Read` when they may not read it).
        """
        pass

    @abstractmethod
    def get_inbox_board_ids(self, board_ids: list[str]) -> set[str]:
        """Which of these boards are some project's inbox.

        Bulk because board listings would otherwise issue one lookup per row; chunked internally,
        because a listing can name every board on the install and the query is parameterized per id.
        """
        pass

    @abstractmethod
    def get_with_inbox_project(self, board_id: str) -> tuple[BoardRecord, Optional[str]]:
        """The board record and the id of the project whose inbox it is, if any, in one query."""
        pass

    @abstractmethod
    def save(
        self,
        board_name: str,
        user_id: str,
        project_id: Optional[str] = None,
    ) -> BoardRecord:
        """Saves a board record for a specific user, in one of their projects or in the Library.

        Raises:
            BoardRecordProjectNotFoundException: `project_id` is not one of the user's projects.
        """
        pass

    @abstractmethod
    def get(
        self,
        board_id: str,
    ) -> BoardRecord:
        """Gets a board record."""
        pass

    @abstractmethod
    def update(self, board_id: str, changes: BoardChanges, actor: BoardViewer) -> tuple[BoardRecord, bool]:
        """Updates a board record, deciding every rule in one transaction under the board's lock, the actor's right
        to make the changes among them. Returns the record and whether its general access changed.

        Raises:
            BoardAccessDeniedError: The actor may not make the changes (for `Read` when they may not read it).
            BoardRecordInboxException: The board is a project's inbox and the changes rename,
                archive, change the general access of or move it. Only the cover may change through here.
            BoardRecordProjectNotFoundException: The destination is not one of the owner's projects.
        """
        pass

    @abstractmethod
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
        """Gets many board records for a specific user, including shared boards. Admin users see all boards."""
        pass

    @abstractmethod
    def get_all(
        self,
        user_id: str,
        is_admin: bool,
        order_by: BoardRecordOrderBy,
        direction: SQLiteDirection,
        include_archived: bool = False,
    ) -> list[BoardRecord]:
        """Gets all board records for a specific user, including shared boards. Admin users see all boards."""
        pass

    @abstractmethod
    def get_members(self, board_id: str) -> list[BoardMemberRecord]:
        """The accounts the board is shared with, ordered by when they were granted their role, then by id."""
        pass

    @abstractmethod
    def set_member(self, board_id: str, user_id: str, role: MemberRole, actor: BoardViewer) -> BoardMemberRecord:
        """Shares the board with the account, or changes its role, deciding every rule in one transaction after
        locking the board. A grant of the role the account already has changes nothing.

        Raises:
            BoardRecordNotFoundException: There is no such board.
            BoardAccessDeniedError: The actor may not manage the board's members (for `Read` when they may not read it).
            BoardRecordInboxException: The board is a project's inbox.
            BoardMemberUserNotFoundException: There is no such account, or it is `system`.
            BoardMemberIsOwnerException: The account owns the board.
            BoardMemberUserInactiveException: The account is deactivated.
        """
        pass

    @abstractmethod
    def remove_member(self, board_id: str, user_id: str, actor: BoardViewer) -> bool:
        """Removes the account from the board's members, in one transaction after locking the board; whether it was
        one. The actor may remove anyone when they manage the board's members, and always themselves.

        Raises:
            BoardRecordNotFoundException: There is no such board.
            BoardAccessDeniedError: The actor may not remove the account (for `Read` when they may not read it).
        """
        pass

    @abstractmethod
    def transfer(self, board_id: str, user_id: str, actor: BoardViewer) -> str:
        """Hands the board to the account in one transaction, returning the previous owner's id. The board moves to
        the Library, the new owner's membership ends, and the previous owner, when their account still exists,
        stays on as an editor. Its media and general access are unchanged.

        Raises:
            BoardRecordNotFoundException: There is no such board.
            BoardAccessDeniedError: The actor may not transfer the board (for `Read` when they may not read it).
            BoardRecordInboxException: The board is a project's inbox.
            BoardMemberUserNotFoundException: There is no such account, or it is `system`.
            BoardMemberIsOwnerException: The account already owns the board.
            BoardMemberUserInactiveException: The account is deactivated.
        """
        pass
