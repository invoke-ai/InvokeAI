from abc import ABC, abstractmethod
from typing import Optional

from invokeai.app.services.board_access.board_access_common import BoardViewer, MemberRole
from invokeai.app.services.board_records.board_records_common import BoardChanges, BoardRecordOrderBy
from invokeai.app.services.boards.boards_common import BoardDTO, BoardMemberDTO, BoardMembersDTO
from invokeai.app.services.shared.pagination import OffsetPaginatedResults, SQLiteDirection


class BoardServiceABC(ABC):
    """High-level service for board management."""

    @abstractmethod
    def create(
        self,
        board_name: str,
        user_id: str,
        project_id: Optional[str] = None,
        *,
        viewer: BoardViewer,
    ) -> BoardDTO:
        """Creates a board for a specific user, in one of their projects or in the Library, described to the
        viewer (their role, allowed actions, the owner's name)."""
        pass

    @abstractmethod
    def get_dto(
        self,
        board_id: str,
        viewer: BoardViewer,
    ) -> BoardDTO:
        """Gets a board, described to the viewer."""
        pass

    @abstractmethod
    def update(
        self,
        board_id: str,
        changes: BoardChanges,
        viewer: BoardViewer,
    ) -> BoardDTO:
        """Updates a board as the viewer, deciding under the board's lock whether they may (see
        `BoardRecordStorageBase.update`), and returns it described to them. A change of general access announces
        `board_access_changed` to everyone."""
        pass

    @abstractmethod
    def get_members(self, board_id: str, viewer: BoardViewer) -> BoardMembersDTO:
        """The board's owner and members, described to a viewer who may read the board: emails only to those who
        may manage its members, and on the viewer's own entry, never for who granted a role."""
        pass

    @abstractmethod
    def set_member(self, board_id: str, user_id: str, role: MemberRole, viewer: BoardViewer) -> BoardMemberDTO:
        """Shares the board with the account, or changes its role, as the viewer (see
        `BoardRecordStorageBase.set_member`), and announces `board_access_changed`."""
        pass

    @abstractmethod
    def remove_member(self, board_id: str, user_id: str, viewer: BoardViewer) -> None:
        """Removes the account from the board's members, as the viewer (see `BoardRecordStorageBase.remove_member`),
        announcing `board_access_changed` when it was one."""
        pass

    @abstractmethod
    def transfer(self, board_id: str, user_id: str, viewer: BoardViewer) -> BoardDTO:
        """Hands the board to the account, as the viewer (see `BoardRecordStorageBase.transfer`), announces
        `board_access_changed`, and returns the board as the viewer now sees it."""
        pass

    @abstractmethod
    def delete_if_unclaimed(
        self,
        board_id: str,
        viewer: BoardViewer,
    ) -> bool:
        """Delete a board unless it is a project's inbox, when the viewer may, deciding both under the board's lock
        (see `BoardRecordStorageBase.delete_if_unclaimed`). Returns whether it was deleted.

        The only deletion there is. An unconditional `delete` used to sit beside this one with no
        callers, which made "a project's board cannot be deleted out from under it" true by
        coincidence rather than by construction — the next caller to reach for the obvious name
        would have silently given it up.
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
    ) -> OffsetPaginatedResults[BoardDTO]:
        """Gets many boards for a specific user, including shared boards. Admin users see all boards."""
        pass

    @abstractmethod
    def get_all(
        self,
        user_id: str,
        is_admin: bool,
        order_by: BoardRecordOrderBy,
        direction: SQLiteDirection,
        include_archived: bool = False,
    ) -> list[BoardDTO]:
        """Gets all boards for a specific user, including shared boards. Admin users see all boards."""
        pass
