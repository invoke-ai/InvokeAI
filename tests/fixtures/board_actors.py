"""Who a test acts as when it changes a board through the board storage, which decides every write for an actor."""

from invokeai.app.services.board_access.board_access_common import BoardViewer

AS_ADMIN = BoardViewer(user_id="test-admin", is_admin=True)
"""For seeding: an admin may make any change the storage allows anyone to make."""


def as_owner(user_id: str) -> BoardViewer:
    """The board's owner, for tests about what an owner may do."""
    return BoardViewer(user_id=user_id, is_admin=False)
