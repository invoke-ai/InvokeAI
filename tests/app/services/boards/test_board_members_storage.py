"""Board members, ownership transfer and owner-rank writes, decided in one transaction, on every database backend."""

import pytest
from sqlalchemy import delete, insert, select

from invokeai.app.services.board_access.board_access_common import (
    BoardAccessDeniedError,
    BoardAction,
    BoardViewer,
    GeneralAccess,
    MemberRole,
)
from invokeai.app.services.board_records import board_records_default
from invokeai.app.services.board_records.board_records_common import BoardChanges
from invokeai.app.services.board_records.board_records_default import BoardRecordStorage
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.boards import board_images, board_members
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.projects import projects
from invokeai.app.services.shared.database.schema.users import users

OWNER, ADMIN, MEMBER, OTHER = "owner", "admin", "member", "other"
AS_OWNER = BoardViewer(user_id=OWNER, is_admin=False)
AS_ADMIN = BoardViewer(user_id=ADMIN, is_admin=True)
AS_OTHER = BoardViewer(user_id=OTHER, is_admin=False)


@pytest.fixture
def board_records(database: Database) -> BoardRecordStorage:
    with database.begin(write=True) as conn:
        conn.execute(
            insert(users),
            [
                {"user_id": user, "email": f"{user}@test.com", "password_hash": "-"}
                for user in (OWNER, ADMIN, MEMBER, OTHER)
            ],
        )
    return BoardRecordStorage(database)


def _members(database: Database, board_id: str) -> dict[str, tuple[str, str | None]]:
    with database.begin(write=False) as conn:
        rows = conn.execute(
            select(board_members.c.user_id, board_members.c.role, board_members.c.granted_by).where(
                board_members.c.board_id == board_id
            )
        ).all()
    return {user_id: (role, granted_by) for user_id, role, granted_by in rows}


def test_a_role_change_regrants_and_an_unchanged_role_leaves_the_grant(
    board_records: BoardRecordStorage, monkeypatch: pytest.MonkeyPatch
) -> None:
    board_id = board_records.save("Board", OWNER).board_id
    monkeypatch.setattr(board_records_default, "now_text", lambda: "2026-01-01 00:00:00.000")
    added = board_records.set_member(board_id, MEMBER, MemberRole.Viewer, AS_OWNER)

    monkeypatch.setattr(board_records_default, "now_text", lambda: "2026-02-01 00:00:00.000")
    changed = board_records.set_member(board_id, MEMBER, MemberRole.Editor, AS_ADMIN)

    monkeypatch.setattr(board_records_default, "now_text", lambda: "2026-03-01 00:00:00.000")
    unchanged = board_records.set_member(board_id, MEMBER, MemberRole.Editor, AS_OWNER)

    assert (added.role, added.granted_by, added.granted_at.isoformat()) == (
        MemberRole.Viewer,
        OWNER,
        "2026-01-01T00:00:00+00:00",
    )
    assert (changed.role, changed.granted_by, changed.granted_at.isoformat()) == (
        MemberRole.Editor,
        ADMIN,
        "2026-02-01T00:00:00+00:00",
    )
    assert unchanged == changed
    assert board_records.get_members(board_id) == [changed]


def test_members_are_listed_by_grant_time_then_account(board_records: BoardRecordStorage, database: Database) -> None:
    board_id = board_records.save("Board", OWNER).board_id
    with database.begin(write=True) as conn:
        conn.execute(
            insert(board_members),
            [
                {"board_id": board_id, "user_id": OTHER, "role": "viewer", "granted_at": "2026-01-02 00:00:00.000"},
                {"board_id": board_id, "user_id": MEMBER, "role": "editor", "granted_at": "2026-01-02 00:00:00.000"},
                {"board_id": board_id, "user_id": ADMIN, "role": "viewer", "granted_at": "2026-01-03 00:00:00.000"},
            ],
        )

    assert [member.user_id for member in board_records.get_members(board_id)] == [MEMBER, OTHER, ADMIN]


def test_a_transfer_hands_over_the_board_in_the_library_and_keeps_the_previous_owner_as_editor(
    board_records: BoardRecordStorage, database: Database
) -> None:
    inbox_id = board_records.save("P", OWNER).board_id
    with database.begin(write=True) as conn:
        conn.execute(insert(projects).values(project_id="p", user_id=OWNER, name="P", data="{}", board_id=inbox_id))
    board_id = board_records.save("Board", OWNER, project_id="p").board_id
    board_records.update(board_id, BoardChanges(general_access=GeneralAccess.Viewer), AS_ADMIN)
    board_records.set_member(board_id, MEMBER, MemberRole.Viewer, AS_OWNER)
    board_records.set_member(board_id, OTHER, MemberRole.Contributor, AS_OWNER)
    media = {"mine.png": OWNER, "theirs.png": OTHER}
    with database.begin(write=True) as conn:
        for name, user_id in media.items():
            conn.execute(
                insert(images).values(
                    image_name=name,
                    image_origin="internal",
                    image_category="general",
                    width=1,
                    height=1,
                    user_id=user_id,
                )
            )
            conn.execute(insert(board_images).values(board_id=board_id, image_name=name))

    previous = board_records.transfer(board_id, MEMBER, AS_ADMIN)

    board = board_records.get(board_id)
    assert previous == OWNER
    assert (board.user_id, board.project_id, board.general_access) == (MEMBER, None, GeneralAccess.Viewer)
    assert _members(database, board_id) == {OWNER: ("editor", ADMIN), OTHER: ("contributor", OWNER)}
    with database.begin(write=False) as conn:
        on_board = conn.execute(
            select(images.c.image_name, images.c.user_id)
            .join(board_images, board_images.c.image_name == images.c.image_name)
            .where(board_images.c.board_id == board_id)
        ).all()
    assert dict(on_board) == media


def test_a_transfer_from_a_deleted_account_adds_no_member(
    board_records: BoardRecordStorage, database: Database
) -> None:
    board_id = board_records.save("Board", OWNER).board_id
    with database.begin(write=True) as conn:
        conn.execute(delete(users).where(users.c.user_id == OWNER))

    assert board_records.transfer(board_id, MEMBER, AS_ADMIN) == OWNER

    assert board_records.get(board_id).user_id == MEMBER
    assert _members(database, board_id) == {}


def test_owner_rank_writes_are_decided_on_the_owner_at_the_time_of_the_write(
    board_records: BoardRecordStorage,
) -> None:
    """A previous owner's delete or general access change that passed the route's check before a transfer lands as
    the editor they now are."""
    board_id = board_records.save("Board", OWNER).board_id
    board_records.transfer(board_id, MEMBER, AS_ADMIN)

    with pytest.raises(BoardAccessDeniedError) as deleting:
        board_records.delete_if_unclaimed(board_id, AS_OWNER)
    with pytest.raises(BoardAccessDeniedError) as sharing:
        board_records.update(board_id, BoardChanges(general_access=GeneralAccess.Viewer), AS_OWNER)
    renamed, _ = board_records.update(board_id, BoardChanges(board_name="Renamed"), AS_OWNER)

    assert (deleting.value.action, sharing.value.action) == (BoardAction.Delete, BoardAction.SetGeneralAccess)
    assert (renamed.board_name, renamed.general_access) == ("Renamed", GeneralAccess.Restricted)


def test_a_caller_who_cannot_read_the_board_is_refused_for_reading_it(board_records: BoardRecordStorage) -> None:
    board_id = board_records.save("Board", OWNER).board_id

    for write in (
        lambda: board_records.update(board_id, BoardChanges(board_name="Mine"), AS_OTHER),
        lambda: board_records.set_member(board_id, MEMBER, MemberRole.Viewer, AS_OTHER),
        lambda: board_records.remove_member(board_id, MEMBER, AS_OTHER),
        lambda: board_records.transfer(board_id, OTHER, AS_OTHER),
    ):
        with pytest.raises(BoardAccessDeniedError) as refused:
            write()
        assert refused.value.action == BoardAction.Read


def test_an_update_reports_whether_general_access_changed(board_records: BoardRecordStorage) -> None:
    board_id = board_records.save("Board", OWNER).board_id
    viewer = BoardChanges(general_access=GeneralAccess.Viewer)

    assert board_records.update(board_id, viewer, AS_OWNER)[1] is True
    assert board_records.update(board_id, viewer, AS_OWNER)[1] is False
    assert board_records.update(board_id, BoardChanges(board_name="Renamed"), AS_OWNER)[1] is False
