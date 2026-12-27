"""Work made in single-user mode belongs to the internal `system` account, which cannot sign in. The first
administrator receives it at setup, and an administrator can take what `system` owns later; bundled content every
account sees stays with `system`."""

import itertools
import json
from typing import Any, Optional

import pytest
from sqlalchemy import insert, select

from invokeai.app.services.intermediates.intermediates_records_default import IntermediatesRecords
from invokeai.app.services.project_records.project_records_common import SPLIT_PROJECT_DOCUMENT_SCHEMA_VERSION
from invokeai.app.services.project_records.project_records_default import ProjectRecordsStorage
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.queries import users as user_queries
from invokeai.app.services.shared.database.queries.users import UserQueries
from invokeai.app.services.shared.database.schema import metadata
from invokeai.app.services.shared.database.schema.boards import board_images, board_members, boards
from invokeai.app.services.shared.database.schema.client_state import client_state
from invokeai.app.services.shared.database.schema.fonts import fonts
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.media_references import media_references
from invokeai.app.services.shared.database.schema.projects import project_workspaces, projects
from invokeai.app.services.shared.database.schema.session_queue import session_queue
from invokeai.app.services.shared.database.schema.style_presets import style_presets
from invokeai.app.services.shared.database.schema.system_prompts import system_prompts
from invokeai.app.services.shared.database.schema.users import user_api_keys
from invokeai.app.services.shared.database.schema.videos import videos
from invokeai.app.services.shared.database.schema.wildcards import wildcards
from invokeai.app.services.shared.database.schema.workflows import workflow_library
from invokeai.app.services.shared.media_references import MediaReferences
from invokeai.app.services.users.users_common import (
    SYSTEM_USER_ID,
    SingleUserWork,
    SingleUserWorkConflicts,
    UserCreateRequest,
)
from invokeai.app.services.users.users_default import UserService

PASSWORD = "Sup3rSecret!pass"
OLD = "2020-01-01 00:00:00.000"
_ids = itertools.count(1)


@pytest.fixture
def users(database: Database) -> UserService:
    return UserService(database)


def _account(users: UserService, email: str, *, is_admin: bool) -> str:
    request = UserCreateRequest(email=email, password=PASSWORD, is_admin=is_admin)
    return users.create(request, strict_password_checking=False).user_id


def _create_admin(users: UserService, email: str = "admin@test.com") -> str:
    request = UserCreateRequest(email=email, password=PASSWORD)
    return users.create_admin(request, strict_password_checking=False).user_id


def _rows(database: Database, table: Any, **values: Any) -> None:
    with database.begin(write=True) as conn:
        conn.execute(insert(table), values)


def _owner(database: Database, table: Any, key: str, value: Any, owner: str = "user_id") -> Optional[str]:
    with database.begin(write=False) as conn:
        return conn.execute(select(table.c[owner]).where(table.c[key] == value)).scalar_one()


def _workflow(database: Database, user_id: str, category: str) -> str:
    workflow_id = f"workflow-{next(_ids)}"
    document = {"name": workflow_id, "description": "", "meta": {"category": category, "version": "3.0.0"}}
    _rows(database, workflow_library, workflow_id=workflow_id, workflow=json.dumps(document), user_id=user_id)
    return workflow_id


def _font(database: Database, owner_id: str, content_hash: str) -> str:
    font_id = f"font-{next(_ids)}"
    _rows(
        database,
        fonts,
        id=font_id,
        owner_id=owner_id,
        scope="private",
        source="uploaded",
        filename="Font.ttf",
        storage_path=f"{font_id}.ttf",
        family="Font",
        label="Font",
        style="normal",
        weight=400,
        content_hash=content_hash,
        byte_size=1,
    )
    return font_id


def _queue_item(database: Database, status: str, **values: Any) -> int:
    item_id = next(_ids)
    _rows(
        database,
        session_queue,
        item_id=item_id,
        batch_id="batch",
        queue_id="default",
        session_id=f"session-{item_id}",
        session="{}",
        status=status,
        **{"user_id": SYSTEM_USER_ID, **values},
    )
    return item_id


def _single_user_work(database: Database) -> dict[str, Any]:
    """One of each kind of work `system` owns after single-user mode, and the bundled content it owns for everyone."""
    project = ProjectRecordsStorage(database).create(SYSTEM_USER_ID, "Project", {"layers": [{"image_name": "img"}]})
    _rows(database, boards, board_id="board", board_name="Board", user_id=SYSTEM_USER_ID)
    _rows(
        database,
        images,
        image_name="img",
        image_origin="internal",
        image_category="general",
        width=8,
        height=8,
        user_id=SYSTEM_USER_ID,
    )
    _rows(
        database,
        videos,
        video_name="vid",
        video_origin="internal",
        video_category="general",
        width=8,
        height=8,
        user_id=SYSTEM_USER_ID,
    )
    for preset_id, preset_type in (("mine", "user"), ("bundled", "default")):
        _rows(database, style_presets, id=preset_id, name=preset_id, preset_data="{}", type=preset_type)
    _rows(database, system_prompts, id="my-prompt", name="Mine", content="c", is_public=True)
    _rows(database, wildcards, id="wildcard", name="colors", user_id=SYSTEM_USER_ID)
    _rows(database, client_state, user_id=SYSTEM_USER_ID, key="layout", value='{"image_name": "img"}')
    _rows(
        database,
        media_references,
        owner_kind="client_state",
        user_id=SYSTEM_USER_ID,
        owner_id="layout",
        media_kind="image",
        media_name="img",
    )
    return {
        "project": project.project_id,
        "board": project.board_id,
        "workflow": _workflow(database, SYSTEM_USER_ID, "user"),
        "bundled_workflow": _workflow(database, SYSTEM_USER_ID, "default"),
        "font": _font(database, SYSTEM_USER_ID, "a" * 64),
        "queued": _queue_item(database, "pending"),
    }


def test_a_new_installation_has_no_single_user_work(users: UserService) -> None:
    # The seeded system prompts belong to `system` for every account, as do bundled presets and workflows.
    assert not users.has_single_user_work()


def test_setup_gives_the_first_administrator_the_work_of_single_user_mode(
    database: Database, users: UserService
) -> None:
    work = _single_user_work(database)
    assert users.has_single_user_work()

    admin = _create_admin(users)

    assert users.single_user_work(admin) == SingleUserWork()
    assert not users.has_single_user_work()
    assert _owner(database, projects, "project_id", work["project"]) == admin
    assert _owner(database, boards, "board_id", work["board"]) == admin
    assert _owner(database, boards, "board_id", "board") == admin
    assert _owner(database, images, "image_name", "img") == admin
    assert _owner(database, videos, "video_name", "vid") == admin
    assert _owner(database, workflow_library, "workflow_id", work["workflow"]) == admin
    assert _owner(database, style_presets, "id", "mine") == admin
    assert _owner(database, system_prompts, "id", "my-prompt") == admin
    assert _owner(database, wildcards, "id", "wildcard") == admin
    assert _owner(database, fonts, "id", work["font"], owner="owner_id") == admin
    # A new account holds no interface state: system's moves with the media it references.
    assert _owner(database, client_state, "key", "layout") == admin
    assert _owner(database, media_references, "owner_id", "layout") == admin
    assert _owner(database, session_queue, "item_id", work["queued"]) == admin
    # Bundled content stays with `system`, which every account reads it from.
    assert _owner(database, style_presets, "id", "bundled") == SYSTEM_USER_ID
    assert _owner(database, workflow_library, "workflow_id", work["bundled_workflow"]) == SYSTEM_USER_ID
    with database.begin(write=False) as conn:
        seeded = conn.execute(select(system_prompts.c.user_id).where(system_prompts.c.id != "my-prompt")).scalars()
        assert set(seeded) == {SYSTEM_USER_ID}


def test_a_failed_transfer_leaves_setup_open(
    database: Database, users: UserService, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _single_user_work(database)

    def fail(*_: Any, **__: Any) -> None:
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(UserQueries, "transfer_work", fail)
    with pytest.raises(RuntimeError):
        _create_admin(users)

    assert not users.has_admin()
    assert users.get_by_email("admin@test.com") is None
    assert _owner(database, projects, "project_id", work["project"]) == SYSTEM_USER_ID

    monkeypatch.undo()
    admin = _create_admin(users)
    assert _owner(database, projects, "project_id", work["project"]) == admin


def test_an_administrator_takes_what_system_owns_and_a_repeat_moves_nothing(
    database: Database, users: UserService
) -> None:
    first = _account(users, "first@test.com", is_admin=True)
    second = _account(users, "second@test.com", is_admin=True)
    work = _single_user_work(database)

    pending = users.single_user_work(second)
    moved = users.transfer_single_user_work(second)[0].moved

    assert moved == pending
    assert moved.projects == moved.boards - 1 == moved.images == moved.queue_items == 1
    assert _owner(database, projects, "project_id", work["project"]) == second
    assert users.transfer_single_user_work(first)[0].moved == SingleUserWork()
    assert users.single_user_work(first) == SingleUserWork()


def test_only_an_active_administrator_receives_the_work(database: Database, users: UserService) -> None:
    plain = _account(users, "plain@test.com", is_admin=False)
    work = _single_user_work(database)

    for recipient in (plain, SYSTEM_USER_ID, "no-such-account"):
        with pytest.raises(PermissionError):
            users.transfer_single_user_work(recipient)

    assert _owner(database, projects, "project_id", work["project"]) == SYSTEM_USER_ID


def test_where_the_administrator_already_uses_a_key_both_rows_are_kept(database: Database, users: UserService) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    _rows(database, wildcards, id="admin-colors", name="colors", values_json='["blue"]', user_id=admin)
    _rows(database, wildcards, id="system-colors", name="colors", values_json='["red"]', user_id=SYSTEM_USER_ID)
    _rows(database, wildcards, id="system-shapes", name="shapes", user_id=SYSTEM_USER_ID)
    admin_font = _font(database, admin, "b" * 64)
    same_font = _font(database, SYSTEM_USER_ID, "b" * 64)
    other_font = _font(database, SYSTEM_USER_ID, "c" * 64)
    expected = SingleUserWork(wildcards=1, fonts=1)

    assert users.single_user_work(admin) == expected
    transfer, _ = users.transfer_single_user_work(admin)
    assert transfer.moved == expected
    assert transfer.skipped == SingleUserWorkConflicts(wildcards=1, fonts=1)

    assert _owner(database, wildcards, "id", "system-shapes") == admin
    assert _owner(database, wildcards, "id", "admin-colors") == admin
    assert _owner(database, wildcards, "id", "system-colors") == SYSTEM_USER_ID
    assert _owner(database, fonts, "id", admin_font, owner="owner_id") == admin
    assert _owner(database, fonts, "id", same_font, owner="owner_id") == SYSTEM_USER_ID
    assert _owner(database, fonts, "id", other_font, owner="owner_id") == admin
    # What the administrator cannot take is not reported as waiting for them.
    assert users.single_user_work(admin) == SingleUserWork()


def test_only_the_cli_transfer_takes_saved_interface_state(database: Database, users: UserService) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    _rows(database, client_state, user_id=SYSTEM_USER_ID, key="panel", value='{"image_name": "img"}')
    _rows(
        database,
        media_references,
        owner_kind="client_state",
        user_id=SYSTEM_USER_ID,
        owner_id="panel",
        media_kind="image",
        media_name="img",
    )

    # Nothing is reported waiting, at setup or for the administrator, and the Users page's transfer moves nothing.
    assert not users.has_single_user_work()
    assert users.single_user_work(admin) == SingleUserWork()
    assert users.transfer_single_user_work(admin)[1] == (0, 0)

    assert _owner(database, client_state, "key", "panel") == SYSTEM_USER_ID
    assert _owner(database, media_references, "owner_id", "panel") == SYSTEM_USER_ID

    # The CLI's does, with the media references it holds.
    assert users.transfer_single_user_work(admin, with_client_state=True)[1] == (1, 0)
    assert _owner(database, client_state, "key", "panel") == admin
    assert _owner(database, media_references, "owner_id", "panel") == admin


def test_the_administrator_is_no_longer_a_member_of_a_board_it_receives(database: Database, users: UserService) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    _rows(database, boards, board_id="shared", board_name="Shared", user_id=SYSTEM_USER_ID)
    _rows(database, board_members, board_id="shared", user_id=admin, role="viewer")

    users.transfer_single_user_work(admin)

    assert _owner(database, boards, "board_id", "shared") == admin
    with database.begin(write=False) as conn:
        assert conn.execute(select(board_members.c.user_id)).scalars().all() == []


def test_pending_and_finished_queue_items_move(database: Database, users: UserService) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    items = (
        _queue_item(database, "pending"),
        root := _queue_item(database, "failed"),
        _queue_item(database, "completed", parent_item_id=root, root_item_id=root),
    )

    assert users.transfer_single_user_work(admin)[0].moved.queue_items == 3
    for item_id in items:
        assert _owner(database, session_queue, "item_id", item_id) == admin


@pytest.mark.parametrize("running", ["in_progress", "waiting"])
def test_nothing_moves_while_a_job_of_systems_runs(database: Database, users: UserService, running: str) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    work = _single_user_work(database)
    root = _queue_item(database, running)
    child = _queue_item(database, "pending", parent_item_id=root, root_item_id=root)
    done_child = _queue_item(database, "completed", parent_item_id=root, root_item_id=root)

    # The running tree is not counted; the rest is, and waits for it.
    assert users.single_user_work(admin).queue_items == 1
    with pytest.raises(ValueError, match="still running"):
        users.transfer_single_user_work(admin)
    assert _owner(database, projects, "project_id", work["project"]) == SYSTEM_USER_ID
    assert _owner(database, session_queue, "item_id", work["queued"]) == SYSTEM_USER_ID

    with database.begin(write=True) as conn:
        conn.execute(
            session_queue.update().where(session_queue.c.item_id.in_((root, child))).values(status="completed")
        )
    assert users.transfer_single_user_work(admin)[0].moved.queue_items == 4
    for item_id in (root, child, done_child, work["queued"]):
        assert _owner(database, session_queue, "item_id", item_id) == admin


def test_setup_creates_the_administrator_but_moves_only_interface_state_while_a_job_of_systems_runs(
    database: Database, users: UserService
) -> None:
    work = _single_user_work(database)
    _queue_item(database, "in_progress")

    admin = _create_admin(users)

    assert users.get(admin) is not None
    assert _owner(database, projects, "project_id", work["project"]) == SYSTEM_USER_ID
    # The Users page never moves interface state, so setup moves it even now.
    assert _owner(database, client_state, "key", "layout") == admin
    assert users.single_user_work(admin).projects == 1


def test_an_intermediate_a_transferred_project_uses_stays_referenced_until_the_project_goes(
    database: Database, users: UserService
) -> None:
    project = ProjectRecordsStorage(database).create(SYSTEM_USER_ID, "Project", {"layers": [{"image_name": "kept"}]})
    _rows(
        database,
        images,
        image_name="kept",
        image_origin="internal",
        image_category="general",
        width=8,
        height=8,
        is_intermediate=True,
        user_id=SYSTEM_USER_ID,
        project_id=project.project_id,
        created_at=OLD,
        file_size_bytes=1,
    )
    admin = _create_admin(users)
    records = IntermediatesRecords(database)

    counts = records.summarize(None)[(admin, project.project_id)]["image"].counts
    assert (counts.referenced, counts.safe) == (1, 0)
    with database.begin(write=False) as conn:
        assert set(conn.execute(select(media_references.c.user_id)).scalars()) == {admin}

    # Its owner deletes the project with the references it indexed under them: none is left to keep the image.
    ProjectRecordsStorage(database).delete(admin, project.project_id)
    assert records.summarize(None)[(admin, None)]["image"].counts.safe == 1


_media_name = media_references.c.media_name


def _references(database: Database) -> set[tuple[str, str, str, str]]:
    with database.begin(write=False) as conn:
        rows = conn.execute(
            select(media_references.c.owner_kind, media_references.c.user_id, media_references.c.owner_id, _media_name)
        ).all()
    return {tuple(row) for row in rows}  # type: ignore[misc]


def test_workspaces_and_workflows_take_their_media_references_along(database: Database, users: UserService) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    projects_storage = ProjectRecordsStorage(database)

    def project(name: str, image: str) -> str:
        return projects_storage.create(
            SYSTEM_USER_ID,
            name,
            {},
            minimum_document_schema_version=SPLIT_PROJECT_DOCUMENT_SCHEMA_VERSION,
            max_document_schema_version=SPLIT_PROJECT_DOCUMENT_SCHEMA_VERSION,
            workspace={"widgets": [{"image_name": image}]},
        ).project_id

    moving = project("Moving", "moving-image")
    # The administrator's own workspace references stay as they are.
    database.queries.media_references.replace(
        owner_kind="project_workspace",
        user_id=admin,
        owner_id="admin-project",
        references=MediaReferences(images={"a"}),
    )
    workflow = _workflow(database, SYSTEM_USER_ID, "user")
    bundled = _workflow(database, SYSTEM_USER_ID, "default")
    for owner_id in (workflow, bundled):
        database.queries.media_references.replace(
            owner_kind="workflow", user_id=SYSTEM_USER_ID, owner_id=owner_id, references=MediaReferences(images={"w"})
        )

    transfer, _ = users.transfer_single_user_work(admin)

    assert transfer.moved.project_workspaces == 1
    assert _owner(database, project_workspaces, "project_id", moving) == admin
    assert _references(database) == {
        ("project_workspace", admin, moving, "moving-image"),
        ("project_workspace", admin, "admin-project", "a"),
        ("workflow", admin, workflow, "w"),
        ("workflow", SYSTEM_USER_ID, bundled, "w"),
    }


def test_a_transfer_keeps_when_each_row_was_last_changed(database: Database, users: UserService) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    _rows(database, boards, board_id="old", board_name="Old", user_id=SYSTEM_USER_ID, updated_at=OLD)
    _rows(database, wildcards, id="old", name="old", user_id=SYSTEM_USER_ID, updated_at=OLD)
    item = _queue_item(database, "completed", updated_at=OLD)

    users.transfer_single_user_work(admin)

    assert _owner(database, boards, "board_id", "old", owner="updated_at") == OLD
    assert _owner(database, wildcards, "id", "old", owner="updated_at") == OLD
    assert _owner(database, session_queue, "item_id", item, owner="updated_at") == OLD


# Every column that names an account and is not moved, with why it stays.
_STAYS_WITH_SYSTEM = {
    ("users", "user_id"): "the account itself",
    ("media_references", "owner_id"): "a document's id, not an account's",
    (
        "board_members",
        "user_id",
    ): "memberships of other accounts' boards; one the target held on a board it receives is dropped",
    ("board_members", "granted_by"): "who granted a membership, a record of the past",
    ("user_invitations", "invited_by"): "who invited an account, a record of the past",
    ("user_sessions", "user_id"): "sign-in sessions; `system` never signs in",
    ("user_api_keys", "user_id"): "authentication credentials belong to the original account and are never transferred",
    ("intermediates_browser_holds", "user_id"): "a short lease an open browser holds",
    ("image_projections", "user_id"): "a cache, rebuilt per account",
    ("session_queue_enqueue_receipts", "user_id"): "a receipt that makes one enqueue request idempotent",
    ("orphaned_projects_2026_08_06", "user_id"): "quarantine a migration kept for recovery",
}


def test_every_owner_column_is_moved_or_stays_for_a_reason() -> None:
    owner_columns = {
        (table.name, column.name)
        for table in metadata.tables.values()
        for column in table.c
        if column.name in {"user_id", "owner_id", "caller_user_id"}
        or any(key.target_fullname == "users.user_id" for key in column.foreign_keys)
    }
    statements = (
        *user_queries._MOVE.values(),
        *user_queries._MOVE_BY_KEY.values(),
        *user_queries._MOVE_DOCUMENT_REFERENCES,
        *user_queries._MOVE_CLIENT_STATE,
    )
    moved = {
        (statement.table.name, getattr(column, "key", column))
        for statement in statements
        for column, value in statement._values.items()
        if getattr(value, "key", None) == "to_user"
    }

    assert not moved & set(_STAYS_WITH_SYSTEM)
    assert owner_columns == moved | set(_STAYS_WITH_SYSTEM)


def test_an_account_returns_its_work_to_single_user_mode(database: Database, users: UserService) -> None:
    work = _single_user_work(database)
    admin = _create_admin(users)
    assert not users.has_single_user_work()
    with database.begin(write=True) as conn:
        conn.execute(session_queue.update().values(status="completed"))

    transfer, interface_state = users.return_work_to_single_user(admin)

    assert (transfer.moved.projects, transfer.moved.queue_items, interface_state) == (1, 1, (1, 0))
    for table, key, value, owner in (
        (projects, "project_id", work["project"], "user_id"),
        (boards, "board_id", work["board"], "user_id"),
        (boards, "board_id", "board", "user_id"),
        (images, "image_name", "img", "user_id"),
        (videos, "video_name", "vid", "user_id"),
        (workflow_library, "workflow_id", work["workflow"], "user_id"),
        (style_presets, "id", "mine", "user_id"),
        (system_prompts, "id", "my-prompt", "user_id"),
        (wildcards, "id", "wildcard", "user_id"),
        (fonts, "id", work["font"], "owner_id"),
        (client_state, "key", "layout", "user_id"),
        (media_references, "owner_id", "layout", "user_id"),
        (session_queue, "item_id", work["queued"], "user_id"),
    ):
        assert _owner(database, table, key, value, owner=owner) == SYSTEM_USER_ID, (table.name, value)
    # The project's references, indexed under its owner, go with it.
    assert {owner for kind, owner, *_ in _references(database) if kind == "project"} == {SYSTEM_USER_ID}
    # Single-user mode, which runs as `system`, lists it again; a later setup or transfer would offer it again.
    assert [p.project_id for p in ProjectRecordsStorage(database).list(SYSTEM_USER_ID)] == [work["project"]]
    assert users.single_user_work(admin).projects == 1


def test_returning_leaves_rows_whose_key_system_holds_and_other_accounts_alone(
    database: Database, users: UserService
) -> None:
    account = _account(users, "account@test.com", is_admin=False)
    other = _account(users, "other@test.com", is_admin=False)
    for owner, prefix in ((account, "account"), (SYSTEM_USER_ID, "system"), (other, "other")):
        _rows(database, wildcards, id=f"{prefix}-colors", name="colors", user_id=owner)
        _rows(database, client_state, user_id=owner, key="layout", value=prefix)
        _rows(database, boards, board_id=f"{prefix}-board", board_name="Board", user_id=owner)
        _rows(
            database,
            media_references,
            owner_kind="client_state",
            user_id=owner,
            owner_id="layout",
            media_kind="image",
            media_name=f"{prefix}-image",
        )
    _rows(database, wildcards, id="account-shapes", name="shapes", user_id=account)
    _rows(database, client_state, user_id=account, key="panel", value="account")
    _rows(
        database,
        media_references,
        owner_kind="client_state",
        user_id=account,
        owner_id="panel",
        media_kind="image",
        media_name="panel-image",
    )
    account_font = _font(database, account, "d" * 64)
    system_font = _font(database, SYSTEM_USER_ID, "d" * 64)
    # Another account's membership on, and image in, a board the account returns.
    _rows(database, board_members, board_id="account-board", user_id=other, role="editor")
    _rows(
        database,
        images,
        image_name="other-image",
        image_origin="internal",
        image_category="general",
        width=8,
        height=8,
        user_id=other,
    )
    _rows(database, board_images, board_id="account-board", image_name="other-image")
    workspace = ProjectRecordsStorage(database).create(
        account,
        "Split",
        {},
        minimum_document_schema_version=SPLIT_PROJECT_DOCUMENT_SCHEMA_VERSION,
        max_document_schema_version=SPLIT_PROJECT_DOCUMENT_SCHEMA_VERSION,
        workspace={"widgets": [{"image_name": "workspace-image"}]},
    )

    transfer, interface_state = users.return_work_to_single_user(account)

    assert transfer.skipped == SingleUserWorkConflicts(wildcards=1, fonts=1)
    # Its own board, and the inbox of its project.
    assert (transfer.moved.wildcards, transfer.moved.boards, interface_state) == (1, 2, (1, 1))
    assert _owner(database, wildcards, "id", "account-shapes") == SYSTEM_USER_ID
    assert _owner(database, boards, "board_id", "account-board") == SYSTEM_USER_ID
    # Where `system` holds the key, both rows stay as they were.
    assert _owner(database, wildcards, "id", "account-colors") == account
    assert _owner(database, fonts, "id", account_font, owner="owner_id") == account
    assert _owner(database, fonts, "id", system_font, owner="owner_id") == SYSTEM_USER_ID
    with database.begin(write=False) as conn:
        layouts = conn.execute(select(client_state.c.user_id, client_state.c.value)).all()
    assert sorted(map(tuple, layouts)) == sorted(
        [(account, "account"), (SYSTEM_USER_ID, "account"), (SYSTEM_USER_ID, "system"), (other, "other")]
    )
    # Each interface state entry keeps its references; the workspace's go with it.
    references = _references(database)
    assert {r for r in references if r[0] == "client_state"} == {
        ("client_state", SYSTEM_USER_ID, "panel", "panel-image"),
        *(
            ("client_state", owner, "layout", f"{prefix}-image")
            for owner, prefix in ((account, "account"), (SYSTEM_USER_ID, "system"), (other, "other"))
        ),
    }
    assert ("project_workspace", SYSTEM_USER_ID, workspace.project_id, "workspace-image") in references
    # Nothing of another account moves.
    assert _owner(database, wildcards, "id", "other-colors") == other
    assert _owner(database, boards, "board_id", "other-board") == other
    assert _owner(database, images, "image_name", "other-image") == other
    with database.begin(write=False) as conn:
        assert conn.execute(select(board_members.c.board_id, board_members.c.user_id)).all() == [
            ("account-board", other)
        ]


@pytest.mark.parametrize("status", ["pending", "in_progress"])
def test_returning_refuses_while_the_account_has_queued_jobs(
    database: Database, users: UserService, status: str
) -> None:
    # A pending job would run as `system`, which cannot read a board another account shared with this one.
    account = _account(users, "account@test.com", is_admin=False)
    _rows(database, boards, board_id="mine", board_name="Mine", user_id=account)
    _queue_item(database, status, user_id=account)

    with pytest.raises(ValueError, match="queued jobs"):
        users.return_work_to_single_user(account)
    assert _owner(database, boards, "board_id", "mine") == account
    for nobody in (SYSTEM_USER_ID, "no-such-account"):
        with pytest.raises(ValueError, match="No such account"):
            users.return_work_to_single_user(nobody)


def test_transferring_work_does_not_transfer_api_keys(database: Database, users: UserService) -> None:
    account = _account(users, "account@test.com", is_admin=False)
    admin = _account(users, "admin@test.com", is_admin=True)

    _rows(database, boards, board_id="api-key-board", board_name="Board", user_id=account)
    _rows(
        database,
        user_api_keys,
        key_id="account-key",
        user_id=account,
        name="Automation",
        key_hash="a" * 64,
        key_prefix="invk_test",
        expires_at="2099-01-01 00:00:00.000",
        token_epoch=0,
    )

    users.return_work_to_single_user(account)

    assert _owner(database, boards, "board_id", "api-key-board") == SYSTEM_USER_ID
    assert _owner(database, user_api_keys, "key_id", "account-key") == account

    users.transfer_single_user_work(admin)

    assert _owner(database, boards, "board_id", "api-key-board") == admin
    assert _owner(database, user_api_keys, "key_id", "account-key") == account
