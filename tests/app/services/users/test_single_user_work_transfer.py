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
from invokeai.app.services.shared.database.queries.users import UserQueries
from invokeai.app.services.shared.database.schema.boards import board_members, boards
from invokeai.app.services.shared.database.schema.client_state import client_state
from invokeai.app.services.shared.database.schema.fonts import fonts
from invokeai.app.services.shared.database.schema.images import images
from invokeai.app.services.shared.database.schema.media_references import media_references
from invokeai.app.services.shared.database.schema.projects import project_workspaces, projects
from invokeai.app.services.shared.database.schema.session_queue import session_queue
from invokeai.app.services.shared.database.schema.style_presets import style_presets
from invokeai.app.services.shared.database.schema.system_prompts import system_prompts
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
    request = UserCreateRequest(email=email, display_name=email, password=PASSWORD, is_admin=is_admin)
    return users.create(request, strict_password_checking=False).user_id


def _create_admin(users: UserService, email: str = "admin@test.com") -> str:
    request = UserCreateRequest(email=email, display_name=email, password=PASSWORD)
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
        user_id=SYSTEM_USER_ID,
        **values,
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
    _rows(database, client_state, user_id=SYSTEM_USER_ID, key="layout", value="{}")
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
    assert _owner(database, client_state, "key", "layout") == admin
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
    moved = users.transfer_single_user_work(second).moved

    assert moved == pending
    assert moved.projects == moved.boards - 1 == moved.images == moved.queue_items == 1
    assert _owner(database, projects, "project_id", work["project"]) == second
    assert users.transfer_single_user_work(first).moved == SingleUserWork()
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
    _rows(database, client_state, user_id=admin, key="layout", value="admin")
    _rows(database, client_state, user_id=SYSTEM_USER_ID, key="layout", value="system")
    _rows(database, client_state, user_id=SYSTEM_USER_ID, key="panel", value='{"image_name": "img"}')
    for key in ("layout", "panel"):
        _rows(
            database,
            media_references,
            owner_kind="client_state",
            user_id=SYSTEM_USER_ID,
            owner_id=key,
            media_kind="image",
            media_name="img",
        )
    admin_font = _font(database, admin, "b" * 64)
    same_font = _font(database, SYSTEM_USER_ID, "b" * 64)
    other_font = _font(database, SYSTEM_USER_ID, "c" * 64)
    expected = SingleUserWork(wildcards=1, fonts=1, client_state=1)

    assert users.single_user_work(admin) == expected
    transfer = users.transfer_single_user_work(admin)
    assert transfer.moved == expected
    assert transfer.skipped == SingleUserWorkConflicts(wildcards=1, fonts=1, client_state=1)

    assert _owner(database, wildcards, "id", "system-shapes") == admin
    assert _owner(database, wildcards, "id", "admin-colors") == admin
    assert _owner(database, wildcards, "id", "system-colors") == SYSTEM_USER_ID
    assert _owner(database, fonts, "id", admin_font, owner="owner_id") == admin
    assert _owner(database, fonts, "id", same_font, owner="owner_id") == SYSTEM_USER_ID
    assert _owner(database, fonts, "id", other_font, owner="owner_id") == admin
    with database.begin(write=False) as conn:
        layouts = conn.execute(select(client_state.c.user_id, client_state.c.key, client_state.c.value)).all()
        references = conn.execute(select(media_references.c.user_id, media_references.c.owner_id)).all()
    assert sorted(map(tuple, layouts)) == [
        (admin, "layout", "admin"),
        (admin, "panel", '{"image_name": "img"}'),
        (SYSTEM_USER_ID, "layout", "system"),
    ]
    # Each document's references stay with it.
    assert sorted(map(tuple, references)) == [(admin, "panel"), (SYSTEM_USER_ID, "layout")]
    # What the administrator cannot take is not reported as waiting for them.
    assert users.single_user_work(admin) == SingleUserWork()


def test_the_administrator_is_no_longer_a_member_of_a_board_it_receives(database: Database, users: UserService) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    _rows(database, boards, board_id="shared", board_name="Shared", user_id=SYSTEM_USER_ID)
    _rows(database, board_members, board_id="shared", user_id=admin, role="viewer")

    users.transfer_single_user_work(admin)

    assert _owner(database, boards, "board_id", "shared") == admin
    with database.begin(write=False) as conn:
        assert conn.execute(select(board_members.c.user_id)).scalars().all() == []


def test_queue_items_move_unless_their_workflow_call_tree_is_running(database: Database, users: UserService) -> None:
    admin = _account(users, "admin@test.com", is_admin=True)
    pending_root = _queue_item(database, "pending")
    finished_root = _queue_item(database, "failed")
    finished_child = _queue_item(database, "completed", parent_item_id=finished_root, root_item_id=finished_root)
    running_root = _queue_item(database, "waiting")
    pending_child = _queue_item(database, "pending", parent_item_id=running_root, root_item_id=running_root)
    done_child = _queue_item(database, "completed", parent_item_id=running_root, root_item_id=running_root)
    in_progress = _queue_item(database, "in_progress")

    assert users.transfer_single_user_work(admin).moved.queue_items == 3

    for item_id in (pending_root, finished_root, finished_child):
        assert _owner(database, session_queue, "item_id", item_id) == admin
    for item_id in (running_root, pending_child, done_child, in_progress):
        assert _owner(database, session_queue, "item_id", item_id) == SYSTEM_USER_ID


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
    shared = project("Shared", "system-image")
    # The administrator already has a workspace in `shared`: system's stays, with its references.
    _rows(database, project_workspaces, project_id=shared, user_id=admin, data="{}")
    database.queries.media_references.replace(
        owner_kind="project_workspace",
        user_id=admin,
        owner_id=shared,
        references=MediaReferences(images={"admin-image"}),
    )
    workflow = _workflow(database, SYSTEM_USER_ID, "user")
    bundled = _workflow(database, SYSTEM_USER_ID, "default")
    for owner_id in (workflow, bundled):
        database.queries.media_references.replace(
            owner_kind="workflow", user_id=SYSTEM_USER_ID, owner_id=owner_id, references=MediaReferences(images={"w"})
        )

    transfer = users.transfer_single_user_work(admin)

    assert (transfer.moved.project_workspaces, transfer.skipped.project_workspaces) == (1, 1)
    assert _references(database) == {
        ("project_workspace", admin, moving, "moving-image"),
        ("project_workspace", admin, shared, "admin-image"),
        ("project_workspace", SYSTEM_USER_ID, shared, "system-image"),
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
