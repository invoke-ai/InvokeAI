"""Coverage for the user-management commands: account deletion, and moving work to and from single-user mode."""

import logging
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from sqlalchemy import insert, select

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.fonts.fonts_common import FontScope
from invokeai.app.services.fonts.fonts_default import FontService
from invokeai.app.services.image_files.image_files_base import ImageFileStorageBase
from invokeai.app.services.project_records.project_records_default import ProjectRecordsStorage
from invokeai.app.services.shared.database.errors import LockTimeoutError
from invokeai.app.services.shared.database.schema.client_state import client_state
from invokeai.app.services.shared.database.schema.session_queue import session_queue
from invokeai.app.services.shared.database.schema.wildcards import wildcards
from invokeai.app.services.shared.database.startup import init_database
from invokeai.app.services.users.users_common import SYSTEM_USER_ID, UserCreateRequest
from invokeai.app.services.users.users_default import UserService
from invokeai.app.util import user_management


@pytest.fixture
def deletion_fixture(tmp_path: Path):
    config = InvokeAIAppConfig(
        use_memory_db=False,
        db_dir=tmp_path / "databases",
        fonts_dir=tmp_path / "fonts",
        fonts_storage_dir=tmp_path / "uploaded-fonts",
    )
    config._root = tmp_path
    logger = logging.getLogger("user-management-font-tests")
    db = init_database(config, logger, Mock(spec=ImageFileStorageBase))
    fonts = FontService(
        db,
        fonts_dir=config.fonts_path,
        storage_dir=config.fonts_storage_path,
        logger=logger,
    )
    users = UserService(db)
    users.create(UserCreateRequest(email="delete-admin@test.com", password="AdminPass123", is_admin=True))
    owner = users.create(UserCreateRequest(email="delete-owner@test.com", password="OwnerPass123"))
    font_bytes = (
        Path(__file__).parents[3] / "invokeai" / "assets" / "fonts" / "inter" / "Inter-Regular.ttf"
    ).read_bytes()
    private = fonts.upload(user_id=owner.user_id, filename="Private.ttf", data=font_bytes).font
    shared = fonts.upload(user_id="system", filename="Shared.ttf", data=font_bytes, scope=FontScope.SHARED).font
    assert private.storage_path is not None
    assert shared.storage_path is not None
    pending = fonts._storage_dir / ("font_" + "a" * 32 + ".ttf")
    pending.write_bytes(font_bytes)
    yield (
        config,
        fonts,
        owner.email,
        shared.id,
        fonts._storage_dir / private.storage_path,
        fonts._storage_dir / shared.storage_path,
        pending,
    )
    fonts.stop()


@pytest.mark.parametrize("interactive", [False, True])
def test_user_delete_commands_clean_private_fonts_and_keep_shared_fonts(
    monkeypatch: pytest.MonkeyPatch, deletion_fixture, interactive: bool
) -> None:
    config, fonts, email, shared_id, private_path, shared_path, pending_path = deletion_fixture
    assert private_path.is_file()
    assert shared_path.is_file()
    assert pending_path.is_file()

    monkeypatch.setattr(user_management, "_cli_config", lambda: config)
    if interactive:
        answers = iter([email, "yes"])
        monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
        deleted = user_management._delete_user_interactive()
    else:
        deleted = user_management._delete_user_cli(email, force=True)

    assert deleted is True
    assert not private_path.exists()
    assert shared_path.is_file()
    assert pending_path.is_file()
    assert fonts.get_accessible(user_id="system", font_id=shared_id).id == shared_id


def test_the_commands_use_the_database_the_install_configures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # `get_config` outside the app reads no `invokeai.yaml`: a database configured there would be missed.
    (tmp_path / "invokeai.yaml").write_text('schema_version: "4.0.3"\ndb_dir: elsewhere\n')
    monkeypatch.setattr("invokeai.app.services.config.get_config", lambda: SimpleNamespace(root_path=tmp_path))

    assert user_management._cli_config().db_path == (tmp_path / "elsewhere" / "invokeai.db").resolve()


@pytest.fixture
def work_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """An install whose `system` account owns a project, a wildcard and interface state from single-user mode."""
    config = InvokeAIAppConfig(use_memory_db=False, db_dir=tmp_path / "databases")
    config._root = tmp_path
    db = init_database(config, logging.getLogger("user-management-work-tests"), Mock(spec=ImageFileStorageBase))
    monkeypatch.setattr(user_management, "_cli_config", lambda: config)
    ProjectRecordsStorage(db).create(SYSTEM_USER_ID, "Earlier", {})
    with db.begin(write=True) as conn:
        conn.execute(insert(wildcards), {"id": "colors", "name": "colors", "user_id": SYSTEM_USER_ID})
        conn.execute(insert(client_state), {"user_id": SYSTEM_USER_ID, "key": "panel", "value": "{}"})
    return db, UserService(db)


def _run(monkeypatch: pytest.MonkeyPatch, command: Any, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["invoke-command", *argv])
    with pytest.raises(SystemExit) as exit_info:
        command()
    return int(exit_info.value.code or 0)


def _projects(db: Any, user_id: str) -> int:
    return len(ProjectRecordsStorage(db).list(user_id))


def _running_system_job(db: Any) -> None:
    with db.begin(write=True) as conn:
        conn.execute(
            insert(session_queue),
            {
                "batch_id": "b",
                "queue_id": "default",
                "session_id": "s",
                "session": "{}",
                "status": "in_progress",
                "user_id": SYSTEM_USER_ID,
            },
        )


def test_useradd_can_give_the_new_administrator_the_work_of_single_user_mode(
    monkeypatch: pytest.MonkeyPatch, work_fixture
) -> None:
    db, users = work_fixture
    argv = ("--email", "cli-admin@test.com", "--password", "AdminPass123", "--transfer-single-user-work")

    # Only an administrator can receive it, and only in command-line mode, which the switch would be ignored outside.
    assert _run(monkeypatch, user_management.useradd, *argv) == 2
    assert _run(monkeypatch, user_management.useradd, "--admin", "--transfer-single-user-work") == 2
    assert users.get_by_email("cli-admin@test.com") is None

    assert _run(monkeypatch, user_management.useradd, *argv, "--admin") == 0
    admin = users.get_by_email("cli-admin@test.com")
    assert admin is not None and _projects(db, admin.user_id) == 1
    assert _projects(db, SYSTEM_USER_ID) == 0
    # Unlike the Users page, the command line also moves interface state: no tab of the new account rewrites it.
    with db.begin(write=False) as conn:
        assert conn.execute(select(client_state.c.user_id)).scalar_one() == admin.user_id


def test_useradd_creates_the_administrator_when_the_transfer_is_refused(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    db, users = work_fixture
    _running_system_job(db)

    created = user_management._add_user_cli("busy@test.com", "AdminPass123", is_admin=True, transfer_work=True)

    assert created is False
    assert users.get_by_email("busy@test.com") is not None
    assert _projects(db, SYSTEM_USER_ID) == 1
    assert "--transfer-single-user-work" in capsys.readouterr().out


def test_useradd_says_the_administrator_exists_when_the_transfer_fails_otherwise(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    _, users = work_fixture

    def busy(*_: Any, **__: Any) -> None:
        raise LockTimeoutError("lock wait timeout")

    monkeypatch.setattr(UserService, "transfer_single_user_work", busy)
    created = user_management._add_user_cli("locked@test.com", "AdminPass123", is_admin=True, transfer_work=True)

    assert created is False
    assert users.get_by_email("locked@test.com") is not None
    out = capsys.readouterr().out
    assert "the database is busy" in out
    assert "The account was created" in out


def test_usermod_moves_work_between_single_user_mode_and_an_account(
    monkeypatch: pytest.MonkeyPatch, work_fixture
) -> None:
    db, users = work_fixture
    admin = users.create(UserCreateRequest(email="mod-admin@test.com", password="AdminPass123", is_admin=True))
    plain = users.create(UserCreateRequest(email="plain@test.com", password="PlainPass123"))
    ProjectRecordsStorage(db).create(plain.user_id, "Plain's", {})

    assert _run(monkeypatch, user_management.usermod, "-e", admin.email, "--transfer-single-user-work") == 0
    assert (_projects(db, admin.user_id), _projects(db, SYSTEM_USER_ID)) == (1, 0)

    # The two switches move work only, never with a change to the account.
    assert _run(monkeypatch, user_management.usermod, "-e", admin.email, "--return-to-single-user", "-n", "X") == 2
    assert _run(monkeypatch, user_management.usermod, "-e", admin.email, "-n", "X", "--force") == 2
    # Without --force it asks first.
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    assert _run(monkeypatch, user_management.usermod, "-e", admin.email, "--return-to-single-user") == 1
    assert _projects(db, admin.user_id) == 1

    assert _run(monkeypatch, user_management.usermod, "-e", admin.email, "--return-to-single-user", "-f") == 0
    assert (_projects(db, admin.user_id), _projects(db, SYSTEM_USER_ID)) == (0, 1)
    assert _projects(db, plain.user_id) == 1


def test_usermod_moves_nothing_while_a_job_runs(monkeypatch: pytest.MonkeyPatch, work_fixture) -> None:
    db, users = work_fixture
    admin = users.create(UserCreateRequest(email="mod-admin@test.com", password="AdminPass123", is_admin=True))
    _running_system_job(db)

    assert _run(monkeypatch, user_management.usermod, "-e", admin.email, "--transfer-single-user-work") == 1
    assert _projects(db, SYSTEM_USER_ID) == 1


def test_usermod_changes_email_and_manages_proxy_identities(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    _db, users = work_fixture
    users.create(UserCreateRequest(email="mod-admin@test.com", password="AdminPass123", is_admin=True))
    person = users.create(UserCreateRequest(email="person@test.com", password="PersonPass123"))
    before = users.get(person.user_id)
    assert before is not None

    assert _run(monkeypatch, user_management.usermod, "-e", "person@test.com", "--link-proxy-id", "alice") == 0
    (identity,) = users.list_identities(person.user_id)
    assert (identity.provider, identity.subject) == ("proxy", "alice")
    # Linking changes nobody's sessions; a second account cannot take the same id.
    assert users.get(person.user_id).token_epoch == before.token_epoch  # type: ignore[union-attr]
    assert _run(monkeypatch, user_management.usermod, "-e", "mod-admin@test.com", "--link-proxy-id", "alice") == 1

    capsys.readouterr()
    assert _run(monkeypatch, user_management.usermod, "-e", "person@test.com", "--list-identities") == 0
    assert identity.identity_id in capsys.readouterr().out

    assert (
        _run(
            monkeypatch,
            user_management.usermod,
            "-e",
            "person@test.com",
            "--unlink-identity",
            identity.identity_id,
        )
        == 0
    )
    assert users.list_identities(person.user_id) == []
    after_unlink = users.get(person.user_id)
    assert after_unlink is not None and after_unlink.token_epoch > before.token_epoch

    assert _run(monkeypatch, user_management.usermod, "-e", "person@test.com", "--new-email", "Renamed@Test.com") == 0
    renamed = users.get(person.user_id)
    assert renamed is not None and renamed.email == "Renamed@test.com"
    assert renamed.token_epoch > after_unlink.token_epoch
    # Duplicate emails, and identity flags without --email, are refused.
    capsys.readouterr()
    assert (
        _run(monkeypatch, user_management.usermod, "-e", "Renamed@test.com", "--new-email", "mod-admin@test.com") == 1
    )
    assert "already exists" in capsys.readouterr().out
    assert _run(monkeypatch, user_management.usermod, "--list-identities") == 2


def test_usermod_lists_identities_without_claiming_an_update(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    _db, users = work_fixture
    users.create(UserCreateRequest(email="lister@test.com", password="ListerPass123"))
    capsys.readouterr()
    assert _run(monkeypatch, user_management.usermod, "-e", "lister@test.com", "--list-identities") == 0
    out = capsys.readouterr().out
    assert "No linked identities" in out and "updated successfully" not in out


def test_usermod_failure_names_what_was_applied_first(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    _db, users = work_fixture
    users.create(UserCreateRequest(email="first@test.com", password="FirstPass123"))
    taken = users.create(UserCreateRequest(email="taken@test.com", password="TakenPass123"))
    capsys.readouterr()
    code = _run(
        monkeypatch,
        user_management.usermod,
        "-e",
        "first@test.com",
        "--link-proxy-id",
        "pid",
        "--new-email",
        "taken@test.com",
    )
    assert code == 1
    out = capsys.readouterr().out
    assert "Already applied before the failure" in out and "pid" in out
    assert users.get(taken.user_id).email == "taken@test.com"  # type: ignore[union-attr]
    assert _run(monkeypatch, user_management.usermod, "-e", "taken@test.com", "--link-proxy-id", "pid") == 1
