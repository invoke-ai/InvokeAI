"""Coverage for the user-management commands: account deletion, and moving work to and from single-user mode."""

import json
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


def test_useradd_makes_an_account_with_a_username_an_email_or_both(
    monkeypatch: pytest.MonkeyPatch, work_fixture
) -> None:
    _, users = work_fixture

    assert _run(monkeypatch, user_management.useradd, "--username", "Solo", "--password", "SoloPass123") == 0
    assert _run(monkeypatch, user_management.useradd, "--email", "mail@test.com", "--password", "MailPass123") == 0
    assert _run(monkeypatch, user_management.useradd, "-e", "both@test.com", "--name", "Both", "-p", "BothPass123") == 0

    solo, mail, both = (
        users.get_by_username("solo"),
        users.get_by_email("mail@test.com"),
        users.get_by_email("both@test.com"),
    )
    assert solo is not None and solo.username == "Solo" and solo.email is None
    assert mail is not None and mail.username is None
    assert both is not None and both.username == "Both"
    # Neither a username nor an email, or no password: nothing is made.
    assert _run(monkeypatch, user_management.useradd, "--password", "SoloPass123") == 1
    assert _run(monkeypatch, user_management.useradd, "--username", "NoPassword") == 1
    assert users.get_by_username("NoPassword") is None


def test_useradd_refuses_a_username_that_is_taken_ignoring_case(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    _, users = work_fixture
    users.create(UserCreateRequest(username="Taken", password="TakenPass123"))

    assert _run(monkeypatch, user_management.useradd, "--username", "TAKEN", "--password", "OtherPass123") == 1
    assert "already exists" in capsys.readouterr().out


def test_usermod_and_userdel_take_a_username_or_an_email_after_user_or_the_old_email_option(
    monkeypatch: pytest.MonkeyPatch, work_fixture
) -> None:
    _, users = work_fixture
    named = users.create(UserCreateRequest(username="Named", email="named@test.com", password="NamedPass123"))
    mail_only = users.create(UserCreateRequest(email="mail-only@test.com", password="MailPass123"))

    assert _run(monkeypatch, user_management.usermod, "--user", "named", "--username", "Renamed") == 0
    assert users.get(named.user_id).username == "Renamed"  # type: ignore[union-attr]
    assert _run(monkeypatch, user_management.usermod, "--user", "named@test.com", "-n", "Again") == 0
    assert users.get(named.user_id).username == "Again"  # type: ignore[union-attr]
    # An account without a username is named by its email, and `--email` still says it.
    assert _run(monkeypatch, user_management.usermod, "--email", "mail-only@test.com", "--username", "Gained") == 0
    assert users.get(mail_only.user_id).username == "Gained"  # type: ignore[union-attr]
    assert _run(monkeypatch, user_management.usermod, "--user", "nobody", "--username", "X") == 1

    assert _run(monkeypatch, user_management.userdel, "--user", "GAINED", "--force") == 0
    assert users.get(mail_only.user_id) is None
    assert _run(monkeypatch, user_management.userdel, "--email", "named@test.com", "-f") == 0
    assert users.get(named.user_id) is None


def test_userlist_shows_the_username_and_an_empty_email(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    _, users = work_fixture
    users.create(UserCreateRequest(username="Listed", password="ListedPass123"))

    assert _run(monkeypatch, user_management.userlist, "--json") == 0
    listed = {entry["username"]: entry for entry in json.loads(capsys.readouterr().out)}
    assert listed["Listed"]["email"] is None
    assert "name" not in listed["Listed"]
    assert _run(monkeypatch, user_management.userlist) == 0
    table = capsys.readouterr().out
    assert "Username" in table
    assert any(line.split()[1:2] == ["Listed"] for line in table.splitlines())


@pytest.mark.parametrize(
    "argv",
    [
        ("--user", "pat", "--email", "pat@test.com", "--username", "X"),
        ("--email", "not-an-email", "--username", "X"),
        ("--user", "pat", "--username", "   "),
    ],
)
def test_usermod_refuses_an_unclear_account_or_a_blank_username(
    monkeypatch: pytest.MonkeyPatch, work_fixture, argv: tuple[str, ...]
) -> None:
    _, users = work_fixture
    pat = users.create(UserCreateRequest(username="Pat", email="pat@test.com", password="PatPass123"))

    assert _run(monkeypatch, user_management.usermod, *argv) == 2
    assert users.get(pat.user_id) == pat


def test_the_hint_to_transfer_later_names_the_account_in_quotes(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    db, _ = work_fixture
    _running_system_job(db)

    user_management._add_user_cli(None, "AdminPass123", "Busy Admin", is_admin=True, transfer_work=True)

    assert 'invoke-usermod --user "Busy Admin" --transfer-single-user-work' in capsys.readouterr().out


def test_usermod_cannot_rename_the_system_account(monkeypatch: pytest.MonkeyPatch, work_fixture) -> None:
    _, users = work_fixture

    assert _run(monkeypatch, user_management.usermod, "--user", "System", "--username", "Other") == 1
    assert users.get(SYSTEM_USER_ID).username == "System"  # type: ignore[union-attr]


def test_a_command_finds_an_account_by_an_email_as_the_database_holds_it_or_by_its_normalized_username(
    monkeypatch: pytest.MonkeyPatch, work_fixture
) -> None:
    _, users = work_fixture
    pat = users.create(UserCreateRequest(username="Pat Lee", email="pat@example.com", password="PatPass123"))

    # The email as a person types it: another case in the domain, spaces around.
    assert user_management._find_user(users, "  pat@EXAMPLE.com ") == pat
    assert user_management._find_user(users, "nobody@example.com") is None
    # The username as it is normalized when stored.
    assert user_management._find_user(users, "ｐａｔ\u00a0 LEE") == pat
    assert _run(monkeypatch, user_management.usermod, "--user", " pat@EXAMPLE.com", "--username", "Patricia") == 0
    assert users.get(pat.user_id).username == "Patricia"  # type: ignore[union-attr]


def test_the_interactive_useradd_makes_an_account_with_a_username_and_no_email(
    monkeypatch: pytest.MonkeyPatch, work_fixture
) -> None:
    _, users = work_fixture
    answers = iter(["Solo Lee", "", "n"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))
    monkeypatch.setattr("getpass.getpass", lambda _prompt: "SoloPass123")

    assert user_management._add_user_interactive() is True

    solo = users.get_by_username("solo lee")
    assert solo is not None and solo.email is None and solo.is_admin is False


def test_the_interactive_useradd_wants_a_username_or_an_email(monkeypatch: pytest.MonkeyPatch, work_fixture) -> None:
    answers = iter(["", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    assert user_management._add_user_interactive() is False
