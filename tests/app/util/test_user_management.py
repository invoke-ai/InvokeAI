"""Coverage for the user-management commands: account deletion, and moving work to and from single-user mode."""

import contextlib
import io
import json
import logging
import os
import re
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


@pytest.fixture(autouse=True)
def _fresh_command_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(user_management, "_loaded_config", None)
    monkeypatch.setattr(user_management, "_expected_database_id", None)


@pytest.fixture(autouse=True)
def _no_database_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("INVOKEAI_DB_DIR", "INVOKEAI_DB_URL"):
        monkeypatch.delenv(name, raising=False)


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


def test_userlist_json_reports_a_failure_as_valid_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    message = 'Cannot open C:\\Users\\me\\"invokeai"\\databases\\invokeai.db'

    def fail(*args: Any, **kwargs: Any) -> None:
        raise OSError(message)

    monkeypatch.setattr(user_management, "_cli_config", lambda: InvokeAIAppConfig(use_memory_db=True))
    monkeypatch.setattr("invokeai.app.services.shared.database.startup.open_migrated_database", fail)

    assert _run(monkeypatch, user_management.userlist, "--json") == 1
    assert json.loads(capsys.readouterr().err) == {"error": message}


def test_useradd_admin_without_credentials_asks_no_admin_question(
    monkeypatch: pytest.MonkeyPatch, work_fixture
) -> None:
    _, users = work_fixture
    questions: list[str] = []
    answers = iter(["Setup Admin", "setup-admin@test.com", ""])

    def ask(prompt: str = "") -> str:
        questions.append(prompt)
        return next(answers)

    monkeypatch.setattr("builtins.input", ask)
    monkeypatch.setattr(user_management.getpass, "getpass", lambda prompt="": "AdminPass123")

    assert _run(monkeypatch, user_management.useradd, "--admin") == 0

    admin = users.get_by_email("setup-admin@test.com")
    assert admin is not None and admin.is_admin
    assert not any("Make this user an administrator" in question for question in questions)
    assert any("Transfer the work" in question for question in questions)


def _write_install(root: Path, db_dir: str, email: str, password: str) -> UserService:
    config = InvokeAIAppConfig(use_memory_db=False, db_dir=root / db_dir)
    config._root = root
    db = init_database(config, logging.getLogger("user-management-install-tests"), Mock(spec=ImageFileStorageBase))
    users = UserService(db)
    users.create(UserCreateRequest(email=email, username="Admin", password=password, is_admin=True))
    return users


def test_usermod_with_config_changes_the_database_that_file_selects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("invokeai.app.services.config.get_config", lambda: SimpleNamespace(root_path=tmp_path))
    monkeypatch.setattr(user_management, "_config_file", None)
    (tmp_path / "invokeai.yaml").write_text('schema_version: "4.0.3"\n')
    (tmp_path / "alternate.yaml").write_text('schema_version: "4.0.3"\ndb_dir: alternate-db\n')
    default_users = _write_install(tmp_path, "databases", "admin@test.com", "OldPassword123")
    alternate_users = _write_install(tmp_path, "alternate-db", "admin@test.com", "OldPassword123")

    argv = ("--config", "alternate.yaml", "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 0

    assert alternate_users.verify_credentials("admin@test.com", "NewPassword123") is not None
    assert alternate_users.verify_credentials("admin@test.com", "OldPassword123") is None
    assert default_users.verify_credentials("admin@test.com", "OldPassword123") is not None


def test_a_config_file_that_does_not_exist_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("invokeai.app.services.config.get_config", lambda: SimpleNamespace(root_path=tmp_path))
    monkeypatch.setattr(user_management, "_config_file", None)
    users = _write_install(tmp_path, "databases", "admin@test.com", "OldPassword123")

    argv = ("--config", "typo.yaml", "--email", "admin@test.com", "--password", "NewPassword123")

    assert _run(monkeypatch, user_management.usermod, *argv) == 1
    assert "typo.yaml" in capsys.readouterr().out
    assert users.verify_credentials("admin@test.com", "OldPassword123") is not None


@pytest.fixture
def password_install(work_fixture):
    _, users = work_fixture
    users.create(UserCreateRequest(email="member@test.com", username="Member", password="OldPassword123"))
    return users


def _stdin(data: str | bytes) -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(data if isinstance(data, bytes) else data.encode("utf-8")), encoding="cp1252")


def _usermod_stdin(monkeypatch: pytest.MonkeyPatch, stdin: str | bytes, *argv: str) -> int:
    monkeypatch.setattr(sys, "stdin", _stdin(stdin))
    return _run(monkeypatch, user_management.usermod, "--email", "member@test.com", "--password-stdin", *argv)


def test_usermod_reads_the_new_password_from_stdin(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    assert _usermod_stdin(monkeypatch, "NewPassword123\n") == 0

    assert password_install.verify_credentials("member@test.com", "NewPassword123") is not None
    assert password_install.verify_credentials("member@test.com", "OldPassword123") is None


def test_password_stdin_strips_only_the_line_ending(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    assert _usermod_stdin(monkeypatch, " New Password123 \r\nignored\n") == 0

    assert password_install.verify_credentials("member@test.com", " New Password123 ") is not None


@pytest.mark.parametrize("stdin", ["Pässwort123\n", "\ufeffPässwort123\r\n"])
def test_password_stdin_decodes_utf8_whatever_the_console_encoding(
    monkeypatch: pytest.MonkeyPatch, password_install, stdin: str | bytes
) -> None:
    # The wrapper's own encoding is cp1252, as on a Windows console: reading through it would store `PÃ¤sswort123`.
    assert _usermod_stdin(monkeypatch, stdin) == 0

    assert password_install.verify_credentials("member@test.com", "Pässwort123") is not None


def test_password_stdin_refuses_invalid_utf8_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, password_install, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _usermod_stdin(monkeypatch, b"Passw\xe4rt123\n") == 1

    out = capsys.readouterr().out
    assert "not valid UTF-8" in out and "xe4" not in out and "position" not in out
    assert password_install.verify_credentials("member@test.com", "OldPassword123") is not None


class _Terminal:
    def isatty(self) -> bool:
        return True


def test_password_stdin_does_not_echo_a_terminal(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    typed = iter(["NewPassword123", "NewPassword123"])
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr(user_management.getpass, "getpass", lambda prompt="": next(typed))

    assert _run(monkeypatch, user_management.usermod, "--email", "member@test.com", "--password-stdin") == 0
    assert password_install.verify_credentials("member@test.com", "NewPassword123") is not None


def test_password_stdin_on_a_terminal_refuses_a_mismatched_confirmation(
    monkeypatch: pytest.MonkeyPatch, password_install
) -> None:
    typed = iter(["NewPassword123", "NewPassword124"])
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr(user_management.getpass, "getpass", lambda prompt="": next(typed))

    assert _run(monkeypatch, user_management.usermod, "--email", "member@test.com", "--password-stdin") == 1
    assert password_install.verify_credentials("member@test.com", "OldPassword123") is not None


@pytest.mark.parametrize("stdin", ["", "\n", "\r\n"])
def test_password_stdin_refuses_an_empty_password(
    monkeypatch: pytest.MonkeyPatch, password_install, stdin: str
) -> None:
    assert _usermod_stdin(monkeypatch, stdin) == 1

    assert password_install.verify_credentials("member@test.com", "OldPassword123") is not None


def test_password_stdin_excludes_password(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    assert _usermod_stdin(monkeypatch, "NewPassword123\n", "--password", "Other12345") == 2

    assert password_install.verify_credentials("member@test.com", "OldPassword123") is not None


def test_password_stdin_needs_an_account(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    monkeypatch.setattr(sys, "stdin", _stdin("NewPassword123\n"))

    assert _run(monkeypatch, user_management.usermod, "--password-stdin") == 2


def test_password_stdin_takes_the_account_by_its_username(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    monkeypatch.setattr(sys, "stdin", _stdin("NewPassword123\n"))

    assert _run(monkeypatch, user_management.usermod, "--user", "member", "--password-stdin") == 0

    assert password_install.verify_credentials("Member", "NewPassword123") is not None


def test_password_stdin_validates_the_strength(
    monkeypatch: pytest.MonkeyPatch, password_install, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _usermod_stdin(monkeypatch, "weak\n") == 1

    assert "Password validation failed" in capsys.readouterr().out
    assert password_install.verify_credentials("member@test.com", "OldPassword123") is not None


@pytest.fixture
def default_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> UserService:
    """An install with an administrator and a member; the member is the account the userdel tests try to delete,
    because the last administrator could not be deleted whatever installation the command opened."""
    monkeypatch.setattr("invokeai.app.services.config.get_config", lambda: SimpleNamespace(root_path=tmp_path))
    monkeypatch.setattr(user_management, "_config_file", None)
    monkeypatch.setenv("INVOKEAI_ROOT", str(tmp_path))
    (tmp_path / "invokeai.yaml").write_text('schema_version: "4.0.3"\n')
    users = _write_install(tmp_path, "databases", "admin@test.com", "OldPassword123")
    users.create(UserCreateRequest(email="member@test.com", username="Member", password="MemberPass123"))
    return users


_DELETE_MEMBER = ("userdel", "--email", "member@test.com", "--force")
_CHANGE_ADMIN = ("usermod", "--email", "admin@test.com", "--password", "NewPassword123")


@pytest.mark.parametrize("empty_option", ["--config=", "--root="])
@pytest.mark.parametrize("argv", [_CHANGE_ADMIN, _DELETE_MEMBER])
def test_an_empty_install_option_stops_the_command_before_it_opens_a_database(
    monkeypatch: pytest.MonkeyPatch, default_install: UserService, argv: tuple[str, ...], empty_option: str
) -> None:
    command, *options = argv

    assert _run(monkeypatch, getattr(user_management, command), empty_option, *options) == 1

    assert default_install.verify_credentials("admin@test.com", "OldPassword123") is not None
    assert default_install.get_by_email("member@test.com") is not None


@pytest.mark.parametrize("command", ["usermod", "userdel"])
def test_a_config_file_that_vanishes_before_loading_changes_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    default_install: UserService,
    command: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    alternate = tmp_path / "alternate.yaml"
    alternate.write_text('schema_version: "4.0.3"\ndb_dir: alternate-db\n')

    def ask(prompt: str = "") -> str:
        # The first question is the email; every later one is a confirmation.
        if alternate.exists():
            alternate.unlink()
            return "member@test.com"
        return "yes"

    monkeypatch.setattr("builtins.input", ask)

    assert _run(monkeypatch, getattr(user_management, command), "--config", "alternate.yaml") == 1

    out = capsys.readouterr().out
    assert "alternate.yaml does not exist" in out
    assert "Traceback" not in out
    assert default_install.get_by_email("member@test.com") is not None
    assert default_install.verify_credentials("admin@test.com", "OldPassword123") is not None


@pytest.mark.parametrize("option", ["--config=", "--config=missing.yaml", "--root=", "--config=malformed.yaml"])
def test_userlist_json_reports_an_unusable_install_as_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    default_install: UserService,
    capsys: pytest.CaptureFixture[str],
    option: str,
) -> None:
    (tmp_path / "malformed.yaml").write_text("schema_version: [unclosed\n")

    assert _run(monkeypatch, user_management.userlist, "--json", option) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error" in json.loads(captured.err)


_SECRET_URL = "mysql+pymysql://u:SENTINEL123@h/db"


@pytest.fixture
def real_config_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]):
    """The commands read the real `get_config`, which caches, from `INVOKEAI_ROOT`."""
    from invokeai.app.services.config import get_config
    from invokeai.backend.util.logging import InvokeAILogger

    get_config.cache_clear()
    monkeypatch.setenv("INVOKEAI_ROOT", str(tmp_path))
    monkeypatch.setattr(user_management, "_config_file", None)
    monkeypatch.setattr(user_management, "_json_errors", False)
    # The app logger got its console handler when a module was imported, bound to pytest's global capture. Replace it
    # with one bound to this test's stderr, so a log line the command writes reaches `capfd`.
    app_logger = logging.getLogger("InvokeAI")
    handlers = list(app_logger.handlers)
    app_logger.handlers.clear()
    monkeypatch.setattr(InvokeAILogger, "loggers", {})
    InvokeAILogger.get_logger()
    capfd.readouterr()
    yield tmp_path
    app_logger.handlers[:] = handlers
    get_config.cache_clear()


_BROKEN_CONFIGS = {
    "invalid": f'schema_version: "4.0.3"\ndb_url: [ "{_SECRET_URL}" ]\n',
    "not_yaml": f'schema_version: "4.0.3"\ndb_url: "{_SECRET_URL}\n',
}
_COMMANDS = {
    "userlist_json": ("userlist", ["--json"]),
    "userlist": ("userlist", []),
    "usermod": ("usermod", ["--email", "a@test.com", "--password", "NewPassword123"]),
}


@pytest.mark.parametrize("explicit", [True, False], ids=["config_option", "root_file"])
@pytest.mark.parametrize("command", _COMMANDS)
@pytest.mark.parametrize("broken", _BROKEN_CONFIGS)
def test_a_broken_config_file_is_reported_without_the_values_in_it(
    monkeypatch: pytest.MonkeyPatch,
    real_config_root: Path,
    capfd: pytest.CaptureFixture[str],
    broken: str,
    command: str,
    explicit: bool,
) -> None:
    name = "bad.yaml" if explicit else "invokeai.yaml"
    (real_config_root / name).write_text(_BROKEN_CONFIGS[broken])
    entry, options = _COMMANDS[command]

    assert _run(monkeypatch, getattr(user_management, entry), *(["--config", name] if explicit else []), *options) == 1

    captured = capfd.readouterr()
    assert "SENTINEL123" not in captured.out + captured.err
    assert name in captured.out + captured.err
    if broken == "invalid":
        assert "db_url" in captured.out + captured.err


@pytest.mark.parametrize("config_option", [[], ["--config", "missing.yaml"]], ids=["no_config", "missing_config"])
def test_userlist_json_reports_an_invalid_environment_as_one_json_object(
    monkeypatch: pytest.MonkeyPatch,
    real_config_root: Path,
    capfd: pytest.CaptureFixture[str],
    config_option: list[str],
) -> None:
    monkeypatch.setenv("INVOKEAI_PORT", "invalid")

    assert _run(monkeypatch, user_management.userlist, "--json", *config_option) == 1

    captured = capfd.readouterr()
    assert captured.out == ""
    assert "port" in json.loads(captured.err)["error"]


def test_userlist_json_logs_nothing_before_a_failure(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    # A database file that has not been migrated: opening it logs "Initializing database" first.
    (real_config_root / "databases").mkdir()
    (real_config_root / "databases" / "invokeai.db").touch()

    assert _run(monkeypatch, user_management.userlist, "--json") == 1

    captured = capfd.readouterr()
    assert captured.out == ""
    assert "error" in json.loads(captured.err)


def test_userlist_json_logs_nothing_beside_the_users(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")
    capfd.readouterr()

    assert _run(monkeypatch, user_management.userlist, "--json") == 0

    captured = capfd.readouterr()
    assert "admin@test.com" in [user["email"] for user in json.loads(captured.out)]
    assert captured.err == ""


def _installation(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], *argv: str, as_json: bool = True
) -> Any:
    assert _run(monkeypatch, user_management.userlist, "--installation", *(["--json"] if as_json else []), *argv) == 0
    captured = capfd.readouterr()
    assert captured.err == ""
    return json.loads(captured.out) if as_json else captured.out


def test_installation_names_the_root_config_file_and_sqlite_database(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    root = real_config_root.resolve()

    info = _installation(monkeypatch, capfd)

    assert re.fullmatch(r"[0-9a-f]{64}", info.pop("database_id"))
    assert info == {
        "root": str(root),
        "config_file": str(root / "invokeai.yaml"),
        "database": str(root / "databases" / "invokeai.db"),
        "database_set_by": None,
    }
    assert not (root / "databases").exists()


def test_installation_follows_the_root_and_config_options(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    other = real_config_root / "other-root"
    other.mkdir()
    (other / "alternate.yaml").write_text('schema_version: "4.0.3"\ndb_dir: alternate-db\n')

    info = _installation(monkeypatch, capfd, "--root", str(other), "--config", "alternate.yaml")

    assert info["root"] == str(other.resolve())
    assert info["config_file"] == str((other / "alternate.yaml").resolve())
    assert info["database"] == str((other / "alternate-db" / "invokeai.db").resolve())


def test_installation_hides_the_url_of_an_external_database(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    (real_config_root / "invokeai.yaml").write_text(f'schema_version: "4.0.3"\ndb_url: "{_SECRET_URL}"\n')

    assert _installation(monkeypatch, capfd, as_json=False).count("external database") == 1
    info = _installation(monkeypatch, capfd)

    assert info["database"] == "external database"
    assert info["database_set_by"] is None
    assert "SENTINEL123" not in json.dumps(info)


@pytest.mark.parametrize(
    ("variable", "value"), [("INVOKEAI_DB_URL", _SECRET_URL), ("INVOKEAI_DB_DIR", "env-databases")]
)
def test_installation_names_the_environment_variable_that_sets_the_database(
    monkeypatch: pytest.MonkeyPatch,
    real_config_root: Path,
    capfd: pytest.CaptureFixture[str],
    variable: str,
    value: str,
) -> None:
    monkeypatch.setenv(variable, value)

    info = _installation(monkeypatch, capfd)

    assert info["database_set_by"] == variable
    assert "SENTINEL123" not in json.dumps(info)


def test_installation_prints_lines_without_json(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    root = real_config_root.resolve()
    monkeypatch.setenv("INVOKEAI_DB_DIR", "env-databases")

    assert _installation(monkeypatch, capfd, as_json=False).splitlines() == [
        f"Root: {root}",
        f"Config file: {root / 'invokeai.yaml'}",
        f"Database: {root / 'env-databases' / 'invokeai.db'} (set by INVOKEAI_DB_DIR)",
    ]


@pytest.mark.parametrize(
    ("entry", "argv", "stdin"),
    [
        ("userlist", ["--json"], ""),
        ("userlist", [], ""),
        ("usermod", ["--email=a@b.c", "--password-stdin"], "Passw0rd123\n"),
    ],
)
def test_an_invalid_environment_leaks_no_value_from_a_fresh_process(
    tmp_path: Path, entry: str, argv: list[str], stdin: str
) -> None:
    # The leak was at import time (`users_default` builds a logger from `get_config`), which only a fresh process runs.
    import os
    import subprocess

    code = (
        "import sys; from invokeai.app.util.user_management import %s as command; "
        "sys.argv = ['invoke-command', *%r]; command()" % (entry, argv)
    )
    env = {
        **os.environ,
        "INVOKEAI_ROOT": str(tmp_path),
        "INVOKEAI_PORT": "S3cretPw9",
        "CUDA_VISIBLE_DEVICES": "-1",
        "PYTHONUTF8": "1",
    }

    result = subprocess.run(
        [sys.executable, "-c", code],
        input=stdin,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )

    assert result.returncode == 1
    assert "S3cretPw9" not in result.stdout + result.stderr
    if entry == "userlist" and argv:
        assert result.stdout == ""
        assert "port" in json.loads(result.stderr)["error"]
    else:
        assert "❌" in result.stdout


def _database_id(monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str], *argv: str) -> str:
    return _installation(monkeypatch, capfd, *argv)["database_id"]


def test_the_installation_id_is_stable_and_follows_the_database(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    default_id = _database_id(monkeypatch, capfd)

    assert default_id == _database_id(monkeypatch, capfd)
    monkeypatch.setenv("INVOKEAI_DB_DIR", "elsewhere")
    assert _database_id(monkeypatch, capfd) != default_id


def test_a_matching_database_id_lets_the_command_run(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    users = _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")
    expected = _database_id(monkeypatch, capfd)

    argv = ("--expect-database-id", expected, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 0

    assert users.verify_credentials("admin@test.com", "NewPassword123") is not None


def test_a_mismatching_database_id_stops_the_command_before_it_changes_anything(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    users = _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")

    argv = ("--expect-database-id", "0" * 64, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 3

    assert "changed since the accounts were listed" in capfd.readouterr().out
    assert users.verify_credentials("admin@test.com", "OldPassword123") is not None


def test_a_config_change_after_listing_leaves_both_databases_alone(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    first = _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")
    second = _write_install(real_config_root, "selected", "admin@test.com", "OldPassword123")
    listed = _database_id(monkeypatch, capfd)
    (real_config_root / "invokeai.yaml").write_text('schema_version: "4.0.3"\ndb_dir: selected\n')

    argv = ("--expect-database-id", listed, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 3

    assert first.verify_credentials("admin@test.com", "OldPassword123") is not None
    assert second.verify_credentials("admin@test.com", "OldPassword123") is not None


def test_a_mismatching_database_id_is_a_json_error_under_json(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")
    capfd.readouterr()

    assert _run(monkeypatch, user_management.userlist, "--json", "--expect-database-id", "0" * 64) == 3

    captured = capfd.readouterr()
    assert captured.out == ""
    assert "changed since the accounts were listed" in json.loads(captured.err)["error"]


def test_an_empty_expected_database_id_is_refused(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    assert _run(monkeypatch, user_management.userlist, "--json", "--expect-database-id=") == 1

    assert "--expect-database-id is empty" in json.loads(capfd.readouterr().err)["error"]


def test_a_failing_migration_backup_changes_no_database(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    from invokeai.app.services.config import config_default

    selected = _write_install(real_config_root, "selected", "admin@test.com", "OldPassword123")
    default = _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")
    (real_config_root / "invokeai.yaml").write_text('schema_version: "4.0.2"\ndb_dir: selected\n')
    real_copy = config_default.shutil.copy

    def copy(src: Any, dst: Any, *args: Any, **kwargs: Any) -> Any:
        if str(dst).endswith(".bak"):
            raise FileNotFoundError(2, "No such file or directory", str(dst))
        return real_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(config_default.shutil, "copy", copy)

    argv = ("--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 1

    out = capfd.readouterr().out
    assert "invokeai.yaml.bak" in out
    assert "does not exist" not in out
    assert selected.verify_credentials("admin@test.com", "OldPassword123") is not None
    assert default.verify_credentials("admin@test.com", "OldPassword123") is not None


class _AsciiStdout(io.TextIOWrapper):
    def __init__(self) -> None:
        super().__init__(io.BytesIO(), encoding="ascii")


def test_a_refusal_keeps_its_exit_status_when_stdout_cannot_encode_the_marker(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")
    stdout = _AsciiStdout()
    monkeypatch.setattr(sys, "stdout", stdout)

    argv = ("--expect-database-id", "0" * 64, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 3

    stdout.flush()
    text = stdout.buffer.getvalue().decode("ascii")  # type: ignore[attr-defined]
    assert "changed since the accounts were listed" in text
    assert "Traceback" not in text + capfd.readouterr().err


@pytest.mark.parametrize("command", ["usermod", "userdel"])
def test_a_mismatching_database_id_stops_an_interactive_command_before_it_asks_anything(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, command: str
) -> None:
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "")
    monkeypatch.setattr("getpass.getpass", lambda prompt="": asked.append(prompt) or "")

    assert _run(monkeypatch, getattr(user_management, command), "--expect-database-id", "0" * 64) == 3

    assert asked == []


def test_the_configuration_that_was_checked_is_the_one_the_command_uses(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    first = _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")
    second = _write_install(real_config_root, "selected", "admin@test.com", "OldPassword123")
    listed = _database_id(monkeypatch, capfd)
    answers = iter(["admin@test.com", "Renamed", "n", "n"])

    def ask(prompt: str = "") -> str:
        # The configuration changes while the command waits for its first answer.
        (real_config_root / "invokeai.yaml").write_text('schema_version: "4.0.3"\ndb_dir: selected\n')
        return next(answers)

    monkeypatch.setattr("builtins.input", ask)

    assert _run(monkeypatch, user_management.usermod, "--expect-database-id", listed) == 0

    assert first.get_by_email("admin@test.com").username == "Renamed"
    assert second.get_by_email("admin@test.com").username == "Admin"


def test_a_changed_database_is_refused_before_anything_is_created(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    _write_install(real_config_root, "databases", "admin@test.com", "OldPassword123")
    listed = _database_id(monkeypatch, capfd)
    (real_config_root / "invokeai.yaml").write_text('schema_version: "4.0.3"\ndb_dir: not-there\n')

    argv = ("--expect-database-id", listed, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 3

    assert not (real_config_root / "not-there").exists()


def test_a_config_file_that_vanished_is_named_even_when_given_by_a_relative_path(tmp_path: Path) -> None:
    root = tmp_path / "root"
    root.mkdir()
    requested = root / ".." / "x.yaml"
    gone = FileNotFoundError(2, "No such file or directory", str((tmp_path / "x.yaml").resolve()))

    assert "does not exist" in user_management._config_failure(gone, requested)


def _link_directory(link: Path, target: Path) -> None:
    """Make `link` point at `target`: a symlink, or a junction where symlinks need a privilege."""
    if link.is_symlink() or link.exists():
        link.rmdir() if not link.is_symlink() else link.unlink()
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        try:
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
        except (ImportError, OSError):
            pytest.skip("neither a symlink nor a junction can be made here")


@pytest.fixture
def linked_databases(real_config_root: Path):
    """Databases A and B with the same account, and `invokeai.yaml` selecting the directory link `current`, which
    points at A."""
    first = _write_install(real_config_root, "dir-a", "admin@test.com", "OldPassword123")
    second = _write_install(real_config_root, "dir-b", "admin@test.com", "OldPassword123")
    _link_directory(real_config_root / "current", real_config_root / "dir-a")
    (real_config_root / "invokeai.yaml").write_text('schema_version: "4.0.3"\ndb_dir: current\n')
    return real_config_root, first, second


def test_the_database_that_passed_the_check_is_the_one_opened_after_a_prompt(
    monkeypatch: pytest.MonkeyPatch, linked_databases, capfd: pytest.CaptureFixture[str]
) -> None:
    root, first, second = linked_databases
    listed = _database_id(monkeypatch, capfd)
    answers = iter(["admin@test.com", "Renamed", "n", "n"])

    def ask(prompt: str = "") -> str:
        # The link is pointed at the other database while the command waits for its first answer.
        _link_directory(root / "current", root / "dir-b")
        return next(answers)

    monkeypatch.setattr("builtins.input", ask)

    assert _run(monkeypatch, user_management.usermod, "--expect-database-id", listed) == 0

    assert first.get_by_email("admin@test.com").username == "Renamed"
    assert second.get_by_email("admin@test.com").username == "Admin"


def test_a_link_pointed_at_another_database_before_the_run_is_refused(
    monkeypatch: pytest.MonkeyPatch, linked_databases, capfd: pytest.CaptureFixture[str]
) -> None:
    root, first, second = linked_databases
    listed = _database_id(monkeypatch, capfd)
    _link_directory(root / "current", root / "dir-b")

    argv = ("--expect-database-id", listed, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 3

    assert first.verify_credentials("admin@test.com", "OldPassword123") is not None
    assert second.verify_credentials("admin@test.com", "OldPassword123") is not None


def _password_hash(database: Path) -> str:
    import sqlite3

    with contextlib.closing(sqlite3.connect(database)) as conn:
        return conn.execute("SELECT password_hash FROM users WHERE email = 'admin@test.com'").fetchone()[0]


@pytest.mark.parametrize("interactive", [False, True])
def test_a_database_file_that_is_a_link_is_refused_before_anything_is_asked_or_opened(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str], interactive: bool
) -> None:
    import sqlite3

    _write_install(real_config_root, "real", "admin@test.com", "OldPassword123")
    # A link names its own -wal and -shm files: move what the install wrote into the database file first.
    with contextlib.closing(sqlite3.connect(real_config_root / "real" / "invokeai.db")) as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    directory = real_config_root / "databases"
    directory.mkdir()
    try:
        os.symlink(real_config_root / "real" / "invokeai.db", directory / "invokeai.db")
    except OSError:
        pytest.skip("a file symlink cannot be made here")
    before = _password_hash(directory / "invokeai.db")
    listed = _database_id(monkeypatch, capfd)
    asked: list[str] = []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "")
    monkeypatch.setattr("getpass.getpass", lambda prompt="": asked.append(prompt) or "")
    argv = [] if interactive else ["--email", "admin@test.com", "--password", "NewPassword123"]

    assert _run(monkeypatch, user_management.usermod, "--expect-database-id", listed, *argv) == 1

    out = capfd.readouterr().out
    assert "A database file that is a link" in out
    assert "without --expect-database-id" in out
    assert asked == []
    assert _password_hash(directory / "invokeai.db") == before

    # Without the option the link is opened as the server opens it.
    argv = ["--email", "admin@test.com", "--password", "NewPassword123"]
    assert _run(monkeypatch, user_management.usermod, *argv) == 0
    assert _password_hash(directory / "invokeai.db") != before


def test_a_database_file_whose_name_differs_in_case_on_disk_is_bound(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    import sqlite3

    _write_install(real_config_root, "source", "admin@test.com", "OldPassword123")
    directory = real_config_root / "databases"
    directory.mkdir()
    on_disk = directory / "InvokeAI.db"
    source, copy = sqlite3.connect(real_config_root / "source" / "invokeai.db"), sqlite3.connect(on_disk)
    source.backup(copy)
    source.close()
    copy.close()
    if not (directory / "invokeai.db").exists():
        pytest.skip("the file system is case-sensitive")
    before = _password_hash(on_disk)
    listed = _database_id(monkeypatch, capfd)

    argv = ("--expect-database-id", listed, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 0

    assert _password_hash(on_disk) != before


@pytest.mark.parametrize("option", ["read_default_file=/etc/other.cnf", "read_default_group=client"])
def test_a_database_url_that_uses_an_option_file_is_refused_before_connecting(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str], option: str
) -> None:
    url = f"mysql+pymysql://u:SENTINEL123@dbhost/dbname?{option}"
    (real_config_root / "invokeai.yaml").write_text(f'schema_version: "4.0.3"\ndb_url: "{url}"\n')
    listed = _database_id(monkeypatch, capfd)
    opened: list[object] = []
    monkeypatch.setattr(
        "invokeai.app.services.shared.database.startup.open_database", lambda *args, **kwargs: opened.append(args)
    )

    argv = ("--expect-database-id", listed, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 1

    captured = capfd.readouterr()
    assert option.split("=")[0] in captured.out
    assert "without --expect-database-id" in captured.out
    assert "SENTINEL123" not in captured.out + captured.err
    assert "dbhost" not in captured.out + captured.err
    assert option.split("=")[1] not in captured.out
    assert opened == []


def _socket_database(monkeypatch: pytest.MonkeyPatch, root: Path, socket: str) -> list[str]:
    """An install whose `db_url` reaches its server through `socket`, and a recorder that stands in for opening the
    database: it notes the socket the config names and stops the command with exit status 7."""
    url = f"mysql+pymysql://u:SENTINEL123@dbhost/dbname?unix_socket={socket}"
    (root / "invokeai.yaml").write_text(f'schema_version: "4.0.3"\ndb_url: "{url}"\n')
    opened: list[str] = []

    def record(config: Any, logger: Any) -> None:
        from invokeai.app.services.shared.database.database import parse_database_url

        opened.append(parse_database_url(config.db_url).query["unix_socket"])
        raise SystemExit(7)

    monkeypatch.setattr("invokeai.app.services.shared.database.startup.open_database", record)
    return opened


def test_a_relative_socket_is_bound_to_the_directory_it_was_listed_from(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    for name in ("a", "b"):
        (real_config_root / name).mkdir()
    opened = _socket_database(monkeypatch, real_config_root, "mysql.sock")
    monkeypatch.chdir(real_config_root / "a")
    listed = _database_id(monkeypatch, capfd)
    argv = ("--expect-database-id", listed, "--email", "admin@test.com", "--password", "NewPassword123")

    monkeypatch.chdir(real_config_root / "b")
    assert _run(monkeypatch, user_management.usermod, *argv) == 3

    out = capfd.readouterr()
    assert "SENTINEL123" not in out.out + out.err
    assert opened == []

    monkeypatch.chdir(real_config_root / "a")
    assert _run(monkeypatch, user_management.usermod, *argv) == 7
    assert opened == [os.path.realpath(real_config_root / "a" / "mysql.sock")]


def test_a_socket_behind_a_link_is_opened_where_it_was_listed_after_a_prompt(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    for name in ("dir-a", "dir-b"):
        (real_config_root / name).mkdir()
    _link_directory(real_config_root / "run", real_config_root / "dir-a")
    opened = _socket_database(monkeypatch, real_config_root, (real_config_root / "run" / "mysql.sock").as_posix())
    listed = _database_id(monkeypatch, capfd)

    def ask(prompt: str = "") -> str:
        _link_directory(real_config_root / "run", real_config_root / "dir-b")
        return "admin@test.com"

    monkeypatch.setattr("builtins.input", ask)

    assert _run(monkeypatch, user_management.usermod, "--expect-database-id", listed) == 7

    assert opened == [os.path.realpath(real_config_root / "dir-a" / "mysql.sock")]


def test_a_socket_behind_a_link_pointed_elsewhere_before_the_run_is_refused(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    for name in ("dir-a", "dir-b"):
        (real_config_root / name).mkdir()
    _link_directory(real_config_root / "run", real_config_root / "dir-a")
    opened = _socket_database(monkeypatch, real_config_root, (real_config_root / "run" / "mysql.sock").as_posix())
    listed = _database_id(monkeypatch, capfd)
    _link_directory(real_config_root / "run", real_config_root / "dir-b")

    argv = ("--expect-database-id", listed, "--email", "admin@test.com", "--password", "NewPassword123")
    assert _run(monkeypatch, user_management.usermod, *argv) == 3

    out = capfd.readouterr()
    assert "SENTINEL123" not in out.out + out.err
    assert opened == []


def test_an_unreadable_database_url_under_expect_database_id_is_a_json_error_without_the_url(
    monkeypatch: pytest.MonkeyPatch, real_config_root: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    url = "mysql+pymysql://u:SENTINEL@123@dbhost/db?unix_socket=mysql.sock"
    (real_config_root / "invokeai.yaml").write_text(f'schema_version: "4.0.3"\ndb_url: "{url}"\n')

    assert _run(monkeypatch, user_management.userlist, "--json", "--expect-database-id", "0" * 64) == 1

    captured = capfd.readouterr()
    assert "cannot be read" in json.loads(captured.err)["error"]
    assert "SENTINEL" not in captured.out + captured.err


def test_usermod_changes_email_and_manages_proxy_identities(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    _db, users = work_fixture
    users.create(UserCreateRequest(email="mod-admin@test.com", password="AdminPass123", is_admin=True))
    person = users.create(UserCreateRequest(email="person@test.com", password="PersonPass123"))
    before = users.get(person.user_id)
    assert before is not None

    assert _run(monkeypatch, user_management.usermod, "-u", "person@test.com", "--link-proxy-id", "alice") == 0
    (identity,) = users.list_identities(person.user_id)
    assert (identity.provider, identity.subject) == ("proxy", "alice")
    # Linking changes nobody's sessions; a second account cannot take the same id.
    assert users.get(person.user_id).token_epoch == before.token_epoch  # type: ignore[union-attr]
    assert _run(monkeypatch, user_management.usermod, "-u", "mod-admin@test.com", "--link-proxy-id", "alice") == 1

    capsys.readouterr()
    assert _run(monkeypatch, user_management.usermod, "-u", "person@test.com", "--list-identities") == 0
    assert identity.identity_id in capsys.readouterr().out

    assert (
        _run(
            monkeypatch,
            user_management.usermod,
            "-u",
            "person@test.com",
            "--unlink-identity",
            identity.identity_id,
        )
        == 0
    )
    assert users.list_identities(person.user_id) == []
    after_unlink = users.get(person.user_id)
    assert after_unlink is not None and after_unlink.token_epoch > before.token_epoch

    assert _run(monkeypatch, user_management.usermod, "-u", "person@test.com", "--new-email", "Renamed@Test.com") == 0
    renamed = users.get(person.user_id)
    assert renamed is not None and renamed.email == "Renamed@test.com"
    assert renamed.token_epoch > after_unlink.token_epoch
    # Duplicate emails, and identity flags without --user, are refused.
    capsys.readouterr()
    assert (
        _run(monkeypatch, user_management.usermod, "-u", "Renamed@test.com", "--new-email", "mod-admin@test.com") == 1
    )
    assert "already exists" in capsys.readouterr().out
    assert _run(monkeypatch, user_management.usermod, "--list-identities") == 2


def test_usermod_lists_identities_without_claiming_an_update(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str]
) -> None:
    _db, users = work_fixture
    users.create(UserCreateRequest(email="lister@test.com", password="ListerPass123"))
    capsys.readouterr()
    assert _run(monkeypatch, user_management.usermod, "-u", "lister@test.com", "--list-identities") == 0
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
        "-u",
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
    assert _run(monkeypatch, user_management.usermod, "-u", "taken@test.com", "--link-proxy-id", "pid") == 1


@pytest.mark.parametrize("value", ["", "  "])
def test_usermod_refuses_a_blank_new_email(
    monkeypatch: pytest.MonkeyPatch, work_fixture, capsys: pytest.CaptureFixture[str], value: str
) -> None:
    _db, users = work_fixture
    person = users.create(UserCreateRequest(email="blank@test.com", password="BlankPass123"))
    capsys.readouterr()

    assert _run(monkeypatch, user_management.usermod, "-u", "blank@test.com", "--new-email", value) == 2
    assert "--new-email cannot be blank" in capsys.readouterr().err
    assert users.get(person.user_id) == person


def test_usermod_links_an_id_with_its_unicode_spaces(monkeypatch: pytest.MonkeyPatch, work_fixture) -> None:
    _db, users = work_fixture
    person = users.create(UserCreateRequest(email="nbsp@test.com", password="NbspPass123"))

    assert _run(monkeypatch, user_management.usermod, "-u", "nbsp@test.com", "--link-proxy-id", " alice\u00a0\t") == 0

    assert [identity.subject for identity in users.list_identities(person.user_id)] == ["alice\u00a0"]
