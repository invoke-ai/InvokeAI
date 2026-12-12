"""Coverage for the user-management commands: account deletion, and moving work to and from single-user mode."""

import io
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
    answers = iter(["setup-admin@test.com", "Setup Admin", ""])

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
    users.create(UserCreateRequest(email=email, display_name="Admin", password=password, is_admin=True))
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

    assert alternate_users.authenticate("admin@test.com", "NewPassword123") is not None
    assert alternate_users.authenticate("admin@test.com", "OldPassword123") is None
    assert default_users.authenticate("admin@test.com", "OldPassword123") is not None


def test_a_config_file_that_does_not_exist_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("invokeai.app.services.config.get_config", lambda: SimpleNamespace(root_path=tmp_path))
    monkeypatch.setattr(user_management, "_config_file", None)
    users = _write_install(tmp_path, "databases", "admin@test.com", "OldPassword123")

    argv = ("--config", "typo.yaml", "--email", "admin@test.com", "--password", "NewPassword123")

    assert _run(monkeypatch, user_management.usermod, *argv) == 1
    assert "typo.yaml" in capsys.readouterr().out
    assert users.authenticate("admin@test.com", "OldPassword123") is not None


@pytest.fixture
def password_install(work_fixture):
    _, users = work_fixture
    users.create(UserCreateRequest(email="member@test.com", display_name="Member", password="OldPassword123"))
    return users


def _stdin(data: str | bytes) -> io.TextIOWrapper:
    return io.TextIOWrapper(io.BytesIO(data if isinstance(data, bytes) else data.encode("utf-8")), encoding="cp1252")


def _usermod_stdin(monkeypatch: pytest.MonkeyPatch, stdin: str | bytes, *argv: str) -> int:
    monkeypatch.setattr(sys, "stdin", _stdin(stdin))
    return _run(monkeypatch, user_management.usermod, "--email", "member@test.com", "--password-stdin", *argv)


def test_usermod_reads_the_new_password_from_stdin(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    assert _usermod_stdin(monkeypatch, "NewPassword123\n") == 0

    assert password_install.authenticate("member@test.com", "NewPassword123") is not None
    assert password_install.authenticate("member@test.com", "OldPassword123") is None


def test_password_stdin_strips_only_the_line_ending(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    assert _usermod_stdin(monkeypatch, " New Password123 \r\nignored\n") == 0

    assert password_install.authenticate("member@test.com", " New Password123 ") is not None


@pytest.mark.parametrize("stdin", ["Pässwort123\n", "\ufeffPässwort123\r\n"])
def test_password_stdin_decodes_utf8_whatever_the_console_encoding(
    monkeypatch: pytest.MonkeyPatch, password_install, stdin: str | bytes
) -> None:
    # The wrapper's own encoding is cp1252, as on a Windows console: reading through it would store `PÃ¤sswort123`.
    assert _usermod_stdin(monkeypatch, stdin) == 0

    assert password_install.authenticate("member@test.com", "Pässwort123") is not None


def test_password_stdin_refuses_invalid_utf8_without_echoing_it(
    monkeypatch: pytest.MonkeyPatch, password_install, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _usermod_stdin(monkeypatch, b"Passw\xe4rt123\n") == 1

    out = capsys.readouterr().out
    assert "not valid UTF-8" in out and "xe4" not in out and "position" not in out
    assert password_install.authenticate("member@test.com", "OldPassword123") is not None


class _Terminal:
    def isatty(self) -> bool:
        return True


def test_password_stdin_does_not_echo_a_terminal(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    typed = iter(["NewPassword123", "NewPassword123"])
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr(user_management.getpass, "getpass", lambda prompt="": next(typed))

    assert _run(monkeypatch, user_management.usermod, "--email", "member@test.com", "--password-stdin") == 0
    assert password_install.authenticate("member@test.com", "NewPassword123") is not None


def test_password_stdin_on_a_terminal_refuses_a_mismatched_confirmation(
    monkeypatch: pytest.MonkeyPatch, password_install
) -> None:
    typed = iter(["NewPassword123", "NewPassword124"])
    monkeypatch.setattr(sys, "stdin", _Terminal())
    monkeypatch.setattr(user_management.getpass, "getpass", lambda prompt="": next(typed))

    assert _run(monkeypatch, user_management.usermod, "--email", "member@test.com", "--password-stdin") == 1
    assert password_install.authenticate("member@test.com", "OldPassword123") is not None


@pytest.mark.parametrize("stdin", ["", "\n", "\r\n"])
def test_password_stdin_refuses_an_empty_password(
    monkeypatch: pytest.MonkeyPatch, password_install, stdin: str
) -> None:
    assert _usermod_stdin(monkeypatch, stdin) == 1

    assert password_install.authenticate("member@test.com", "OldPassword123") is not None


def test_password_stdin_excludes_password(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    assert _usermod_stdin(monkeypatch, "NewPassword123\n", "--password", "Other12345") == 2

    assert password_install.authenticate("member@test.com", "OldPassword123") is not None


def test_password_stdin_needs_an_email(monkeypatch: pytest.MonkeyPatch, password_install) -> None:
    monkeypatch.setattr(sys, "stdin", _stdin("NewPassword123\n"))

    assert _run(monkeypatch, user_management.usermod, "--password-stdin") == 2


def test_password_stdin_validates_the_strength(
    monkeypatch: pytest.MonkeyPatch, password_install, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _usermod_stdin(monkeypatch, "weak\n") == 1

    assert "Password validation failed" in capsys.readouterr().out
    assert password_install.authenticate("member@test.com", "OldPassword123") is not None


@pytest.fixture
def default_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> UserService:
    """An install with an administrator and a member; the member is the account the userdel tests try to delete,
    because the last administrator could not be deleted whatever installation the command opened."""
    monkeypatch.setattr("invokeai.app.services.config.get_config", lambda: SimpleNamespace(root_path=tmp_path))
    monkeypatch.setattr(user_management, "_config_file", None)
    monkeypatch.setenv("INVOKEAI_ROOT", str(tmp_path))
    (tmp_path / "invokeai.yaml").write_text('schema_version: "4.0.3"\n')
    users = _write_install(tmp_path, "databases", "admin@test.com", "OldPassword123")
    users.create(UserCreateRequest(email="member@test.com", display_name="Member", password="MemberPass123"))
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

    assert default_install.authenticate("admin@test.com", "OldPassword123") is not None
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
    assert default_install.authenticate("admin@test.com", "OldPassword123") is not None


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
