from pathlib import Path

import pytest

from invokeai.app.api_app import _admin_account_message
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.users.users_common import UserCreateRequest, UserUpdateRequest
from invokeai.app.services.users.users_default import UserService


@pytest.fixture(autouse=True)
def _no_database_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("INVOKEAI_DB_DIR", "INVOKEAI_DB_URL"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def user_service(database: Database) -> UserService:
    return UserService(database)


def _config(root: Path, multiuser: bool = True, **settings: object) -> InvokeAIAppConfig:
    config = InvokeAIAppConfig(multiuser=multiuser, **settings)
    config._root = root
    return config


@pytest.fixture
def config(tmp_path: Path) -> InvokeAIAppConfig:
    return _config(tmp_path)


def _admin(email: str) -> UserCreateRequest:
    return UserCreateRequest(email=email, display_name="Admin", password="AdminPassword123", is_admin=True)


def test_names_the_administrator_and_the_installation(user_service: UserService, config: InvokeAIAppConfig):
    user_service.create(_admin("admin@example.com"))

    lines = _admin_account_message(config, user_service)

    assert lines[0] == "Administrator account: admin@example.com"
    assert "Reset password in the Invoke launcher" in lines[1]
    assert lines[2:] == [f"  Root: {config.root_path}", f"  Database: {config.db_path}"]


def test_builds_no_command_from_an_email_or_path_a_shell_would_expand(user_service: UserService, tmp_path: Path):
    other = user_service.create(_admin("admin@example.com"))
    user_service.create(_admin("admin$team@example.com"))
    user_service.update(other.user_id, UserUpdateRequest(is_active=False))
    root = tmp_path / "in$voke"

    lines = _admin_account_message(_config(root), user_service)

    assert lines[0] == "Administrator account: admin$team@example.com"
    assert f"  Root: {root.resolve()}" in lines
    assert not any("admin@example.com" in line for line in lines)
    assert not any("--email" in line or "--password" in line for line in lines)
    assert not any("$" in line for line in lines if "invoke-" in line)


def test_points_to_setup_when_no_administrator_exists(user_service: UserService, config: InvokeAIAppConfig):
    lines = _admin_account_message(config, user_service)

    assert "No administrator account yet" in lines[0]
    assert "invoke-useradd --admin" in lines[0]
    assert "as --root" in lines[0]
    assert not any("invoke-usermod" in line for line in lines)
    assert f"  Root: {config.root_path}" in lines


def test_prints_nothing_in_single_user_mode(user_service: UserService, tmp_path: Path):
    user_service.create(_admin("admin@example.com"))

    assert _admin_account_message(_config(tmp_path, multiuser=False), user_service) == []


def test_skips_a_deactivated_administrator(user_service: UserService, config: InvokeAIAppConfig):
    first = user_service.create(_admin("first@example.com"))
    user_service.create(_admin("second@example.com"))
    user_service.update(first.user_id, UserUpdateRequest(is_active=False))

    lines = _admin_account_message(config, user_service)

    assert lines[0] == "Administrator account: second@example.com"
    assert "first@example.com" not in "\n".join(lines)


def test_names_a_config_file_outside_the_root(user_service: UserService, tmp_path: Path):
    config = _config(tmp_path)
    config._config_file = tmp_path / "elsewhere" / "alternate.yaml"

    lines = _admin_account_message(config, user_service)

    assert f"  Config file: {tmp_path / 'elsewhere' / 'alternate.yaml'}" in lines


def test_shows_an_external_database_without_its_url(
    user_service: UserService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    url = "mariadb+pymysql://invoke:hunter2@db.example/invokeai"

    lines = _admin_account_message(_config(tmp_path, db_url=url), user_service)

    assert lines[-1] == "  Database: external database (db_url in the config file)"
    assert "hunter2" not in "\n".join(lines)


def test_names_the_environment_variable_that_selects_the_database(
    user_service: UserService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("INVOKEAI_DB_URL", "mariadb+pymysql://invoke:hunter2@db.example/invokeai")

    lines = _admin_account_message(_config(tmp_path), user_service)

    assert lines[-1] == ("  Database: external database (set by INVOKEAI_DB_URL; set it the same way for the command)")
    assert "hunter2" not in "\n".join(lines)
