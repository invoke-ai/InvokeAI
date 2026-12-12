from pathlib import Path

import pytest

from invokeai.app.api_app import _admin_account_message
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.users.users_common import UserCreateRequest, UserUpdateRequest
from invokeai.app.services.users.users_default import UserService


@pytest.fixture
def user_service(database: Database) -> UserService:
    return UserService(database)


def _config(root: Path, multiuser: bool) -> InvokeAIAppConfig:
    config = InvokeAIAppConfig(multiuser=multiuser)
    config._root = root
    return config


@pytest.fixture
def config(tmp_path: Path) -> InvokeAIAppConfig:
    return _config(tmp_path, multiuser=True)


def _admin(email: str) -> UserCreateRequest:
    return UserCreateRequest(email=email, display_name="Admin", password="AdminPassword123", is_admin=True)


def test_names_the_administrator_and_the_reset_command(user_service: UserService, config: InvokeAIAppConfig):
    user_service.create(_admin("admin@example.com"))

    message = _admin_account_message(config, user_service)

    assert message is not None
    assert "admin@example.com" in message
    assert 'invoke-usermod --root "' in message
    assert '--email="admin@example.com"' in message
    assert str(config.root_path) in message


def test_points_to_setup_when_no_administrator_exists(user_service: UserService, config: InvokeAIAppConfig):
    message = _admin_account_message(config, user_service)

    assert message is not None
    assert "No administrator account yet" in message
    assert "invoke-usermod" not in message
    assert f'invoke-useradd --root "{config.root_path}" --admin' in message


def test_prints_nothing_in_single_user_mode(user_service: UserService, tmp_path: Path):
    user_service.create(_admin("admin@example.com"))

    assert _admin_account_message(_config(tmp_path, multiuser=False), user_service) is None


def test_skips_a_deactivated_administrator(user_service: UserService, config: InvokeAIAppConfig):
    first = user_service.create(_admin("first@example.com"))
    user_service.create(_admin("second@example.com"))
    user_service.update(first.user_id, UserUpdateRequest(is_active=False))

    message = _admin_account_message(config, user_service)

    assert message is not None
    assert "second@example.com" in message
    assert "first@example.com" not in message
