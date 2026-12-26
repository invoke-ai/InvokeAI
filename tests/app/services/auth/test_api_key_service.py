"""API-key lifecycle and account isolation through the real database and user service."""

import logging
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from threading import Barrier, Event
from unittest.mock import Mock

import pytest
from pydantic import ValidationError
from sqlalchemy import event, select, update
from sqlalchemy.exc import DBAPIError

from invokeai.app.services.auth import api_key_service
from invokeai.app.services.auth.api_key_service import (
    ActiveApiKeyError,
    ApiKeyRateLimitError,
    ApiKeyService,
    StaleApiKeySessionError,
)
from invokeai.app.services.auth.api_key_utils import generate_api_key, hash_api_key
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import (
    ConflictError,
    DatabaseError,
    UniqueViolation,
    redact_api_key_error,
)
from invokeai.app.services.shared.database.schema.users import user_api_keys
from invokeai.app.services.shared.database.types import timestamp_text
from invokeai.app.services.users.users_common import SYSTEM_USER_ID, UserCreateRequest, UserUpdateRequest
from invokeai.app.services.users.users_default import UserService
from tests.fixtures.database import capture_statements

_NOW = datetime(2026, 12, 24, 0, 0, tzinfo=timezone.utc)


@pytest.fixture
def config() -> InvokeAIAppConfig:
    return InvokeAIAppConfig(multiuser=True, api_keys_enabled=True, api_keys_max_lifetime_days=30)


@pytest.fixture
def keys(database: Database, config: InvokeAIAppConfig) -> ApiKeyService:
    return ApiKeyService(database, config)


@pytest.fixture
def accounts(database: Database) -> tuple[str, str, str]:
    users = UserService(database)
    admin = users.create(UserCreateRequest(username="Admin", password="TestPassword123", is_admin=True))
    alice = users.create(UserCreateRequest(username="Alice", password="TestPassword123"))
    bob = users.create(UserCreateRequest(username="Bob", password="TestPassword123"))
    return admin.user_id, alice.user_id, bob.user_id


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Mock:
    clock = Mock()
    clock.now.return_value = _NOW
    monkeypatch.setattr(api_key_service, "datetime", clock)
    return clock


def test_disabled_by_default_and_single_user_mode_reject_keys(
    database: Database,
    keys: ApiKeyService,
    config: InvokeAIAppConfig,
    accounts: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    monkeypatch.delenv("INVOKEAI_API_KEYS_ENABLED", raising=False)
    default = ApiKeyService(database, InvokeAIAppConfig(multiuser=True))
    assert default.authenticate(created.secret) is None
    with pytest.raises(PermissionError):
        default.create(alice, "Automation", 1, actor_token_epoch=0)
    config.multiuser = False
    assert keys.authenticate(created.secret) is None
    with pytest.raises(PermissionError):
        keys.set_permission(admin, alice, True, actor_token_epoch=0)
    with pytest.raises(PermissionError):
        keys.create(alice, "Automation", 1, actor_token_epoch=0)


def test_admin_grants_permission_but_is_not_automatically_eligible(
    keys: ApiKeyService, accounts: tuple[str, str, str]
) -> None:
    admin, alice, bob = accounts
    for user in (admin, alice):
        assert keys.get_permission(user, user, actor_token_epoch=0) is False
        with pytest.raises(PermissionError):
            keys.create(user, "Automation", 1, actor_token_epoch=0)
    with pytest.raises(PermissionError):
        keys.set_permission(alice, alice, True, actor_token_epoch=0)
    with pytest.raises(PermissionError):
        keys.set_permission(alice, bob, True, actor_token_epoch=0)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    assert keys.get_permission(alice, alice, actor_token_epoch=0) is True
    assert keys.get_permission(admin, alice, actor_token_epoch=0) is True
    assert keys.get_permission(bob, bob, actor_token_epoch=0) is False


def test_creation_returns_secret_once_and_authenticates_live_account(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, " Automation ", 2, actor_token_epoch=0)
    metadata = created.metadata
    assert metadata.name == "Automation"
    assert metadata.key_prefix == created.secret[:12]
    assert metadata.created_at == _NOW
    assert metadata.expires_at == _NOW + timedelta(days=2)
    assert created.secret not in repr(created)
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == [metadata]
    with database.begin(write=False) as conn:
        row = conn.execute(select(user_api_keys)).one()._mapping
        assert row["key_hash"] == hash_api_key(created.secret)
        assert created.secret not in row.values()
    account = keys.authenticate(created.secret)
    assert account is not None and account.user_id == alice and not account.is_admin
    assert keys.list_keys(alice, alice, actor_token_epoch=0)[0].last_used_at == _NOW
    assert keys.authenticate(metadata.key_id) is None
    assert keys.authenticate(metadata.key_prefix) is None
    assert keys.authenticate("invk_" + "A" * 43) is None


def test_cross_account_management_is_denied_except_for_active_admin(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str]
) -> None:
    admin, alice, bob = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    with pytest.raises(PermissionError):
        keys.list_keys(bob, alice, actor_token_epoch=0)
    with pytest.raises(PermissionError):
        keys.get_permission(bob, alice, actor_token_epoch=0)
    with pytest.raises(PermissionError):
        keys.revoke(bob, alice, created.metadata.key_id, actor_token_epoch=0)
    assert not keys.revoke(bob, bob, created.metadata.key_id, actor_token_epoch=0)
    assert keys.list_keys(admin, alice, actor_token_epoch=0) == [created.metadata]
    assert keys.revoke(admin, alice, created.metadata.key_id, actor_token_epoch=0)
    assert not keys.revoke(admin, alice, created.metadata.key_id, actor_token_epoch=0)
    assert keys.authenticate(created.secret) is None
    UserService(database).update(bob, UserUpdateRequest(is_active=False))
    with pytest.raises(PermissionError):
        keys.list_keys(bob, bob, actor_token_epoch=0)


def test_live_role_changes_and_password_epoch_are_enforced(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str]
) -> None:
    admin, alice, _ = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    users.update(alice, UserUpdateRequest(is_admin=True))
    account = keys.authenticate(created.secret)
    assert account is not None and account.is_admin
    users.update(alice, UserUpdateRequest(is_admin=False))
    account = keys.authenticate(created.secret)
    assert account is not None and not account.is_admin
    users.update(alice, UserUpdateRequest(password="AnotherPassword123"))
    assert keys.authenticate(created.secret) is None
    assert keys.authenticate(keys.create(alice, "Replacement", 1, actor_token_epoch=1).secret) is not None


def test_revocation_and_account_lifecycle_never_revive_keys(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str]
) -> None:
    admin, alice, _ = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    first = keys.create(alice, "First", 1, actor_token_epoch=0)
    keys.set_permission(admin, alice, False, actor_token_epoch=0)
    assert keys.authenticate(first.secret) is None
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    assert keys.authenticate(first.secret) is None
    second = keys.create(alice, "Second", 1, actor_token_epoch=0)
    users.update(alice, UserUpdateRequest(is_active=False))
    assert keys.authenticate(second.secret) is None
    users.update(alice, UserUpdateRequest(is_active=True))
    assert keys.authenticate(second.secret) is None
    third = keys.create(alice, "Third", 1, actor_token_epoch=0)
    users.delete(alice)
    assert keys.authenticate(third.secret) is None


def test_system_and_missing_accounts_cannot_create_or_receive_permission(
    keys: ApiKeyService, accounts: tuple[str, str, str]
) -> None:
    admin, _, _ = accounts
    for user_id in (SYSTEM_USER_ID, "missing"):
        with pytest.raises(PermissionError):
            keys.create(user_id, "Automation", 1, actor_token_epoch=0)
        with pytest.raises(ValueError):
            keys.set_permission(admin, user_id, True, actor_token_epoch=0)


@pytest.mark.parametrize("name", ["", " ", "a" * 129, "two\nlines"])
def test_invalid_names_are_rejected(keys: ApiKeyService, accounts: tuple[str, str, str], name: str) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    with pytest.raises(ValueError, match="name"):
        keys.create(alice, name, 1, actor_token_epoch=0)
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == []


@pytest.mark.parametrize("days", [0, -1, 31, 366, True])
def test_invalid_lifetimes_are_rejected(keys: ApiKeyService, accounts: tuple[str, str, str], days: int) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    with pytest.raises(ValueError, match="lifetime"):
        keys.create(alice, "Automation", days, actor_token_epoch=0)


def test_default_maximum_lifetime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INVOKEAI_API_KEYS_MAX_LIFETIME_DAYS", raising=False)
    assert InvokeAIAppConfig().api_keys_max_lifetime_days == 90


@pytest.mark.parametrize("days", [0, -1, 366])
def test_configuration_rejects_out_of_range_lifetimes(days: int) -> None:
    with pytest.raises(ValidationError, match="api_keys_max_lifetime_days"):
        InvokeAIAppConfig(api_keys_max_lifetime_days=days)


@pytest.mark.parametrize("days", [1, 365])
def test_service_enforces_configured_lifetime_boundary(
    keys: ApiKeyService, config: InvokeAIAppConfig, accounts: tuple[str, str, str], clock: Mock, days: int
) -> None:
    admin, alice, _ = accounts
    config.api_keys_max_lifetime_days = days
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", days, actor_token_epoch=0)
    assert created.metadata.expires_at == _NOW + timedelta(days=days)
    with pytest.raises(ValueError, match="lifetime"):
        keys.create(alice, "Too long", days + 1, actor_token_epoch=0)


def test_lowering_lifetime_limit_does_not_change_existing_expiry(
    keys: ApiKeyService, config: InvokeAIAppConfig, accounts: tuple[str, str, str]
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 30, actor_token_epoch=0)
    config.api_keys_max_lifetime_days = 7
    assert keys.authenticate(created.secret) is not None
    assert keys.list_keys(alice, alice, actor_token_epoch=0)[0].expires_at == created.metadata.expires_at
    with pytest.raises(ValueError, match="lifetime"):
        keys.create(alice, "Too long", 8, actor_token_epoch=0)


def test_service_hard_limit_even_if_configuration_is_modified(
    keys: ApiKeyService, config: InvokeAIAppConfig, accounts: tuple[str, str, str]
) -> None:
    admin, alice, _ = accounts
    # Settings are validated on load, but can be changed in memory.
    config.api_keys_max_lifetime_days = 1000
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    with pytest.raises(ValueError, match="lifetime"):
        keys.create(alice, "Too long", 366, actor_token_epoch=0)


def test_expiration_boundary_and_throttled_last_used(
    keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    assert keys.authenticate(created.secret) is not None
    clock.now.return_value = _NOW + timedelta(seconds=30)
    assert keys.authenticate(created.secret) is not None
    assert keys.list_keys(alice, alice, actor_token_epoch=0)[0].last_used_at == _NOW
    clock.now.return_value = _NOW + timedelta(minutes=1)
    assert keys.authenticate(created.secret) is not None
    assert keys.list_keys(alice, alice, actor_token_epoch=0)[0].last_used_at == clock.now.return_value
    clock.now.return_value = created.metadata.expires_at - timedelta(milliseconds=1)
    assert keys.authenticate(created.secret) is not None
    clock.now.return_value = created.metadata.expires_at
    assert keys.authenticate(created.secret) is None


def test_expired_and_revoked_keys_free_active_capacity(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    clock: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_ACTIVE_API_KEYS", 2)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    first = keys.create(alice, "First", 1, actor_token_epoch=0)
    second = keys.create(alice, "Second", 1, actor_token_epoch=0)
    with pytest.raises(ValueError, match="limit"):
        keys.create(alice, "Third", 1, actor_token_epoch=0)
    keys.revoke(alice, alice, first.metadata.key_id, actor_token_epoch=0)
    keys.create(alice, "Third", 1, actor_token_epoch=0)
    with database.begin(write=True) as conn:
        conn.execute(
            update(user_api_keys)
            .where(user_api_keys.c.key_id == second.metadata.key_id)
            .values(expires_at=timestamp_text(_NOW))
        )
    keys.create(alice, "Fourth", 1, actor_token_epoch=0)
    assert len(keys.list_keys(alice, alice, actor_token_epoch=0)) == 4


def test_concurrent_creation_cannot_exceed_active_limit(
    keys: ApiKeyService, accounts: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_ACTIVE_API_KEYS", 1)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    barrier = Barrier(2)

    def issue() -> bool:
        barrier.wait(timeout=10)
        try:
            keys.create(alice, "Automation", 1, actor_token_epoch=0)
        except ValueError as exc:
            assert "limit" in str(exc)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(issue) for _ in range(2)]
        assert sorted(future.result(timeout=30) for future in futures) == [False, True]
    assert len(keys.list_keys(alice, alice, actor_token_epoch=0)) == 1


def test_repeated_key_rotation_preserves_active_keys_and_bounds_history(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock
) -> None:
    admin, alice, bob = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    keys.set_permission(admin, bob, True, actor_token_epoch=0)
    active = keys.create(alice, "Old but active", 30, actor_token_epoch=0)
    other = keys.create(bob, "Other account", 30, actor_token_epoch=0)
    history = []
    for i in range(99):
        clock.now.return_value = _NOW + timedelta(seconds=4 * (i + 1))
        created = keys.create(alice, f"Rotation {i}", 1, actor_token_epoch=0)
        assert keys.revoke(alice, alice, created.metadata.key_id, actor_token_epoch=0)
        history.append(created)
    assert len(keys.list_keys(alice, alice, actor_token_epoch=0)) == 100
    assert database.queries.api_keys.count_all(alice) == 100

    for i in range(3):
        clock.now.return_value = _NOW + timedelta(minutes=8, seconds=i)
        created = keys.create(alice, "Replacement", 1, actor_token_epoch=0)
        retained = {key.key_id for key in keys.list_keys(alice, alice, actor_token_epoch=0)}
        assert len(retained) == 100
        assert database.queries.api_keys.count_all(alice) == 100
        assert database.queries.api_keys.get(alice, history[i].metadata.key_id) is None
        assert active.metadata.key_id in retained
        assert created.metadata.key_id in retained
        assert history[i].metadata.key_id not in retained
        assert history[i + 1].metadata.key_id in retained
        assert keys.authenticate(history[i].secret) is None
        assert keys.revoke(alice, alice, created.metadata.key_id, actor_token_epoch=0)

    assert keys.authenticate(active.secret) is not None
    assert keys.list_keys(bob, bob, actor_token_epoch=0) == [other.metadata]
    assert keys.authenticate(other.secret) is not None


def test_pruning_removes_expired_and_previous_epoch_keys_before_active_keys(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    clock: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_RETAINED_API_KEYS", 3)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    obsolete = keys.create(alice, "Previous epoch", 30, actor_token_epoch=0)
    UserService(database).update(alice, UserUpdateRequest(password="AnotherPassword123"))
    clock.now.return_value = _NOW + timedelta(seconds=1)
    expired = keys.create(alice, "Short lived", 1, actor_token_epoch=1)
    active = keys.create(alice, "Active", 30, actor_token_epoch=1)
    clock.now.return_value = expired.metadata.expires_at

    first = keys.create(alice, "Replacement 1", 1, actor_token_epoch=1)
    assert {key.key_id for key in keys.list_keys(alice, alice, actor_token_epoch=1)} == {
        expired.metadata.key_id,
        active.metadata.key_id,
        first.metadata.key_id,
    }
    second = keys.create(alice, "Replacement 2", 1, actor_token_epoch=1)
    assert {key.key_id for key in keys.list_keys(alice, alice, actor_token_epoch=1)} == {
        active.metadata.key_id,
        first.metadata.key_id,
        second.metadata.key_id,
    }
    assert keys.authenticate(obsolete.secret) is None
    assert keys.authenticate(expired.secret) is None
    assert keys.authenticate(active.secret) is not None


def test_concurrent_creation_respects_retained_limit(
    keys: ApiKeyService, accounts: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_RETAINED_API_KEYS", 3)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    for _ in range(2):
        historical = keys.create(alice, "History", 1, actor_token_epoch=0)
        assert keys.revoke(alice, alice, historical.metadata.key_id, actor_token_epoch=0)
    active = keys.create(alice, "Active", 1, actor_token_epoch=0)
    barrier = Barrier(2)

    def issue() -> str:
        barrier.wait(timeout=10)
        return keys.create(alice, "Concurrent replacement", 1, actor_token_epoch=0).metadata.key_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(issue) for _ in range(2)]
        replacements = {future.result(timeout=30) for future in futures}
    assert len(replacements) == 2
    retained = {key.key_id for key in keys.list_keys(alice, alice, actor_token_epoch=0)}
    assert retained == replacements | {active.metadata.key_id}


def test_password_change_frees_active_key_capacity(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_ACTIVE_API_KEYS", 2)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    old = [keys.create(alice, "Old", 1, actor_token_epoch=0) for _ in range(2)]
    with pytest.raises(ValueError, match="Active API key limit"):
        keys.create(alice, "Over capacity", 1, actor_token_epoch=0)
    UserService(database).update(alice, UserUpdateRequest(password="AnotherPassword123"))
    assert all(keys.authenticate(key.secret) is None for key in old)
    new = [keys.create(alice, "Replacement", 1, actor_token_epoch=1) for _ in range(2)]
    assert all(keys.authenticate(key.secret) is not None for key in new)
    with pytest.raises(ValueError, match="Active API key limit"):
        keys.create(alice, "Over capacity", 1, actor_token_epoch=1)


def test_failed_issuance_rolls_back_historical_pruning(
    keys: ApiKeyService, accounts: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_RETAINED_API_KEYS", 2)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    historical = keys.create(alice, "Historical", 1, actor_token_epoch=0)
    assert keys.revoke(alice, alice, historical.metadata.key_id, actor_token_epoch=0)
    active = keys.create(alice, "Active", 1, actor_token_epoch=0)
    before = keys.list_keys(alice, alice, actor_token_epoch=0)
    # Force the real database's unique-digest constraint to fail after pruning.
    monkeypatch.setattr(api_key_service, "generate_api_key", lambda: active.secret)
    with pytest.raises(UniqueViolation):
        keys.create(alice, "Duplicate", 1, actor_token_epoch=0)
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == before
    assert keys.authenticate(active.secret) is not None


def test_retention_never_prunes_an_active_key(
    keys: ApiKeyService, accounts: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_RETAINED_API_KEYS", 2)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    active = [keys.create(alice, "Active", 1, actor_token_epoch=0) for _ in range(2)]
    before = keys.list_keys(alice, alice, actor_token_epoch=0)
    with pytest.raises(ValueError, match="Retained API key limit"):
        keys.create(alice, "Over capacity", 1, actor_token_epoch=0)
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == before
    assert all(keys.authenticate(key.secret) is not None for key in active)


def _application_statements(statements: list[tuple[str, object]]) -> list[str]:
    # Ignore dialect-specific transaction control and session settings.
    verbs = [statement.lstrip().split(None, 1)[0].upper() for statement, _ in statements]
    return [verb for verb in verbs if verb in ("SELECT", "INSERT", "UPDATE", "DELETE")]


def test_authentication_uses_one_read_when_usage_update_is_not_due(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    with capture_statements(database) as statements:
        assert keys.authenticate(created.secret) is not None
    assert _application_statements(statements) == ["SELECT", "SELECT", "SELECT", "UPDATE"]
    clock.now.return_value = _NOW + timedelta(seconds=30)
    with capture_statements(database) as statements:
        account = keys.authenticate(created.secret)
    assert account == UserService(database).get(alice)
    assert _application_statements(statements) == ["SELECT"]
    assert keys.list_keys(alice, alice, actor_token_epoch=0)[0].last_used_at == _NOW
    clock.now.return_value = _NOW + timedelta(minutes=1)
    with capture_statements(database) as statements:
        assert keys.authenticate(created.secret) is not None
    assert _application_statements(statements) == ["SELECT", "SELECT", "SELECT", "UPDATE"]
    assert keys.list_keys(alice, alice, actor_token_epoch=0)[0].last_used_at == clock.now.return_value


@pytest.mark.parametrize("state", ["unknown", "expired", "revoked", "old_epoch", "withdrawn", "inactive", "deleted"])
def test_invalid_credentials_never_enter_usage_write_path(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock, state: str
) -> None:
    admin, alice, _ = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    secret = created.secret
    if state == "unknown":
        secret = "invk_" + "A" * 43
    elif state == "expired":
        clock.now.return_value = created.metadata.expires_at
    elif state == "revoked":
        assert keys.revoke(alice, alice, created.metadata.key_id, actor_token_epoch=0)
    elif state == "old_epoch":
        users.update(alice, UserUpdateRequest(password="AnotherPassword123"))
    elif state == "withdrawn":
        keys.set_permission(admin, alice, False, actor_token_epoch=0)
    elif state == "inactive":
        users.update(alice, UserUpdateRequest(is_active=False))
    elif state == "deleted":
        users.delete(alice)
    with capture_statements(database) as statements:
        assert keys.authenticate(secret) is None
    assert _application_statements(statements) == ["SELECT"]
    metadata = database.queries.api_keys.get(alice, created.metadata.key_id)
    assert metadata is None or metadata.last_used_at is None


@pytest.mark.parametrize("change", ["revocation", "permission", "deactivation", "password", "deletion"])
def test_due_usage_update_rechecks_after_committed_lifecycle_change(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    admin, alice, _ = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    original_run = database.queries.run
    read_finished = Event()
    resume = Event()

    def pause_after_read(work, *, read_only=False):
        result = original_run(work, read_only=read_only)
        if read_only:
            # Pause outside the actual read transaction so a different thread can commit a change.
            assert result is not None
            read_finished.set()
            assert resume.wait(timeout=10)
        return result

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        patch.setattr(database.queries, "run", pause_after_read)
        future = pool.submit(keys.authenticate, created.secret)
        try:
            assert read_finished.wait(timeout=10)
            if change == "revocation":
                assert keys.revoke(alice, alice, created.metadata.key_id, actor_token_epoch=0)
            elif change == "permission":
                keys.set_permission(admin, alice, False, actor_token_epoch=0)
            elif change == "deactivation":
                users.update(alice, UserUpdateRequest(is_active=False))
            elif change == "password":
                users.update(alice, UserUpdateRequest(password="AnotherPassword123"))
            else:
                users.delete(alice)
        finally:
            resume.set()
        assert future.result(timeout=30) is None
    metadata = database.queries.api_keys.get(alice, created.metadata.key_id)
    if change == "deletion":
        assert metadata is None
    else:
        assert metadata is not None and metadata.last_used_at is None
        if change != "password":
            assert metadata.revoked_at is not None
    assert keys.authenticate(created.secret) is None


@pytest.mark.parametrize("change", ["permission", "deactivation", "password", "deletion"])
def test_creation_racing_account_change_preserves_lifecycle_invariants(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], change: str
) -> None:
    admin, alice, _ = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    old = keys.create(alice, "Old", 1, actor_token_epoch=0)
    barrier = Barrier(2)

    def issue():
        barrier.wait(timeout=10)
        try:
            return keys.create(alice, "Concurrent key", 1, actor_token_epoch=0)
        except PermissionError:
            return None

    def change_account() -> None:
        barrier.wait(timeout=10)
        if change == "permission":
            keys.set_permission(admin, alice, False, actor_token_epoch=0)
        elif change == "deactivation":
            users.update(alice, UserUpdateRequest(is_active=False))
        elif change == "password":
            users.update(alice, UserUpdateRequest(password="AnotherPassword123"))
        else:
            users.delete(alice)

    with ThreadPoolExecutor(max_workers=2) as pool:
        issued = pool.submit(issue)
        changed = pool.submit(change_account)
        changed.result(timeout=30)
        created = issued.result(timeout=30)

    assert keys.authenticate(old.secret) is None
    if change == "password":
        # The old session can issue only before rotation, never in the new epoch.
        account = users.get(alice)
        assert account is not None and account.token_epoch == 1
        if created is not None:
            with database.begin(write=False) as conn:
                epoch = conn.execute(
                    select(user_api_keys.c.token_epoch).where(user_api_keys.c.key_id == created.metadata.key_id)
                ).scalar_one()
            assert epoch == 0
            assert keys.authenticate(created.secret) is None
        return
    if change == "permission":
        keys.set_permission(admin, alice, True, actor_token_epoch=0)
    elif change == "deactivation":
        users.update(alice, UserUpdateRequest(is_active=True))
    else:
        assert users.get(alice) is None
        assert database.queries.api_keys.page(alice, 100) == []
    if created is not None:
        assert keys.authenticate(created.secret) is None
    assert keys.authenticate(old.secret) is None


def test_concurrent_due_usage_updates_write_only_once(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    clock: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    assert keys.authenticate(created.secret) is not None
    clock.now.return_value = _NOW + timedelta(minutes=1)
    barrier = Barrier(2)
    original_run = database.queries.run

    def synchronize_reads(work, *, read_only=False):
        result = original_run(work, read_only=read_only)
        if read_only:
            assert result is not None
            barrier.wait(timeout=10)
        return result

    with monkeypatch.context() as patch, capture_statements(database) as statements:
        patch.setattr(database.queries, "run", synchronize_reads)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(keys.authenticate, created.secret) for _ in range(2)]
            assert all(future.result(timeout=30) is not None for future in futures)
    assert _application_statements(statements).count("UPDATE") == 1
    assert keys.list_keys(alice, alice, actor_token_epoch=0)[0].last_used_at == clock.now.return_value


def test_permission_grant_racing_admin_demotion_checks_live_role(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str]
) -> None:
    _, alice, bob = accounts
    users = UserService(database)
    users.update(alice, UserUpdateRequest(is_admin=True))
    barrier = Barrier(2)

    def grant() -> bool:
        barrier.wait(timeout=10)
        try:
            keys.set_permission(alice, bob, True, actor_token_epoch=0)
        except PermissionError:
            return False
        return True

    def demote() -> None:
        barrier.wait(timeout=10)
        users.update(alice, UserUpdateRequest(is_admin=False))

    with ThreadPoolExecutor(max_workers=2) as pool:
        granted = pool.submit(grant)
        demoted = pool.submit(demote)
        demoted.result(timeout=30)
        assert keys.get_permission(bob, bob, actor_token_epoch=0) is granted.result(timeout=30)
    with pytest.raises(PermissionError):
        keys.set_permission(alice, bob, True, actor_token_epoch=0)


@pytest.mark.parametrize("change", ["permission", "deactivation"])
def test_failed_bulk_revocation_rolls_back_account_change(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], change: str
) -> None:
    admin, alice, _ = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    before_account = users.get(alice)
    before_keys = keys.list_keys(alice, alice, actor_token_epoch=0)
    seen_account_update = False

    def fail_revocation(conn, cursor, statement, parameters, context, executemany):
        nonlocal seen_account_update
        # Fail at the real SQL boundary, after the account write but before bulk revocation.
        sql = statement.upper().replace("`", "").replace('"', "").split()
        if sql[:2] == ["UPDATE", "USERS"]:
            seen_account_update = True
        if sql[:2] == ["UPDATE", "USER_API_KEYS"]:
            assert seen_account_update
            raise RuntimeError("injected bulk revocation failure")

    event.listen(database.engine, "before_cursor_execute", fail_revocation)
    try:
        with pytest.raises(RuntimeError, match="injected bulk revocation failure"):
            if change == "permission":
                keys.set_permission(admin, alice, False, actor_token_epoch=0)
            else:
                users.update(alice, UserUpdateRequest(is_active=False))
    finally:
        event.remove(database.engine, "before_cursor_execute", fail_revocation)
    assert users.get(alice) == before_account
    assert keys.get_permission(alice, alice, actor_token_epoch=0) is True
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == before_keys
    assert keys.authenticate(created.secret) is not None


@pytest.mark.parametrize("setting", ["api_keys_enabled", "multiuser"])
def test_global_suspension_does_not_permanently_revoke_keys(
    keys: ApiKeyService, config: InvokeAIAppConfig, accounts: tuple[str, str, str], setting: str
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    active = keys.create(alice, "Active", 1, actor_token_epoch=0)
    revoked = keys.create(alice, "Revoked", 1, actor_token_epoch=0)
    assert keys.revoke(alice, alice, revoked.metadata.key_id, actor_token_epoch=0)
    setattr(config, setting, False)
    assert keys.authenticate(active.secret) is None
    with pytest.raises(PermissionError):
        keys.create(alice, "Disabled", 1, actor_token_epoch=0)
    setattr(config, setting, True)
    assert keys.authenticate(active.secret) is not None
    assert keys.authenticate(revoked.secret) is None


def test_even_an_inserted_system_key_cannot_authenticate(database: Database, keys: ApiKeyService) -> None:
    system = UserService(database).get(SYSTEM_USER_ID)
    assert system is not None and system.is_active
    secret = generate_api_key()
    digest = hash_api_key(secret)
    assert digest is not None
    now = datetime.now(timezone.utc)
    database.queries.api_keys.set_permission(SYSTEM_USER_ID, True, now)
    database.queries.api_keys.insert(
        key_id="system-key",
        user_id=SYSTEM_USER_ID,
        name="Invalid system credential",
        key_hash=digest,
        key_prefix=secret[:12],
        created_at=now,
        expires_at=now + timedelta(days=1),
        token_epoch=system.token_epoch,
    )
    assert keys.authenticate(secret) is None


def test_metadata_serialization_excludes_credentials(keys: ApiKeyService, accounts: tuple[str, str, str]) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    metadata = asdict(keys.list_keys(alice, alice, actor_token_epoch=0)[0])
    assert set(metadata) == {
        "key_id",
        "user_id",
        "name",
        "key_prefix",
        "created_at",
        "expires_at",
        "last_used_at",
        "revoked_at",
        "is_current",
    }
    assert created.secret not in str(metadata)
    digest = hash_api_key(created.secret)
    assert digest is not None and digest not in str(metadata)


def test_creation_failure_does_not_expose_credentials(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    digest = hash_api_key(created.secret)
    assert digest is not None
    assert database.engine.hide_parameters
    monkeypatch.setattr(api_key_service, "generate_api_key", lambda: created.secret)
    with pytest.raises(UniqueViolation) as raised:
        keys.create(alice, "Duplicate", 1, actor_token_epoch=0)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    diagnostics = "".join(traceback.format_exception(raised.value)) + caplog.text
    assert created.secret not in diagnostics
    assert digest not in diagnostics
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == [created.metadata]


@pytest.mark.parametrize("phase", ["snapshot", "usage_update"])
def test_authentication_database_failure_is_closed_and_redacted(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    phase: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    digest = hash_api_key(created.secret)
    assert digest is not None

    def fail_statement(conn, cursor, statement, parameters, context, executemany):
        sql = statement.lower().replace("`", "").replace('"', "").lstrip()
        if "user_api_keys" in sql and (
            (phase == "snapshot" and sql.startswith("select")) or (phase == "usage_update" and sql.startswith("update"))
        ):
            # Simulate an unclassified driver error that includes sensitive diagnostic text.
            raise DBAPIError(statement, parameters, Exception(f"Driver failure: {digest} {created.secret}"))

    event.listen(database.engine, "before_cursor_execute", fail_statement)
    try:
        with pytest.raises(DatabaseError, match="API key database statement failed") as raised:
            keys.authenticate(created.secret)
    finally:
        event.remove(database.engine, "before_cursor_execute", fail_statement)
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    diagnostics = "".join(traceback.format_exception(raised.value)) + caplog.text
    assert digest not in diagnostics
    assert created.secret not in diagnostics
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == [created.metadata]
    assert keys.authenticate(created.secret) is not None


@pytest.mark.parametrize("dialect", ["mysql", "mariadb"])
@pytest.mark.parametrize("code, expected", [(1062, UniqueViolation), (1213, ConflictError)])
def test_server_driver_diagnostics_keep_error_type_without_digest(dialect: str, code: int, expected: type) -> None:
    digest = "a" * 64
    error = DBAPIError(
        "INSERT INTO user_api_keys (key_hash) VALUES (%s)",
        (digest,),
        Exception(code, f"Driver diagnostic: {digest}"),
    )
    redacted = redact_api_key_error(error, dialect)
    assert type(redacted) is expected
    assert digest not in str(redacted)
    assert redacted is not None and redacted.__cause__ is None


@pytest.mark.sqlite_only
def test_verbose_sqlite_trace_redacts_credential_queries(
    database: Database,
    config: InvokeAIAppConfig,
    accounts: tuple[str, str, str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    admin, alice, _ = accounts
    logger = logging.getLogger("test_api_key_verbose")
    caplog.set_level(logging.DEBUG, logger=logger.name)
    verbose = Database.open_sqlite(None, logger, verbose=True)
    try:
        database.sqlite.conn.backup(verbose.sqlite.conn)
        keys = ApiKeyService(verbose, config)
        keys.set_permission(admin, alice, True, actor_token_epoch=0)
        created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
        digest = hash_api_key(created.secret)
        assert digest is not None
        assert keys.authenticate(created.secret) is not None
        assert "[API key SQL redacted]" in caplog.text
        assert digest not in caplog.text
        assert created.secret not in caplog.text
        assert "BEGIN IMMEDIATE" in caplog.text
        with verbose.begin(write=False) as conn:
            conn.exec_driver_sql("SELECT 1")
        assert "SELECT 1" in caplog.text
    finally:
        verbose.dispose()


@pytest.mark.parametrize("recent, snapshot_number", [(True, 1), (False, 1), (False, 2)])
def test_expiration_during_snapshot_rejects_credentials(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    clock: Mock,
    recent: bool,
    snapshot_number: int,
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    clock.now.return_value = created.metadata.expires_at - timedelta(seconds=10)
    if recent:
        assert keys.authenticate(created.secret) is not None
    before = keys.list_keys(alice, alice, actor_token_epoch=0)[0]
    snapshots = 0

    def expire_before_select(conn, cursor, statement, parameters, context, executemany):
        nonlocal snapshots
        if "user_api_keys" in statement.lower() and statement.lstrip().lower().startswith("select"):
            snapshots += 1
            if snapshots == snapshot_number:
                # The bound timestamp has already been sampled but the SELECT has not executed.
                clock.now.return_value = created.metadata.expires_at

    event.listen(database.engine, "before_cursor_execute", expire_before_select)
    try:
        with capture_statements(database) as statements:
            assert keys.authenticate(created.secret) is None
    finally:
        event.remove(database.engine, "before_cursor_execute", expire_before_select)
    assert snapshots == snapshot_number
    assert _application_statements(statements) == ["SELECT"] * (1 if snapshot_number == 1 else 3)
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == [before]


@pytest.mark.parametrize("classified", [True, False])
def test_direct_transaction_error_does_not_retain_sensitive_context(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    classified: bool,
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Automation", 1, actor_token_epoch=0)
    digest = hash_api_key(created.secret)
    assert digest is not None
    expected = UniqueViolation if classified else DatabaseError
    with pytest.raises(expected) as raised:
        with database.begin(write=True) as conn:
            row = (
                conn.execute(select(user_api_keys).where(user_api_keys.c.key_id == created.metadata.key_id))
                .mappings()
                .one()
            )
            conn.execute(
                update(user_api_keys).where(user_api_keys.c.key_id == created.metadata.key_id).values(name="Changed")
            )
            if classified:
                conn.execute(user_api_keys.insert(), {**row, "key_id": "duplicate-key"})
            else:
                raise DBAPIError(
                    "SELECT key_hash FROM user_api_keys", (digest,), Exception(f"Driver diagnostic: {digest}")
                )
    assert type(raised.value) is expected
    assert raised.value.__cause__ is None
    assert raised.value.__context__ is None
    assert digest not in "".join(traceback.format_exception(raised.value))
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == [created.metadata]


def test_stale_owner_session_cannot_manage_keys_or_prune_history(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    admin, alice, _ = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    old = keys.create(alice, "Old session", 1, actor_token_epoch=0)
    monkeypatch.setattr(api_key_service, "MAX_RETAINED_API_KEYS", 1)
    users.update(alice, UserUpdateRequest(password="AnotherPassword123"))
    live = users.get(alice)
    assert live is not None and live.token_epoch == 1
    before = database.queries.api_keys.page(alice, 100)
    with pytest.raises(StaleApiKeySessionError):
        keys.create(alice, "Stale issuance", 1, actor_token_epoch=0)
    with pytest.raises(StaleApiKeySessionError):
        keys.revoke(alice, alice, old.metadata.key_id, actor_token_epoch=0)
    with pytest.raises(StaleApiKeySessionError):
        keys.list_keys(alice, alice, actor_token_epoch=0)
    with pytest.raises(StaleApiKeySessionError):
        keys.get_permission(alice, alice, actor_token_epoch=0)
    assert database.queries.api_keys.page(alice, 100) == before
    assert keys.authenticate(old.secret) is None

    # A newly authenticated session may replace inactive history normally.
    replacement = keys.create(alice, "Fresh session", 1, actor_token_epoch=live.token_epoch)
    assert keys.get_permission(alice, alice, actor_token_epoch=live.token_epoch)
    assert keys.list_keys(alice, alice, actor_token_epoch=live.token_epoch) == [replacement.metadata]
    assert keys.authenticate(replacement.secret) is not None
    assert keys.revoke(alice, alice, replacement.metadata.key_id, actor_token_epoch=live.token_epoch)
    assert keys.authenticate(replacement.secret) is None


def test_stale_admin_session_cannot_manage_other_accounts(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str]
) -> None:
    admin, alice, bob = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Active", 1, actor_token_epoch=0)
    users.update(admin, UserUpdateRequest(password="AnotherPassword123"))
    live = users.get(admin)
    assert live is not None and live.is_admin and live.token_epoch == 1
    with pytest.raises(StaleApiKeySessionError):
        keys.set_permission(admin, bob, True, actor_token_epoch=0)
    with pytest.raises(StaleApiKeySessionError):
        keys.set_permission(admin, alice, False, actor_token_epoch=0)
    with pytest.raises(StaleApiKeySessionError):
        keys.revoke(admin, alice, created.metadata.key_id, actor_token_epoch=0)
    with pytest.raises(StaleApiKeySessionError):
        keys.list_keys(admin, alice, actor_token_epoch=0)
    with pytest.raises(StaleApiKeySessionError):
        keys.get_permission(admin, alice, actor_token_epoch=0)
    assert not keys.get_permission(bob, bob, actor_token_epoch=0)
    assert keys.get_permission(alice, alice, actor_token_epoch=0)
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == [created.metadata]
    assert keys.authenticate(created.secret) is not None

    # The actor epoch, not the target epoch, governs cross-account management.
    keys.set_permission(admin, bob, True, actor_token_epoch=live.token_epoch)
    assert keys.get_permission(admin, bob, actor_token_epoch=live.token_epoch)
    assert keys.list_keys(admin, alice, actor_token_epoch=live.token_epoch)[0].key_id == created.metadata.key_id
    assert keys.revoke(admin, alice, created.metadata.key_id, actor_token_epoch=live.token_epoch)
    assert keys.authenticate(created.secret) is None


def test_password_rotation_after_issuance_starts_rejects_stale_session(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    admin, alice, _ = accounts
    users = UserService(database)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)

    # This hook runs after issuance starts, before the owner lock/transaction.
    # A preflight-only epoch check would allow issuance in the new epoch.
    def rotate_before_transaction() -> str:
        users.update(alice, UserUpdateRequest(password="AnotherPassword123"))
        return generate_api_key()

    with monkeypatch.context() as patch:
        patch.setattr(api_key_service, "generate_api_key", rotate_before_transaction)
        with pytest.raises(StaleApiKeySessionError):
            keys.create(alice, "Stale", 1, actor_token_epoch=0)
    assert database.queries.api_keys.page(alice, 100) == []
    live = users.get(alice)
    assert live is not None and live.token_epoch == 1
    created = keys.create(alice, "Fresh", 1, actor_token_epoch=live.token_epoch)
    assert keys.authenticate(created.secret) is not None


def test_creation_budget_survives_revocation_password_rotation_and_service_restart(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock, config: InvokeAIAppConfig
) -> None:
    admin, alice, bob = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    keys.set_permission(admin, bob, True, actor_token_epoch=0)
    for i in range(api_key_service.MAX_API_KEY_CREATIONS_PER_MINUTE):
        issued = keys.create(alice, f"Rotation {i}", 1, actor_token_epoch=0)
        assert keys.revoke(alice, alice, issued.metadata.key_id, actor_token_epoch=0)
    keys.set_permission(admin, alice, False, actor_token_epoch=0)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    UserService(database).update(alice, UserUpdateRequest(password="AnotherPassword123"))
    restarted = ApiKeyService(database, config)
    with pytest.raises(ApiKeyRateLimitError):
        restarted.create(alice, "Too soon", 1, actor_token_epoch=1)
    assert restarted.create(bob, "Independent budget", 1, actor_token_epoch=0).metadata.is_current
    clock.now.return_value = _NOW + timedelta(seconds=59)
    with pytest.raises(ApiKeyRateLimitError):
        restarted.create(alice, "Still too soon", 1, actor_token_epoch=1)
    clock.now.return_value = _NOW + timedelta(seconds=60)
    assert restarted.create(alice, "Window elapsed", 1, actor_token_epoch=1).metadata.is_current


def test_concurrent_creation_respects_shared_rolling_budget(
    database: Database,
    keys: ApiKeyService,
    accounts: tuple[str, str, str],
    config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
    clock: Mock,
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_API_KEY_CREATIONS_PER_MINUTE", 1)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    barrier = Barrier(2)

    def issue(service: ApiKeyService) -> bool:
        barrier.wait(timeout=10)
        try:
            service.create(alice, "Concurrent issuance", 1, actor_token_epoch=0)
        except ApiKeyRateLimitError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(issue, service) for service in (keys, ApiKeyService(database, config))]
        assert sorted(future.result(timeout=30) for future in futures) == [False, True]
    assert database.queries.api_keys.count_all(alice) == 1


def test_failed_creation_does_not_consume_rolling_budget(
    keys: ApiKeyService, accounts: tuple[str, str, str], monkeypatch: pytest.MonkeyPatch, clock: Mock
) -> None:
    admin, alice, _ = accounts
    monkeypatch.setattr(api_key_service, "MAX_API_KEY_CREATIONS_PER_MINUTE", 2)
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    first = keys.create(alice, "First", 1, actor_token_epoch=0)
    with monkeypatch.context() as patch:
        patch.setattr(api_key_service, "generate_api_key", lambda: first.secret)
        with pytest.raises(UniqueViolation):
            keys.create(alice, "Duplicate", 1, actor_token_epoch=0)
    second = keys.create(alice, "Second", 1, actor_token_epoch=0)
    assert second.secret != first.secret
    with pytest.raises(ApiKeyRateLimitError):
        keys.create(alice, "Third", 1, actor_token_epoch=0)
    assert len(keys.list_keys(alice, alice, actor_token_epoch=0)) == 2


@pytest.mark.parametrize("state", ["revoked", "expired", "invalidated"])
def test_remove_inactive_history_retains_record_and_prevents_authentication(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock, state: str
) -> None:
    admin, alice, bob = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    keys.set_permission(admin, bob, True, actor_token_epoch=0)
    removed = keys.create(alice, "Mistake", 1, actor_token_epoch=0)
    other = keys.create(bob, "Other account", 30, actor_token_epoch=0)
    epoch = 0
    if state == "revoked":
        assert keys.revoke(alice, alice, removed.metadata.key_id, actor_token_epoch=0)
    elif state == "expired":
        clock.now.return_value = removed.metadata.expires_at
    else:
        UserService(database).update(alice, UserUpdateRequest(password="AnotherPassword123"))
        epoch = 1
    clock.now.return_value = max(clock.now.return_value, _NOW + timedelta(seconds=1))
    survivor = keys.create(alice, "Replacement", 30, actor_token_epoch=epoch)
    with database.begin(write=False) as conn:
        before = dict(
            conn.execute(select(user_api_keys).where(user_api_keys.c.key_id == removed.metadata.key_id)).one()._mapping
        )
    assert keys.remove_history(alice, alice, removed.metadata.key_id, actor_token_epoch=epoch)
    assert not keys.remove_history(alice, alice, removed.metadata.key_id, actor_token_epoch=epoch)
    assert keys.list_keys(alice, alice, actor_token_epoch=epoch) == [survivor.metadata]
    assert keys.list_keys(admin, alice, actor_token_epoch=0, admin_only=True) == [survivor.metadata]
    assert keys.list_keys(bob, bob, actor_token_epoch=0) == [other.metadata]
    with database.begin(write=False) as conn:
        after = dict(
            conn.execute(select(user_api_keys).where(user_api_keys.c.key_id == removed.metadata.key_id)).one()._mapping
        )
    assert after["history_removed_at"] == timestamp_text(clock.now.return_value)
    assert after["revoked_at"] == (before["revoked_at"] or after["history_removed_at"])
    assert {k: v for k, v in after.items() if k not in {"revoked_at", "history_removed_at"}} == {
        k: v for k, v in before.items() if k not in {"revoked_at", "history_removed_at"}
    }
    assert keys.authenticate(removed.secret) is None
    clock.now.return_value = _NOW  # Even a backwards clock correction cannot revive a removed key.
    assert keys.authenticate(removed.secret) is None
    assert keys.authenticate(survivor.secret) is not None
    assert keys.authenticate(other.secret) is not None


def test_history_removal_authorization_and_active_key_conflict(
    database: Database, keys: ApiKeyService, config: InvokeAIAppConfig, accounts: tuple[str, str, str]
) -> None:
    admin, alice, bob = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Active", 1, actor_token_epoch=0)
    key_id = created.metadata.key_id
    for actor in (alice, admin):
        with pytest.raises(ActiveApiKeyError):
            keys.remove_history(actor, alice, key_id, actor_token_epoch=0)
    assert keys.authenticate(created.secret) is not None
    assert keys.revoke(alice, alice, key_id, actor_token_epoch=0)
    with pytest.raises(PermissionError):
        keys.remove_history(bob, alice, key_id, actor_token_epoch=0)
    with pytest.raises(PermissionError):
        keys.remove_history(alice, alice, key_id, actor_token_epoch=0, admin_only=True)
    assert not keys.remove_history(bob, bob, key_id, actor_token_epoch=0)
    UserService(database).update(admin, UserUpdateRequest(password="AnotherPassword123"))
    with pytest.raises(StaleApiKeySessionError):
        keys.remove_history(admin, alice, key_id, actor_token_epoch=0, admin_only=True)
    for setting in ("api_keys_enabled", "multiuser"):
        setattr(config, setting, False)
        try:
            with pytest.raises(PermissionError):
                keys.remove_history(alice, alice, key_id, actor_token_epoch=0)
        finally:
            setattr(config, setting, True)
    assert len(keys.list_keys(alice, alice, actor_token_epoch=0)) == 1
    assert keys.remove_history(admin, alice, key_id, actor_token_epoch=1, admin_only=True)
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == []


def test_history_removal_preserves_rolling_budget_and_retention(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock, config: InvokeAIAppConfig
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    oldest_ids = set()
    for i in range(100):
        clock.now.return_value = _NOW + timedelta(minutes=i // 20)
        issued = keys.create(alice, f"Rotation {i}", 1, actor_token_epoch=0)
        if i < 20:
            oldest_ids.add(issued.metadata.key_id)
        assert keys.revoke(alice, alice, issued.metadata.key_id, actor_token_epoch=0)
        assert keys.remove_history(alice, alice, issued.metadata.key_id, actor_token_epoch=0)
    restarted = ApiKeyService(database, config)
    assert restarted.list_keys(alice, alice, actor_token_epoch=0) == []
    assert database.queries.api_keys.count_all(alice) == 100
    clock.now.return_value = _NOW + timedelta(minutes=4, seconds=59)
    with pytest.raises(ApiKeyRateLimitError):
        restarted.create(alice, "Too soon", 1, actor_token_epoch=0)
    assert database.queries.api_keys.count_all(alice) == 100
    clock.now.return_value = _NOW + timedelta(minutes=5)
    replacement = restarted.create(alice, "Replacement", 1, actor_token_epoch=0)
    assert restarted.list_keys(alice, alice, actor_token_epoch=0) == [replacement.metadata]
    assert database.queries.api_keys.count_all(alice) == 100
    with database.begin(write=False) as conn:
        remaining = conn.execute(select(user_api_keys.c.key_id).where(user_api_keys.c.user_id == alice)).scalars().all()
    # Tied creation timestamps are ordered by key ID, not insertion order.
    assert len(remaining) == 100
    assert replacement.metadata.key_id in remaining
    assert min(oldest_ids) not in remaining


def test_failed_history_removal_rolls_back_implicit_revocation(
    database: Database, keys: ApiKeyService, accounts: tuple[str, str, str], clock: Mock
) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Expired", 1, actor_token_epoch=0)
    clock.now.return_value = created.metadata.expires_at

    def fail_removal(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("UPDATE") and "history_removed_at" in statement.lower():
            raise RuntimeError("injected history removal failure")

    event.listen(database.engine, "before_cursor_execute", fail_removal)
    try:
        with pytest.raises(RuntimeError, match="injected history removal failure"):
            keys.remove_history(alice, alice, created.metadata.key_id, actor_token_epoch=0)
    finally:
        event.remove(database.engine, "before_cursor_execute", fail_removal)
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == [created.metadata]
    assert database.queries.api_keys.count_all(alice) == 1
    assert keys.remove_history(alice, alice, created.metadata.key_id, actor_token_epoch=0)


def test_concurrent_history_removal_is_single_winner(keys: ApiKeyService, accounts: tuple[str, str, str]) -> None:
    admin, alice, _ = accounts
    keys.set_permission(admin, alice, True, actor_token_epoch=0)
    created = keys.create(alice, "Revoked", 1, actor_token_epoch=0)
    assert keys.revoke(alice, alice, created.metadata.key_id, actor_token_epoch=0)
    barrier = Barrier(2)

    def remove(actor: str) -> bool:
        barrier.wait(timeout=10)
        return keys.remove_history(actor, alice, created.metadata.key_id, actor_token_epoch=0)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(remove, actor) for actor in (alice, admin)]
        assert sorted(future.result(timeout=30) for future in futures) == [False, True]
    assert keys.list_keys(alice, alice, actor_token_epoch=0) == []
