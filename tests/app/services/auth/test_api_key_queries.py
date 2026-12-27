"""Account-scoped API key persistence using the real migrated database."""

from dataclasses import asdict
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from invokeai.app.services.auth.api_key_utils import generate_api_key, hash_api_key
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.schema.users import user_api_keys
from invokeai.app.services.users.users_common import UserCreateRequest, UserUpdateRequest
from invokeai.app.services.users.users_default import UserService

_NOW = datetime(2026, 12, 24, 0, 0, tzinfo=timezone.utc)


def _account(database: Database, name: str) -> str:
    return UserService(database).create(UserCreateRequest(username=name, password="TestPassword123")).user_id


def _insert(database: Database, user_id: str, key_id: str, created_at: datetime = _NOW) -> str:
    key = generate_api_key()
    digest = hash_api_key(key)
    assert digest is not None
    database.queries.api_keys.insert(
        key_id=key_id,
        user_id=user_id,
        name="Automation",
        key_hash=digest,
        key_prefix=key[:12],
        created_at=created_at,
        expires_at=created_at + timedelta(days=7),
        token_epoch=0,
    )
    return key


def test_stores_digest_and_returns_only_non_secret_metadata(database: Database) -> None:
    owner = _account(database, "Alice")
    secret = _insert(database, owner, "key-a")
    metadata = database.queries.api_keys.get(owner, "key-a")

    assert metadata is not None
    assert asdict(metadata) == {
        "key_id": "key-a",
        "user_id": owner,
        "name": "Automation",
        "key_prefix": secret[:12],
        "created_at": _NOW,
        "expires_at": _NOW + timedelta(days=7),
        "last_used_at": None,
        "revoked_at": None,
        "is_current": False,
    }
    with database.begin(write=False) as conn:
        row = conn.execute(select(user_api_keys)).one()
        assert row._mapping["key_hash"] == hash_api_key(secret)
        assert secret not in row


def test_pages_are_owner_scoped_and_stably_ordered(database: Database) -> None:
    alice = _account(database, "Alice")
    bob = _account(database, "Bob")
    _insert(database, alice, "a")
    _insert(database, alice, "b")
    _insert(database, alice, "c", _NOW + timedelta(seconds=1))
    _insert(database, bob, "d")

    queries = database.queries.api_keys
    assert [key.key_id for key in queries.page(alice, limit=2)] == ["c", "a"]
    assert [key.key_id for key in queries.page(alice, limit=2, offset=2)] == ["b"]
    assert [key.key_id for key in queries.page(bob, limit=2)] == ["d"]
    assert queries.get(alice, "d") is None
    assert queries.get(bob, "a") is None
    assert queries.page(alice, limit=2, offset=4) == []
    assert queries.page(alice, limit=100, offset=100) == []


@pytest.mark.parametrize(
    ("limit", "offset"),
    [(0, 0), (-1, 0), (101, 0), (1, -1), (1, 101), (1, 10**100), (True, 0), (1, False), (1.5, 0), (1, 0.5)],
)
def test_invalid_page_is_rejected(database: Database, limit: int, offset: int) -> None:
    with pytest.raises(ValueError, match="Invalid API key page"):
        database.queries.api_keys.page("missing", limit=limit, offset=offset)


def test_revocation_is_owner_scoped_and_preserves_original_timestamp(database: Database) -> None:
    alice = _account(database, "Alice")
    bob = _account(database, "Bob")
    _insert(database, alice, "a")
    _insert(database, alice, "b")
    _insert(database, bob, "c")
    queries = database.queries.api_keys
    revoked_at = _NOW + timedelta(minutes=1)

    assert not queries.revoke(bob, "a", revoked_at)
    assert not queries.revoke(alice, "missing", revoked_at)
    assert queries.revoke(alice, "a", revoked_at)
    assert not queries.revoke(alice, "a", revoked_at + timedelta(minutes=1))
    assert {key.key_id: key.revoked_at for key in queries.page(alice, limit=10)} == {"a": revoked_at, "b": None}
    assert {key.key_id: key.revoked_at for key in queries.page(bob, limit=10)} == {"c": None}


def test_timestamps_are_stored_in_utc(database: Database) -> None:
    owner = _account(database, "Alice")
    local_time = _NOW.astimezone(timezone(timedelta(hours=11)))
    _insert(database, owner, "a", local_time)
    queries = database.queries.api_keys
    assert queries.revoke(owner, "a", local_time + timedelta(hours=1))
    metadata = queries.get(owner, "a")
    assert metadata is not None
    assert metadata.created_at == _NOW
    assert metadata.created_at.utcoffset() == timedelta(0)
    assert metadata.expires_at == _NOW + timedelta(days=7)
    assert metadata.revoked_at == _NOW + timedelta(hours=1)


def test_naive_timestamps_are_rejected_without_changing_records(database: Database) -> None:
    owner = _account(database, "Alice")
    _insert(database, owner, "a")
    naive_time = _NOW.replace(tzinfo=None)
    with pytest.raises(ValueError, match="must include a timezone"):
        _insert(database, owner, "b", naive_time)
    with pytest.raises(ValueError, match="must include a timezone"):
        database.queries.api_keys.revoke(owner, "a", naive_time)
    assert database.queries.api_keys.get(owner, "b") is None
    metadata = database.queries.api_keys.get(owner, "a")
    assert metadata is not None
    assert metadata.revoked_at is None


def test_withdrawing_permission_revokes_keys_without_affecting_other_accounts(database: Database) -> None:
    alice = _account(database, "Alice")
    bob = _account(database, "Bob")
    queries = database.queries.api_keys
    assert queries.permission(alice) is False
    assert queries.permission("missing") is None
    queries.set_permission(alice, True, _NOW)
    queries.set_permission(bob, True, _NOW)
    _insert(database, alice, "a")
    _insert(database, alice, "b")
    _insert(database, bob, "c")
    first_revocation = _NOW + timedelta(minutes=1)
    withdrawal = _NOW + timedelta(minutes=2)
    assert queries.revoke(alice, "a", first_revocation)

    queries.set_permission(alice, False, withdrawal)
    assert queries.permission(alice) is False
    queries.set_permission(alice, False, withdrawal + timedelta(minutes=1))
    queries.set_permission(alice, True, withdrawal + timedelta(minutes=2))

    assert queries.permission(alice) is True
    assert {key.key_id: key.revoked_at for key in queries.page(alice, limit=10)} == {
        "a": first_revocation,
        "b": withdrawal,
    }
    assert queries.permission(bob) is True
    assert {key.key_id: key.revoked_at for key in queries.page(bob, limit=10)} == {"c": None}


def test_deactivating_account_permanently_revokes_its_keys(database: Database) -> None:
    alice = _account(database, "Alice")
    bob = _account(database, "Bob")
    service = UserService(database)
    queries = database.queries.api_keys
    queries.set_permission(alice, True, _NOW)
    queries.set_permission(bob, True, _NOW)
    _insert(database, alice, "a")
    _insert(database, bob, "b")
    original = service.get(alice)
    assert original is not None

    inactive = service.update(alice, UserUpdateRequest(is_active=False))
    revoked = queries.get(alice, "a")
    assert revoked is not None and revoked.revoked_at is not None
    assert not inactive.is_active
    active = service.update(alice, UserUpdateRequest(is_active=True))

    assert active.is_active
    assert active.token_epoch == original.token_epoch
    assert queries.permission(alice) is True
    assert queries.get(alice, "a") == revoked
    assert {key.key_id: key.revoked_at for key in queries.page(bob, limit=10)} == {"b": None}


def test_history_removal_hides_only_owned_revoked_keys_before_pagination(database: Database) -> None:
    alice = _account(database, "Alice")
    bob = _account(database, "Bob")
    queries = database.queries.api_keys
    _insert(database, alice, "a")
    _insert(database, alice, "b", _NOW + timedelta(seconds=1))
    _insert(database, alice, "c", _NOW + timedelta(seconds=2))
    _insert(database, bob, "d")
    at = _NOW + timedelta(seconds=3)
    assert not queries.remove_history(alice, "b", at)
    assert queries.revoke(alice, "b", at)
    assert not queries.remove_history(bob, "b", at)
    assert not queries.remove_history(alice, "missing", at)
    assert queries.remove_history(alice, "b", at + timedelta(seconds=1))
    assert not queries.remove_history(alice, "b", at + timedelta(seconds=2))
    assert queries.get(alice, "b") is None
    assert [key.key_id for key in queries.page(alice, 1)] == ["c"]
    assert [key.key_id for key in queries.page(alice, 1, 1)] == ["a"]
    assert queries.page(alice, 1, 2) == []
    assert [key.key_id for key in queries.page(bob, 10)] == ["d"]
    assert queries.count_all(alice) == 3
    assert queries.count_recent(alice, _NOW - timedelta(seconds=1)) == 3
    with database.begin(write=False) as conn:
        row = conn.execute(select(user_api_keys).where(user_api_keys.c.key_id == "b")).one()._mapping
    assert datetime.fromisoformat(row["revoked_at"]).replace(tzinfo=timezone.utc) == at
    assert datetime.fromisoformat(row["history_removed_at"]).replace(tzinfo=timezone.utc) == at + timedelta(seconds=1)
