import logging
from datetime import datetime, timedelta, timezone

import pytest

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import CheckViolation, LockTimeoutError
from invokeai.app.services.shared.database.types import timestamp_text
from invokeai.app.services.users.users_common import UserCreateRequest
from invokeai.app.services.users.users_default import UserService
from invokeai.app.services.worker_tokens.worker_tokens_common import (
    WorkerTokenAccountNotFoundError,
    WorkerTokenNotFoundError,
)
from invokeai.app.services.worker_tokens.worker_tokens_default import LAST_USED_INTERVAL, WorkerTokensService
from tests.fixtures.database import capture_statements


@pytest.fixture
def service(database: Database) -> WorkerTokensService:
    return WorkerTokensService(database)


def test_a_secret_authenticates_its_own_token_until_it_is_revoked(
    service: WorkerTokensService, database: Database
) -> None:
    user = UserService(database).create(UserCreateRequest(email="a@test.com", password="TestPass123"))
    first, first_secret = service.create("first", "remote_invoke", user.user_id)
    second, second_secret = service.create("second", "lean_worker", None)
    assert first_secret != second_secret

    found = service.authenticate(first_secret)
    assert found is not None
    assert (found.id, found.user_id, found.purpose) == (first.id, user.user_id, "remote_invoke")
    assert service.authenticate(first_secret + "x") is None
    with database.begin(write=True) as conn:
        conn.exec_driver_sql("UPDATE worker_tokens SET created_at = '2020-01-01' WHERE name = 'second'")
    assert [token.name for token in service.list()] == ["second", "first"]

    service.revoke(first.id)

    assert service.authenticate(first_secret) is None
    assert service.authenticate(second_secret) is not None
    assert [token.id for token in service.list()] == [second.id]
    with pytest.raises(WorkerTokenNotFoundError):
        service.revoke(first.id)


def test_a_secret_without_the_prefix_costs_no_query(service: WorkerTokensService, database: Database) -> None:
    with capture_statements(database) as statements:
        assert service.authenticate("eyJhbGciOiJIUzI1NiJ9.e30.x") is None
    assert statements == []


def test_the_last_use_is_written_only_when_it_has_gone_stale(service: WorkerTokensService, database: Database) -> None:
    _, secret = service.create("x", "lean_worker", None)

    def set_last_used(value: str) -> None:
        with database.begin(write=True) as conn:
            conn.exec_driver_sql(f"UPDATE worker_tokens SET last_used_at = '{value}'")

    def stored() -> str:
        return service.list()[0].last_used_at or ""

    def written(statements: list) -> int:
        return sum(statement.lstrip().upper().startswith("UPDATE") for statement, _ in statements)

    assert stored() == ""
    service.authenticate(secret)
    assert stored() != ""

    now = datetime.now(timezone.utc)
    recent = timestamp_text(now - LAST_USED_INTERVAL + timedelta(minutes=1))
    set_last_used(recent)
    with capture_statements(database) as statements:
        service.authenticate(secret)
    assert written(statements) == 0
    assert stored() == recent

    stale = timestamp_text(now - LAST_USED_INTERVAL - timedelta(minutes=1))
    set_last_used(stale)
    service.authenticate(secret)
    assert stored() > recent


def test_binding_a_token_to_an_account_that_is_gone_says_so(service: WorkerTokensService) -> None:
    with pytest.raises(WorkerTokenAccountNotFoundError):
        service.create("x", "remote_invoke", "deleted-meanwhile")


def test_a_busy_database_does_not_refuse_a_valid_token(
    service: WorkerTokensService, database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    created, secret = service.create("x", "lean_worker", None)

    def busy(*args: object) -> None:
        raise LockTimeoutError("the database is locked")

    monkeypatch.setattr(database.queries.worker_tokens, "set_last_used", busy)

    found = service.authenticate(secret)

    assert found is not None
    assert (found.id, found.last_used_at) == (created.id, None)


def test_the_log_names_the_token_but_never_its_secret(
    service: WorkerTokensService, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="WorkerTokensService")

    created, secret = service.create("two\nlines", "lean_worker", None)
    service.authenticate(secret)
    service.revoke(created.id)

    messages = [record.getMessage() for record in caplog.records]
    for action in ("Created", "Revoked"):
        (line,) = [message for message in messages if message.startswith(f"{action} worker token {created.id}")]
        assert "name='two\\nlines'" in line
    assert secret.removeprefix("invoke_worker_") not in caplog.text


@pytest.mark.parametrize(("purpose", "user_id"), [("remote_invoke", None), ("lean_worker", "system")])
def test_the_database_refuses_a_purpose_that_does_not_fit_the_account(
    service: WorkerTokensService, purpose: str, user_id: str | None
) -> None:
    with pytest.raises(CheckViolation):
        service.create("x", purpose, user_id)  # type: ignore[arg-type]
