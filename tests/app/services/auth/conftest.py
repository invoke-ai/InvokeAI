import pytest

from invokeai.app.services.auth import token_service


@pytest.fixture(autouse=True)
def setup_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(token_service, "_jwt_secret", "test-secret-key-for-unit-tests-only-do-not-use-in-production")
