"""Unit tests for JWT token service."""

from datetime import datetime, timedelta, timezone
from unittest.mock import Mock

import jwt
import pytest

from invokeai.app.services.auth import token_service
from invokeai.app.services.auth.token_service import (
    OidcFlowData,
    TokenData,
    create_access_token,
    create_oidc_flow_token,
    get_jwt_secret,
    get_token_remaining_seconds,
    set_jwt_secret,
    verify_oidc_flow_token,
    verify_token,
)


@pytest.mark.parametrize("admin", [True, False])
def test_signed_token_round_trips_user_and_session_claims(admin: bool):
    data = TokenData(
        user_id="user_with_complex_id_12345",
        email="complex.email+tag@example.com",
        is_admin=admin,
        remember_me=True,
        token_epoch=4,
    )
    token = create_access_token(data)

    assert jwt.get_unverified_header(token)["alg"] == "HS256"
    assert verify_token(token) == data


@pytest.mark.parametrize("lifetime", [None, timedelta(seconds=1), timedelta(hours=1), timedelta(days=7)])
def test_token_expiration_matches_requested_lifetime(monkeypatch: pytest.MonkeyPatch, lifetime: timedelta | None):
    # Issue in the future so second-granularity JWTs cannot expire during the assertion.
    now = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(minutes=10)
    clock = Mock()
    clock.now.return_value = now
    monkeypatch.setattr(token_service, "datetime", clock)
    data = TokenData(user_id="user123", email="test@example.com", is_admin=False)
    token = create_access_token(data, expires_delta=lifetime)

    expected_seconds = (lifetime or timedelta(hours=24)).total_seconds()
    assert verify_token(token) == data
    claims = jwt.decode(token, get_jwt_secret(), algorithms=["HS256"])
    assert claims["exp"] == now.timestamp() + expected_seconds
    assert get_token_remaining_seconds(token) == expected_seconds


def test_expired_token_has_no_session_or_remaining_lifetime():
    data = TokenData(user_id="user123", email="test@example.com", is_admin=False)
    token = create_access_token(data, expires_delta=timedelta(minutes=-1))

    assert verify_token(token) is None
    assert get_token_remaining_seconds(token) is None


@pytest.mark.parametrize(
    "token",
    ["", "invalid_token_string", "not.a.token", "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.invalid", "header.payload"],
)
def test_malformed_token_is_rejected(token: str):
    assert verify_token(token) is None


def test_tampered_signature_and_payload_are_rejected():
    data = TokenData(user_id="user123", email="test@example.com", is_admin=False)
    token = create_access_token(data)
    header, payload, signature = token.split(".")
    assert verify_token(token) == data

    altered_signature = ("X" if signature[0] != "X" else "Y") + signature[1:]
    assert verify_token(f"{header}.{payload}.{altered_signature}") is None

    admin_token = create_access_token(data.model_copy(update={"is_admin": True}))
    admin_payload = admin_token.split(".")[1]
    assert verify_token(f"{header}.{admin_payload}.{signature}") is None


class TestTokenRemainingSeconds:
    """Tests for the remaining-lifetime helper behind the media cookie."""

    def test_numeric_string_exp_does_not_raise(self):
        """PyJWT accepts any `exp` that `int()` takes, so a validly signed numeric-string claim reaches the arithmetic."""
        exp = int(datetime.now(timezone.utc).timestamp()) + 3600
        token = jwt.encode(
            {"user_id": "user123", "email": "test@example.com", "is_admin": False, "exp": str(exp)},
            get_jwt_secret(),
            algorithm="HS256",
        )

        remaining = get_token_remaining_seconds(token)

        assert remaining is not None and 3500 < remaining <= 3600


class TestTokenAlgorithmHandling:
    """Signature checks that a corrupted-base64 token cannot exercise: these decode cleanly."""

    _ADMIN_CLAIMS = {"user_id": "user123", "email": "test@example.com", "is_admin": True}

    def test_rejects_token_signed_with_another_key(self):
        token = jwt.encode(self._ADMIN_CLAIMS, "another-secret-key-of-sufficient-length-for-hs256", algorithm="HS256")

        assert verify_token(token) is None

    def test_rejects_unsigned_token(self):
        token = jwt.encode(self._ADMIN_CLAIMS, key=None, algorithm="none")

        assert verify_token(token) is None

    def test_rejects_other_hmac_algorithm_with_the_real_secret(self):
        token = jwt.encode(self._ADMIN_CLAIMS, get_jwt_secret(), algorithm="HS512")

        assert verify_token(token) is None


class TestOidcFlowToken:
    FLOW = OidcFlowData(state="s", nonce="n", code_verifier="v")

    def test_round_trip(self) -> None:
        assert verify_oidc_flow_token(create_oidc_flow_token(self.FLOW)) == self.FLOW

    def test_access_token_is_not_a_flow_token_and_the_reverse(self) -> None:
        access = create_access_token(TokenData(user_id="u", email="a@example.com", is_admin=True))
        assert verify_oidc_flow_token(access) is None
        assert verify_token(create_oidc_flow_token(self.FLOW)) is None

    def test_flow_token_signed_with_the_jwt_secret_itself_is_refused(self) -> None:
        claims = {"state": "s", "nonce": "n", "code_verifier": "v", "aud": "invokeai:oidc-flow", "exp": 4102444800}
        assert verify_oidc_flow_token(jwt.encode(claims, get_jwt_secret(), algorithm="HS256")) is None

    def test_flow_token_does_not_survive_a_new_secret(self) -> None:
        flow = create_oidc_flow_token(self.FLOW)
        original = get_jwt_secret()
        set_jwt_secret("another-secret-of-sufficient-length-for-hs256")
        try:
            assert verify_oidc_flow_token(flow) is None
        finally:
            set_jwt_secret(original)
