"""The OpenID Connect service against an in-process provider: real keys, real signatures, the real request code."""

import base64
import email.message
import hashlib
import hmac
import json
import threading
import time
import urllib.request
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
import requests
from cryptography.hazmat.primitives import serialization
from pydantic import ValidationError

from invokeai.app.services.auth import oidc as oidc_module
from invokeai.app.services.auth.oidc import (
    FETCH_FAILURE_TTL_SECONDS,
    JWKS_REFETCH_COOLDOWN_SECONDS,
    STALE_LIMIT_SECONDS,
    OidcConfigError,
    OidcError,
    OidcService,
    TicketStore,
    check_oidc_config,
    flow_cookie,
    is_oidc_enabled,
    ticket_cookie,
)
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.users.users_common import ExternalIdentity
from tests.fixtures.fake_oidc_provider import (
    CLIENT_ID,
    CLIENT_SECRET,
    ISSUER,
    FakeOidcProvider,
    UnreachableProvider,
    ec_key,
    rsa_key,
)

REDIRECT = "https://invoke.example/api/v1/auth/oidc/callback"


def make_config(**overrides: Any) -> InvokeAIAppConfig:
    values: dict[str, Any] = {
        "use_memory_db": True,
        "multiuser": True,
        "oidc_issuer": ISSUER,
        "oidc_client_id": CLIENT_ID,
        "oidc_client_secret": CLIENT_SECRET,
        "oidc_redirect_url": REDIRECT,
    }
    values.update(overrides)
    return InvokeAIAppConfig(**values)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def idp() -> FakeOidcProvider:
    return FakeOidcProvider()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def make_service(idp: FakeOidcProvider, clock: Clock):
    services: list[OidcService] = []

    def make(**config: Any) -> OidcService:
        service = OidcService(make_config(**config), session=idp.session(), monotonic=clock)
        services.append(service)
        return service

    yield make
    for service in services:
        service.stop()


@pytest.fixture
def service(make_service) -> OidcService:
    return make_service()


def sign_in(service: OidcService, idp: FakeOidcProvider, **claims: Any) -> ExternalIdentity:
    """A complete sign-in whose ID token carries `claims` over the valid defaults."""
    request = service.begin()
    idp.respond_with(idp.id_token(request.nonce, **claims))
    return service.complete("code-1", nonce=request.nonce, code_verifier=request.code_verifier)


def rejected(service: OidcService, idp: FakeOidcProvider, code: str = "invalid_id_token", **claims: Any) -> None:
    with pytest.raises(OidcError) as error:
        sign_in(service, idp, **claims)
    assert error.value.code == code


# --- the authorization request ----------------------------------------------------------------------------------


def test_authorization_request_carries_pkce_and_flow_parameters(service: OidcService) -> None:
    request = service.begin()
    parts = urlsplit(request.url)
    query = {name: values[0] for name, values in parse_qs(parts.query).items()}

    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == f"{ISSUER}/authorize"
    assert query["response_type"] == "code"
    assert query["client_id"] == CLIENT_ID
    assert query["redirect_uri"] == REDIRECT
    assert query["scope"] == "openid email profile"
    assert query["state"] == request.state
    assert query["nonce"] == request.nonce
    assert query["code_challenge_method"] == "S256"
    expected = base64.urlsafe_b64encode(hashlib.sha256(request.code_verifier.encode()).digest()).rstrip(b"=")
    assert query["code_challenge"] == expected.decode()
    assert 43 <= len(request.code_verifier) <= 128


def test_each_authorization_request_is_unique(service: OidcService) -> None:
    first, second = service.begin(), service.begin()
    assert len({first.state, second.state, first.nonce, second.nonce, first.code_verifier, second.code_verifier}) == 6


# --- discovery --------------------------------------------------------------------------------------------------


def test_discovery_issuer_mismatch_is_refused(make_service, idp: FakeOidcProvider) -> None:
    idp.discovery_overrides["issuer"] = "https://evil.example"
    with pytest.raises(OidcError) as error:
        make_service().begin()
    assert error.value.code == "unavailable"


def test_discovery_is_cached_for_an_hour(make_service, idp: FakeOidcProvider, clock: Clock) -> None:
    service = make_service()
    service.begin()
    service.begin()
    assert idp.count("/.well-known/openid-configuration") == 1

    clock.now += 3601
    service.begin()
    assert idp.count("/.well-known/openid-configuration") == 2


def test_a_failed_discovery_is_remembered_briefly(make_service, idp: FakeOidcProvider, clock: Clock) -> None:
    service = make_service()
    idp.discovery_status = 503
    for _ in range(3):
        with pytest.raises(OidcError) as error:
            service.begin()
        assert error.value.code == "unavailable"
    assert idp.count("/.well-known/openid-configuration") == 1

    idp.discovery_status = 200
    clock.now += FETCH_FAILURE_TTL_SECONDS - 1
    with pytest.raises(OidcError):
        service.begin()
    assert idp.count("/.well-known/openid-configuration") == 1

    clock.now += 2
    service.begin()
    assert idp.count("/.well-known/openid-configuration") == 2


def test_old_discovery_serves_while_the_provider_is_down(make_service, idp: FakeOidcProvider, clock: Clock) -> None:
    service = make_service()
    service.begin()
    idp.discovery_status = 503

    clock.now += 3601
    assert service.begin().url.startswith(f"{ISSUER}/authorize")
    assert idp.count("/.well-known/openid-configuration") == 2
    service.begin()  # the failure is remembered: no further request
    assert idp.count("/.well-known/openid-configuration") == 2

    clock.now += FETCH_FAILURE_TTL_SECONDS + 1
    service.begin()
    assert idp.count("/.well-known/openid-configuration") == 3

    clock.now += STALE_LIMIT_SECONDS
    with pytest.raises(OidcError) as error:
        service.begin()
    assert error.value.code == "unavailable"


def test_a_stale_value_is_reported_once_per_failed_fetch(
    make_service, idp: FakeOidcProvider, clock: Clock, caplog: pytest.LogCaptureFixture
) -> None:
    service = make_service()
    service.begin()
    idp.discovery_status = 503
    clock.now += 3601
    caplog.set_level("WARNING")
    caplog.clear()
    for _ in range(4):  # one failed fetch, then requests answered from the old document and the remembered failure
        service.begin()
    assert len([r for r in caplog.records if "could not be refreshed" in r.getMessage()]) == 1

    clock.now += FETCH_FAILURE_TTL_SECONDS + 1
    service.begin()  # a new failed fetch is reported again
    assert len([r for r in caplog.records if "could not be refreshed" in r.getMessage()]) == 2


def test_old_keys_verify_while_the_provider_is_down(make_service, idp: FakeOidcProvider, clock: Clock) -> None:
    service = make_service()
    sign_in(service, idp)
    idp.jwks_status = 503

    clock.now += 3601
    assert sign_in(service, idp).subject == "user-1"
    assert idp.count("/jwks") == 2

    clock.now += STALE_LIMIT_SECONDS
    with pytest.raises(OidcError):
        sign_in(service, idp)


def run_concurrently(count: int, call: Any) -> tuple[list[Any], list[threading.Thread]]:
    """Start `count` threads that call `call()` at the same time; their results (or exceptions) collect in the list."""
    results: list[Any] = []
    start = threading.Barrier(count)

    def run() -> None:
        start.wait(timeout=5)
        try:
            results.append(call())
        except Exception as e:
            results.append(e)

    threads = [threading.Thread(target=run) for _ in range(count)]
    for thread in threads:
        thread.start()
    return results, threads


def wait_for(condition: Any, seconds: float = 5) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.005)


def test_concurrent_callers_share_one_discovery_request(make_service, idp: FakeOidcProvider) -> None:
    service = make_service()
    gate = idp.gates["/.well-known/openid-configuration"] = threading.Event()
    results, threads = run_concurrently(6, service.begin)
    wait_for(lambda: idp.count("/.well-known/openid-configuration") == 1)
    time.sleep(0.1)  # the others are waiting for it
    gate.set()
    for thread in threads:
        thread.join(timeout=5)

    assert idp.count("/.well-known/openid-configuration") == 1
    assert len(results) == 6 and all(not isinstance(r, Exception) for r in results)


def test_concurrent_callers_share_one_failure(make_service, idp: FakeOidcProvider) -> None:
    service = make_service()
    idp.discovery_status = 503
    gate = idp.gates["/.well-known/openid-configuration"] = threading.Event()
    results, threads = run_concurrently(6, service.begin)
    wait_for(lambda: idp.count("/.well-known/openid-configuration") == 1)
    time.sleep(0.1)
    gate.set()
    for thread in threads:
        thread.join(timeout=5)

    assert idp.count("/.well-known/openid-configuration") == 1
    assert [r.code for r in results if isinstance(r, OidcError)] == ["unavailable"] * 6


def test_a_waiter_gives_up_before_the_fetch_deadline(
    make_service, idp: FakeOidcProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With nothing cached, the threadpool thread of a waiting request is released after `FETCH_WAIT_SECONDS`."""
    monkeypatch.setattr(oidc_module, "FETCH_WAIT_SECONDS", 0.2)
    service = make_service()
    gate = idp.gates["/.well-known/openid-configuration"] = threading.Event()
    leader = threading.Thread(target=lambda: service.begin())
    leader.start()
    wait_for(lambda: idp.count("/.well-known/openid-configuration") == 1)

    started = time.monotonic()
    with pytest.raises(OidcError) as error:
        service.begin()
    waited = time.monotonic() - started
    gate.set()
    leader.join(timeout=5)

    assert error.value.code == "unavailable"
    assert waited < 3  # the fetch itself is held for up to 10 s by the gate
    assert idp.count("/.well-known/openid-configuration") == 1


def test_a_waiter_with_an_old_value_is_served_it_instead_of_waiting(
    make_service, idp: FakeOidcProvider, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(oidc_module, "FETCH_WAIT_SECONDS", 0.2)
    service = make_service()
    service.begin()
    clock.now += 3601
    gate = idp.gates["/.well-known/openid-configuration"] = threading.Event()
    leader = threading.Thread(target=lambda: service.begin())
    leader.start()
    wait_for(lambda: idp.count("/.well-known/openid-configuration") == 2)

    started = time.monotonic()
    assert service.begin().url.startswith(f"{ISSUER}/authorize")
    waited = time.monotonic() - started
    gate.set()
    leader.join(timeout=5)
    assert waited < 3


def test_a_slow_key_fetch_does_not_hold_up_other_requests(make_service, idp: FakeOidcProvider) -> None:
    service = make_service()
    service.begin()  # discovery is cached
    gate = idp.gates["/jwks"] = threading.Event()
    request = service.begin()
    idp.respond_with(idp.id_token(request.nonce))
    verifying = threading.Thread(
        target=lambda: service.complete("c", nonce=request.nonce, code_verifier=request.code_verifier)
    )
    verifying.start()
    wait_for(lambda: idp.count("/jwks") == 1)

    started = time.monotonic()
    service.begin()  # needs only the cached discovery document
    assert time.monotonic() - started < 1
    gate.set()
    verifying.join(timeout=5)


def test_a_provider_that_trickles_its_answer_is_given_up_on(
    idp: FakeOidcProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Trickle(requests.adapters.BaseAdapter):
        def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:  # type: ignore[override]
            class Raw:
                def stream(self, amt: int, decode_content: bool = True) -> Any:
                    for _ in range(100):
                        time.sleep(0.05)
                        yield b" "

                def close(self) -> None:
                    pass

                def release_conn(self) -> None:
                    pass

            response = requests.Response()
            response.status_code = 200
            response.raw = Raw()  # type: ignore[assignment]
            return response

        def close(self) -> None:
            pass

    monkeypatch.setattr(oidc_module, "REQUEST_DEADLINE_SECONDS", 0.3)
    session = requests.Session()
    session.mount(ISSUER, Trickle())
    started = time.monotonic()
    with pytest.raises(OidcError) as error:
        OidcService(make_config(), session=session).begin()
    assert error.value.code == "unavailable"
    assert time.monotonic() - started < 3  # not the 5 s the body would take


def test_cookies_of_the_provider_are_never_kept(idp: FakeOidcProvider) -> None:
    session = idp.session()
    OidcService(make_config(), session=session)
    answer = email.message.Message()
    answer["Set-Cookie"] = "sid=person-a; Path=/"
    response = type("Response", (), {"info": lambda self: answer})()
    session.cookies.extract_cookies(response, urllib.request.Request(f"{ISSUER}/token"))  # type: ignore[arg-type]
    assert len(session.cookies) == 0


def test_unreachable_provider_is_unavailable(idp: FakeOidcProvider) -> None:
    session = requests.Session()
    session.mount(ISSUER, UnreachableProvider())
    with pytest.raises(OidcError) as error:
        OidcService(make_config(), session=session).begin()
    assert error.value.code == "unavailable"


def test_endpoints_must_be_https(make_service, idp: FakeOidcProvider) -> None:
    idp.discovery_overrides["token_endpoint"] = "http://idp.example/token"
    with pytest.raises(OidcError) as error:
        make_service().begin()
    assert error.value.code == "unavailable"


# --- ID token verification --------------------------------------------------------------------------------------


def test_valid_token_yields_the_identity(service: OidcService, idp: FakeOidcProvider) -> None:
    identity = sign_in(service, idp, sub="abc-123", email="Alice@Example.com")
    assert identity.provider == ISSUER
    assert identity.subject == "abc-123"
    assert identity.email == "Alice@example.com"
    assert identity.email_verified is True
    assert identity.name == "Alice"
    assert identity.by_email is False


@pytest.mark.parametrize(
    "claims",
    [
        {"iss": "https://evil.example"},
        {"aud": "another-client"},
        {"aud": [CLIENT_ID, "other"]},
        {"aud": [CLIENT_ID, "other"], "azp": "other"},
        {"azp": "other"},
        {"nonce": "somebody-elses-nonce"},
        {"nonce": None},
        {"exp": int(time.time()) - 3600},
        {"iat": int(time.time()) + 3600},
        {"sub": None},
        {"exp": None},
        {"iat": None},
    ],
    ids=lambda c: ",".join(f"{k}={'-' if v is None else 'x'}" for k, v in c.items()),
)
def test_token_with_a_wrong_claim_is_refused(service: OidcService, idp: FakeOidcProvider, claims: dict) -> None:
    rejected(service, idp, **claims)


def test_multiple_audiences_are_fine_with_the_matching_azp(service: OidcService, idp: FakeOidcProvider) -> None:
    assert sign_in(service, idp, aud=[CLIENT_ID, "other"], azp=CLIENT_ID).subject == "user-1"


def test_small_clock_skew_is_tolerated(service: OidcService, idp: FakeOidcProvider) -> None:
    assert sign_in(service, idp, iat=int(time.time()) + 30).subject == "user-1"
    assert sign_in(service, idp, exp=int(time.time()) - 30).subject == "user-1"


def test_unsigned_token_is_refused(service: OidcService, idp: FakeOidcProvider) -> None:
    request = service.begin()
    now = int(time.time())
    claims = {"iss": ISSUER, "sub": "x", "aud": CLIENT_ID, "exp": now + 60, "iat": now, "nonce": request.nonce}

    def part(data: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()

    idp.respond_with(f"{part({'alg': 'none', 'typ': 'JWT'})}.{part(claims)}.")
    with pytest.raises(OidcError) as error:
        service.complete("c", nonce=request.nonce, code_verifier=request.code_verifier)
    assert error.value.code == "invalid_id_token"


def test_hs256_signed_with_the_public_key_is_refused(service: OidcService, idp: FakeOidcProvider) -> None:
    """Algorithm confusion: the provider's public key, used as an HMAC secret, must not verify."""
    request = service.begin()
    now = int(time.time())
    claims = {"iss": ISSUER, "sub": "x", "aud": CLIENT_ID, "exp": now + 60, "iat": now, "nonce": request.nonce}

    def part(data: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()

    signing_input = f"{part({'alg': 'HS256', 'kid': idp.keys[0].kid})}.{part(claims)}"
    public_pem = (
        idp.keys[0]
        .private.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    )
    signature = hmac.new(public_pem, signing_input.encode(), hashlib.sha256).digest()
    idp.respond_with(f"{signing_input}.{base64.urlsafe_b64encode(signature).rstrip(b'=').decode()}")
    with pytest.raises(OidcError) as error:
        service.complete("c", nonce=request.nonce, code_verifier=request.code_verifier)
    assert error.value.code == "invalid_id_token"


def test_algorithm_the_provider_did_not_announce_is_refused(make_service, idp: FakeOidcProvider) -> None:
    idp.discovery_overrides["id_token_signing_alg_values_supported"] = ["ES256"]
    rejected(make_service(), idp)  # the default key signs RS256


def test_rs256_is_assumed_when_discovery_names_no_algorithms(make_service, idp: FakeOidcProvider) -> None:
    idp.discovery_overrides["id_token_signing_alg_values_supported"] = None
    assert sign_in(make_service(), idp).subject == "user-1"


def test_ec_signed_token_is_accepted(make_service, idp: FakeOidcProvider) -> None:
    idp.keys = [ec_key()]
    assert sign_in(make_service(), idp).subject == "user-1"


def test_token_signed_by_another_key_is_refused(service: OidcService, idp: FakeOidcProvider) -> None:
    rejected(service, idp, key=rsa_key("rsa-1", variant="rsa2"))


def test_key_of_the_wrong_type_for_the_algorithm_is_not_used(make_service, idp: FakeOidcProvider) -> None:
    """The set holds only an EC key under the kid the RS256 token names: the key does not fit, so nothing verifies."""
    idp.keys = [ec_key("rsa-1")]
    idp.discovery_overrides["id_token_signing_alg_values_supported"] = ["RS256", "ES256"]
    request = (service := make_service()).begin()
    idp.respond_with(idp.id_token(request.nonce, key=rsa_key("rsa-1")))
    with pytest.raises(OidcError) as error:
        service.complete("c", nonce=request.nonce, code_verifier=request.code_verifier)
    assert error.value.code == "invalid_id_token"


@pytest.mark.parametrize(
    "jwk",
    [{"use": "enc"}, {"alg": "RS384"}, {"alg": "ES256"}, {"key_ops": ["encrypt"]}, {"key_ops": []}],
    ids=["use-enc", "alg-rs384", "alg-es256", "key-ops-encrypt", "key-ops-empty"],
)
def test_a_key_not_meant_for_this_signature_is_not_used(make_service, idp: FakeOidcProvider, jwk: dict) -> None:
    idp.keys = [rsa_key("rsa-1", **jwk)]
    rejected(make_service(), idp)


@pytest.mark.parametrize(
    "jwk",
    [{"use": None}, {"alg": None}, {"key_ops": ["verify"]}, {"key_ops": ["sign", "verify"]}],
    ids=["no-use", "no-alg", "key-ops-verify", "key-ops-both"],
)
def test_a_key_meant_for_this_signature_is_used(make_service, idp: FakeOidcProvider, jwk: dict) -> None:
    idp.keys = [rsa_key("rsa-1", **jwk)]
    assert sign_in(make_service(), idp).subject == "user-1"


def test_a_malformed_key_is_skipped_and_the_others_still_verify(
    make_service, idp: FakeOidcProvider, caplog: pytest.LogCaptureFixture
) -> None:
    """`alg` as a list makes PyJWK raise a TypeError, not a PyJWTError."""
    idp.keys = [rsa_key("rsa-1"), rsa_key("bad", alg=["RS256"])]
    caplog.set_level("WARNING")
    assert sign_in(make_service(), idp).subject == "user-1"
    assert len([r for r in caplog.records if "could not be read" in r.getMessage()]) == 1


def test_a_key_set_of_only_malformed_keys_is_an_invalid_token_not_a_crash(make_service, idp: FakeOidcProvider) -> None:
    idp.keys = [rsa_key("rsa-1", alg=["RS256"])]
    rejected(make_service(), idp)


def test_a_short_rsa_key_is_not_used(make_service, idp: FakeOidcProvider) -> None:
    idp.keys = [rsa_key("rsa-1", variant="rsa-small")]
    rejected(make_service(), idp, key=idp.keys[0])


# --- key rotation -----------------------------------------------------------------------------------------------


def test_unknown_kid_refetches_the_key_set_and_accepts_the_rotated_key(
    make_service, idp: FakeOidcProvider, clock: Clock
) -> None:
    service = make_service()
    sign_in(service, idp)
    assert idp.count("/jwks") == 1

    rotated = rsa_key("rsa-2", variant="rsa2")
    idp.keys = [rotated]
    clock.now += JWKS_REFETCH_COOLDOWN_SECONDS + 1
    assert sign_in(service, idp, key=rotated).subject == "user-1"
    assert idp.count("/jwks") == 2


def test_unknown_kid_refetches_at_most_once_per_cooldown(make_service, idp: FakeOidcProvider, clock: Clock) -> None:
    service = make_service()
    sign_in(service, idp)
    stranger = rsa_key("unknown", variant="rsa2")

    clock.now += JWKS_REFETCH_COOLDOWN_SECONDS + 1
    for _ in range(3):
        rejected(service, idp, key=stranger)
    assert idp.count("/jwks") == 2  # the first fetch plus one refetch for three unknown-kid tokens

    clock.now += JWKS_REFETCH_COOLDOWN_SECONDS + 1
    rejected(service, idp, key=stranger)
    assert idp.count("/jwks") == 3


def test_a_token_without_kid_needs_exactly_one_usable_key(make_service, idp: FakeOidcProvider) -> None:
    service = make_service()
    assert sign_in(service, idp, headers={"kid": None}).subject == "user-1"

    idp.keys = [rsa_key("a"), rsa_key("b", variant="rsa2")]
    fresh = make_service()
    request = fresh.begin()
    idp.respond_with(idp.id_token(request.nonce, key=idp.keys[0], headers={"kid": None}))
    with pytest.raises(OidcError) as error:
        fresh.complete("c", nonce=request.nonce, code_verifier=request.code_verifier)
    assert error.value.code == "invalid_id_token"


# --- the code exchange ------------------------------------------------------------------------------------------


def test_confidential_client_uses_basic_authentication(service: OidcService, idp: FakeOidcProvider) -> None:
    request = service.begin()
    idp.respond_with(idp.id_token(request.nonce))
    service.complete("the-code", nonce=request.nonce, code_verifier=request.code_verifier)

    sent = idp.last("/token")
    expected = base64.b64encode(f"{CLIENT_ID}:{CLIENT_SECRET}".encode()).decode()
    assert sent.headers["Authorization"] == f"Basic {expected}"
    assert "client_secret" not in sent.form
    assert sent.form["grant_type"] == "authorization_code"
    assert sent.form["code"] == "the-code"
    assert sent.form["redirect_uri"] == REDIRECT
    assert sent.form["code_verifier"] == request.code_verifier


def test_post_authentication_when_basic_is_not_offered(make_service, idp: FakeOidcProvider) -> None:
    idp.discovery_overrides["token_endpoint_auth_methods_supported"] = ["client_secret_post"]
    sign_in(make_service(), idp)
    sent = idp.last("/token")
    assert "Authorization" not in sent.headers
    assert sent.form["client_id"] == CLIENT_ID
    assert sent.form["client_secret"] == CLIENT_SECRET


def test_public_client_sends_only_its_id(make_service, idp: FakeOidcProvider) -> None:
    sign_in(make_service(oidc_client_secret=None), idp)
    sent = idp.last("/token")
    assert "Authorization" not in sent.headers
    assert sent.form["client_id"] == CLIENT_ID
    assert "client_secret" not in sent.form


@pytest.mark.parametrize(
    "status,body",
    [
        (400, {"error": "invalid_grant"}),
        (200, {"token_type": "Bearer", "access_token": "a"}),
        (200, {"token_type": "mac", "access_token": "a", "id_token": "x"}),
    ],
    ids=["error-status", "no-id-token", "not-bearer"],
)
def test_token_endpoint_failure_is_a_failed_exchange(
    service: OidcService, idp: FakeOidcProvider, status: int, body: dict
) -> None:
    request = service.begin()
    idp.token_status, idp.token_body = status, body
    with pytest.raises(OidcError) as error:
        service.complete("c", nonce=request.nonce, code_verifier=request.code_verifier)
    assert error.value.code == "token_exchange_failed"


# --- userinfo ---------------------------------------------------------------------------------------------------


def test_userinfo_supplies_email_and_name_the_token_lacks(service: OidcService, idp: FakeOidcProvider) -> None:
    idp.userinfo_body = {"sub": "user-1", "email": "bob@example.com", "email_verified": True, "name": "Bob"}
    identity = sign_in(service, idp, email=None, email_verified=None, name=None)
    assert (identity.email, identity.email_verified, identity.name) == ("bob@example.com", True, "Bob")
    assert idp.last("/userinfo").headers["Authorization"] == "Bearer access-1"


def test_userinfo_supplies_the_name_and_login_name_the_token_lacks(service: OidcService, idp: FakeOidcProvider) -> None:
    idp.userinfo_body = {
        "sub": "user-1",
        "email": "bob@example.com",
        "name": "Bob Builder",
        "preferred_username": "bob",
    }

    identity = sign_in(service, idp, email=None, email_verified=None, name=None)

    assert (identity.name, identity.login_name) == ("Bob Builder", "bob")


def test_a_failing_userinfo_asked_for_the_login_name_does_not_fail_the_sign_in(
    service: OidcService, idp: FakeOidcProvider
) -> None:
    idp.userinfo_status, idp.userinfo_body = 500, {}

    identity = sign_in(service, idp)

    assert idp.count("/userinfo") == 1
    assert (identity.email, identity.name, identity.login_name) == ("alice@example.com", "Alice", None)


def test_userinfo_with_another_subject_is_ignored(service: OidcService, idp: FakeOidcProvider) -> None:
    idp.userinfo_body = {"sub": "somebody-else", "email": "mallory@example.com", "email_verified": True}
    identity = sign_in(service, idp, email=None, email_verified=None, name=None)
    assert identity.email is None
    assert identity.email_verified is False


def test_userinfo_is_not_asked_when_the_token_is_complete(service: OidcService, idp: FakeOidcProvider) -> None:
    sign_in(service, idp, preferred_username="alice")
    assert idp.count("/userinfo") == 0


def test_a_failing_userinfo_does_not_fail_the_sign_in(service: OidcService, idp: FakeOidcProvider) -> None:
    idp.userinfo_status, idp.userinfo_body = 500, {}
    identity = sign_in(service, idp, email=None, email_verified=None)
    assert identity.email is None and identity.subject == "user-1"


def test_the_verified_flag_belongs_to_the_email_it_came_with(service: OidcService, idp: FakeOidcProvider) -> None:
    idp.userinfo_body = {"sub": "user-1", "email": "bob@example.com", "email_verified": True}
    identity = sign_in(service, idp, email="alice@example.com", email_verified=False, name=None)
    assert (identity.email, identity.email_verified) == ("alice@example.com", False)


@pytest.mark.parametrize("claim", ["true", 1, None])
def test_only_a_boolean_true_verifies_the_email(service: OidcService, idp: FakeOidcProvider, claim: Any) -> None:
    assert sign_in(service, idp, email_verified=claim).email_verified is False


def test_an_invalid_email_is_dropped(service: OidcService, idp: FakeOidcProvider) -> None:
    identity = sign_in(service, idp, email="not an email")
    assert identity.email is None and identity.email_verified is False


@pytest.mark.parametrize(
    ("token", "userinfo", "expected"),
    [
        ({"name": "Ann", "preferred_username": "ann_p"}, None, "Ann"),
        ({"name": "  ", "preferred_username": "ann_p"}, None, "ann_p"),
        (
            {"name": None, "preferred_username": "ann_p", "email": None, "email_verified": None},
            {"sub": "user-1", "name": "Ann Info", "preferred_username": "info_p"},
            "ann_p",
        ),
        (
            {"name": None, "email": None, "email_verified": None},
            {"sub": "user-1", "name": "Ann Info", "preferred_username": "info_p"},
            "Ann Info",
        ),
    ],
    ids=["name-first", "blank-name-skipped", "token-before-userinfo", "userinfo-name-before-its-username"],
)
def test_the_name_is_the_first_of_name_and_preferred_username_in_the_token_then_in_userinfo(
    service: OidcService, idp: FakeOidcProvider, token: dict[str, Any], userinfo: dict[str, Any] | None, expected: str
) -> None:
    if userinfo is not None:
        idp.userinfo_body = userinfo

    assert sign_in(service, idp, **token).name == expected


def test_preferred_username_names_the_account_when_there_is_no_name(
    service: OidcService, idp: FakeOidcProvider
) -> None:
    assert sign_in(service, idp, name=None, preferred_username="alice").name == "alice"


def test_the_login_name_is_the_preferred_username_beside_the_name(service: OidcService, idp: FakeOidcProvider) -> None:
    identity = sign_in(service, idp, name="Alice Liddell", preferred_username="alice")

    assert (identity.name, identity.login_name) == ("Alice Liddell", "alice")


def test_names_and_email_lose_surrounding_spaces_and_tabs_and_the_subject_stays_as_sent(
    service: OidcService, idp: FakeOidcProvider
) -> None:
    identity = sign_in(
        service,
        idp,
        sub=" \tuser-1\u00a0 ",
        email="\talice@example.com ",
        name=" \talice\u00a0 ",
        preferred_username="\u3000al\t ",
    )

    assert identity.subject == " \tuser-1\u00a0 "
    assert identity.email == "alice@example.com"
    assert identity.name == "alice\u00a0"
    assert identity.login_name == "\u3000al"


def test_a_claim_of_unicode_spaces_alone_names_nobody(service: OidcService, idp: FakeOidcProvider) -> None:
    identity = sign_in(service, idp, name="\u00a0", preferred_username="\u3000 ")

    assert (identity.name, identity.login_name) == (None, None)


def test_an_email_with_a_unicode_space_is_no_email(service: OidcService, idp: FakeOidcProvider) -> None:
    identity = sign_in(service, idp, email="alice@example.com\u00a0")

    assert (identity.email, identity.email_verified) == (None, False)


@pytest.mark.parametrize("subject", [" \t", "\u00a0"], ids=["spaces-and-tabs", "unicode-space"])
def test_a_blank_subject_is_refused(service: OidcService, idp: FakeOidcProvider, subject: str) -> None:
    with pytest.raises(OidcError) as error:
        sign_in(service, idp, sub=subject)

    assert error.value.code == "invalid_id_token"


# --- tickets ----------------------------------------------------------------------------------------------------


def identity(subject: str = "s") -> ExternalIdentity:
    return ExternalIdentity(provider=ISSUER, subject=subject)


def test_ticket_is_used_once() -> None:
    store = TicketStore()
    handle = store.add(identity())
    claim = store.claim(handle)
    assert claim is not None and claim.identity == identity()
    assert store.claim(handle) is None


def test_a_claimed_ticket_can_be_put_back_with_its_expiry(clock: Clock) -> None:
    store = TicketStore(lifetime=300, clock=clock)
    handle = store.add(identity())
    clock.now += 100
    claim = store.claim(handle)
    assert claim is not None
    store.restore(claim)

    clock.now += 150
    again = store.claim(handle)
    assert again is not None and again.identity == identity()
    store.restore(again)
    clock.now += 51  # 301 s after it was added
    assert store.claim(handle) is None


def test_an_expired_claim_is_not_put_back(clock: Clock) -> None:
    store = TicketStore(lifetime=300, clock=clock)
    handle = store.add(identity())
    claim = store.claim(handle)
    assert claim is not None
    clock.now += 301
    store.restore(claim)
    assert store.claim(handle) is None


def test_only_one_of_many_concurrent_claims_gets_the_ticket() -> None:
    store = TicketStore()
    handle = store.add(identity())
    results, threads = run_concurrently(16, lambda: store.claim(handle))
    for thread in threads:
        thread.join(timeout=5)
    assert len([r for r in results if r is not None]) == 1


def test_ticket_expires(clock: Clock) -> None:
    store = TicketStore(lifetime=300, clock=clock)
    handle = store.add(identity())
    clock.now += 299
    claim = store.claim(handle)
    assert claim is not None
    store.restore(claim)
    clock.now += 2
    assert store.claim(handle) is None


def test_ticket_store_is_bounded_and_drops_expired_entries_first(clock: Clock) -> None:
    store = TicketStore(lifetime=100, capacity=3, clock=clock)
    old = store.add(identity("old"))
    clock.now += 60
    kept = [store.add(identity("a")), store.add(identity("b"))]
    clock.now += 50  # `old` has expired, the others have not
    newest = store.add(identity("c"))
    last = store.add(identity("d"))  # full of live entries: the oldest goes
    assert store.claim(old) is None
    assert store.claim(kept[0]) is None
    assert all(store.claim(handle) is not None for handle in (kept[1], newest, last))


def test_tickets_are_unguessable() -> None:
    store = TicketStore()
    handles = {store.add(identity()) for _ in range(50)}
    assert len(handles) == 50
    assert all(len(h) >= 43 for h in handles)  # 32 random bytes, urlsafe


# --- the HTTP session -------------------------------------------------------------------------------------------


def test_stop_closes_the_session(idp: FakeOidcProvider) -> None:
    closed: list[bool] = []

    class Session(requests.Session):
        def close(self) -> None:
            closed.append(True)

    OidcService(make_config(), session=Session()).stop()
    assert closed == [True]


# --- configuration ----------------------------------------------------------------------------------------------


def test_oidc_is_off_by_default() -> None:
    config = InvokeAIAppConfig(use_memory_db=True)
    assert not is_oidc_enabled(config)
    check_oidc_config(config)
    assert config.oidc_scopes == ["openid", "email", "profile"]
    assert config.oidc_auto_create is False


@pytest.mark.parametrize(
    "field,value",
    [
        ("oidc_issuer", "http://idp.example"),
        ("oidc_issuer", "idp.example"),
        ("oidc_issuer", "https://idp.example?x=1"),
        ("oidc_redirect_url", "http://invoke.example/api/v1/auth/oidc/callback"),
        ("oidc_redirect_url", "/api/v1/auth/oidc/callback"),
        ("oidc_scopes", ["email", "profile"]),
        ("oidc_scopes", ["openid email"]),
    ],
)
def test_invalid_values_are_rejected(field: str, value: Any) -> None:
    with pytest.raises(ValidationError):
        InvokeAIAppConfig(use_memory_db=True, **{field: value})


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.5.5.5", "[::1]"])
def test_http_is_allowed_for_loopback_hosts(host: str) -> None:
    config = InvokeAIAppConfig(use_memory_db=True, oidc_issuer=f"http://{host}:9091")
    assert config.oidc_issuer == f"http://{host}:9091"


def test_http_is_refused_for_a_non_loopback_address() -> None:
    with pytest.raises(ValidationError):
        InvokeAIAppConfig(use_memory_db=True, oidc_issuer="http://192.168.1.5:9091")


def test_complete_configuration_passes_the_startup_check() -> None:
    check_oidc_config(make_config())
    check_oidc_config(make_config(oidc_client_secret=None))


@pytest.mark.parametrize(
    "overrides",
    [
        {"oidc_client_id": None},
        {"oidc_redirect_url": None},
        {"oidc_issuer": None},
        {"multiuser": False},
        {"oidc_redirect_url": "https://invoke.example/callback"},
        {"oidc_redirect_url": "https://invoke.example/invoke/api/v1/auth/oidc/callback"},
    ],
    ids=["no-client-id", "no-redirect", "no-issuer", "single-user", "wrong-path", "path-without-base-url"],
)
def test_startup_refuses_an_inconsistent_configuration(overrides: dict) -> None:
    with pytest.raises(OidcConfigError):
        check_oidc_config(make_config(**overrides))


def test_the_client_secret_is_kept_as_written() -> None:
    assert InvokeAIAppConfig(use_memory_db=True, oidc_client_secret=" s3 cret ").oidc_client_secret == " s3 cret "
    assert InvokeAIAppConfig(use_memory_db=True, oidc_client_secret="  ").oidc_client_secret is None


def test_a_redirect_path_with_a_prefix_suggests_the_base_url() -> None:
    with pytest.raises(OidcConfigError) as error:
        check_oidc_config(
            make_config(oidc_redirect_url="https://invoke.example/invoke/api/v1/auth/oidc/callback", base_url=None)
        )
    message = str(error.value)
    assert "must have the path '/api/v1/auth/oidc/callback'" in message
    assert "set base_url to '/invoke'" in message


def test_a_wrong_redirect_path_names_the_expected_one() -> None:
    with pytest.raises(OidcConfigError) as error:
        check_oidc_config(make_config(base_url="/invoke", oidc_redirect_url="https://invoke.example/callback"))
    assert "must have the path '/invoke/api/v1/auth/oidc/callback'" in str(error.value)
    assert "base_url" not in str(error.value)


def test_a_service_needs_the_whole_configuration() -> None:
    with pytest.raises(OidcConfigError):
        OidcService(make_config(oidc_client_id=None))


@pytest.mark.parametrize(
    "redirect,flow,ticket",
    [
        (
            "https://invoke.example/api/v1/auth/oidc/callback",
            ("__Host-invokeai_oidc_flow", "/", True),
            ("__Host-invokeai_oidc_ticket", "/", True),
        ),
        (
            "HTTPS://invoke.example/invoke/api/v1/auth/oidc/callback",
            ("__Host-invokeai_oidc_flow", "/", True),
            ("__Host-invokeai_oidc_ticket", "/", True),
        ),
        (
            "http://localhost:9090/api/v1/auth/oidc/callback",
            ("invokeai_oidc_flow", "/api/v1/auth/oidc", False),
            ("invokeai_oidc_ticket", "/api/v1/auth/external", False),
        ),
    ],
    ids=["https", "https-upper-case-with-prefix", "http-loopback"],
)
def test_cookie_names_and_paths_follow_the_redirect_scheme(redirect: str, flow: tuple, ticket: tuple) -> None:
    config = InvokeAIAppConfig(use_memory_db=True, oidc_redirect_url=redirect)
    assert (flow_cookie(config).name, flow_cookie(config).path, flow_cookie(config).secure) == flow
    assert (ticket_cookie(config).name, ticket_cookie(config).path, ticket_cookie(config).secure) == ticket


def test_http_cookies_are_scoped_to_the_base_url() -> None:
    config = InvokeAIAppConfig(
        use_memory_db=True,
        base_url="/invoke",
        oidc_redirect_url="http://127.0.0.1:9090/invoke/api/v1/auth/oidc/callback",
    )
    assert flow_cookie(config).path == "/invoke/api/v1/auth/oidc"
    assert ticket_cookie(config).path == "/invoke/api/v1/auth/external"


def test_redirect_path_includes_the_base_url() -> None:
    check_oidc_config(
        make_config(base_url="/invoke", oidc_redirect_url="https://invoke.example/invoke/api/v1/auth/oidc/callback")
    )
    with pytest.raises(OidcConfigError):
        check_oidc_config(make_config(base_url="/invoke"))
