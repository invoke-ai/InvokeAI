import asyncio
import functools

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from invokeai.app.api.proxy_identity import (
    PROXY_IDENTITY_SCOPE_KEY,
    ProxyIdentity,
    ProxyIdentityMiddleware,
    proxy_identity_of,
)
from invokeai.app.run_app import build_server_app
from invokeai.app.services.config.config_default import InvokeAIAppConfig


def sync(fn):
    """The test suite has no async plugin: run each coroutine test to completion."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


PROXY = "10.0.0.5"
STRANGER = "203.0.113.7"


async def echo(request: Request) -> JSONResponse:
    identity = proxy_identity_of(request.scope)
    return JSONResponse(
        {
            "identity": None
            if identity is None
            else {
                "subject": identity.subject,
                "email": identity.email,
                "name": identity.name,
                "by_email": identity.by_email,
            },
            "headers": sorted(set(request.headers.keys())),
            "client": list(request.client) if request.client else None,
            "scheme": request.url.scheme,
            "root_path": request.scope.get("root_path"),
        }
    )


def echo_app() -> Starlette:
    return Starlette(routes=[Route("/echo", echo)])


def id_mode(app=None, **overrides) -> ProxyIdentityMiddleware:
    kwargs = {
        "user_header": "x-auth-user",
        "email_header": "x-auth-email",
        "name_header": "x-auth-name",
        "trusted_networks": ["10.0.0.0/24"],
    }
    kwargs.update(overrides)
    return ProxyIdentityMiddleware(app or echo_app(), **kwargs)


def email_mode(app=None) -> ProxyIdentityMiddleware:
    return id_mode(app, user_header=None, name_header=None)


async def get(app, headers, peer=PROXY):
    transport = httpx.ASGITransport(app=app, client=(peer, 4000))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get("/echo", headers=headers)


@sync
async def test_trusted_peer_id_mode_sets_identity_and_strips_headers():
    response = await get(
        id_mode(), [("x-auth-user", " u-1 "), ("x-auth-email", "A@B.org"), ("x-auth-name", "Ann"), ("x-other", "1")]
    )
    body = response.json()
    assert body["identity"] == {"subject": "u-1", "email": "A@B.org", "name": "Ann", "by_email": False}
    assert not any(h.startswith("x-auth-") for h in body["headers"])
    assert "x-other" in body["headers"]


@sync
async def test_trusted_peer_email_mode_uses_email_as_subject():
    response = await get(email_mode(), [("x-auth-email", "a@b.org"), ("x-auth-user", "ignored")])
    body = response.json()
    assert body["identity"] == {"subject": "a@b.org", "email": "a@b.org", "name": None, "by_email": True}
    assert "x-auth-user" in body["headers"]  # not a configured header in email mode


@sync
async def test_optional_headers_may_be_absent_or_empty():
    body = (await get(id_mode(), [("x-auth-user", "u-1"), ("x-auth-email", "  ")])).json()
    assert body["identity"] == {"subject": "u-1", "email": None, "name": None, "by_email": False}


@sync
async def test_missing_or_empty_key_header_gives_no_identity():
    assert (await get(id_mode(), [("x-auth-email", "a@b.org")])).json()["identity"] is None
    assert (await get(id_mode(), [("x-auth-user", "   ")])).json()["identity"] is None


@sync
async def test_untrusted_peer_gets_no_identity_but_headers_are_removed():
    response = await get(id_mode(), [("x-auth-user", "admin"), ("x-forwarded-for", PROXY)], peer=STRANGER)
    body = response.json()
    assert body["identity"] is None
    assert "x-auth-user" not in body["headers"]


@pytest.mark.parametrize("peer", ["::ffff:10.0.0.5", "10.0.0.5"])
@sync
async def test_ipv4_mapped_peer_counts_as_its_ipv4_address(peer):
    body = (await get(id_mode(), [("x-auth-user", "u")], peer=peer)).json()
    assert body["identity"] is not None


@sync
async def test_ipv4_mapped_untrusted_peer_is_untrusted():
    assert (await get(id_mode(), [("x-auth-user", "u")], peer="::ffff:203.0.113.7")).json()["identity"] is None


@sync
async def test_ipv6_network_and_non_ip_peer():
    app = id_mode(trusted_networks=["fd00::/8"])
    assert (await get(app, [("x-auth-user", "u")], peer="fd00::1")).json()["identity"] is not None
    assert (await get(app, [("x-auth-user", "u")], peer="localhost")).json()["identity"] is None


@pytest.mark.parametrize(
    "headers",
    [
        [("x-auth-user", "a"), ("x-auth-user", "b")],
        [("x-auth-user", "u"), ("x-auth-email", "a@b"), ("x-auth-email", "c@d")],
        [("x-auth-user", "u"), ("x-auth-name", "a"), ("x-auth-name", "a")],
        [("x-auth-user", "u" * 256)],
        [("x-auth-user", "u"), ("x-auth-email", "bad\x01name")],
        [("x-auth-user", "u"), ("x-auth-email", "bad\x7fname")],
    ],
)
@sync
async def test_misbehaving_trusted_proxy_gets_400(headers):
    response = await get(id_mode(), headers)
    assert response.status_code == 400
    assert response.headers["content-type"].startswith("text/plain")


@sync
async def test_invalid_utf8_value_gets_400():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope)

    middleware = id_mode(app)
    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "client": (PROXY, 1),
        "headers": [(b"x-auth-user", b"\xff\xfe")],
    }
    await middleware(scope, None, send)
    assert sent[0]["status"] == 400
    assert seen == []


@sync
async def test_duplicates_from_untrusted_peer_are_just_ignored():
    response = await get(id_mode(), [("x-auth-user", "a"), ("x-auth-user", "b")], peer=STRANGER)
    assert response.status_code == 200
    assert response.json()["identity"] is None


@sync
async def test_max_length_value_is_accepted():
    body = (await get(id_mode(), [("x-auth-user", "u" * 255)])).json()
    assert body["identity"]["subject"] == "u" * 255


@sync
async def test_websocket_identity_and_refusal():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope)

    middleware = id_mode(app)
    sent = []

    async def send(message):
        sent.append(message)

    caller_headers = [(b"x-auth-user", b"u-1"), (b"x-keep", b"1")]
    scope = {"type": "websocket", "client": (PROXY, 1), "headers": caller_headers}
    await middleware(scope, None, send)
    assert proxy_identity_of(seen[0]) == ProxyIdentity("u-1", None, None, False)
    assert seen[0]["headers"] == [(b"x-keep", b"1")]
    assert caller_headers == [(b"x-auth-user", b"u-1"), (b"x-keep", b"1")]

    seen.clear()
    scope = {"type": "websocket", "client": (PROXY, 1), "headers": [(b"x-auth-user", b"a"), (b"x-auth-user", b"b")]}
    await middleware(scope, None, send)
    assert seen == []
    assert sent == [{"type": "websocket.close", "code": 1008}]


@sync
async def test_lifespan_passes_through_untouched():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope)

    scope = {"type": "lifespan", "asgi": {"version": "3.0"}}
    await id_mode(app)(scope, None, None)
    assert seen == [scope]
    assert seen[0] is scope


@sync
async def test_client_cannot_plant_an_identity_in_the_scope():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope)

    scope = {
        "type": "http",
        "client": (STRANGER, 1),
        "headers": [],
        PROXY_IDENTITY_SCOPE_KEY: ProxyIdentity("x", None, None, False),
    }
    await id_mode(app)(scope, None, None)
    assert proxy_identity_of(seen[0]) is None


@sync
async def test_untrusted_peer_warning_is_logged_once_per_address(caplog):
    app = id_mode()
    with caplog.at_level("WARNING", logger="InvokeAI"):
        await get(app, [("x-auth-user", "a")], peer=STRANGER)
        await get(app, [("x-auth-user", "a")], peer=STRANGER)
        await get(app, [("x-auth-user", "a")], peer="203.0.113.8")
        await get(app, [], peer="203.0.113.9")  # no identity headers, nothing to warn about
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 2
    assert STRANGER in warnings[0]
    assert "203.0.113.8" in warnings[1]


@sync
async def test_warned_peers_are_bounded():
    app = id_mode()
    for i in range(300):
        await get(app, [("x-auth-user", "a")], peer=f"198.51.{i // 250}.{i % 250}")
    assert len(app._warned) <= 256


# --- build_server_app -------------------------------------------------------------------------------------------


def _config(**kwargs) -> InvokeAIAppConfig:
    return InvokeAIAppConfig(**kwargs)


async def _client_and_scheme(app, peer, headers):
    body = (await get(app, headers, peer=peer)).json()
    return body["client"], body["scheme"], body["root_path"]


@pytest.mark.parametrize("peer", ["127.0.0.1", "10.9.9.9"])
@sync
async def test_build_server_app_without_proxy_auth_matches_uvicorn_default(monkeypatch, peer):
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    headers = [("x-forwarded-for", "198.51.100.4"), ("x-forwarded-proto", "https")]
    built = build_server_app(echo_app(), _config())
    expected = ProxyHeadersMiddleware(echo_app(), trusted_hosts="127.0.0.1")
    assert await _client_and_scheme(built, peer, headers) == await _client_and_scheme(expected, peer, headers)


@sync
async def test_build_server_app_honors_forwarded_allow_ips_env_without_base_url(monkeypatch):
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "10.9.9.9")
    headers = [("x-forwarded-for", "198.51.100.4")]
    built = build_server_app(echo_app(), _config())
    assert (await _client_and_scheme(built, "10.9.9.9", headers))[0] == ["198.51.100.4", 0]
    assert (await _client_and_scheme(built, "127.0.0.1", headers))[0] == ["127.0.0.1", 4000]


@sync
async def test_build_server_app_with_base_url_uses_config_hosts_and_sets_root_path(monkeypatch):
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "127.0.0.1")
    config = _config(base_url="/invoke", forwarded_allow_ips="10.9.9.9")
    headers = [("x-forwarded-for", "198.51.100.4")]
    built = build_server_app(echo_app(), config)
    client, _, root_path = await _client_and_scheme(built, "10.9.9.9", headers)
    assert client == ["198.51.100.4", 0]
    assert root_path == "/invoke"
    assert (await _client_and_scheme(built, "127.0.0.1", headers))[0] == ["127.0.0.1", 4000]


@sync
async def test_build_server_app_with_proxy_auth_trusts_real_peer_not_forwarded_for(monkeypatch):
    config = _config(
        proxy_auth_user_header="x-auth-user",
        proxy_auth_trusted_networks=["10.0.0.5"],
        base_url="/invoke",
        forwarded_allow_ips="*",
    )
    built = build_server_app(echo_app(), config)
    # A stranger sends X-Forwarded-For naming the proxy: uvicorn rewrites request.client, the identity must stay out.
    response = await get(built, [("x-auth-user", "root"), ("x-forwarded-for", PROXY)], peer=STRANGER)
    body = response.json()
    assert body["identity"] is None
    assert body["client"] == [PROXY, 0]
    assert "x-auth-user" not in body["headers"]
    # The real proxy is trusted whatever X-Forwarded-For says.
    body = (await get(built, [("x-auth-user", "u-1"), ("x-forwarded-for", STRANGER)], peer=PROXY)).json()
    assert body["identity"]["subject"] == "u-1"
    assert body["client"] == [STRANGER, 0]
    assert body["root_path"] == "/invoke"


# --- display names, header reuse, logging ----------------------------------------------------------------------


def _name_request(value: bytes, middleware: ProxyIdentityMiddleware | None = None):
    seen = []

    async def app(scope, receive, send):
        seen.append(scope)

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "client": (PROXY, 1), "headers": [(b"x-auth-user", b"u"), (b"x-auth-name", value)]}
    asyncio.run((middleware or id_mode(app))(scope, None, send))
    return seen, sent


@pytest.mark.parametrize(
    "value", [b"\xff\xfe", b"bad\x01name", b"n" * 256, b"=?utf-8?b?!!!?=", b"=?no-such-charset?q?abc?="]
)
def test_a_bad_display_name_is_dropped_not_refused(value, caplog):
    with caplog.at_level("WARNING", logger="InvokeAI"):
        seen, sent = _name_request(value)
    assert sent == []
    assert proxy_identity_of(seen[0]) == ProxyIdentity("u", None, None, False)
    assert len(caplog.records) == 1
    assert "x-auth-name" in caplog.text and "ignored" in caplog.text
    assert "bad" not in caplog.text.replace("bad ", "")  # the value itself is never logged


def test_a_bad_display_name_is_logged_once_per_header_and_reason(caplog):
    middleware = id_mode(lambda *a: asyncio.sleep(0))
    with caplog.at_level("WARNING", logger="InvokeAI"):
        _name_request(b"\xff", middleware)
        _name_request(b"\xfe", middleware)
        _name_request(b"a" * 300, middleware)
    assert len(caplog.records) == 2


def test_refusals_name_header_and_reason_once(caplog):
    middleware = id_mode(lambda *a: asyncio.sleep(0))
    with caplog.at_level("WARNING", logger="InvokeAI"):
        for _ in range(3):
            asyncio.run(
                middleware(
                    {"type": "http", "client": (PROXY, 1), "headers": [(b"x-auth-user", b"a"), (b"x-auth-user", b"b")]},
                    None,
                    lambda m: asyncio.sleep(0),
                )
            )
    assert len(caplog.records) == 1
    assert "x-auth-user" in caplog.text and "more than once" in caplog.text


def test_duplicate_name_header_is_refused():
    seen, sent = _name_request(b"a")
    assert sent == [] and len(seen) == 1
    middleware = id_mode(lambda *a: asyncio.sleep(0))
    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "client": (PROXY, 1),
        "headers": [(b"x-auth-user", b"u"), (b"x-auth-name", b"a"), (b"x-auth-name", b"b")],
    }
    asyncio.run(middleware(scope, None, send))
    assert sent[0]["status"] == 400


def test_a_value_with_non_ascii_text_is_kept_as_sent_even_if_it_contains_an_encoded_word_lookalike():
    seen, _ = _name_request("\u0141ukasz =?utf-8?q?M=C3=BCller?=".encode())
    assert proxy_identity_of(seen[0]).name == "\u0141ukasz =?utf-8?q?M=C3=BCller?="
    seen, _ = _name_request("Jos\u00e9 =?utf-8?q?x?=".encode())
    assert proxy_identity_of(seen[0]).name == "Jos\u00e9 =?utf-8?q?x?="


def test_encoded_word_display_names_are_decoded_for_the_name_header_only():
    seen, _ = _name_request(b"=?utf-8?q?M=C3=BCller_Ann?=")
    assert proxy_identity_of(seen[0]).name == "M\u00fcller Ann"
    seen, _ = _name_request("Jos\u00e9".encode())
    assert proxy_identity_of(seen[0]).name == "Jos\u00e9"
    # Key headers are compared as sent.
    seen = []

    async def app(scope, receive, send):
        seen.append(scope)

    scope = {"type": "http", "client": (PROXY, 1), "headers": [(b"x-auth-user", b"=?utf-8?q?abc?=")]}
    asyncio.run(id_mode(app)(scope, None, None))
    assert proxy_identity_of(seen[0]).subject == "=?utf-8?q?abc?="


def test_a_name_header_that_is_also_a_key_header_follows_the_key_rules():
    middleware = id_mode(lambda *a: asyncio.sleep(0), name_header="x-auth-user")
    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "client": (PROXY, 1), "headers": [(b"x-auth-user", b"\xff")]}
    asyncio.run(middleware(scope, None, send))
    assert sent[0]["status"] == 400


def test_one_header_may_be_user_and_email():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope)

    middleware = id_mode(app, email_header="x-auth-user", name_header=None)
    scope = {"type": "http", "client": (PROXY, 1), "headers": [(b"x-auth-user", b"alice@github")]}
    asyncio.run(middleware(scope, None, None))
    assert proxy_identity_of(seen[0]) == ProxyIdentity("alice@github", "alice@github", None, False)


def test_uvicorn_does_not_wrap_its_own_forwarded_header_handling_around_the_identity_middleware(monkeypatch):
    from invokeai.app.run_app import build_server_app, build_uvicorn_config

    # uvicorn would trust every peer for X-Forwarded-For if it were left to do the wrapping.
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    config = InvokeAIAppConfig(
        proxy_auth_user_header="x-auth-user", proxy_auth_trusted_networks=["10.0.0.5"], multiuser=True
    )
    server_config = build_uvicorn_config(build_server_app(echo_app(), config), config)
    server_config.load()

    async def request(peer, headers):
        transport = httpx.ASGITransport(app=server_config.loaded_app, client=(peer, 4000))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return (await client.get("/echo", headers=headers)).json()

    forged = {"x-forwarded-for": PROXY, "x-auth-user": "root"}
    body = asyncio.run(request(STRANGER, forged))
    assert body["identity"] is None
    assert "x-auth-user" not in body["headers"]
    genuine = asyncio.run(request(PROXY, {"x-auth-user": "u-1"}))
    assert genuine["identity"]["subject"] == "u-1"


def test_only_http_whitespace_is_trimmed_from_an_id():
    """`alice` and `alice` plus a no-break space are two ids: trimming Unicode spaces would merge two people."""
    middleware = ProxyIdentityMiddleware(
        None, user_header="x-user", email_header=None, name_header=None, trusted_networks=["127.0.0.1"]
    )

    def subject(value: str) -> str:
        identity = middleware._read_identity([(b"x-user", value.encode("utf-8"))])
        assert identity is not None
        return identity.subject

    assert subject(" \talice ") == "alice"
    assert subject("alice\u00a0") == "alice\u00a0"
    assert subject("\u3000alice") == "\u3000alice"


@pytest.mark.parametrize("value", ["\u00a0", "\u3000 \u2003"])
def test_an_id_of_unicode_spaces_alone_is_no_identity(value: str) -> None:
    middleware = ProxyIdentityMiddleware(
        None, user_header="x-user", email_header=None, name_header=None, trusted_networks=["127.0.0.1"]
    )

    assert middleware._read_identity([(b"x-user", value.encode("utf-8"))]) is None
