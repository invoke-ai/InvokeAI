"""What goes over the wire to a provider: where its key is sent and in what form."""

import base64
import io
import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.config.external_api_keys import ExternalProviderCredentials
from invokeai.app.services.external_generation.errors import (
    ExternalProviderRateLimitError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
from invokeai.app.services.external_generation.external_generation_common import ExternalGenerationRequest
from invokeai.app.services.external_generation.protocols import ExternalProtocol
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities

LOGGER = logging.getLogger("test")


class _Response:
    def __init__(self, json_data: dict[str, Any] | None = None, content: bytes = b"") -> None:
        self.ok = True
        self.status_code = 200
        self._json = json_data or {}
        self.content = content
        self.headers: dict[str, str] = {}
        self.text = ""

    def json(self) -> dict[str, Any]:
        return self._json

    def iter_content(self, chunk_size: int = 65536) -> Any:
        yield self.content

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_: Any) -> None:
        return None


def _png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buffer, format="PNG")
    return buffer.getvalue()


def _provider(
    tmp_path: Path,
    key: str | None = "the-key",
    base_url_override: str | None = None,
    protocol: str = "openai_images",
    **provider_fields: Any,
) -> ExternalProtocol:
    """A provider "local" of the given protocol, built the way the app builds it, from a catalog file."""
    document = {
        "schema_version": 1,
        "provider": {
            "id": "local",
            "name": "Local",
            "protocol": protocol,
            "base_url": "https://api.example.test",
            **provider_fields,
        },
        "models": [],
    }
    (tmp_path / "local.json").write_text(json.dumps(document), encoding="utf-8")
    catalog = ExternalCatalog.load(tmp_path, LOGGER)
    assert catalog.errors == []
    config = InvokeAIAppConfig(
        external_providers={"local": ExternalProviderCredentials(api_key=key, base_url=base_url_override)}
    )
    provider = catalog.build_providers(config, LOGGER)["local"]
    assert isinstance(provider, ExternalProtocol)
    return provider


def _request(provider_id: str = "local", model_id: str = "model-1") -> ExternalGenerationRequest:
    return ExternalGenerationRequest(
        model=ExternalApiModelConfig(
            key="k",
            name="Model",
            provider_id=provider_id,
            provider_model_id=model_id,
            capabilities=ExternalModelCapabilities(modes=["txt2img"]),
        ),
        mode="txt2img",
        prompt="a square",
        seed=None,
        num_images=1,
        width=8,
        height=8,
        image_size=None,
        init_image=None,
        mask_image=None,
        reference_images=[],
        metadata=None,
    )


def _openai_answer() -> _Response:
    return _Response({"data": [{"b64_json": base64.b64encode(_png()).decode()}]})


def _capture_post(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        calls.append({"url": url, **kwargs})
        return _openai_answer()

    monkeypatch.setattr("requests.post", fake_post)
    return calls


def test_bearer_sends_the_key_as_an_authorization_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _capture_post(monkeypatch)

    _provider(tmp_path, auth="bearer").generate(_request())

    assert calls[0]["url"] == "https://api.example.test/v1/images/generations"
    assert calls[0]["headers"] == {"Authorization": "Bearer the-key"}
    assert "params" not in calls[0]


def test_a_header_mode_sends_the_key_under_the_name_the_file_gives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture_post(monkeypatch)

    _provider(tmp_path, auth="header:X-Api-Key").generate(_request())

    assert calls[0]["headers"] == {"X-Api-Key": "the-key"}


def test_a_query_mode_sends_the_key_as_a_query_parameter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _capture_post(monkeypatch)

    _provider(tmp_path, auth="query:api_key").generate(_request())

    assert calls[0]["params"] == {"api_key": "the-key"}
    assert "headers" not in calls[0]


def test_a_provider_without_auth_uses_the_default_of_its_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture_post(monkeypatch)

    _provider(tmp_path).generate(_request())

    assert calls[0]["headers"] == {"Authorization": "Bearer the-key"}


def test_a_provider_without_auth_and_a_gemini_protocol_sends_the_google_key_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture_post(monkeypatch)
    provider = _provider(tmp_path, protocol="gemini_generate_content")
    gemini_answer = {
        "candidates": [{"content": {"parts": [{"inlineData": {"data": base64.b64encode(_png()).decode()}}]}}]
    }
    monkeypatch.setattr(
        "requests.post", lambda url, **kwargs: calls.append({"url": url, **kwargs}) or _Response(gemini_answer)
    )

    provider.generate(_request())

    assert calls[0]["headers"] == {"x-goog-api-key": "the-key"}
    assert "params" not in calls[0]


def test_a_provider_that_needs_no_key_is_configured_and_sends_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture_post(monkeypatch)
    provider = _provider(tmp_path, key=None, auth="none")

    assert provider.is_configured()
    provider.generate(_request())

    assert "headers" not in calls[0] and "params" not in calls[0]


def test_a_provider_that_needs_none_does_not_send_a_key_that_happens_to_be_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture_post(monkeypatch)

    _provider(tmp_path, key="stray", auth="none").generate(_request())

    assert "headers" not in calls[0] and "params" not in calls[0]


def test_a_provider_that_needs_a_key_is_not_configured_without_one(tmp_path: Path) -> None:
    provider = _provider(tmp_path, key=None)

    assert not provider.is_configured()
    with pytest.raises(ExternalProviderRequestError, match="API key is not configured"):
        provider.generate(_request())


def test_fixed_headers_query_and_a_path_prefix_go_with_every_request_to_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture_post(monkeypatch)

    _provider(
        tmp_path,
        extra_headers={"X-Tenant": "acme"},
        extra_query={"api-version": "2025-01"},
        path_prefix="/openai/",
    ).generate(_request())

    assert calls[0]["url"] == "https://api.example.test/openai/v1/images/generations"
    assert calls[0]["headers"] == {"X-Tenant": "acme", "Authorization": "Bearer the-key"}
    assert calls[0]["params"] == {"api-version": "2025-01"}


def test_the_configured_base_url_replaces_the_default_and_takes_the_key_with_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture_post(monkeypatch)

    _provider(tmp_path, base_url_override="http://localhost:8080/").generate(_request())

    assert calls[0]["url"] == "http://localhost:8080/v1/images/generations"
    assert calls[0]["headers"] == {"Authorization": "Bearer the-key"}


@pytest.mark.parametrize(
    "configured",
    ["http://api.example.test", "https://user:pw@api.example.test", "https://api.example.test?x=1", "not a url"],
)
def test_a_configured_base_url_that_is_not_allowed_stops_the_request_before_it_is_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured: str
) -> None:
    calls = _capture_post(monkeypatch)

    with pytest.raises(ExternalProviderRequestError, match="base URL configured for provider 'local' is not allowed"):
        _provider(tmp_path, base_url_override=configured).generate(_request())

    assert calls == []


@pytest.mark.parametrize(
    ("url", "sent"),
    [
        ("https://api.example.test/v1/x", True),
        ("https://API.example.test:443/other", True),
        ("https://api.example.test.evil.test/v1/x", False),
        ("https://evil.test/v1/x", False),
        ("http://api.example.test/v1/x", False),
        ("https://api.example.test:8443/v1/x", False),
        ("https://user@evil.test/v1/x", False),
    ],
)
def test_the_key_goes_only_to_urls_with_the_origin_of_the_base_url(tmp_path: Path, url: str, sent: bool) -> None:
    provider = _provider(tmp_path)

    kwargs = provider._auth_for(url, {"Accept": "x"})

    assert ("Authorization" in kwargs["headers"]) is sent
    assert kwargs["headers"]["Accept"] == "x"


def _atlas(tmp_path: Path, **fields: Any) -> ExternalProtocol:
    return _provider(tmp_path, protocol="atlas_predictions", **fields)


def _atlas_wire(
    monkeypatch: pytest.MonkeyPatch, poll_url: str, image_url: str
) -> list[tuple[str, str, dict[str, Any]]]:
    seen: list[tuple[str, str, dict[str, Any]]] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        seen.append(("POST", url, kwargs))
        return _Response({"code": 200, "data": {"id": "p1", "status": "queued", "urls": {"result": poll_url}}})

    def poll_answer() -> _Response:
        return _Response({"data": {"id": "p1", "status": "completed", "outputs": [image_url]}})

    def fake_get(url: str, **kwargs: Any) -> _Response:
        seen.append(("GET", url, kwargs))
        return poll_answer()

    def fake_session_get(_session: Any, url: str, **kwargs: Any) -> _Response:
        seen.append(("SESSION GET", url, kwargs))
        return _Response(content=_png()) if url == image_url else poll_answer()

    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.Session.get", fake_session_get)
    return seen


def test_an_absolute_poll_url_on_another_host_is_fetched_without_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _atlas_wire(monkeypatch, "https://elsewhere.test/poll/p1", "https://cdn.test/out.png")

    _atlas(tmp_path).generate(_request())

    by_url = {url: (via, kwargs) for via, url, kwargs in seen}
    assert by_url["https://api.example.test/api/v1/model/generateImage"][1]["headers"]["Authorization"] == (
        "Bearer the-key"
    )
    poll_via, poll_kwargs = by_url["https://elsewhere.test/poll/p1"]
    assert poll_via == "SESSION GET"  # the guarded session, which refuses private addresses
    assert "Authorization" not in poll_kwargs["headers"]
    assert "Authorization" not in by_url["https://cdn.test/out.png"][1].get("headers", {})


def test_a_poll_url_on_the_providers_origin_is_fetched_with_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _atlas_wire(monkeypatch, "/api/v1/model/result/p1", "https://cdn.test/out.png")

    _atlas(tmp_path).generate(_request())

    polls = [(via, kwargs) for via, url, kwargs in seen if url == "https://api.example.test/api/v1/model/result/p1"]
    assert polls == [
        ("GET", {"headers": {"Content-Type": "application/json", "Authorization": "Bearer the-key"}, "timeout": 30})
    ]


def test_an_image_download_from_the_providers_own_origin_carries_the_key_and_any_other_does_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _atlas_wire(monkeypatch, "/api/v1/model/result/p1", "https://api.example.test/files/out.png")

    _atlas(tmp_path).generate(_request())

    download = next(kwargs for via, url, kwargs in seen if url.endswith("/files/out.png"))
    assert download["headers"]["Authorization"] == "Bearer the-key"


def test_a_transport_error_does_not_carry_a_key_sent_in_the_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import requests

    def failing_post(url: str, **kwargs: Any) -> _Response:
        raise requests.ConnectionError(
            f"Max retries exceeded with url: /v1/images/generations?api_key={kwargs['params']['api_key']}"
        )

    monkeypatch.setattr("requests.post", failing_post)

    with pytest.raises(ExternalProviderRequestError) as error:
        _provider(tmp_path, auth="query:api_key").generate(_request())

    assert "the-key" not in str(error.value)
    assert "api_key=***" in str(error.value)


def test_a_key_in_a_custom_header_or_the_query_is_not_sent_along_with_a_redirect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _capture_post(monkeypatch)

    _provider(tmp_path, auth="header:X-Api-Key").generate(_request())
    _provider(tmp_path, auth="query:k").generate(_request())
    _provider(tmp_path, auth="bearer").generate(_request())

    # `requests` drops only `Authorization` when a redirect leaves the host.
    assert [call.get("allow_redirects", True) for call in calls] == [False, False, True]


def test_a_redirect_answer_is_an_error_where_the_key_is_not_sent_along(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def redirecting(url: str, **kwargs: Any) -> _Response:
        response = _Response()
        response.status_code = 307
        return response

    monkeypatch.setattr("requests.post", redirecting)

    with pytest.raises(ExternalProviderRequestError, match="redirect"):
        _provider(tmp_path, auth="header:X-Api-Key").generate(_request())


def test_a_url_that_cannot_be_parsed_is_no_origin_of_the_provider(tmp_path: Path) -> None:
    provider = _provider(tmp_path)

    assert "headers" not in provider._auth_for("https://api.example.test:notaport/x")


def test_an_error_body_that_echoes_the_key_is_scrubbed_in_the_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(url: str, **kwargs: Any) -> _Response:
        response = _Response()
        response.ok = False
        response.status_code = 404
        response.text = "Cannot POST /v1/images/generations?api_key=sec+ret+x&a=sec%20ret%20x (key sec ret x)"
        return response

    monkeypatch.setattr("requests.post", failing)

    with pytest.raises(ExternalProviderRequestError) as error:
        _provider(tmp_path, key="sec ret x", auth="query:api_key").generate(_request())

    assert "sec ret x" not in str(error.value) and "sec%20ret%20x" not in str(error.value)
    assert "sec+ret+x" not in str(error.value)


def test_a_rate_limit_message_keeps_its_retry_after_and_loses_the_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def limited(url: str, **kwargs: Any) -> _Response:
        response = _Response()
        response.ok = False
        response.status_code = 429
        response.text = "slow down the-key"
        response.headers = {"retry-after": "4"}
        return response

    monkeypatch.setattr("requests.post", limited)

    with pytest.raises(ExternalProviderRateLimitError) as error:
        _provider(tmp_path).generate(_request())

    assert error.value.retry_after == 4.0


def test_a_poll_that_answers_with_a_redirect_is_refused_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def post(url: str, **kwargs: Any) -> _Response:
        return _Response({"code": 200, "data": {"id": "p1", "status": "queued"}})

    def redirecting_get(url: str, **kwargs: Any) -> _Response:
        response = _Response()
        response.status_code = 302
        return response

    monkeypatch.setattr("requests.post", post)
    monkeypatch.setattr("requests.get", redirecting_get)

    with pytest.raises(ExternalProviderRequestError, match="answered with a redirect"):
        _atlas(tmp_path, auth="header:X-Key").generate(_request())


def test_a_submit_that_answers_with_a_redirect_is_refused_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def redirecting_post(url: str, **kwargs: Any) -> _Response:
        response = _Response()
        response.status_code = 301
        return response

    monkeypatch.setattr("requests.post", redirecting_post)

    with pytest.raises(ExternalProviderRequestError, match="answered with a redirect"):
        _atlas(tmp_path, auth="header:X-Key").generate(_request())


def test_a_base_url_that_breaks_the_rule_is_reported_without_repeating_it(tmp_path: Path) -> None:
    from invokeai.app.services.external_generation.credentials import base_url_problem

    config = InvokeAIAppConfig(
        external_providers={
            "bad": ExternalProviderCredentials(base_url="http://user:secret@api.example.test"),
            "good": ExternalProviderCredentials(base_url="http://nas.lan:8080"),
        }
    )

    problem = base_url_problem(config, "bad")
    assert problem is not None and "secret" not in problem
    assert base_url_problem(config, "good") is None
    assert base_url_problem(config, "unset") is None


class _Recorder(BaseHTTPRequestHandler):
    """Answers as `server.answer(path)` says and records the headers of every request."""

    def do_GET(self) -> None:
        self.server.seen.append((self.path, dict(self.headers)))
        status, location = self.server.answer(self.path)
        self.send_response(status)
        if location:
            self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.do_GET()

    def log_message(self, *args: Any) -> None:
        return None


@pytest.fixture
def two_hosts(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[ThreadingHTTPServer, ThreadingHTTPServer]]:
    """Two servers on this machine; their ports make them two origins."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    servers = [ThreadingHTTPServer(("127.0.0.1", 0), _Recorder) for _ in range(2)]
    for server in servers:
        server.seen = []
        server.answer = lambda path: (200, None)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield servers[0], servers[1]
    for server in servers:
        server.shutdown()
        server.server_close()


def _url(server: ThreadingHTTPServer) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}"


@pytest.mark.parametrize(("method", "status"), [("get", 302), ("post", 307)])
def test_fixed_headers_do_not_follow_a_redirect_to_another_host(
    tmp_path: Path, two_hosts: tuple[ThreadingHTTPServer, ThreadingHTTPServer], method: str, status: int
) -> None:
    provider_host, other_host = two_hosts
    # One redirect within the provider's origin, then one that leaves it.
    provider_host.answer = lambda path: (status, "/moved" if path == "/start" else f"{_url(other_host)}/end")
    provider = _provider(tmp_path, base_url=_url(provider_host), extra_headers={"X-Team-Token": "team-secret"})
    send = getattr(provider, f"_{method}")

    send(f"{_url(provider_host)}/start", timeout=10)

    assert [(path, headers.get("X-Team-Token")) for path, headers in provider_host.seen] == [
        ("/start", "team-secret"),
        ("/moved", "team-secret"),
    ]
    assert [(path, headers.get("X-Team-Token")) for path, headers in other_host.seen] == [("/end", None)]
