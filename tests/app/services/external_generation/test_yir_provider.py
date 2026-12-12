import http.server
import io
import logging
import threading
from typing import Any, Iterator

import pytest
import requests
from PIL import Image

from invokeai.app.services.config.config_default import EXTERNAL_PROVIDER_CONFIG_FIELDS, InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import (
    ExternalProviderRateLimitError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGenerationRequest,
    ExternalGenerationResult,
)
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.external_generation.providers import yir
from invokeai.app.services.external_generation.providers.yir import YirProvider
from invokeai.app.util.ssrf import UnsafeDownloadURLException
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig
from invokeai.backend.model_manager.starter_models import STARTER_MODELS
from invokeai.version import __version__

_IMAGE_URL = "https://files.yir.test/result.png"
_YIR_STARTERS = [model for model in STARTER_MODELS if model.source.startswith("external://yir/")]


class DummyResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        json_data: Any = None,
        content: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.ok = status_code < 400
        self._json_data = json_data
        self.text = "" if json_data is None else str(json_data)
        self.content = content
        self.headers = headers or {}

    def json(self) -> Any:
        if self._json_data is None:
            raise ValueError("no JSON body")
        return self._json_data

    def iter_content(self, chunk_size: int = 65536) -> Iterator[bytes]:
        for index in range(0, len(self.content), chunk_size):
            yield self.content[index : index + chunk_size]

    def __enter__(self) -> "DummyResponse":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def _png_bytes(mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, (16, 16)).save(buffer, format="PNG")
    return buffer.getvalue()


def _job(status: str, **fields: Any) -> dict[str, Any]:
    return {"id": "job_1", "object": "job", "status": status, "model": "prodia/flux-fast-schnell", **fields}


def _succeeded_job(*urls: str) -> dict[str, Any]:
    files = [{"url": url, "media_type": "image/png", "expires_at": 1} for url in urls]
    return _job("succeeded", final_provider="fal", result={"availability": "available", "files": files})


class _ImageHandler(http.server.BaseHTTPRequestHandler):
    requests_served = 0

    def do_GET(self) -> None:  # noqa: N802
        type(self).requests_served += 1
        body = _png_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        pass


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    # A developer's real key in the environment must never reach a test that expects no key.
    monkeypatch.delenv("INVOKEAI_EXTERNAL_YIR_API_KEY", raising=False)
    monkeypatch.setattr(yir, "_POLL_INTERVAL", 0.0)


def _provider(**config: str) -> YirProvider:
    return YirProvider(InvokeAIAppConfig(external_yir_api_key="yir-key", **config), logging.getLogger("test"))


def _starter_config(provider_model_id: str) -> ExternalApiModelConfig:
    starter = next(model for model in _YIR_STARTERS if model.source == f"external://yir/{provider_model_id}")
    assert starter.capabilities is not None
    return ExternalApiModelConfig(
        key=provider_model_id,
        name=starter.name,
        provider_id="yir",
        provider_model_id=provider_model_id,
        capabilities=starter.capabilities,
    )


def _request(
    provider_model_id: str = "prodia/flux-fast-schnell",
    width: int = 1024,
    height: int = 1024,
    image_size: str | None = None,
) -> ExternalGenerationRequest:
    return ExternalGenerationRequest(
        model=_starter_config(provider_model_id),
        mode="txt2img",
        prompt="a blue square",
        seed=None,
        num_images=1,
        width=width,
        height=height,
        image_size=image_size,
        init_image=None,
        mask_image=None,
        reference_images=[],
        metadata=None,
    )


def _submitted_payload(
    monkeypatch: pytest.MonkeyPatch, provider_model_id: str, width: int, height: int, image_size: str | None = None
) -> dict[str, Any]:
    """The payload Yir would receive after the generation service has bucketed and validated the request."""
    provider = _provider()
    submitted: list[dict[str, Any]] = []

    def fake_generate(request: ExternalGenerationRequest) -> ExternalGenerationResult:
        submitted.append(provider._build_payload(request))
        return ExternalGenerationResult(images=[])

    monkeypatch.setattr(provider, "generate", fake_generate)
    ExternalGenerationService({"yir": provider}, logging.getLogger("test")).generate(
        _request(provider_model_id, width, height, image_size)
    )
    return submitted[0]


def test_yir_is_registered_with_config_fields_and_starter_models() -> None:
    assert {"external_yir_api_key", "external_yir_base_url"} <= set(EXTERNAL_PROVIDER_CONFIG_FIELDS)
    assert len(_YIR_STARTERS) == 10
    assert _provider().is_configured()
    assert not YirProvider(InvokeAIAppConfig(), logging.getLogger("test")).is_configured()


def test_yir_requires_api_key() -> None:
    provider = YirProvider(InvokeAIAppConfig(), logging.getLogger("test"))

    with pytest.raises(ExternalProviderRequestError, match="API key is not configured"):
        provider.generate(_request())


def test_yir_submits_polls_and_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    posts: list[dict[str, Any]] = []
    polls: list[dict[str, Any]] = []
    downloads: list[dict[str, Any]] = []
    poll_responses = iter([_job("running"), _succeeded_job(_IMAGE_URL)])

    def fake_post(url: str, **kwargs: Any) -> DummyResponse:
        posts.append({"url": url, **kwargs})
        return DummyResponse(status_code=202, json_data=_job("queued"))

    def fake_get(url: str, **kwargs: Any) -> DummyResponse:
        polls.append({"url": url, **kwargs})
        return DummyResponse(json_data=next(poll_responses))

    def fake_download(session: requests.Session, url: str, **kwargs: Any) -> DummyResponse:
        downloads.append({"url": url, "session_headers": dict(session.headers), **kwargs})
        return DummyResponse(content=_png_bytes("RGBA"))

    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.Session.get", fake_download)

    result = _provider().generate(_request("google/nano-banana-pro", 1376, 768))

    [post] = posts
    assert post["url"] == "https://gateway.yir.ai/v1/images/generations"
    assert post["headers"]["Authorization"] == "Bearer yir-key"
    assert post["headers"]["Idempotency-Key"]
    assert post["headers"]["User-Agent"] == f"InvokeAI/{__version__}"
    assert post["json"] == {
        "model": "google/nano-banana-pro",
        "input": {"type": "text", "prompt": "a blue square"},
        "parameters": {"aspect_ratio": "16:9", "resolution": "1K"},
    }
    assert [poll["url"] for poll in polls] == ["https://gateway.yir.ai/v1/jobs/job_1"] * 2
    assert all(poll["headers"]["Authorization"] == "Bearer yir-key" for poll in polls)
    assert all(poll["headers"]["User-Agent"] == f"InvokeAI/{__version__}" for poll in polls)
    # The short-lived result URL is fetched without the Yir key.
    [download] = downloads
    assert download["url"] == _IMAGE_URL
    assert "Authorization" not in download["session_headers"]
    assert len(result.images) == 1
    assert result.images[0].image.mode == "RGBA"
    assert result.provider_request_id == "job_1"
    assert result.provider_metadata == {"model": "prodia/flux-fast-schnell", "final_provider": "fal"}


def test_yir_uses_base_url_override(monkeypatch: pytest.MonkeyPatch) -> None:
    requested: list[str] = []

    def fake_post(url: str, **_kwargs: Any) -> DummyResponse:
        requested.append(url)
        return DummyResponse(status_code=202, json_data=_job("queued"))

    def fake_get(url: str, **_kwargs: Any) -> DummyResponse:
        requested.append(url)
        return DummyResponse(json_data=_succeeded_job(_IMAGE_URL))

    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.Session.get", lambda *_args, **_kwargs: DummyResponse(content=_png_bytes()))

    _provider(external_yir_base_url="https://proxy.yir.test/").generate(_request())

    assert requested == ["https://proxy.yir.test/v1/images/generations", "https://proxy.yir.test/v1/jobs/job_1"]


def test_yir_submission_rate_limit_carries_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"error": {"code": "YIR_RATE_LIMITED", "message": "slow down", "retryable": True}, "request_id": "req_1"}
    monkeypatch.setattr(
        "requests.post",
        lambda *_args, **_kwargs: DummyResponse(status_code=429, json_data=body, headers={"Retry-After": "7"}),
    )

    with pytest.raises(ExternalProviderRateLimitError, match="YIR_RATE_LIMITED: slow down") as error:
        _provider().generate(_request())

    assert error.value.retry_after == 7.0


def test_yir_rejected_submission_reports_error_code(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {
        "error": {"code": "YIR_INSUFFICIENT_BALANCE", "message": "Add funds", "retryable": False},
        "request_id": "req_2",
    }
    monkeypatch.setattr("requests.post", lambda *_args, **_kwargs: DummyResponse(status_code=402, json_data=body))

    with pytest.raises(
        ExternalProviderRequestError, match=r"402: YIR_INSUFFICIENT_BALANCE: Add funds \(request req_2\)"
    ):
        _provider().generate(_request())


def test_yir_polling_survives_transient_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """A dropped poll must not abandon a job that keeps running (and billing) server-side."""
    outcomes: Iterator[Any] = iter(
        [
            requests.ConnectionError("reset"),
            DummyResponse(status_code=503),
            DummyResponse(status_code=429),
            DummyResponse(json_data=_succeeded_job(_IMAGE_URL)),
        ]
    )

    def fake_get(*_args: Any, **_kwargs: Any) -> DummyResponse:
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr("requests.post", lambda *_args, **_kwargs: DummyResponse(json_data=_job("queued")))
    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.Session.get", lambda *_args, **_kwargs: DummyResponse(content=_png_bytes()))

    assert len(_provider().generate(_request()).images) == 1


def test_yir_failed_job_reports_error_code(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = _job("failed", error={"code": "YIR_CONTENT_REJECTED", "message": "Prompt rejected", "retryable": False})
    monkeypatch.setattr("requests.post", lambda *_args, **_kwargs: DummyResponse(json_data=_job("queued")))
    monkeypatch.setattr("requests.get", lambda *_args, **_kwargs: DummyResponse(json_data=failed))

    with pytest.raises(ExternalProviderRequestError, match="job_1 failed: YIR_CONTENT_REJECTED: Prompt rejected"):
        _provider().generate(_request())


def test_yir_job_failed_at_submission_is_not_polled(monkeypatch: pytest.MonkeyPatch) -> None:
    failed = _job("failed", error={"code": "YIR_INPUT_REJECTED", "message": "Prompt too long", "retryable": False})
    monkeypatch.setattr("requests.post", lambda *_args, **_kwargs: DummyResponse(json_data=failed))
    monkeypatch.setattr("requests.get", lambda *_args, **_kwargs: pytest.fail("a terminal job must not be polled"))

    with pytest.raises(ExternalProviderRequestError, match="job_1 failed: YIR_INPUT_REJECTED: Prompt too long"):
        _provider().generate(_request())


def test_yir_download_error_does_not_expose_signed_url(monkeypatch: pytest.MonkeyPatch) -> None:
    signed_url = "https://files.yir.test/result.png?signature=secret-token"

    def fake_download(*_args: Any, **_kwargs: Any) -> DummyResponse:
        raise requests.ConnectionError(f"Max retries exceeded with url: {signed_url}")

    monkeypatch.setattr("requests.post", lambda *_args, **_kwargs: DummyResponse(json_data=_succeeded_job(signed_url)))
    monkeypatch.setattr("requests.Session.get", fake_download)

    with pytest.raises(ExternalProviderRequestError) as error:
        _provider().generate(_request())

    assert "secret-token" not in str(error.value)
    assert error.value.__cause__ is None and error.value.__suppress_context__


def test_yir_cancels_job_after_poll_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    posts: list[str] = []

    def fake_post(url: str, **_kwargs: Any) -> DummyResponse:
        posts.append(url)
        return DummyResponse(json_data=_job("queued"))

    monkeypatch.setattr(yir, "_POLL_TIMEOUT", 0.0)
    monkeypatch.setattr("requests.post", fake_post)

    with pytest.raises(ExternalProviderRequestError, match="timed out"):
        _provider().generate(_request())

    assert posts == ["https://gateway.yir.ai/v1/images/generations", "https://gateway.yir.ai/v1/jobs/job_1/cancel"]


def test_yir_refuses_non_public_result_url(monkeypatch: pytest.MonkeyPatch) -> None:
    _ImageHandler.requests_served = 0
    server = http.server.HTTPServer(("127.0.0.1", 0), _ImageHandler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    result_url = f"http://127.0.0.1:{server.server_address[1]}/x.png"
    monkeypatch.setattr("requests.post", lambda *_args, **_kwargs: DummyResponse(json_data=_job("queued")))
    monkeypatch.setattr("requests.get", lambda *_args, **_kwargs: DummyResponse(json_data=_succeeded_job(result_url)))

    try:
        with pytest.raises(ExternalProviderRequestError, match="^Yir returned an unsafe image URL$") as error:
            _provider().generate(_request())
    finally:
        server.shutdown()
        server.server_close()

    assert isinstance(error.value.__cause__, UnsafeDownloadURLException)
    assert _ImageHandler.requests_served == 0


@pytest.mark.parametrize(
    "starter, preset",
    [
        (starter, preset)
        for starter in _YIR_STARTERS
        for preset in (starter.capabilities.resolution_presets or [] if starter.capabilities else [])
    ],
    ids=lambda value: getattr(value, "label", None) or getattr(value, "source", None),
)
def test_yir_preset_dimensions_round_trip_to_their_parameters(
    monkeypatch: pytest.MonkeyPatch, starter: Any, preset: Any
) -> None:
    """The active UI sends only a preset's dimensions, so they alone must select the preset's ratio and tier, and they
    must fit its 64-4096 px generation limits."""
    assert 64 <= min(preset.width, preset.height) and max(preset.width, preset.height) <= 4096
    payload = _submitted_payload(
        monkeypatch, starter.source.removeprefix("external://yir/"), preset.width, preset.height
    )

    assert payload["parameters"] == {"aspect_ratio": preset.aspect_ratio, "resolution": preset.image_size}


@pytest.mark.parametrize(
    "provider_model_id, width, height, image_size, expected",
    [
        # Free dimensions snap to the closest allowed ratio and the tier nearest their pixel area.
        ("google/nano-banana-2", 1368, 768, None, {"aspect_ratio": "16:9", "resolution": "1K"}),
        ("google/nano-banana-2", 1000, 700, None, {"aspect_ratio": "3:2", "resolution": "1K"}),
        ("openai/gpt-image-2", 3072, 4096, None, {"aspect_ratio": "3:4", "resolution": "4K"}),
        # A tier the model does not offer falls back to the nearest one it does.
        ("bytedance/seedream-5.0-pro", 4096, 4096, None, {"aspect_ratio": "1:1", "resolution": "2K"}),
        ("prodia/flux-fast-schnell", 1536, 864, None, {"aspect_ratio": "1:1", "resolution": "1K"}),
        # An explicit preset name wins over the dimensions.
        ("minimax/minimax-h3-image", 1024, 1024, "4K", {"aspect_ratio": "1:1", "resolution": "4K"}),
    ],
)
def test_yir_maps_free_dimensions_to_model_parameters(
    monkeypatch: pytest.MonkeyPatch,
    provider_model_id: str,
    width: int,
    height: int,
    image_size: str | None,
    expected: dict[str, str],
) -> None:
    payload = _submitted_payload(monkeypatch, provider_model_id, width, height, image_size)

    assert payload["parameters"] == expected
