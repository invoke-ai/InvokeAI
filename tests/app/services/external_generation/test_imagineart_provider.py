import io
import logging
from typing import Any, Iterator

import pytest
from PIL import Image

from invokeai.app.services.config.config_default import EXTERNAL_PROVIDER_CONFIG_FIELDS, InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import (
    ExternalProviderCapabilityError,
    ExternalProviderRateLimitError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGenerationRequest,
    ExternalReferenceImage,
)
from invokeai.app.services.external_generation.providers.imagineart import ImagineArtProvider
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig
from invokeai.backend.model_manager.starter_models import STARTER_MODELS


class DummyResponse:
    def __init__(
        self,
        *,
        ok: bool,
        status_code: int = 200,
        json_data: dict[str, Any] | None = None,
        text: str = "",
        content: bytes = b"",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.ok = ok
        self.status_code = status_code
        self._json_data = json_data or {}
        self.text = text
        self.content = content
        self.headers = headers or {}

    def json(self) -> dict[str, Any]:
        return self._json_data

    def iter_content(self, chunk_size: int = 65536) -> Iterator[bytes]:
        for index in range(0, len(self.content), chunk_size):
            yield self.content[index : index + chunk_size]

    def __enter__(self) -> "DummyResponse":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def _png_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), color="blue").save(buffer, format="PNG")
    return buffer.getvalue()


def _starter_config(provider_model_id: str) -> ExternalApiModelConfig:
    """Build a model config from the registered starter model, so payloads are checked
    against the capabilities the app actually ships."""
    source = f"external://imagineart/{provider_model_id}"
    starter = next(model for model in STARTER_MODELS if model.source == source)
    assert starter.capabilities is not None
    return ExternalApiModelConfig(
        key=provider_model_id,
        name=starter.name,
        provider_id="imagineart",
        provider_model_id=provider_model_id,
        capabilities=starter.capabilities,
    )


def _request(provider_model_id: str = "imagineart-2.0", **overrides: Any) -> ExternalGenerationRequest:
    fields: dict[str, Any] = {
        "model": _starter_config(provider_model_id),
        "mode": "txt2img",
        "prompt": "a blue square",
        "seed": 42,
        "num_images": 1,
        "width": 1536,
        "height": 864,
        "image_size": None,
        "init_image": None,
        "mask_image": None,
        "reference_images": [],
        "metadata": None,
    }
    fields.update(overrides)
    return ExternalGenerationRequest(**fields)


def _provider() -> ImagineArtProvider:
    return ImagineArtProvider(InvokeAIAppConfig(external_imagineart_api_key="test-key"), logging.getLogger("test"))


def test_imagineart_registration() -> None:
    assert "external_imagineart_api_key" in EXTERNAL_PROVIDER_CONFIG_FIELDS
    assert "external_imagineart_base_url" in EXTERNAL_PROVIDER_CONFIG_FIELDS
    sources = [model.source for model in STARTER_MODELS if model.source.startswith("external://imagineart/")]
    assert sources == [
        "external://imagineart/imagineart-2.0",
        "external://imagineart/imagineart-2.0-edit",
        "external://imagineart/imagineart-1.5-pro",
    ]


def test_imagineart_is_configured() -> None:
    assert _provider().is_configured()
    assert not ImagineArtProvider(InvokeAIAppConfig(), logging.getLogger("test")).is_configured()


def test_imagineart_submit_poll_and_download(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}
    image_url = "https://cdn.imagine.art/output.png"
    polls = iter(
        [
            DummyResponse(ok=True, json_data={"status": "success", "data": {"id": "gen-1", "status": "processing"}}),
            DummyResponse(
                ok=True,
                json_data={
                    "status": "success",
                    "data": {"id": "gen-1", "status": "completed", "images": [{"url": image_url}]},
                },
            ),
        ]
    )

    def fake_request(method: str, url: str, **kwargs: Any) -> DummyResponse:
        captured.update(method=method, url=url, headers=kwargs["headers"], json=kwargs["json"])
        return DummyResponse(
            ok=True, status_code=202, json_data={"status": "success", "data": {"id": "gen-1", "status": "pending"}}
        )

    def fake_get(url: str, **kwargs: Any) -> DummyResponse:
        assert url == "https://api.imagine.art/v1/generations/gen-1/status"
        return next(polls)

    def fake_download(_session: Any, url: str, **kwargs: Any) -> DummyResponse:
        assert url == image_url
        assert kwargs["stream"] is True
        return DummyResponse(ok=True, content=_png_bytes())

    monkeypatch.setattr("requests.request", fake_request)
    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.Session.get", fake_download)
    monkeypatch.setattr("invokeai.app.services.external_generation.providers.imagineart.time.sleep", lambda _s: None)

    result = _provider().generate(_request())

    assert captured["method"] == "POST"
    assert captured["url"] == "https://api.imagine.art/v1/image/generate"
    assert captured["headers"] == {"Authorization": "Bearer test-key", "Content-Type": "application/json"}
    # Only fields from the model's published input schema; the seed is not one of them.
    assert captured["json"] == {
        "model": "imagineart-2.0",
        "input": {"prompt": "a blue square", "aspect_ratio": "16:9"},
    }
    assert len(result.images) == 1
    assert result.images[0].image.size == (16, 16)
    assert result.provider_request_id == "gen-1"


def test_imagineart_edit_uploads_input_images(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}
    put_calls: list[dict[str, Any]] = []

    def fake_request(method: str, url: str, **kwargs: Any) -> DummyResponse:
        if url.endswith("/assets/files/uploads"):
            assert kwargs["json"]["content_type"] == "image/png"
            assert kwargs["json"]["content_length"] > 0
            return DummyResponse(
                ok=True,
                json_data={
                    "status": "success",
                    "data": {"id": "asset-1", "upload_url": "https://storage.test/upload-1"},
                },
            )
        captured.update(url=url, json=kwargs["json"])
        return DummyResponse(
            ok=True, status_code=202, json_data={"status": "success", "data": {"id": "gen-2", "status": "pending"}}
        )

    def fake_put(url: str, **kwargs: Any) -> DummyResponse:
        put_calls.append({"url": url, "headers": kwargs["headers"], "data": kwargs["data"]})
        return DummyResponse(ok=True)

    def fake_get(url: str, **kwargs: Any) -> DummyResponse:
        if "/assets/files/" in url:
            return DummyResponse(
                ok=True, json_data={"status": "success", "data": {"id": "asset-1", "status": "finished"}}
            )
        return DummyResponse(
            ok=True,
            json_data={
                "status": "success",
                "data": {"id": "gen-2", "status": "completed", "images": [{"url": "https://cdn.imagine.art/edit.png"}]},
            },
        )

    monkeypatch.setattr("requests.request", fake_request)
    monkeypatch.setattr("requests.put", fake_put)
    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr(
        "requests.Session.get", lambda _session, _url, **_kwargs: DummyResponse(ok=True, content=_png_bytes())
    )

    result = _provider().generate(
        _request(
            "imagineart-2.0-edit",
            mode="img2img",
            width=1024,
            height=1024,
            init_image=Image.new("RGB", (32, 32), color="red"),
        )
    )

    # The signed upload URL must not carry the API key.
    assert put_calls[0]["url"] == "https://storage.test/upload-1"
    assert put_calls[0]["headers"] == {"Content-Type": "image/png"}
    assert captured["json"] == {
        "model": "imagineart-2.0-edit",
        "input": {
            "prompt": "a blue square",
            "aspect_ratio": "1:1",
            "image_urls": ["https://asset.imagine.art/processed/asset-1"],
        },
    }
    assert len(result.images) == 1


def test_imagineart_refuses_unsupported_requests() -> None:
    provider = _provider()
    with pytest.raises(ExternalProviderCapabilityError, match="does not accept input images"):
        provider.generate(_request(init_image=Image.new("RGB", (8, 8))))
    with pytest.raises(ExternalProviderCapabilityError, match="requires an input image"):
        provider.generate(_request("imagineart-2.0-edit", mode="img2img"))
    with pytest.raises(ExternalProviderCapabilityError, match="one image per request"):
        provider.generate(_request(num_images=2))
    with pytest.raises(ExternalProviderCapabilityError, match="2000 characters"):
        provider.generate(_request(prompt="x" * 2001))
    with pytest.raises(ExternalProviderCapabilityError, match="at most 3 input images"):
        provider.generate(
            _request(
                "imagineart-2.0-edit",
                mode="img2img",
                init_image=Image.new("RGB", (8, 8)),
                reference_images=[ExternalReferenceImage(image=Image.new("RGB", (8, 8))) for _ in range(3)],
            )
        )


def test_imagineart_rate_limit_on_submit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "requests.request",
        lambda *_args, **_kwargs: DummyResponse(ok=False, status_code=429, headers={"Retry-After": "2.5"}),
    )
    with pytest.raises(ExternalProviderRateLimitError) as error:
        _provider().generate(_request())
    assert error.value.retry_after == 2.5


def test_imagineart_failed_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "requests.request",
        lambda *_args, **_kwargs: DummyResponse(
            ok=True, status_code=202, json_data={"status": "success", "data": {"id": "gen-3", "status": "pending"}}
        ),
    )
    monkeypatch.setattr(
        "requests.get",
        lambda *_args, **_kwargs: DummyResponse(
            ok=True,
            json_data={"status": "success", "data": {"id": "gen-3", "status": "failed", "message": "upstream error"}},
        ),
    )
    with pytest.raises(ExternalProviderRequestError, match="upstream error"):
        _provider().generate(_request())


def test_imagineart_error_redacts_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "requests.request",
        lambda *_args, **_kwargs: DummyResponse(
            ok=False,
            status_code=401,
            json_data={"status": "error", "code": 1000, "message": "key test-key is invalid"},
        ),
    )
    with pytest.raises(ExternalProviderRequestError) as error:
        _provider().generate(_request())
    assert "test-key" not in str(error.value)
    assert "[redacted]" in str(error.value)
