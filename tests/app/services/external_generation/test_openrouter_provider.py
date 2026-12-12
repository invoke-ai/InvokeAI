import http.server
import io
import logging
import threading
from typing import Any, Iterator

import pytest
from PIL import Image

from invokeai.app.services.config.config_default import EXTERNAL_PROVIDER_CONFIG_FIELDS, InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import (
    ExternalProviderRateLimitError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGenerationRequest,
    ExternalReferenceImage,
)
from invokeai.app.services.external_generation.image_utils import encode_image_base64
from invokeai.app.services.external_generation.providers.openrouter import OpenRouterProvider
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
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


def _starter_config(provider_model_id: str) -> ExternalApiModelConfig:
    source = f"external://openrouter/{provider_model_id}"
    starter = next(model for model in STARTER_MODELS if model.source == source)
    assert starter.capabilities is not None
    return ExternalApiModelConfig(
        key=provider_model_id,
        name=starter.name,
        provider_id="openrouter",
        provider_model_id=provider_model_id,
        capabilities=starter.capabilities,
    )


def _request(
    provider_model_id: str = "openai/gpt-image-2.5-sunburst",
    *,
    mode: str = "txt2img",
    width: int = 1280,
    height: int = 720,
    image_size: str | None = None,
    num_images: int = 1,
    seed: int | None = None,
    init_image: Image.Image | None = None,
    reference_images: list[ExternalReferenceImage] | None = None,
) -> ExternalGenerationRequest:
    return ExternalGenerationRequest(
        model=_starter_config(provider_model_id),
        mode=mode,  # type: ignore[arg-type]
        prompt="a blue square",
        seed=seed,
        num_images=num_images,
        width=width,
        height=height,
        image_size=image_size,
        init_image=init_image,
        mask_image=None,
        reference_images=reference_images or [],
        metadata=None,
    )


def test_openrouter_registration_and_starter_models() -> None:
    assert "external_openrouter_api_key" in EXTERNAL_PROVIDER_CONFIG_FIELDS
    assert "external_openrouter_base_url" in EXTERNAL_PROVIDER_CONFIG_FIELDS
    starters = [model for model in STARTER_MODELS if model.source.startswith("external://openrouter/")]
    assert len(starters) >= 4
    for starter in starters:
        assert "OpenRouter API key" in starter.description
        assert "usage costs" in starter.description


def test_openrouter_is_configured() -> None:
    assert not OpenRouterProvider(InvokeAIAppConfig(), logging.getLogger("test")).is_configured()
    assert OpenRouterProvider(
        InvokeAIAppConfig(external_openrouter_api_key="or-key"), logging.getLogger("test")
    ).is_configured()


def test_openrouter_requires_api_key() -> None:
    provider = OpenRouterProvider(InvokeAIAppConfig(), logging.getLogger("test"))
    with pytest.raises(ExternalProviderRequestError, match="not configured"):
        provider.generate(_request())


def test_openrouter_generate_b64_and_normalize_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenRouterProvider(
        InvokeAIAppConfig(
            external_openrouter_api_key="or-key",
            external_openrouter_base_url="https://openrouter.ai/api/v1/",
        ),
        logging.getLogger("test"),
    )
    encoded = encode_image_base64(Image.new("RGB", (16, 16), color="green"))
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: int) -> DummyResponse:
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return DummyResponse(
            ok=True,
            json_data={"data": [{"b64_json": encoded}]},
            headers={"x-request-id": "req-or-1"},
        )

    monkeypatch.setattr("requests.post", fake_post)
    result = provider.generate(_request("bytedance-seed/seedream-5-0-pro", image_size="2K", seed=42, num_images=1))

    assert captured["url"] == "https://openrouter.ai/api/v1/images"
    assert captured["headers"]["Authorization"] == "Bearer or-key"
    assert captured["json"] == {
        "model": "bytedance-seed/seedream-5-0-pro",
        "prompt": "a blue square",
        "response_format": "b64_json",
        "aspect_ratio": "16:9",
        "resolution": "2K",
        "seed": 42,
    }
    assert result.provider_request_id == "req-or-1"
    assert len(result.images) == 1
    assert result.images[0].image.size == (16, 16)


def test_openrouter_img2img_and_reference_images(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenRouterProvider(InvokeAIAppConfig(external_openrouter_api_key="or-key"), logging.getLogger("test"))
    encoded = encode_image_base64(Image.new("RGB", (8, 8), color="red"))
    captured: dict[str, Any] = {}

    def fake_post(url: str, headers: dict[str, str], json: dict[str, Any], timeout: int) -> DummyResponse:
        captured["json"] = json
        return DummyResponse(ok=True, json_data={"data": [{"b64_json": encoded}]})

    monkeypatch.setattr("requests.post", fake_post)
    init_img = Image.new("RGB", (8, 8), color="blue")
    ref_img = Image.new("RGB", (8, 8), color="yellow")
    provider.generate(
        _request(
            "openai/gpt-image-2.5-sunburst",
            mode="img2img",
            num_images=2,
            init_image=init_img,
            reference_images=[ExternalReferenceImage(image=ref_img)],
        )
    )

    assert captured["json"]["n"] == 2
    refs = captured["json"]["input_references"]
    assert len(refs) == 2
    assert refs[0]["type"] == "image_url"
    assert refs[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openrouter_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenRouterProvider(InvokeAIAppConfig(external_openrouter_api_key="or-key"), logging.getLogger("test"))

    def fake_post(*_args: Any, **_kwargs: Any) -> DummyResponse:
        return DummyResponse(ok=False, status_code=429, text="slow down", headers={"retry-after": "15"})

    monkeypatch.setattr("requests.post", fake_post)
    with pytest.raises(ExternalProviderRateLimitError) as exc_info:
        provider.generate(_request())
    assert exc_info.value.retry_after == 15.0


def test_openrouter_refuses_non_public_result_url(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenRouterProvider(InvokeAIAppConfig(external_openrouter_api_key="or-key"), logging.getLogger("test"))
    _ImageHandler.requests_served = 0
    server = http.server.HTTPServer(("127.0.0.1", 0), _ImageHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        local_url = f"http://127.0.0.1:{server.server_port}/output.png"

        def fake_post(*_args: Any, **_kwargs: Any) -> DummyResponse:
            return DummyResponse(ok=True, json_data={"data": [{"url": local_url}]})

        monkeypatch.setattr("requests.post", fake_post)
        with pytest.raises(ExternalProviderRequestError, match="unsafe image URL"):
            provider.generate(_request())
        assert _ImageHandler.requests_served == 0
    finally:
        server.shutdown()
        server.server_close()


def test_openrouter_custom_model_fallback_capabilities() -> None:
    custom_model = ExternalApiModelConfig(
        key="custom_or",
        name="Custom OpenRouter",
        provider_id="openrouter",
        provider_model_id="recraft/recraft-v4",
        capabilities=ExternalModelCapabilities(modes=["txt2img"]),
    )
    provider = OpenRouterProvider(InvokeAIAppConfig(external_openrouter_api_key="or-key"), logging.getLogger("test"))
    req = ExternalGenerationRequest(
        model=custom_model,
        mode="txt2img",
        prompt="hello",
        seed=None,
        num_images=1,
        width=1024,
        height=1024,
        image_size=None,
        init_image=None,
        mask_image=None,
        reference_images=[],
        metadata=None,
    )
    payload = provider._build_payload(req)
    assert payload["model"] == "recraft/recraft-v4"
    assert payload["aspect_ratio"] == "1:1"
