"""Negative prompt, steps, guidance, strength, image inputs of edit models, and masks: what the service accepts, drops
and converts, and the request body each protocol writes for them. Models come from the bundled catalog."""

import dataclasses
import io
import json
import logging
from pathlib import Path
from typing import Any

import pytest
import requests
from PIL import Image

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import (
    ExternalProviderCapabilityError,
    ExternalProviderRateLimitError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGenerationRequest,
    ExternalReferenceImage,
)
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.external_generation.image_utils import (
    decode_image_base64,
    encode_image_base64,
    mask_to_provider_format,
)
from invokeai.app.services.external_generation.protocols.dashscope import DashScopeProfile, DashScopeProtocol
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig
from tests.fixtures.external_catalog import CATALOG, build_provider, catalog_starter

LOGGER = logging.getLogger("test")


class _Response:
    ok = True
    status_code = 200
    text = ""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, Any]:
        return self._payload


def _png() -> str:
    return encode_image_base64(Image.new("RGB", (8, 8), "green"))


def _model(provider_id: str, model_id: str) -> ExternalApiModelConfig:
    return ExternalApiModelConfig(
        key=f"{provider_id}_model",
        name=model_id,
        provider_id=provider_id,
        provider_model_id=model_id,
        capabilities=catalog_starter(f"external://{provider_id}/{model_id}").capabilities,
    )


def _request(provider_id: str, model_id: str, **fields: Any) -> ExternalGenerationRequest:
    base: dict[str, Any] = {
        "model": _model(provider_id, model_id),
        "mode": "txt2img",
        "prompt": "p",
        "seed": None,
        "num_images": 1,
        "width": 1024,
        "height": 1024,
        "image_size": None,
        "init_image": None,
        "mask_image": None,
        "reference_images": [],
        "metadata": None,
    }
    return ExternalGenerationRequest(**{**base, **fields})


def _service(provider_id: str) -> ExternalGenerationService:
    config = InvokeAIAppConfig(**{f"external_{provider_id}_api_key": "key"})
    return ExternalGenerationService(
        {provider_id: build_provider(provider_id, config, LOGGER)}, LOGGER, catalog=CATALOG
    )


def _post(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        calls.append({"url": url, **kwargs})
        return _Response(payload)

    monkeypatch.setattr("requests.post", fake_post)
    return calls


def _refs(count: int) -> list[ExternalReferenceImage]:
    return [ExternalReferenceImage(image=Image.new("RGB", (16, 16), "red")) for _ in range(count)]


def _mask(regenerate_left: bool = True) -> Image.Image:
    """Invoke's convention: black regenerates, white keeps. The left half is the one that is black."""
    mask = Image.new("L", (16, 16), 255)
    mask.paste(0 if regenerate_left else 255, (0, 0, 8, 16))
    return mask


class _Capture:
    """Stands in for a provider behind the real service and records what the service hands over."""

    def __init__(self, provider_id: str) -> None:
        from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
        from invokeai.app.services.external_generation.external_generation_common import ExternalGenerationResult

        class Provider(ExternalProvider):
            def is_configured(self) -> bool:
                return True

            def generate(inner, request: ExternalGenerationRequest) -> ExternalGenerationResult:  # noqa: N805
                self.sent = request
                return ExternalGenerationResult(images=[])

        self.sent: ExternalGenerationRequest | None = None
        provider = Provider(InvokeAIAppConfig(), LOGGER)
        provider.provider_id = provider_id
        self.service = ExternalGenerationService({provider_id: provider}, LOGGER, catalog=CATALOG)

    def run(self, request: ExternalGenerationRequest) -> ExternalGenerationRequest:
        self.service.generate(request)
        assert self.sent is not None
        return self.sent


# ---- the service: dropping, ranges, input image counts ----


def test_unsupported_sampling_fields_are_dropped_and_supported_ones_pass() -> None:
    capture = _Capture("alibabacloud")
    sent = capture.run(_request("alibabacloud", "qwen-image-2.0", negative_prompt="blurry", steps=20, guidance=3.0))
    assert (sent.negative_prompt, sent.steps, sent.guidance) == ("blurry", None, None)

    capture = _Capture("atlascloud")
    sent = capture.run(
        _request("atlascloud", "black-forest-labs/flux-dev", negative_prompt="blurry", steps=20, guidance=3.5)
    )
    assert (sent.negative_prompt, sent.steps, sent.guidance) == (None, 20, 3.5)


def test_a_blank_negative_prompt_is_dropped() -> None:
    sent = _Capture("alibabacloud").run(_request("alibabacloud", "qwen-image-2.0", negative_prompt="  "))

    assert sent.negative_prompt is None


def test_strength_needs_an_init_image_and_a_model_that_takes_it() -> None:
    flux = "black-forest-labs/flux-dev"
    capture = _Capture("atlascloud")
    assert capture.run(_request("atlascloud", flux, strength=0.6)).strength is None

    init = Image.new("RGB", (16, 16))
    assert capture.run(_request("atlascloud", flux, mode="img2img", init_image=init, strength=0.6)).strength == 0.6

    capture = _Capture("seedream")
    sent = capture.run(_request("seedream", "seedream-5-0-260128", mode="img2img", init_image=init, strength=0.6))
    assert sent.strength is None


@pytest.mark.parametrize(
    ("field", "value"), [("steps", 51), ("steps", 0), ("guidance", 20.5), ("guidance", 0.5), ("strength", 1.5)]
)
def test_a_value_outside_the_panel_range_is_rejected(field: str, value: float) -> None:
    init = Image.new("RGB", (16, 16))
    request = _request("atlascloud", "black-forest-labs/flux-dev", mode="img2img", init_image=init, **{field: value})

    with pytest.raises(ExternalProviderCapabilityError, match=f"takes a {field} of at (least|most)"):
        _Capture("atlascloud").run(request)


def test_a_value_at_the_edge_of_the_range_is_accepted() -> None:
    init = Image.new("RGB", (16, 16))
    request = _request(
        "atlascloud",
        "black-forest-labs/flux-dev",
        mode="img2img",
        init_image=init,
        steps=50,
        guidance=1,
        strength=1.0,
    )

    sent = _Capture("atlascloud").run(request)

    assert (sent.steps, sent.guidance, sent.strength) == (50, 1, 1.0)


def test_an_edit_only_model_needs_an_input_image_in_every_mode() -> None:
    capture = _Capture("atlascloud")
    model = "black-forest-labs/flux-2-pro/edit"

    with pytest.raises(ExternalProviderCapabilityError, match="needs at least 1 input image"):
        capture.run(_request("atlascloud", model))

    assert capture.run(_request("atlascloud", model, reference_images=_refs(1))).reference_images
    assert capture.run(_request("atlascloud", model, mode="img2img", init_image=Image.new("RGB", (16, 16)))).init_image


def test_the_init_image_counts_toward_the_input_image_limit() -> None:
    init = Image.new("RGB", (16, 16))
    capture = _Capture("alibabacloud")

    assert capture.run(
        _request("alibabacloud", "qwen-image-2.0", mode="img2img", init_image=init, reference_images=_refs(2))
    )
    with pytest.raises(ExternalProviderCapabilityError, match="at most 3 input images"):
        capture.run(
            _request("alibabacloud", "qwen-image-2.0", mode="img2img", init_image=init, reference_images=_refs(3))
        )


# ---- masks ----


def test_an_alpha_mask_is_transparent_where_the_model_regenerates() -> None:
    init = Image.new("RGB", (16, 16), "blue")

    mask = mask_to_provider_format(_mask(), init, "alpha")

    assert mask is not None
    assert mask.mode == "RGBA"
    assert mask.getpixel((2, 8))[3] == 0
    assert mask.getpixel((12, 8))[3] == 255
    assert mask.getpixel((2, 8))[:3] == (0, 0, 255)


def test_a_binary_mask_is_white_where_the_model_regenerates() -> None:
    init = Image.new("RGB", (16, 16))

    mask = mask_to_provider_format(_mask(), init, "binary")

    assert mask is not None
    assert (mask.mode, mask.getpixel((2, 8)), mask.getpixel((12, 8))) == ("L", 255, 0)


def test_a_mask_is_thresholded_and_resized_to_the_init_image() -> None:
    soft = Image.new("L", (8, 8), 200)
    soft.paste(100, (0, 0, 4, 8))

    mask = mask_to_provider_format(soft, Image.new("RGB", (32, 32)), "binary")

    assert mask is not None
    assert mask.size == (32, 32)
    assert set(mask.getdata()) == {0, 255}
    assert mask.getpixel((2, 16)) == 255
    assert mask.getpixel((30, 16)) == 0


def test_a_mask_that_regenerates_nothing_is_none() -> None:
    assert mask_to_provider_format(Image.new("L", (8, 8), 255), Image.new("RGB", (8, 8)), "alpha") is None


def test_the_service_hands_the_protocol_a_mask_in_the_models_format() -> None:
    init = Image.new("RGB", (16, 16), "blue")
    capture = _Capture("openai")
    sent = capture.run(_request("openai", "gpt-image-2", mode="inpaint", init_image=init, mask_image=_mask()))
    assert sent.mask_image is not None and sent.mask_image.mode == "RGBA"
    assert sent.mask_image.getpixel((2, 8))[3] == 0

    capture = _Capture("gemini")
    sent = capture.run(_request("gemini", "gemini-nano-banana-3", mode="inpaint", init_image=init, mask_image=_mask()))
    assert sent.mask_image is not None and sent.mask_image.getpixel((2, 8)) == 255


def test_an_inpaint_mask_that_keeps_everything_is_refused_before_any_request() -> None:
    capture = _Capture("openai")
    request = _request(
        "openai",
        "gpt-image-2",
        mode="inpaint",
        init_image=Image.new("RGB", (16, 16)),
        mask_image=Image.new("L", (16, 16), 255),
    )

    with pytest.raises(ExternalProviderCapabilityError, match="nothing to regenerate"):
        capture.run(request)

    assert capture.sent is None


def test_a_mask_outside_inpaint_mode_is_dropped() -> None:
    request = _request(
        "openai", "gpt-image-2", mode="img2img", init_image=Image.new("RGB", (16, 16)), mask_image=_mask()
    )

    assert _Capture("openai").run(request).mask_image is None


# ---- DashScope ----


def _dashscope(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    calls = _post(
        monkeypatch,
        {"request_id": "r", "output": {"choices": [{"message": {"content": [{"image": "https://x/a.png"}]}}]}},
    )
    monkeypatch.setattr(DashScopeProtocol, "_download_image", lambda self, url: Image.new("RGB", (4, 4)))
    return calls


def test_dashscope_sends_the_negative_prompt_and_the_init_image_before_the_references(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _dashscope(monkeypatch)
    init = Image.new("RGB", (16, 16), "blue")

    _service("alibabacloud").generate(
        _request(
            "alibabacloud",
            "qwen-image-2.0",
            mode="img2img",
            init_image=init,
            reference_images=_refs(1),
            negative_prompt="blurry",
            width=2048,
            height=2048,
        )
    )

    body = calls[0]["json"]
    content = body["input"]["messages"][0]["content"]
    assert [list(part) for part in content] == [["image"], ["image"], ["text"]]
    assert decode_image_base64(content[0]["image"].split(",", 1)[1]).getpixel((0, 0)) == (0, 0, 255)
    assert decode_image_base64(content[1]["image"].split(",", 1)[1]).getpixel((0, 0)) == (255, 0, 0)
    assert body["parameters"]["negative_prompt"] == "blurry"
    assert "enable_interleave" not in body["parameters"]


def test_a_wan_image_model_sends_enable_interleave_false(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _dashscope(monkeypatch)

    _service("alibabacloud").generate(
        _request("alibabacloud", "wan2.6-image", reference_images=_refs(2), width=1280, height=1280)
    )

    assert calls[0]["json"]["parameters"]["enable_interleave"] is False
    assert calls[0]["json"]["parameters"]["n"] == 1


def test_dashscope_async_models_take_the_negative_prompt_too(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _post(monkeypatch, {"output": {}})
    provider = build_provider("alibabacloud", InvokeAIAppConfig(external_alibabacloud_api_key="key"), LOGGER)
    request = _request(
        "alibabacloud",
        "wan2.6-t2i",
        negative_prompt="blurry",
        protocol_profile=DashScopeProfile(endpoint="async"),
    )

    with pytest.raises(ExternalProviderRequestError, match="missing task_id"):
        provider.generate(request)

    assert calls[0]["json"]["parameters"]["negative_prompt"] == "blurry"
    assert calls[0]["json"]["input"] == {"prompt": "p"}


# ---- Atlas Cloud ----


def _atlas_payload(request: ExternalGenerationRequest) -> dict[str, Any]:
    provider = build_provider("atlascloud", InvokeAIAppConfig(external_atlascloud_api_key="key"), LOGGER)
    entry = CATALOG.get_model("atlascloud", request.model.provider_model_id)
    assert entry is not None
    return provider._build_payload(dataclasses.replace(request, protocol_profile=entry.profile))  # type: ignore[attr-defined]


def test_atlas_sends_the_sampling_fields_under_their_wire_names() -> None:
    payload = _atlas_payload(
        _request(
            "atlascloud",
            "black-forest-labs/flux-dev",
            mode="img2img",
            init_image=Image.new("RGB", (16, 16)),
            negative_prompt="blurry",
            steps=30,
            guidance=4.0,
            strength=0.7,
        )
    )

    assert (payload["negative_prompt"], payload["num_inference_steps"], payload["guidance_scale"]) == (
        "blurry",
        30,
        4.0,
    )
    assert payload["strength"] == 0.7


def test_atlas_writes_a_single_image_as_a_data_uri() -> None:
    init = Image.new("RGB", (16, 16), "blue")

    payload = _atlas_payload(_request("atlascloud", "black-forest-labs/flux-dev", mode="img2img", init_image=init))

    image = payload["image"]
    assert isinstance(image, str) and image.startswith("data:image/png;base64,")
    assert decode_image_base64(image.split(",", 1)[1]).getpixel((0, 0)) == (0, 0, 255)


def test_atlas_writes_a_list_of_images_with_the_init_image_first() -> None:
    init = Image.new("RGB", (16, 16), "blue")

    payload = _atlas_payload(
        _request(
            "atlascloud",
            "black-forest-labs/flux-2-pro/edit",
            mode="img2img",
            init_image=init,
            reference_images=_refs(2),
        )
    )

    images = payload["images"]
    assert isinstance(images, list) and len(images) == 3
    assert [decode_image_base64(i.split(",", 1)[1]).getpixel((0, 0)) for i in images] == [
        (0, 0, 255),
        (255, 0, 0),
        (255, 0, 0),
    ]


def test_atlas_refuses_two_images_for_a_single_image_model() -> None:
    with pytest.raises(ExternalProviderRequestError, match="takes one input image, got 2"):
        _atlas_payload(_request("atlascloud", "microsoft/mai-image-2.5/edit", reference_images=_refs(2)))


def test_atlas_uploads_images_and_sends_the_returned_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        calls.append({"url": url, **kwargs})
        return _Response(
            {
                "code": 200,
                "message": "success",
                "data": {
                    "type": "image",
                    "download_url": f"https://media.test/{len(calls)}.png",
                    "filename": "x.png",
                    "size": 1,
                },
            }
        )

    monkeypatch.setattr("requests.post", fake_post)

    payload = _atlas_payload(_request("atlascloud", "google/nano-banana-2/edit", reference_images=_refs(2)))

    assert [call["url"] for call in calls] == ["https://api.atlascloud.ai/api/v1/model/uploadMedia"] * 2
    assert calls[0]["headers"]["Authorization"] == "Bearer key"
    name, content, mime = calls[0]["files"]["file"]
    assert (name, mime) == ("image.png", "image/png")
    assert Image.open(content).size == (16, 16)
    assert payload["images"] == ["https://media.test/1.png", "https://media.test/2.png"]


def test_a_failed_atlas_upload_is_an_error_without_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    class Rejected(_Response):
        ok = False
        status_code = 401
        text = "bad key"

    monkeypatch.setattr("requests.post", lambda url, **kwargs: Rejected({}))

    with pytest.raises(ExternalProviderRequestError, match="image upload failed with status 401"):
        _atlas_payload(_request("atlascloud", "google/nano-banana-2/edit", reference_images=_refs(1)))


def test_an_atlas_upload_answer_without_a_url_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _post(monkeypatch, {"data": {}})

    with pytest.raises(ExternalProviderRequestError, match="missing the media URL"):
        _atlas_payload(_request("atlascloud", "google/nano-banana-2/edit", reference_images=_refs(1)))


def test_atlas_polls_prediction_by_id_when_the_answer_names_no_url() -> None:
    from invokeai.app.services.external_generation.protocols.atlas_predictions import AtlasPredictionsProtocol

    url = AtlasPredictionsProtocol._get_poll_url({"id": "p1"}, "https://api.atlascloud.ai", "p1")

    assert url == "https://api.atlascloud.ai/api/v1/model/prediction/p1"


# ---- Gemini masks ----


def _gemini_parts(monkeypatch: pytest.MonkeyPatch, request: ExternalGenerationRequest) -> list[dict[str, Any]]:
    calls = _post(monkeypatch, {"candidates": [{"content": {"parts": [{"inlineData": {"data": _png()}}]}}]})
    _service("gemini").generate(request)
    return calls[0]["json"]["contents"][0]["parts"]


def test_gemini_tags_the_base_image_and_the_mask_for_a_model_with_a_binary_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    init = Image.new("RGB", (16, 16), "blue")

    parts = _gemini_parts(
        monkeypatch,
        _request(
            "gemini",
            "gemini-nano-banana-3",
            mode="inpaint",
            init_image=init,
            mask_image=_mask(),
            reference_images=_refs(1),
            image_size="1K",
        ),
    )

    assert [next(iter(part)) for part in parts] == ["inlineData", "inlineData", "text", "inlineData"]
    assert parts[0]["imageMetadata"] == {"referenceType": "BASE_IMAGE"}
    assert parts[1]["imageMetadata"] == {"referenceType": "MASK"}
    assert "imageMetadata" not in parts[3]
    assert parts[1]["inlineData"]["mimeType"] == "image/png"
    mask = decode_image_base64(parts[1]["inlineData"]["data"])
    assert (mask.getpixel((2, 8)), mask.getpixel((12, 8))) == ((255, 255, 255), (0, 0, 0))


def test_gemini_sends_no_tags_without_a_mask(monkeypatch: pytest.MonkeyPatch) -> None:
    parts = _gemini_parts(
        monkeypatch,
        _request(
            "gemini", "gemini-nano-banana-3", mode="img2img", init_image=Image.new("RGB", (16, 16)), image_size="1K"
        ),
    )

    assert all("imageMetadata" not in part for part in parts)


# ---- seeds ----


def test_a_seed_above_int32_is_reduced_once_and_reported_as_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _dashscope(monkeypatch)
    seed = 2**31 + 12345

    result = _service("alibabacloud").generate(
        _request("alibabacloud", "qwen-image-2.0", seed=seed, width=2048, height=2048)
    )

    assert calls[0]["json"]["parameters"]["seed"] == 12345
    assert result.seed_used == 12345
    assert [image.seed for image in result.images] == [12345]


# ---- Seedream ----


def test_a_seedream_model_without_sequential_generation_sends_neither_field(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _post(monkeypatch, {"data": [{"b64_json": _png()}]})
    service = _service("seedream")

    service.generate(_request("seedream", "dola-seedream-5-5-261028", width=2048, height=2048))
    service.generate(_request("seedream", "seedream-5-0-260128", width=2048, height=2048, num_images=2))

    assert "sequential_image_generation" not in calls[0]["json"]
    assert calls[1]["json"]["sequential_image_generation"] == "auto"


def test_a_seedream_model_without_sequential_generation_makes_one_image_per_request() -> None:
    with pytest.raises(ExternalProviderCapabilityError, match="at most 1 images per request"):
        _Capture("seedream").run(_request("seedream", "dola-seedream-5-5-261028", num_images=2))


# ---- the bundled catalog ----


def test_the_bundled_catalog_loads_every_model() -> None:
    assert CATALOG.errors == []


def test_shut_down_models_are_gone_and_their_replacements_are_there() -> None:
    gone = [
        ("openai", "dall-e-3"),
        ("openai", "gpt-image-1"),
        ("openai", "gpt-image-1-mini"),
        ("openai", "gpt-image-1.5"),
        ("alibabacloud", "qwen-image-max"),
        ("seedream", "seedream-5-0-lite-260128"),
    ]
    new = [
        ("openai", "gpt-image-2.5-sunburst"),
        ("openai", "gpt-image-2.6-flare"),
        ("gemini", "gemini-nano-banana-3"),
        ("seedream", "dola-seedream-5-5-261028"),
        ("alibabacloud", "qwen-image-3.0"),
        ("alibabacloud", "wan2.7-image"),
        ("atlascloud", "google/nano-banana-2/edit"),
    ]
    assert [key for key in gone if CATALOG.get_model(*key) is not None] == []
    assert [key for key in new if CATALOG.get_model(*key) is None] == []


def test_every_model_that_takes_a_mask_names_its_format_and_an_input_image_path() -> None:
    for entry in CATALOG.models:
        capabilities = entry.capabilities
        if "inpaint" in capabilities.modes:
            assert capabilities.mask_format != "none", entry.provider_model_id
        if capabilities.min_input_images is not None:
            assert capabilities.supports_reference_images, entry.provider_model_id
            assert (capabilities.max_reference_images or 0) >= capabilities.min_input_images, entry.provider_model_id
        for name in ("steps", "guidance", "strength"):
            declared = getattr(capabilities, f"supports_{name}")
            controls = [c.name for c in (entry.panel_schema.generation if entry.panel_schema else [])]
            assert declared == (name in controls), (entry.provider_model_id, name)


def test_an_init_image_in_txt2img_mode_runs_as_img2img_when_the_model_has_that_mode() -> None:
    init = Image.new("RGB", (16, 16))
    capture = _Capture("atlascloud")

    sent = capture.run(_request("atlascloud", "black-forest-labs/flux-dev", init_image=init, strength=0.5))
    assert (sent.mode, sent.init_image is init, sent.strength) == ("img2img", True, 0.5)

    # An edit-only model counts that init image toward its minimum.
    sent = capture.run(_request("atlascloud", "black-forest-labs/flux-2-pro/edit", init_image=init))
    assert sent.mode == "img2img"


def test_an_init_image_is_dropped_with_its_strength_when_the_model_has_no_img2img_mode() -> None:
    init = Image.new("RGB", (16, 16))

    sent = _Capture("alibabacloud").run(_request("alibabacloud", "wan2.6-t2i", init_image=init, strength=0.5))

    assert (sent.mode, sent.init_image, sent.strength) == ("txt2img", None, None)


@pytest.mark.parametrize(("seed", "sent"), [(2**31 - 1, 2**31 - 1), (2**32 - 1, 2**31 - 1), (-1, -1), (0, 0)])
def test_only_seeds_above_int32_are_reduced(seed: int, sent: int) -> None:
    assert _Capture("alibabacloud").run(_request("alibabacloud", "qwen-image-2.0", seed=seed)).seed == sent


# ---- rate limit errors keep the provider's reason ----


class _TooMany(_Response):
    ok = False
    status_code = 429

    def __init__(self, payload: dict[str, Any], text: str = "") -> None:
        super().__init__(payload)
        self.text = text or str(payload)
        self.headers = {"Retry-After": "7"}


_RATE_LIMITED = [
    ("seedream", "seedream-5-0-260128", {"error": {"code": "SetLimitExceeded", "message": "model paused: KEY"}}),
    ("openai", "gpt-image-2", {"error": {"message": "model paused: KEY", "type": "x"}}),
    ("gemini", "gemini-2.5-flash-image", {"error": {"code": 429, "message": "model paused: KEY"}}),
    ("atlascloud", "black-forest-labs/flux-dev", {"code": 429, "message": "model paused: KEY"}),
    ("alibabacloud", "qwen-image-2.0", {"code": "Throttling", "message": "model paused: KEY"}),
]


@pytest.mark.parametrize(("provider_id", "model_id", "body"), _RATE_LIMITED)
def test_a_429_shows_the_providers_reason_with_the_key_scrubbed(
    monkeypatch: pytest.MonkeyPatch, provider_id: str, model_id: str, body: dict[str, Any]
) -> None:
    from invokeai.app.services.external_generation.errors import ExternalProviderRateLimitError

    monkeypatch.setattr("requests.post", lambda url, **kwargs: _TooMany(body))
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    provider = build_provider(provider_id, InvokeAIAppConfig(**{f"external_{provider_id}_api_key": "KEY"}), LOGGER)
    entry = CATALOG.get_model(provider_id, model_id)
    assert entry is not None
    request = dataclasses.replace(_request(provider_id, model_id), protocol_profile=entry.profile)

    with pytest.raises(ExternalProviderRateLimitError) as caught:
        provider.generate(request)

    assert caught.value.retry_after == 7
    assert "model paused: ***" in str(caught.value)
    assert "KEY" not in str(caught.value).replace("***", "")


def test_a_429_without_a_json_message_shows_a_bounded_slice_of_the_body(monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.app.services.external_generation.errors import ExternalProviderRateLimitError

    monkeypatch.setattr("requests.post", lambda url, **kwargs: _TooMany({}, text="x" * 2000))
    provider = build_provider("seedream", InvokeAIAppConfig(external_seedream_api_key="KEY"), LOGGER)

    with pytest.raises(ExternalProviderRateLimitError) as caught:
        provider.generate(_request("seedream", "seedream-5-0-260128"))

    assert str(caught.value).endswith("x" * 500)
    assert "x" * 501 not in str(caught.value)


# ---- a job the provider has accepted is never submitted again ----

_JOB_PROTOCOLS = ["atlascloud", "alibabacloud"]


class _Status:
    def __init__(self, status_code: int, payload: dict[str, Any], headers: dict[str, str] | None = None) -> None:
        self.status_code = status_code
        self.ok = status_code < 400
        self.text = json.dumps(payload)
        self.headers = headers or {}
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


class _ImageDownload(_Status):
    def __init__(self) -> None:
        super().__init__(200, {})

    def __enter__(self) -> "_ImageDownload":
        return self

    def __exit__(self, *_args: object) -> None:
        pass

    def iter_content(self, chunk_size: int) -> list[bytes]:
        buffer = io.BytesIO()
        Image.new("RGB", (8, 8), "green").save(buffer, format="PNG")
        return [buffer.getvalue()]


@dataclasses.dataclass
class _Jobs:
    """A provider that accepts a job and then answers its status requests from `answers`, the last one repeating.
    Time passes only when something sleeps."""

    service: ExternalGenerationService
    request: ExternalGenerationRequest
    job_id: str
    answers: list[_Status | Exception] = dataclasses.field(default_factory=list)
    submissions: int = 0
    now: float = 0.0
    sleeps: list[float] = dataclasses.field(default_factory=list)

    def install(self, monkeypatch: pytest.MonkeyPatch, accepted: dict[str, Any]) -> None:
        def post(url: str, **_kwargs: Any) -> _Status:
            self.submissions += 1
            return _Status(200, accepted)

        def get(url: str, **_kwargs: Any) -> _Status:
            assert url.endswith(self.job_id)
            answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            if isinstance(answer, Exception):
                raise answer
            return answer

        def sleep(seconds: float) -> None:
            self.sleeps.append(seconds)
            self.now += seconds

        monkeypatch.setattr("requests.post", post)
        monkeypatch.setattr("requests.get", get)
        monkeypatch.setattr("requests.Session.get", lambda _session, url, **_kwargs: _ImageDownload())
        monkeypatch.setattr("time.sleep", sleep)
        monkeypatch.setattr("time.monotonic", lambda: self.now)


def _jobs(provider_id: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[_Jobs, _Status]:
    """The fake provider behind the real service, and the status answer of its finished job."""
    if provider_id == "atlascloud":
        jobs = _Jobs(_service("atlascloud"), _request("atlascloud", "black-forest-labs/flux-dev"), "job-7")
        jobs.install(monkeypatch, {"code": 200, "data": {"id": "job-7"}})
        done = {"status": "completed", "outputs": ["https://cdn.example.test/out.png"]}
        return jobs, _Status(200, {"code": 200, "data": done})

    # No bundled DashScope model uses the task endpoint, so one of an own catalog does.
    bundled = CATALOG.providers["alibabacloud"]
    document = {
        "schema_version": 2,
        "provider": {
            "id": "alibabacloud",
            "name": "A",
            "protocol": bundled.protocol,
            "base_url": bundled.base_url,
        },
        "models": [
            {
                "provider_model_id": "own-async",
                "name": "Own async",
                "description": "A test model.",
                "capabilities": {"modes": ["txt2img"]},
                "protocol_profile": {"endpoint": "async"},
            }
        ],
    }
    (tmp_path / "alibabacloud.json").write_text(json.dumps(document), encoding="utf-8")
    catalog = ExternalCatalog.load(tmp_path, LOGGER)
    providers = catalog.build_providers(InvokeAIAppConfig(external_alibabacloud_api_key="key"), LOGGER)
    model = ExternalApiModelConfig(
        key="own",
        name="Own async",
        provider_id="alibabacloud",
        provider_model_id="own-async",
        capabilities=catalog.models[0].capabilities,
    )
    request = dataclasses.replace(_request("alibabacloud", "qwen-image-2.0"), model=model)
    jobs = _Jobs(ExternalGenerationService(providers, LOGGER, catalog=catalog), request, "job-7")
    jobs.install(monkeypatch, {"output": {"task_id": "job-7"}})
    done = {"task_status": "SUCCEEDED", "results": [{"b64_image": _png()}]}
    return jobs, _Status(200, {"output": done})


@pytest.mark.parametrize("provider_id", _JOB_PROTOCOLS)
def test_failing_status_requests_only_delay_the_poll_of_a_submitted_job(
    provider_id: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jobs, done = _jobs(provider_id, monkeypatch, tmp_path)
    limited = _Status(429, {"message": "slow down"}, {"Retry-After": "7"})
    jobs.answers = [limited] * 4 + [_Status(503, {}), requests.ConnectionError("reset"), done]

    result = jobs.service.generate(jobs.request)

    assert len(result.images) == 1
    assert jobs.submissions == 1
    assert jobs.sleeps[:4] == [7, 7, 7, 7]


@pytest.mark.parametrize("provider_id", _JOB_PROTOCOLS)
@pytest.mark.parametrize(
    "failure",
    [_Status(429, {"message": "slow down"}), _Status(502, {}), requests.Timeout("no answer")],
    ids=["429", "502", "timeout"],
)
def test_a_job_whose_status_stays_unreadable_is_given_up_by_its_id_without_a_second_submission(
    provider_id: str, failure: _Status | Exception, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jobs, _done = _jobs(provider_id, monkeypatch, tmp_path)
    jobs.answers = [failure]

    with pytest.raises(ExternalProviderRequestError, match="job-7 timed out") as error:
        jobs.service.generate(jobs.request)

    assert not isinstance(error.value, ExternalProviderRateLimitError)
    assert jobs.submissions == 1
    assert jobs.now == pytest.approx(300)


@pytest.mark.parametrize("provider_id", _JOB_PROTOCOLS)
def test_a_refused_status_request_ends_the_job_naming_it(
    provider_id: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jobs, _done = _jobs(provider_id, monkeypatch, tmp_path)
    jobs.answers = [_Status(401, {"message": "key revoked"})]

    with pytest.raises(ExternalProviderRequestError, match="job-7.*401"):
        jobs.service.generate(jobs.request)

    assert jobs.submissions == 1


@pytest.mark.parametrize("provider_id", _JOB_PROTOCOLS)
def test_a_finished_job_whose_image_cannot_be_downloaded_is_named_by_its_id(
    provider_id: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jobs, done = _jobs(provider_id, monkeypatch, tmp_path)
    if provider_id == "alibabacloud":
        results = [{"url": "https://cdn.example.test/out.png"}]
        done = _Status(200, {"output": {"task_status": "SUCCEEDED", "results": results}})
    jobs.answers = [done]

    class _Unavailable(_ImageDownload):
        def __init__(self) -> None:
            _Status.__init__(self, 503, {})

    monkeypatch.setattr("requests.Session.get", lambda _session, url, **_kwargs: _Unavailable())

    with pytest.raises(ExternalProviderRequestError, match="job-7: Failed to download.*503"):
        jobs.service.generate(jobs.request)

    assert jobs.submissions == 1


def test_a_finished_dashscope_task_with_an_undecodable_image_is_named_by_its_id(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    jobs, _done = _jobs("alibabacloud", monkeypatch, tmp_path)
    results = [{"b64_image": "bm90IGFuIGltYWdl"}]
    jobs.answers = [_Status(200, {"output": {"task_status": "SUCCEEDED", "results": results}})]

    with pytest.raises(ExternalProviderRequestError, match="job-7: output was not a valid image"):
        jobs.service.generate(jobs.request)


@pytest.mark.parametrize("result_url", ["abc", "ftp://cdn.example.test/status", "https://"])
def test_an_unusable_status_url_ends_the_job_at_once(result_url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    now = [0.0]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    accepted = {"code": 200, "data": {"id": "job-7", "urls": {"result": result_url}}}
    monkeypatch.setattr("requests.post", lambda url, **_kwargs: _Status(200, accepted))
    monkeypatch.setattr("time.sleep", sleep)
    monkeypatch.setattr("time.monotonic", lambda: now[0])

    with pytest.raises(ExternalProviderRequestError, match="job-7: invalid status URL"):
        _service("atlascloud").generate(_request("atlascloud", "black-forest-labs/flux-dev"))

    assert sleeps == []
