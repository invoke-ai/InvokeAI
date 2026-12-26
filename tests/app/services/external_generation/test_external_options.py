"""Model options: the declaration schema, catalog loading, request validation and the request body they produce."""

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import (
    ExternalProviderCapabilityError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
    ExternalReferenceImage,
)
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.external_generation.external_options import (
    resolve_provider_options,
    write_request_options,
)
from invokeai.app.services.external_generation.image_utils import encode_image_base64
from invokeai.app.services.model_records.model_records_sql import ModelRecordServiceSQL
from invokeai.app.services.shared.database.database import Database
from invokeai.backend.model_manager.configs.external_api import (
    ExternalApiModelConfig,
    ExternalModelCapabilities,
    ExternalModelOption,
)
from tests.fixtures.external_catalog import CATALOG, build_provider, catalog_profile, catalog_starter

LOGGER = logging.getLogger("test")


def _option(**overrides: Any) -> dict[str, Any]:
    return {
        "key": "style",
        "type": "enum",
        "values": ["a", "b"],
        "default": "a",
        "request_field": "style",
        "label": "Style",
        **overrides,
    }


# ---- the declaration schema ----


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"key": "Style"}, "key"),
        ({"key": "1style"}, "key"),
        ({"request_field": "a..b"}, "request_field"),
        ({"request_field": "a.b-c"}, "request_field"),
        ({"values": None}, "enum option needs"),
        ({"values": []}, "enum option needs"),
        ({"values": ["a", "a"]}, "repeat"),
        ({"default": "c"}, "default"),
        ({"default": None}, "needs a 'default'"),
        ({"omit_values": ["c"]}, "omit_values"),
        ({"value_labels": {"c": "C"}}, "not in 'values'"),
        ({"request_values": {"c": "C"}}, "not in 'values'"),
        ({"translations": {"de": {"value_labels": {"c": "C"}}}}, "translations.de.value_labels"),
        ({"type": "boolean", "values": None, "default": None, "nullable": True}, "'nullable' is only allowed"),
        ({"type": "string", "values": None, "default": None, "nullable": True}, "'nullable' is only allowed"),
        ({"type": "number", "values": None, "default": 1.0, "min": float("nan")}, "min"),
        ({"type": "number", "values": None, "default": 1.0, "max": float("inf")}, "max"),
        ({"type": "number", "values": None, "default": 1.0, "step": float("inf")}, "step"),
        ({"type": "number", "values": None, "default": float("nan")}, "finite"),
        ({"type": "number", "values": None, "default": 10**400}, "finite"),
        ({"type": "number", "values": None, "default": 1.0, "omit_values": [-(10**400)]}, "finite"),
        ({"request_values": {"a": float("inf")}}, "request_values"),
        ({"request_values": {"a": 10**400}}, "request_values"),
        ({"type": "number", "values": None, "default": 1.0, "omit_values": [float("inf")]}, "finite"),
        ({"type": "string", "values": None, "default": 3}, "default"),
        ({"type": "boolean", "values": None, "default": "yes"}, "default"),
        ({"type": "string", "default": "x"}, "only allowed on an enum"),
        ({"min": 1}, "only allowed on an integer or number"),
        ({"type": "number", "values": None, "default": 1.0, "min": 3, "max": 2}, "must not exceed"),
        ({"type": "number", "values": None, "default": 5.0, "min": 0, "max": 2}, "at most 2"),
        ({"type": "integer", "values": None, "default": 1.5}, "an integer"),
        ({"type": "integer", "values": None, "default": True}, "an integer"),
        ({"type": "number", "values": None, "default": -1, "min": 0}, "at least 0"),
        ({"label": ""}, "label"),
        ({"unknown_field": 1}, "unknown_field"),
    ],
)
def test_an_invalid_option_declaration_is_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        ExternalModelOption.model_validate(_option(**overrides))


@pytest.mark.parametrize("option_type", ["enum", "integer", "number"])
def test_nullable_is_allowed_on_enum_integer_and_number_options(option_type: str) -> None:
    extra = {"values": ["a"]} if option_type == "enum" else {"values": None}
    assert ExternalModelOption.model_validate(_option(type=option_type, nullable=True, default=None, **extra)).nullable


def test_nullable_options_may_default_to_null_and_others_may_not() -> None:
    option = ExternalModelOption.model_validate(_option(nullable=True, default=None))
    assert option.default is None
    assert (
        ExternalModelOption.model_validate(_option(type="integer", values=None, default=3, min=1, max=5)).default == 3
    )


# ---- the catalog ----


def _write_catalog(directory: Path, models: list[dict[str, Any]], option_sets: dict[str, Any] | None = None) -> None:
    provider: dict[str, Any] = {
        "id": "atlascloud",
        "name": "Test Provider",
        "protocol": "atlas_predictions",
        "base_url": "https://api.example.test",
    }
    if option_sets is not None:
        provider["option_sets"] = option_sets
    (directory / "atlascloud.json").write_text(
        json.dumps({"schema_version": 1, "provider": provider, "models": models}), encoding="utf-8"
    )


def _model(model_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "provider_model_id": model_id,
        "name": model_id,
        "description": "A test model.",
        "capabilities": {"modes": ["txt2img"]},
        **extra,
    }


def test_two_options_of_a_model_may_not_write_the_same_request_field(tmp_path: Path) -> None:
    _write_catalog(
        tmp_path,
        [_model("clash", options=[_option(), _option(key="other")]), _model("fine", options=[_option()])],
    )

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0")

    assert [m.provider_model_id for m in catalog.models] == ["fine"]
    assert "two options write the request field 'style'" in catalog.errors[0].message


def test_an_option_inside_another_options_request_field_is_a_per_model_error(tmp_path: Path) -> None:
    _write_catalog(
        tmp_path,
        [
            _model("nested", options=[_option(request_field="a"), _option(key="other", request_field="a.b")]),
            _model("fine", options=[_option(request_field="ab"), _option(key="other", request_field="a.b")]),
        ],
    )

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0")

    assert [m.provider_model_id for m in catalog.models] == ["fine"]
    assert [e.location for e in catalog.errors] == ["models[0].options"]
    assert "'a.b' lies inside the request field 'a'" in catalog.errors[0].message


def test_a_huge_integer_in_a_declaration_fails_only_its_model(tmp_path: Path) -> None:
    number = {"type": "number", "values": None, "default": 10**400, "request_field": "n"}
    _write_catalog(tmp_path, [_model("huge", options=[_option(**number)]), _model("fine")])

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0")

    assert [m.provider_model_id for m in catalog.models] == ["fine"]
    assert catalog.errors[0].location.startswith("models[0].options[0]")


def test_models_get_their_options_from_a_named_set_or_inline(tmp_path: Path) -> None:
    _write_catalog(
        tmp_path,
        [_model("by-set", options="styles"), _model("inline", options=[_option(key="other")]), _model("none")],
        option_sets={"styles": [_option()]},
    )

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0")

    assert catalog.errors == []
    options = {m.provider_model_id: [o.key for o in m.options] for m in catalog.models}
    assert options == {"by-set": ["style"], "inline": ["other"], "none": []}


def test_a_bad_option_set_or_declaration_only_takes_its_models_down(tmp_path: Path) -> None:
    _write_catalog(
        tmp_path,
        [
            _model("good", options="styles"),
            _model("unknown-set", options="missing"),
            _model("broken-set", options="broken"),
            _model("duplicate-keys", options=[_option(), _option()]),
            _model("bad-inline", options=[_option(default="zzz")]),
            _model("after"),
        ],
        option_sets={"styles": [_option()], "broken": [_option(key="BAD")]},
    )

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0")

    assert [m.provider_model_id for m in catalog.models] == ["good", "after"]
    errors = {error.location: error.message for error in catalog.errors}
    assert "unknown option set 'missing'" in errors["models[1].options"]
    assert any(location.startswith("provider.option_sets.broken") for location in errors)
    assert "duplicate option key 'style'" in errors["models[3].options"]
    assert any(location.startswith("models[4].options[0]") for location in errors)
    assert len(errors) == 4


def test_the_overlay_carries_options_and_the_total_image_limit_but_stored_records_do_not() -> None:
    entry = CATALOG.get_model("seedream", "seedream-5-0-260128")
    assert entry is not None
    stored = ExternalApiModelConfig(
        key="seedream_stored",
        name="Seedream 5.0",
        source="external://seedream/seedream-5-0-260128",
        provider_id="seedream",
        provider_model_id="seedream-5-0-260128",
        capabilities=ExternalModelCapabilities(modes=["txt2img"]),
    )

    overlaid = CATALOG.apply_to_config(stored)

    assert [option.key for option in overlaid.options or []] == ["watermark", "optimize_prompt"]
    assert overlaid.capabilities.max_total_images == 15
    assert stored.options is None


@pytest.mark.parametrize(
    ("source", "provider_model_id", "options"),
    [
        ("external://custom/mine", "gpt-image-1", ["quality", "background", "input_fidelity"]),
        ("external://openai/gpt-image-1", "not-in-catalog", None),
    ],
)
def test_the_overlaid_options_follow_the_ids_generation_uses_not_the_source(
    source: str, provider_model_id: str, options: list[str] | None
) -> None:
    stored = ExternalApiModelConfig(
        key="edited",
        name="Edited",
        source=source,
        provider_id="openai",
        provider_model_id=provider_model_id,
        capabilities=ExternalModelCapabilities(),
    )

    overlaid = CATALOG.apply_to_config(stored)

    assert ([option.key for option in overlaid.options] if overlaid.options is not None else None) == options


def test_a_model_without_a_catalog_entry_has_no_options() -> None:
    custom = ExternalApiModelConfig(
        key="custom",
        name="Custom",
        source="external://openai/not-in-catalog",
        provider_id="openai",
        provider_model_id="not-in-catalog",
        capabilities=ExternalModelCapabilities(),
    )
    assert CATALOG.apply_to_config(custom).options is None


# ---- validating and defaulting a request's values ----


def _declared() -> list[ExternalModelOption]:
    return [
        ExternalModelOption.model_validate(raw)
        for raw in (
            _option(key="style", default="a"),
            {"key": "steps", "type": "integer", "min": 1, "max": 5, "default": 2, "request_field": "s", "label": "S"},
            {
                "key": "strength",
                "type": "number",
                "min": 0,
                "max": 1,
                "nullable": True,
                "default": None,
                "request_field": "t",
                "label": "T",
            },
            {"key": "fast", "type": "boolean", "default": False, "request_field": "f", "label": "F"},
            {"key": "tag", "type": "string", "default": "x", "request_field": "g", "label": "G"},
            {
                "key": "fidelity",
                "type": "boolean",
                "default": True,
                "request_field": "h",
                "label": "H",
                "requires_image_inputs": True,
            },
        )
    ]


def _resolve(provided: dict[str, Any] | None, **kwargs: Any) -> dict[str, Any]:
    return resolve_provider_options(_declared(), provided, model_name="Model X", has_image_inputs=False, **kwargs)


def test_missing_options_get_their_defaults_and_valid_values_are_kept() -> None:
    assert _resolve(None) == {"style": "a", "steps": 2, "strength": None, "fast": False, "tag": "x"}
    assert _resolve({"style": "b", "steps": 5, "strength": 0.25, "fast": True, "tag": ""}) == {
        "style": "b",
        "steps": 5,
        "strength": 0.25,
        "fast": True,
        "tag": "",
    }
    assert _resolve({"strength": None})["strength"] is None


def test_options_that_need_an_image_are_dropped_without_one_and_kept_with_one() -> None:
    assert "fidelity" not in _resolve({"fidelity": False})
    with_image = resolve_provider_options(_declared(), {"fidelity": False}, model_name="Model X", has_image_inputs=True)
    assert with_image["fidelity"] is False


@pytest.mark.parametrize(
    ("provided", "message"),
    [
        ({"nope": 1}, "Unknown option 'nope' for Model X"),
        ({"style": "c"}, "Invalid value 'c' for option 'style' of Model X"),
        ({"style": None}, "Option 'style' of Model X cannot be null"),
        ({"steps": 6}, "Invalid value 6 for option 'steps' of Model X: must be at most 5"),
        ({"steps": 0}, "must be at least 1"),
        ({"steps": 2.5}, "an integer"),
        ({"steps": True}, "an integer"),
        ({"strength": 1.5}, "must be at most 1"),
        ({"strength": "high"}, "a number"),
        ({"fast": 1}, "a boolean"),
        ({"tag": ["x"]}, "a string"),
        ({"fidelity": "yes"}, "a boolean"),
    ],
)
def test_invalid_option_values_are_rejected_naming_the_option_and_the_model(
    provided: dict[str, Any], message: str
) -> None:
    with pytest.raises(ExternalProviderCapabilityError, match=message):
        _resolve(provided)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 10**400, -(10**400)])
def test_non_finite_numbers_are_rejected(value: float) -> None:
    with pytest.raises(ExternalProviderCapabilityError, match="finite"):
        _resolve({"strength": value})


def test_number_options_are_sent_as_floats_and_integer_options_stay_integers() -> None:
    resolved = _resolve({"strength": 1, "steps": 3})

    assert resolved["strength"] == 1.0
    assert isinstance(resolved["strength"], float)
    assert isinstance(resolved["steps"], int)


@pytest.mark.parametrize(("value", "expected"), [(7, "7"), (0.5, "0.5"), (10**400, str(10**400))])
def test_string_options_take_numbers_as_their_text(value: float, expected: str) -> None:
    assert _resolve({"tag": value})["tag"] == expected


@pytest.mark.parametrize("value", [True, float("nan"), float("inf")])
def test_string_options_still_reject_booleans_and_non_finite_numbers(value: Any) -> None:
    with pytest.raises(ExternalProviderCapabilityError, match="expected a string"):
        _resolve({"tag": value})


def test_unknown_keys_can_be_ignored_for_legacy_callers() -> None:
    assert _resolve({"nope": 1, "style": "b"}, ignore_unknown=True)["style"] == "b"


# ---- writing options into a request body ----


def _writable() -> list[ExternalModelOption]:
    return [
        ExternalModelOption.model_validate(raw)
        for raw in (
            _option(
                key="quality", values=["auto", "high"], default="auto", omit_values=["auto"], request_field="quality"
            ),
            _option(
                key="level",
                values=["lo", "hi"],
                nullable=True,
                default=None,
                request_field="config.thinking.level",
                request_values={"lo": "LOW", "hi": "HIGH"},
            ),
            {
                "key": "optimize",
                "type": "boolean",
                "default": False,
                "omit_values": [False],
                "request_field": "opts.optimize",
                "label": "O",
            },
            {"key": "wm", "type": "boolean", "default": False, "request_field": "watermark", "label": "W"},
            {
                "key": "temp",
                "type": "number",
                "nullable": True,
                "default": None,
                "request_field": "config.temp",
                "label": "T",
            },
        )
    ]


def test_options_are_written_at_their_request_field_into_a_json_body() -> None:
    body: dict[str, Any] = {"config": {"existing": 1}}

    write_request_options(
        body,
        _writable(),
        {"quality": "high", "level": "hi", "optimize": True, "wm": False, "temp": 0.5},
    )

    assert body == {
        "config": {"existing": 1, "thinking": {"level": "HIGH"}, "temp": 0.5},
        "quality": "high",
        "opts": {"optimize": True},
        "watermark": False,
    }


def test_null_values_and_omit_values_are_not_written() -> None:
    body: dict[str, Any] = {}

    write_request_options(
        body, _writable(), {"quality": "auto", "level": None, "optimize": False, "wm": True, "temp": None}
    )

    assert body == {"watermark": True}


def test_options_in_a_multipart_form_are_flat_fields_with_json_style_booleans() -> None:
    form: dict[str, Any] = {"model": "m"}

    write_request_options(
        form, _writable(), {"quality": "high", "level": "lo", "optimize": True, "wm": False, "temp": 1.5}, form=True
    )

    assert form == {
        "model": "m",
        "quality": "high",
        "config[thinking][level]": "LOW",
        "opts[optimize]": "true",
        "watermark": "false",
        "config[temp]": 1.5,
    }


def test_omit_values_match_numbers_by_value_but_never_a_boolean_as_a_number() -> None:
    options = [
        ExternalModelOption.model_validate(
            {
                "key": "n",
                "type": "number",
                "default": 0.0,
                "omit_values": [0],
                "request_field": "n",
                "label": "N",
            }
        ),
        ExternalModelOption.model_validate(
            {
                "key": "b",
                "type": "boolean",
                "default": False,
                "omit_values": [False],
                "request_field": "b",
                "label": "B",
            }
        ),
    ]
    body: dict[str, Any] = {}
    write_request_options(body, options, {"n": 0.0, "b": False})
    assert body == {}

    write_request_options(body, options, {"n": 0.5, "b": True})
    assert body == {"n": 0.5, "b": True}


def test_an_option_that_meets_a_value_the_protocol_set_is_an_error_naming_it() -> None:
    options = _writable()

    with pytest.raises(ExternalProviderCapabilityError, match="Option 'quality' cannot be written to 'quality'"):
        write_request_options({"quality": "low"}, options, {"quality": "high"})
    with pytest.raises(ExternalProviderCapabilityError, match="Option 'temp' .*'config' is not an object"):
        write_request_options({"config": "x"}, options, {"temp": 0.5})
    with pytest.raises(ExternalProviderCapabilityError, match="Option 'wm' .*already sets it"):
        write_request_options({"watermark": "true"}, options, {"wm": True}, form=True)


# ---- through the service and the real protocols ----


class _Response:
    ok = True
    status_code = 200
    text = ""
    headers: dict[str, str] = {}

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload

    def json(self) -> dict[str, Any]:
        return self._payload


def _png() -> str:
    return encode_image_base64(Image.new("RGB", (8, 8), "green"))


def _service(provider_id: str) -> ExternalGenerationService:
    config = InvokeAIAppConfig(**{f"external_{provider_id}_api_key": "key"})
    return ExternalGenerationService(
        {provider_id: build_provider(provider_id, config, LOGGER)}, LOGGER, catalog=CATALOG
    )


def _request(provider_id: str, model_id: str, options: dict[str, Any], **kwargs: Any) -> ExternalGenerationRequest:
    model = ExternalApiModelConfig(
        key="m",
        name=model_id,
        provider_id=provider_id,
        provider_model_id=model_id,
        capabilities=catalog_starter(f"external://{provider_id}/{model_id}").capabilities,
    )
    fields: dict[str, Any] = {
        "model": model,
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
        "provider_options": options,
    }
    return ExternalGenerationRequest(**{**fields, **kwargs})


def _post(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, **kwargs: Any) -> _Response:
        calls.append({"url": url, **kwargs})
        return _Response(payload)

    monkeypatch.setattr("requests.post", fake_post)
    return calls


def test_openai_options_reach_the_generations_body_and_auto_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _post(monkeypatch, {"data": [{"b64_json": _png()}]})

    result = _service("openai").generate(
        _request("openai", "gpt-image-1", {"quality": "high", "background": "auto", "input_fidelity": "high"})
    )

    assert calls[0]["url"].endswith("/v1/images/generations")
    assert calls[0]["json"] == {
        "model": "gpt-image-1",
        "prompt": "p",
        "n": 1,
        "size": "1024x1024",
        "output_format": "png",
        "quality": "high",
    }
    assert result.effective_options == {"quality": "high", "background": "auto"}


def test_openai_input_fidelity_is_sent_in_the_edits_form_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _post(monkeypatch, {"data": [{"b64_json": _png()}]})
    reference = ExternalReferenceImage(image=Image.new("RGB", (8, 8), "red"))

    result = _service("openai").generate(
        _request(
            "openai",
            "gpt-image-1",
            {"background": "transparent", "input_fidelity": "low"},
            reference_images=[reference],
        )
    )

    assert calls[0]["url"].endswith("/v1/images/edits")
    assert calls[0]["data"] == {
        "model": "gpt-image-1",
        "prompt": "p",
        "n": 1,
        "size": "1024x1024",
        "output_format": "png",
        "background": "transparent",
        "input_fidelity": "low",
    }
    assert result.effective_options == {"quality": "auto", "background": "transparent", "input_fidelity": "low"}


def test_gemini_options_go_into_the_generation_config(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _post(monkeypatch, {"candidates": [{"content": {"parts": [{"inlineData": {"data": _png()}}]}}]})

    _service("gemini").generate(
        _request("gemini", "gemini-2.5-flash-image", {"temperature": 0.3, "thinking_level": "high"})
    )

    body = calls[0]["json"]
    assert body["generationConfig"]["temperature"] == 0.3
    # A top-level `thinkingConfig` is rejected by the API with 400 "Unknown name".
    assert "thinkingConfig" not in body
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "HIGH"}


def test_gemini_without_values_sends_neither_option(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _post(monkeypatch, {"candidates": [{"content": {"parts": [{"inlineData": {"data": _png()}}]}}]})

    _service("gemini").generate(_request("gemini", "gemini-2.5-flash-image", {}))

    assert "temperature" not in calls[0]["json"]["generationConfig"]
    assert "thinkingConfig" not in calls[0]["json"]["generationConfig"]


def test_seedream_sends_the_watermark_and_nests_the_prompt_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _post(monkeypatch, {"data": [{"b64_json": _png()}]})
    service = _service("seedream")

    service.generate(_request("seedream", "seedream-5-0-260128", {"watermark": True, "optimize_prompt": True}))
    service.generate(_request("seedream", "seedream-5-0-260128", {}))

    assert calls[0]["json"]["watermark"] is True
    assert calls[0]["json"]["optimize_prompt_options"] == {"optimize_prompt": True}
    assert calls[1]["json"]["watermark"] is False
    assert "optimize_prompt_options" not in calls[1]["json"]


def test_an_invalid_option_never_reaches_the_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _post(monkeypatch, {"data": [{"b64_json": _png()}]})

    with pytest.raises(ExternalProviderCapabilityError, match="option 'quality' of gpt-image-1"):
        _service("openai").generate(_request("openai", "gpt-image-1", {"quality": "ultra"}))
    with pytest.raises(ExternalProviderCapabilityError, match="Unknown option 'guidance_scale' for dall-e-3"):
        _service("openai").generate(_request("openai", "dall-e-3", {"guidance_scale": 3}))

    assert calls == []


@pytest.mark.parametrize(
    ("provider_id", "model_id"),
    [
        ("alibabacloud", "qwen-image-2.0"),
        ("alibabacloud", "wan2.6-t2i"),
        ("atlascloud", "black-forest-labs/flux-schnell"),
        ("minimax", "MiniMax-H3-Image"),
    ],
)
def test_every_protocol_sends_a_declared_option(
    monkeypatch: pytest.MonkeyPatch, provider_id: str, model_id: str
) -> None:
    """The result reports declared options as used, so a protocol must not leave one out of its request."""
    calls: list[dict[str, Any]] = []

    class _Refused(_Response):
        ok = False
        status_code = 400

    def fake_post(url: str, **kwargs: Any) -> _Response:
        calls.append(kwargs)
        return _Refused({})

    monkeypatch.setattr("requests.post", fake_post)
    provider = build_provider(provider_id, InvokeAIAppConfig(**{f"external_{provider_id}_api_key": "key"}), LOGGER)
    request = _request(
        provider_id,
        model_id,
        {"style": "b"},
        declared_options=(ExternalModelOption.model_validate(_option(request_field="extra.style")),),
        protocol_profile=catalog_profile(provider_id, model_id),
    )

    with pytest.raises(ExternalProviderRequestError):
        provider.generate(request)

    body = calls[0]["json"] if "json" in calls[0] else json.loads(calls[0]["data"])
    assert body["extra"] == {"style": "b"}


# ---- max_total_images for every protocol ----


class _FakeProvider(ExternalProvider):
    provider_id = "atlascloud"

    def __init__(self) -> None:
        super().__init__(InvokeAIAppConfig(), LOGGER)
        self.requests: list[ExternalGenerationRequest] = []

    def is_configured(self) -> bool:
        return True

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        self.requests.append(request)
        return ExternalGenerationResult(images=[ExternalGeneratedImage(image=Image.new("RGB", (4, 4)))])


def test_max_total_images_counts_inputs_and_outputs_for_any_protocol(tmp_path: Path) -> None:
    _write_catalog(tmp_path, [_model("limited", capabilities={"modes": ["txt2img", "img2img"], "max_total_images": 4})])
    provider = _FakeProvider()
    service = ExternalGenerationService(
        {"atlascloud": provider}, LOGGER, catalog=ExternalCatalog.load(tmp_path, LOGGER, "7.1.0")
    )
    model = ExternalApiModelConfig(
        key="m",
        name="Limited",
        provider_id="atlascloud",
        provider_model_id="limited",
        capabilities=ExternalModelCapabilities(modes=["txt2img", "img2img"], max_total_images=4),
    )
    base = _request("openai", "gpt-image-1", {}, model=model)
    init = Image.new("RGB", (8, 8))

    service.generate(base.__class__(**{**base.__dict__, "num_images": 3, "init_image": init, "mode": "img2img"}))
    assert len(provider.requests) == 1

    with pytest.raises(ExternalProviderCapabilityError, match="Limited supports at most 4 images total .* got 5"):
        service.generate(base.__class__(**{**base.__dict__, "num_images": 4, "init_image": init, "mode": "img2img"}))
    assert len(provider.requests) == 1


# ---- the capability limits are enforced for every protocol ----


def _limited_service(
    provider: _FakeProvider, **limits: Any
) -> tuple[ExternalGenerationService, ExternalApiModelConfig]:
    capabilities = {"modes": ["txt2img", "img2img"], "supports_reference_images": True, **limits}
    service = ExternalGenerationService({"atlascloud": provider}, LOGGER, catalog=CATALOG)
    model = ExternalApiModelConfig(
        key="m",
        name="Limited",
        provider_id="atlascloud",
        provider_model_id="limited",
        capabilities=ExternalModelCapabilities(**capabilities),
    )
    return service, model


@pytest.mark.parametrize(
    ("limits", "size", "message"),
    [
        ({"min_image_pixels": 655_360}, (1024, 640), None),
        ({"min_image_pixels": 655_360}, (1023, 640), "Limited requires an image area of at least 655,360 pixels"),
        ({"max_aspect_ratio": 3}, (3072, 1024), None),
        ({"max_aspect_ratio": 3}, (1024, 3073), "Limited supports an aspect ratio of at most 3:1"),
        ({"max_aspect_ratio": 1.5}, (1600, 1000), "Limited supports an aspect ratio of at most 1.5:1"),
    ],
)
def test_output_size_limits_refuse_before_the_provider_is_called(
    limits: dict[str, Any], size: tuple[int, int], message: str | None
) -> None:
    provider = _FakeProvider()
    service, model = _limited_service(provider, **limits)
    request = _request("openai", "gpt-image-1", {}, model=model, width=size[0], height=size[1])

    if message is None:
        service.generate(request)
        assert len(provider.requests) == 1
    else:
        with pytest.raises(ExternalProviderCapabilityError, match=message):
            service.generate(request)
        assert provider.requests == []


@pytest.mark.parametrize(("references", "init", "accepted"), [(3, False, True), (2, True, True), (3, True, False)])
def test_max_input_images_counts_the_init_image_with_the_references(
    references: int, init: bool, accepted: bool
) -> None:
    provider = _FakeProvider()
    service, model = _limited_service(provider, max_input_images=3)
    image = Image.new("RGB", (8, 8))
    request = _request(
        "openai",
        "gpt-image-1",
        {},
        model=model,
        mode="img2img" if init else "txt2img",
        init_image=image if init else None,
        reference_images=[ExternalReferenceImage(image=image)] * references,
    )

    if accepted:
        service.generate(request)
        assert len(provider.requests) == 1
    else:
        with pytest.raises(ExternalProviderCapabilityError, match="Limited supports at most 3 inputs, .* got 4"):
            service.generate(request)
        assert provider.requests == []


def test_the_node_check_counts_inputs_against_the_catalog_limit_not_the_stored_record() -> None:
    """A record stored by an older Invoke has no `max_input_images`; the catalog's value decides."""
    stored = ExternalApiModelConfig(
        key="m",
        name="MiniMax H3-Image",
        provider_id="minimax",
        provider_model_id="MiniMax-H3-Image",
        capabilities=ExternalModelCapabilities(modes=["txt2img", "img2img"], supports_reference_images=True),
    )
    service = ExternalGenerationService({}, LOGGER, catalog=CATALOG)

    service.check_input_images(stored, 16)
    with pytest.raises(ExternalProviderCapabilityError, match="at most 16 inputs"):
        service.check_input_images(stored, 17)


def test_a_stored_record_without_the_size_limits_is_refused_by_the_catalog_limits(
    mock_sqlite_database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A MiniMax record stored before the limits existed follows the catalog through the service's overlay."""
    stored = ExternalApiModelConfig(
        key="minimax_stored",
        name="MiniMax H3-Image",
        provider_id="minimax",
        provider_model_id="MiniMax-H3-Image",
        capabilities=ExternalModelCapabilities(modes=["txt2img", "img2img"], supports_reference_images=True),
    )
    store = ModelRecordServiceSQL(mock_sqlite_database, LOGGER)
    store.add_model(stored)
    calls = _post(monkeypatch, {"data": [{"b64_json": _png()}]})
    config = InvokeAIAppConfig(external_minimax_api_key="key")
    service = ExternalGenerationService(
        {"minimax": build_provider("minimax", config, LOGGER)}, LOGGER, record_store=store, catalog=CATALOG
    )
    request = _request("minimax", "MiniMax-H3-Image", {}, model=stored, width=512, height=512)

    with pytest.raises(ExternalProviderCapabilityError, match="requires an image area of at least 655,360 pixels"):
        service.generate(request)
    assert calls == []


def test_a_stored_record_without_options_still_gets_the_catalog_options_and_the_total_limit_and_keeps_the_flags(
    mock_sqlite_database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A record stored by an older Invoke has neither `options` nor `max_total_images`, so the service replaces it
    with the catalog overlay; the request's other fields (here `ignore_unknown_options`) must survive that."""
    stored = ExternalApiModelConfig(
        key="seedream_stored",
        name="Seedream 5.0",
        provider_id="seedream",
        provider_model_id="seedream-5-0-260128",
        capabilities=ExternalModelCapabilities(modes=["txt2img", "img2img"], max_images_per_request=15),
    )
    store = ModelRecordServiceSQL(mock_sqlite_database, LOGGER)
    store.add_model(stored)
    calls = _post(monkeypatch, {"data": [{"b64_json": _png()}]})
    config = InvokeAIAppConfig(external_seedream_api_key="key")
    service = ExternalGenerationService(
        {"seedream": build_provider("seedream", config, LOGGER)}, LOGGER, record_store=store, catalog=CATALOG
    )
    request = _request(
        "seedream",
        "seedream-5-0-260128",
        {"watermark": True, "quality": "high"},
        model=stored,
        ignore_unknown_options=True,
        width=2048,
        height=2048,
    )

    result = service.generate(request)

    assert calls[0]["json"]["watermark"] is True
    assert result.effective_options == {"watermark": True, "optimize_prompt": False}
    assert result.ignored_options == ("quality",)

    too_many = dataclasses.replace(request, num_images=15, init_image=Image.new("RGB", (8, 8)), mode="img2img")
    with pytest.raises(ExternalProviderCapabilityError, match="supports at most 15 images total"):
        service.generate(too_many)
