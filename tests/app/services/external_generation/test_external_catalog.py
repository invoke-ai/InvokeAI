import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.external_generation.errors import ExternalProviderRequestError
from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
from invokeai.app.services.external_generation.external_generation_common import ExternalGenerationRequest
from invokeai.app.services.external_generation.protocols.atlas_predictions import AtlasPredictionsProfile
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
from tests.fixtures.external_catalog import CATALOG

LOGGER = logging.getLogger("test")


def _model(model_id: str = "vendor/model", **extra: Any) -> dict[str, Any]:
    return {
        "provider_model_id": model_id,
        "name": f"Model {model_id}",
        "description": "A test model.",
        "capabilities": {"modes": ["txt2img"], "supports_seed": True},
        **extra,
    }


def _write(directory: Path, provider_id: str = "atlascloud", **overrides: Any) -> Path:
    data: dict[str, Any] = {
        "schema_version": 1,
        "provider": {
            "id": provider_id,
            "name": "Test Provider",
            "protocol": "atlas_predictions",
            "base_url": "https://api.example.test",
        },
        "models": [_model()],
    }
    data.update(overrides)
    path = directory / f"{provider_id}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _load(directory: Path, invoke_version: str = "7.1.0") -> ExternalCatalog:
    return ExternalCatalog.load(directory, LOGGER, invoke_version)


def test_the_bundled_catalog_loads_without_errors() -> None:
    assert CATALOG.errors == []
    assert CATALOG.locked == []
    assert set(CATALOG.providers) == {"openai", "gemini", "atlascloud", "alibabacloud", "seedream", "minimax"}


def _post_url(provider: Any, monkeypatch: pytest.MonkeyPatch) -> str:
    """The URL a provider posts a request to (the response is a refusal, so nothing else happens)."""
    posted: list[str] = []

    def fake_post(url: str, **_kwargs: Any) -> SimpleNamespace:
        posted.append(url)
        return SimpleNamespace(ok=False, status_code=400, text="no", headers={})

    monkeypatch.setattr("requests.post", fake_post)
    request = ExternalGenerationRequest(
        model=ExternalApiModelConfig(
            key="m",
            name="M",
            provider_id="openai",
            provider_model_id="vendor/model",
            capabilities=ExternalModelCapabilities(),
        ),
        mode="txt2img",
        prompt="p",
        seed=None,
        num_images=1,
        width=64,
        height=64,
        image_size=None,
        init_image=None,
        mask_image=None,
        reference_images=[],
        metadata=None,
    )
    with pytest.raises(ExternalProviderRequestError):
        provider.generate(request)
    return posted[0]


def test_providers_use_the_catalog_base_url_unless_the_app_config_overrides_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(
        tmp_path,
        "openai",
        provider={"id": "openai", "name": "O", "protocol": "openai_images", "base_url": "https://api.example.test/"},
    )
    catalog = _load(tmp_path)

    default = catalog.build_providers(InvokeAIAppConfig(external_openai_api_key="key"), LOGGER)["openai"]
    overridden = catalog.build_providers(
        InvokeAIAppConfig(external_openai_api_key="key", external_openai_base_url="https://proxy.test/"), LOGGER
    )["openai"]
    unconfigured = catalog.build_providers(InvokeAIAppConfig(), LOGGER)["openai"]

    assert _post_url(default, monkeypatch) == "https://api.example.test/v1/images/generations"
    assert _post_url(overridden, monkeypatch) == "https://proxy.test/v1/images/generations"
    assert default.is_configured() and not unconfigured.is_configured()


def test_a_newer_schema_version_skips_only_that_file(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", schema_version=2, models=[{"anything": "the future format may hold"}])
    _write(
        tmp_path, "openai", provider={"id": "openai", "name": "O", "protocol": "openai_images", "base_url": "https://o"}
    )

    catalog = _load(tmp_path)

    assert set(catalog.providers) == {"openai"}
    assert [(error.file, error.location) for error in catalog.errors] == [("atlascloud.json", "schema_version")]
    assert "requires a newer Invoke" in catalog.errors[0].message


@pytest.mark.parametrize("content", ["{not json", "[]", '{"schema_version": "1"}', '{"schema_version": 1, "extra": 1}'])
def test_an_unreadable_file_is_recorded_and_never_raises(tmp_path: Path, content: str) -> None:
    (tmp_path / "broken.json").write_text(content, encoding="utf-8")
    _write(tmp_path, "atlascloud")

    catalog = _load(tmp_path)

    assert set(catalog.providers) == {"atlascloud"}
    assert [error.file for error in catalog.errors] == ["broken.json"]


@pytest.mark.parametrize(
    ("running", "required"),
    [
        ("7.1.0", "7.1.1"),
        ("7.1.0", "7.2.0"),
        ("7.2.0rc1", "7.2.1"),
        ("7.2.0.dev12+g1234", "7.3.0"),
        ("7.2.0.post3", "7.2.1"),
    ],
)
def test_min_invoke_version_locks_a_model_without_validating_its_body(
    tmp_path: Path, running: str, required: str
) -> None:
    future_model = {"provider_model_id": "vendor/future", "name": "Future", "field_of_a_later_format": [1, 2]}
    _write(tmp_path, models=[_model("vendor/now"), {**future_model, "min_invoke_version": required}])

    catalog = _load(tmp_path, running)

    assert catalog.get_model("atlascloud", "vendor/now") is not None
    assert catalog.get_model("atlascloud", "vendor/future") is None
    assert catalog.locked_version("atlascloud", "vendor/future") == required
    assert catalog.locked_version("atlascloud", "vendor/now") is None
    assert catalog.errors == []


@pytest.mark.parametrize(
    ("running", "required"),
    [
        ("7.1.0", "7.1.0"),
        ("7.1.0", "7.0.0"),
        # Pre-releases and dev builds count as their final release, so a model announced for 7.2.0 works on 7.2.0rc1.
        ("7.2.0rc1", "7.2.0"),
        ("7.2.0.dev12+g1234", "7.2.0"),
        # A post release is its release, not a later one: it neither locks its own release nor skips ahead.
        ("7.2.0.post3", "7.2.0"),
        ("7.2.0", "7.2.0.post3"),
        ("7.2", "7.2.0"),
    ],
)
def test_a_model_the_running_version_satisfies_is_usable(tmp_path: Path, running: str, required: str) -> None:
    _write(tmp_path, models=[_model("vendor/new", min_invoke_version=required)])

    catalog = _load(tmp_path, running)

    assert catalog.get_model("atlascloud", "vendor/new") is not None
    assert catalog.locked == [] and catalog.errors == []


def test_a_provider_that_needs_a_newer_invoke_locks_all_its_models(tmp_path: Path) -> None:
    provider = {
        "id": "atlascloud",
        "name": "Future",
        "protocol": "protocol_from_a_later_release",
        "base_url": "https://x",
        "min_invoke_version": "9.0.0",
    }
    _write(tmp_path, provider=provider, models=[_model("a"), _model("b")])

    catalog = _load(tmp_path)

    assert catalog.providers == {}
    assert [(m.provider_model_id, m.required_version) for m in catalog.locked] == [("a", "9.0.0"), ("b", "9.0.0")]
    assert catalog.errors == []


def test_a_malformed_min_invoke_version_is_an_error_not_a_lock(tmp_path: Path) -> None:
    _write(tmp_path, models=[_model("ok"), _model("bad", min_invoke_version="soon")])

    catalog = _load(tmp_path)

    assert catalog.get_model("atlascloud", "ok") is not None
    assert catalog.locked == []
    assert [error.location for error in catalog.errors] == ["models[1].min_invoke_version"]


def test_an_invalid_model_is_skipped_and_the_others_stay_usable(tmp_path: Path) -> None:
    _write(
        tmp_path,
        models=[
            _model("good-before"),
            _model("bad-profile", protocol_profile={"size_style": "not-a-style", "unknown_field": True}),
            _model("bad-capabilities", capabilities={"modes": ["txt2img"], "max_images_per_request": 0}),
            "not even an object",
            _model("good-after", protocol_profile={"size_style": "image_size", "size_presets": ["square"]}),
        ],
    )

    catalog = _load(tmp_path)

    assert [m.provider_model_id for m in catalog.models] == ["good-before", "good-after"]
    assert sorted({error.location.split(".")[0] for error in catalog.errors}) == ["models[1]", "models[2]", "models[3]"]
    assert {error.location for error in catalog.errors if error.location.startswith("models[1]")} == {
        "models[1].protocol_profile.size_style",
        "models[1].protocol_profile.unknown_field",
    }
    profile = catalog.get_model("atlascloud", "good-after").profile  # type: ignore[union-attr]
    assert isinstance(profile, AtlasPredictionsProfile)
    assert profile.size_presets == ("square",)


def test_an_unknown_protocol_skips_the_provider(tmp_path: Path) -> None:
    provider = {"id": "atlascloud", "name": "X", "protocol": "carrier_pigeon", "base_url": "https://x"}
    _write(tmp_path, provider=provider)

    catalog = _load(tmp_path)

    assert catalog.providers == {} and catalog.models == []
    assert [error.location for error in catalog.errors] == ["provider.protocol"]


def test_an_invalid_provider_block_skips_its_file(tmp_path: Path) -> None:
    _write(tmp_path, provider={"id": "atlascloud", "protocol": "atlas_predictions", "base_url": "https://x"})

    catalog = _load(tmp_path)

    assert catalog.providers == {} and catalog.models == []
    assert [error.location for error in catalog.errors] == ["provider.name"]


def test_a_duplicate_provider_id_across_files_keeps_the_first_file(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("first")])
    (tmp_path / "zz-copy.json").write_text((tmp_path / "atlascloud.json").read_text().replace("first", "second"))

    catalog = _load(tmp_path)

    assert [m.provider_model_id for m in catalog.models] == ["first"]
    assert [(error.file, error.location) for error in catalog.errors] == [("zz-copy.json", "provider.id")]


def test_a_duplicate_model_id_within_a_provider_keeps_the_first_entry(tmp_path: Path) -> None:
    _write(tmp_path, models=[_model("same", name="First"), _model("other"), _model("same", name="Second")])

    catalog = _load(tmp_path)

    assert catalog.get_model("atlascloud", "same").name == "First"  # type: ignore[union-attr]
    assert [error.location for error in catalog.errors] == ["models[2].provider_model_id"]


def test_a_locked_and_a_usable_entry_with_the_same_model_id_are_a_duplicate(tmp_path: Path) -> None:
    _write(
        tmp_path,
        models=[
            _model("same", min_invoke_version="99.0.0"),
            _model("same"),
            _model("other"),
            _model("other", min_invoke_version="99.0.0"),
        ],
    )

    catalog = _load(tmp_path)

    assert catalog.locked_version("atlascloud", "same") == "99.0.0"
    assert catalog.get_model("atlascloud", "same") is None
    assert catalog.get_model("atlascloud", "other") is not None
    assert catalog.locked_version("atlascloud", "other") is None
    assert [error.location for error in catalog.errors] == [
        "models[1].provider_model_id",
        "models[3].provider_model_id",
    ]


def test_a_locked_provider_is_reported_as_locked_even_when_its_file_uses_newer_keys(tmp_path: Path) -> None:
    provider = {
        "id": "atlascloud",
        "name": "F",
        "protocol": "p",
        "base_url": "https://x",
        "min_invoke_version": "9.0.0",
    }
    _write(tmp_path, provider=provider, key_from_a_later_format={"x": 1}, models=[_model("a")])

    catalog = _load(tmp_path)

    assert catalog.errors == []
    assert catalog.locked_version("atlascloud", "a") == "9.0.0"
    assert catalog.locked_version("atlascloud", "listed-nowhere") == "9.0.0"


def test_a_provider_whose_config_fields_do_not_exist_is_skipped(tmp_path: Path) -> None:
    provider = {"id": "newco", "name": "N", "protocol": "openai_images", "base_url": "https://x"}
    _write(tmp_path, "newco", provider=provider)
    _write(tmp_path, "openai", provider={**provider, "id": "openai"})

    catalog = _load(tmp_path)

    assert set(catalog.providers) == {"openai"}
    assert [(error.file, error.location) for error in catalog.errors] == [("newco.json", "provider.id")]
    assert "external_newco_api_key" in catalog.errors[0].message
    assert set(catalog.build_providers(InvokeAIAppConfig(), LOGGER)) == {"openai"}


def test_a_file_that_breaks_the_loader_is_recorded_and_the_others_still_load(tmp_path: Path) -> None:
    (tmp_path / "deep.json").write_text("[" * 100_000 + "]" * 100_000, encoding="utf-8")
    _write(tmp_path, "atlascloud")

    catalog = _load(tmp_path)

    assert set(catalog.providers) == {"atlascloud"}
    assert [error.file for error in catalog.errors] == ["deep.json"]


def test_load_problems_are_logged_with_file_name_and_location(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write(tmp_path, models=[_model("good"), _model("bad", capabilities={"modes": ["nope"]})])

    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        _load(tmp_path)

    assert any("atlascloud.json: models[1].capabilities.modes[0]" in record.getMessage() for record in caplog.records)


def test_a_missing_bundled_catalog_is_logged_as_an_error(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger=LOGGER.name):
        catalog = _load(tmp_path)

    assert catalog.models == []
    assert any(record.levelno == logging.ERROR and str(tmp_path) in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("locked_first", [True, False])
def test_a_provider_id_used_by_a_locked_and_a_usable_file_is_a_duplicate_in_either_file_order(
    tmp_path: Path, locked_first: bool
) -> None:
    locked = {"id": "atlascloud", "name": "F", "protocol": "p", "base_url": "https://x", "min_invoke_version": "9.0.0"}
    _write(tmp_path, "a-locked" if locked_first else "z-locked", provider=locked, models=[_model("future")])
    _write(tmp_path, "m-usable", provider={**locked, "protocol": "atlas_predictions", "min_invoke_version": None})

    catalog = _load(tmp_path)

    assert [error.location for error in catalog.errors] == ["provider.id"]
    assert "duplicate provider id" in catalog.errors[0].message
    # Whichever file came first owns the id.
    assert (catalog.providers == {}) == locked_first
    assert (catalog.locked_version("atlascloud", "future") == "9.0.0") == locked_first


def test_two_locked_files_with_one_provider_id_are_a_duplicate(tmp_path: Path) -> None:
    locked = {"id": "atlascloud", "name": "F", "protocol": "p", "base_url": "https://x", "min_invoke_version": "9.0.0"}
    _write(tmp_path, "a-first", provider=locked, models=[])
    _write(tmp_path, "b-second", provider={**locked, "min_invoke_version": "10.0.0"}, models=[])

    catalog = _load(tmp_path)

    assert [(e.file, e.location) for e in catalog.errors] == [("b-second.json", "provider.id")]
    assert catalog.locked_version("atlascloud", "any") == "9.0.0"
