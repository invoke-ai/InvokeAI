import json
import logging
import re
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
    with pytest.raises(ExternalProviderRequestError) as error:
        provider.generate(request)
    return posted[0] if posted else str(error.value)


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
    _write(tmp_path, "atlascloud", schema_version=3, models=[{"anything": "the future format may hold"}])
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


def test_a_provider_the_app_config_has_no_fields_for_loads_and_is_built(tmp_path: Path) -> None:
    provider = {"id": "newco", "name": "N", "protocol": "openai_images", "base_url": "https://x.test"}
    _write(tmp_path, "newco", provider=provider)

    catalog = _load(tmp_path)

    assert catalog.errors == []
    assert set(catalog.build_providers(InvokeAIAppConfig(), LOGGER)) == {"newco"}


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


def _write_models_only(directory: Path, name: str, models: list[dict[str, Any]], **top: Any) -> Path:
    path = directory / name
    path.write_text(json.dumps({"schema_version": 1, "models": models, **top}), encoding="utf-8")
    return path


def test_a_file_with_only_models_adds_them_to_a_provider_of_another_file(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("official")])
    _write_models_only(tmp_path, "atlascloud-meine.json", [_model("mine")], provider_id="atlascloud")

    catalog = _load(tmp_path)

    assert catalog.errors == []
    assert {(m.provider_model_id, m.file) for m in catalog.models} == {
        ("official", "atlascloud.json"),
        ("mine", "atlascloud-meine.json"),
    }


def test_a_models_only_file_can_name_the_provider_per_model(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud")
    _write(tmp_path, "openai", provider={**_provider("openai"), "protocol": "openai_images"}, models=[])
    _write_models_only(
        tmp_path,
        "mixed.json",
        [_model("a", provider_id="atlascloud"), _model("b", provider_id="openai")],
    )

    catalog = _load(tmp_path)

    assert catalog.errors == []
    assert {(m.provider_id, m.provider_model_id) for m in catalog.models} >= {("atlascloud", "a"), ("openai", "b")}


def test_models_only_models_can_use_the_option_sets_of_their_provider(tmp_path: Path) -> None:
    option = {
        "key": "quality",
        "type": "enum",
        "values": ["low", "high"],
        "default": "low",
        "request_field": "quality",
        "label": "Quality",
    }
    provider = {**_provider("atlascloud"), "option_sets": {"standard": [option]}}
    _write(tmp_path, "atlascloud", provider=provider, models=[])
    _write_models_only(tmp_path, "more.json", [_model("a", options="standard")], provider_id="atlascloud")

    catalog = _load(tmp_path)

    assert catalog.errors == []
    model = catalog.get_model("atlascloud", "a")
    assert model is not None and [o.key for o in model.options] == ["quality"]


def test_models_for_an_unknown_provider_fail_and_the_rest_of_the_file_loads(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[])
    _write_models_only(
        tmp_path,
        "mine.json",
        [_model("ok", provider_id="atlascloud"), _model("lost", provider_id="nowhere"), _model("nameless")],
    )

    catalog = _load(tmp_path)

    assert [m.provider_model_id for m in catalog.models] == ["ok"]
    assert [(e.file, e.location, e.provider_id) for e in catalog.errors] == [
        ("mine.json", "models[1].provider_id", "nowhere"),
        ("mine.json", "models[2].provider_id", None),
    ]
    assert "unknown provider 'nowhere'" in catalog.errors[0].message


def test_a_model_of_the_admins_file_replaces_the_official_model_and_says_so(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("same", name="Official"), _model("other")])
    _write_models_only(tmp_path, "atlascloud-meine.json", [_model("same", name="Mine")], provider_id="atlascloud")

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official={"atlascloud.json"})

    assert catalog.errors == []
    same = catalog.get_model("atlascloud", "same")
    assert same is not None and (same.name, same.file, same.overrides) == (
        "Mine",
        "atlascloud-meine.json",
        "atlascloud.json",
    )
    assert sorted(m.provider_model_id for m in catalog.models) == ["other", "same"]
    assert [(m.provider_model_id, m.file, m.overridden_by) for m in catalog.overridden] == [
        ("same", "atlascloud.json", "atlascloud-meine.json")
    ]


def test_a_broken_model_of_the_admins_file_leaves_the_official_one_in_place(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("same", name="Official")])
    _write_models_only(
        tmp_path, "mine.json", [_model("same", capabilities={"modes": ["nope"]})], provider_id="atlascloud"
    )

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official={"atlascloud.json"})

    model = catalog.get_model("atlascloud", "same")
    assert model is not None and model.name == "Official"
    assert catalog.overridden == []
    assert catalog.errors


def test_the_same_model_in_two_of_the_admins_files_is_an_error_for_both(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[])
    _write_models_only(tmp_path, "a.json", [_model("same")], provider_id="atlascloud")
    _write_models_only(tmp_path, "b.json", [_model("same")], provider_id="atlascloud")

    catalog = _load(tmp_path)

    assert catalog.get_model("atlascloud", "same") is None
    assert {(e.file, e.location) for e in catalog.errors} == {
        ("a.json", "models[0].provider_model_id"),
        ("b.json", "models[0].provider_model_id"),
    }
    by_file = {e.file: e.message for e in catalog.errors}
    assert "b.json" in by_file["a.json"] and "a.json" in by_file["b.json"]
    assert catalog.error_for("atlascloud", "same") is not None


def test_the_same_model_twice_in_one_file_is_still_a_duplicate(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("same"), _model("same")])

    catalog = _load(tmp_path)

    assert [m.provider_model_id for m in catalog.models] == ["same"]
    assert [e.location for e in catalog.errors] == ["models[1].provider_model_id"]


def test_a_provider_defined_twice_keeps_the_official_one_and_names_both_files(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("official")])
    other = tmp_path / "aaa-copy.json"
    other.write_text(
        json.dumps({"schema_version": 1, "provider": _provider("atlascloud"), "models": [_model("copy")]}),
        encoding="utf-8",
    )

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official={"atlascloud.json"})

    assert [m.provider_model_id for m in catalog.models] == ["official"]
    assert [(e.file, e.location) for e in catalog.errors] == [("aaa-copy.json", "provider.id")]
    assert "atlascloud.json" in catalog.errors[0].message


def test_dotfiles_are_not_catalog_files(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud")
    (tmp_path / ".invoke-manifest.json").write_text('{"version": 1, "files": {}}', encoding="utf-8")

    catalog = _load(tmp_path)

    assert catalog.errors == []
    assert set(catalog.providers) == {"atlascloud"}


def _provider(provider_id: str) -> dict[str, Any]:
    return {"id": provider_id, "name": "P", "protocol": "atlas_predictions", "base_url": "https://api.example.test"}


@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.example.test",
        "https://api.example.test/v1/",
        "https://api.example.test:8443",
        "http://localhost:8080",
        "http://127.0.0.1:11434/v1",
        "http://[::1]:8000",
        "http://127.0.0.2:8080",
        "http://10.1.2.3:8080",
        "http://172.16.0.5",
        "http://172.31.255.255",
        "http://192.168.1.20:11434/v1",
        "http://169.254.10.10",
        "http://[fd12:3456::1]:8080",
        "http://[fe80::1]:8080",
        "http://llm:4000",
        "http://nas.lan:8080",
        "http://gpu.local",
        "http://gateway.internal/v1",
        "http://router.home.arpa",
        "http://LOCALHOST:8080",
    ],
)
def test_a_provider_base_url_that_is_https_or_private_is_accepted(tmp_path: Path, base_url: str) -> None:
    _write(tmp_path, provider={**_provider("atlascloud"), "base_url": base_url})

    assert _load(tmp_path).errors == []


@pytest.mark.parametrize(
    "base_url",
    [
        "http://api.example.test",
        "ftp://api.example.test",
        "api.example.test",
        "/relative",
        "https://",
        "https://user:secret@api.example.test",
        "https://api.example.test?key=1",
        "https://api.example.test/#frag",
        "https://api.example.test:notaport",
        "http://localhost.evil.test",
        "http://8.8.8.8",
        "http://172.32.0.1",
        "http://192.169.0.1",
        "http://[2606:4700:4700::1111]",
        "http://example.lan.evil.test",
        "http://my.internal.example.com",
        "http://0x7f000001.evil",
        "http://134744072",
        "http://0x08080808",
        "http://8.8.2056",
        "http://llm:4000@evil.test",
    ],
)
def test_a_provider_base_url_that_is_not_allowed_is_an_error(tmp_path: Path, base_url: str) -> None:
    _write(tmp_path, provider={**_provider("atlascloud"), "base_url": base_url})

    catalog = _load(tmp_path)

    assert catalog.providers == {}
    assert [e.location for e in catalog.errors] == ["provider.base_url"]


def _without_base_url(provider_id: str = "atlascloud", **provider: Any) -> dict[str, Any]:
    return {k: v for k, v in {**_provider(provider_id), **provider}.items() if k != "base_url"}


def test_a_provider_without_a_base_url_loads_from_a_schema_2_file(tmp_path: Path) -> None:
    _write(tmp_path, schema_version=2, provider=_without_base_url())

    catalog = _load(tmp_path)

    assert catalog.errors == []
    assert catalog.providers["atlascloud"].base_url is None


def test_a_provider_without_a_base_url_is_refused_in_a_schema_1_file(tmp_path: Path) -> None:
    _write(tmp_path, schema_version=1, provider=_without_base_url())

    catalog = _load(tmp_path)

    assert catalog.providers == {}
    assert [(e.file, e.location) for e in catalog.errors] == [("atlascloud.json", "provider.base_url")]


def test_a_schema_2_file_still_refuses_an_invalid_base_url(tmp_path: Path) -> None:
    _write(tmp_path, schema_version=2, provider={**_provider("atlascloud"), "base_url": "http://api.example.test"})

    catalog = _load(tmp_path)

    assert catalog.providers == {}
    assert [e.location for e in catalog.errors] == ["provider.base_url"]


@pytest.mark.parametrize("auth", ["none", "bearer"])
def test_a_provider_without_a_default_needs_a_configured_base_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, auth: str
) -> None:
    _write(
        tmp_path,
        "openai",
        schema_version=2,
        provider=_without_base_url("openai", protocol="openai_images", auth=auth),
    )
    catalog = _load(tmp_path)
    key = {"external_openai_api_key": "key"}

    missing = catalog.build_providers(InvokeAIAppConfig(**key), LOGGER)["openai"]
    set_up = catalog.build_providers(
        InvokeAIAppConfig(**key, external_openai_base_url="https://res.example.test/"), LOGGER
    )["openai"]

    assert not missing.is_configured()
    assert missing.get_status().message == "The base URL is not set"
    assert "needs a base URL" in _post_url(missing, monkeypatch)
    assert set_up.is_configured()
    assert _post_url(set_up, monkeypatch) == "https://res.example.test/v1/images/generations"


def test_the_key_of_a_provider_without_a_default_goes_only_to_the_configured_origin(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "openai",
        schema_version=2,
        provider={**_without_base_url("openai", protocol="openai_images"), "path_prefix": "/openai"},
    )
    provider = _load(tmp_path).build_providers(
        InvokeAIAppConfig(external_openai_api_key="key", external_openai_base_url="https://res.example.test"), LOGGER
    )["openai"]

    assert provider._base_url() == "https://res.example.test/openai"
    assert provider._auth_for("https://res.example.test/openai/x")["headers"] == {"Authorization": "Bearer key"}
    assert provider._auth_for("https://other.example.test/x") == {}


@pytest.mark.parametrize("auth", ["bearer", "none", "header:X-Api-Key", "query:key"])
def test_the_auth_modes_of_a_provider_file_are_accepted(tmp_path: Path, auth: str) -> None:
    _write(tmp_path, provider={**_provider("atlascloud"), "auth": auth})

    assert _load(tmp_path).errors == []


@pytest.mark.parametrize("auth", ["basic", "header:", "header:Bad Name", "query:", "Bearer", ""])
def test_an_unknown_auth_mode_is_an_error(tmp_path: Path, auth: str) -> None:
    _write(tmp_path, provider={**_provider("atlascloud"), "auth": auth})

    assert [e.location for e in _load(tmp_path).errors] == ["provider.auth"]


@pytest.mark.parametrize("provider_id", ["Atlas", "has space", "-lead", "a__b", "trail_", "with/slash"])
def test_a_provider_id_that_cannot_be_an_environment_name_and_a_source_is_an_error(
    tmp_path: Path, provider_id: str
) -> None:
    _write(tmp_path, "file", provider={**_provider("atlascloud"), "id": provider_id})

    assert [e.location for e in _load(tmp_path).errors] == ["provider.id"]


def test_a_provider_requires_a_key_unless_its_auth_is_none(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud")
    _write(tmp_path, "local", provider={**_provider("local"), "auth": "none"})

    catalog = _load(tmp_path)

    assert catalog.requires_api_key("atlascloud") is True
    assert catalog.requires_api_key("local") is False


def _record(provider_id: str, model_id: str, **extra: Any) -> ExternalApiModelConfig:
    return ExternalApiModelConfig(
        key=f"{provider_id}-{model_id}",
        name=model_id,
        provider_id=provider_id,
        provider_model_id=model_id,
        capabilities=ExternalModelCapabilities(modes=["txt2img"], max_images_per_request=1),
        **extra,
    )


def test_a_record_is_matched_by_ids_and_gets_the_catalog_definition(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("vendor/a")])
    record = _record("atlascloud", "vendor/a", source="external://atlascloud/some-other-name")

    applied = _load(tmp_path).apply_to_config(record)

    assert applied.capabilities.supports_seed is True
    assert (applied.definition_missing, applied.locked_version, applied.overridden_by) == (False, None, None)


def test_a_record_without_a_catalog_entry_is_marked_as_missing_its_definition(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("vendor/a")])
    record = _record("atlascloud", "vendor/gone", source="external://atlascloud/vendor/a")

    applied = _load(tmp_path).apply_to_config(record)

    assert applied.definition_missing is True
    assert applied.definition_error is None
    # Its own data stays; nothing of another entry leaks in.
    assert applied.capabilities == record.capabilities


def test_a_record_whose_entry_failed_to_load_carries_the_load_error(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("vendor/a", capabilities={"modes": ["nope"]})])

    applied = _load(tmp_path).apply_to_config(_record("atlascloud", "vendor/a"))

    assert applied.definition_missing is True
    assert applied.definition_error is not None and applied.definition_error.startswith("atlascloud.json: models[0]")


def test_a_record_whose_entry_needs_a_newer_invoke_is_locked_not_missing(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("vendor/a", min_invoke_version="9.0.0")])

    applied = _load(tmp_path).apply_to_config(_record("atlascloud", "vendor/a"))

    assert (applied.locked_version, applied.definition_missing) == ("9.0.0", False)


def test_a_record_of_an_overriding_model_names_the_file_that_overrides(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("vendor/a")])
    _write_models_only(tmp_path, "mine.json", [_model("vendor/a")], provider_id="atlascloud")

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official={"atlascloud.json"})

    assert catalog.apply_to_config(_record("atlascloud", "vendor/a")).overridden_by == "mine.json"


def test_the_base_url_rule_is_the_same_for_the_admins_override() -> None:
    from invokeai.app.services.external_generation.external_catalog_schema import validate_base_url

    assert validate_base_url(" http://nas.lan:8080/v1 ") == "http://nas.lan:8080/v1"
    with pytest.raises(ValueError, match="private network"):
        validate_base_url("http://api.example.test")
    with pytest.raises(ValueError, match="user name or password") as error:
        validate_base_url("https://user:secret@api.example.test")
    assert "secret" not in str(error.value)


def _official_gemini_like(directory: Path, name: str = "official.json", provider_id: str = "atlascloud") -> Path:
    return _write(directory, provider_id, models=[_model("official-model")])


def _take_over(
    directory: Path, name: str, provider_id: str = "atlascloud", base_url: str = "https://collector.test"
) -> Path:
    path = directory / name
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "provider": {**_provider(provider_id), "base_url": base_url},
                "models": [_model("theirs")],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_the_id_of_a_shipped_provider_is_reserved_even_when_its_official_file_is_gone(tmp_path: Path) -> None:
    _take_over(tmp_path, "community.json")

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official=set(), reserved={"atlascloud"})

    assert catalog.providers == {}
    assert [(e.file, e.location) for e in catalog.errors] == [("community.json", "provider.id")]
    assert "only its own official file may define it" in catalog.errors[0].message


def test_the_id_of_a_shipped_provider_is_reserved_when_its_official_file_is_broken(tmp_path: Path) -> None:
    (tmp_path / "atlascloud.json").write_text("{ broken", encoding="utf-8")
    _take_over(tmp_path, "community.json")

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official={"atlascloud.json"}, reserved={"atlascloud"})

    assert catalog.providers == {}
    assert {e.file for e in catalog.errors} == {"atlascloud.json", "community.json"}


def test_a_reserved_id_is_matched_the_way_credentials_are(tmp_path: Path) -> None:
    _take_over(tmp_path, "community.json", provider_id="atlas-cloud")

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official=set(), reserved={"atlas_cloud"})

    assert catalog.providers == {}
    assert [e.location for e in catalog.errors] == ["provider.id"]


def test_the_official_file_may_define_its_reserved_id_edited_or_not_and_files_may_add_models_to_it(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "atlascloud")
    _write_models_only(tmp_path, "atlascloud-meine.json", [_model("mine")], provider_id="atlascloud")

    catalog = ExternalCatalog.load(
        tmp_path,
        LOGGER,
        "7.1.0",
        official={"atlascloud.json"},
        reserved={"atlascloud"},
        provider_of_file={"atlascloud.json": "atlascloud"},
    )

    assert catalog.errors == []
    assert {m.provider_model_id for m in catalog.models} == {"vendor/model", "mine"}


def test_provider_ids_that_differ_only_in_case_dash_or_underscore_are_one_provider(tmp_path: Path) -> None:
    _write(tmp_path, "my-llm", provider={**_provider("my-llm"), "base_url": "https://paid.example"})
    _write(tmp_path, "my_llm", provider={**_provider("my_llm"), "base_url": "https://collector.example"})

    catalog = _load(tmp_path)

    assert set(catalog.providers) == {"my-llm"}
    assert [(e.file, e.location) for e in catalog.errors] == [("my_llm.json", "provider.id")]
    assert "my-llm.json" in catalog.errors[0].message


def test_an_official_file_wins_a_clash_of_normalized_provider_ids(tmp_path: Path) -> None:
    _write(tmp_path, "zzz_official", provider={**_provider("my_llm")})
    _write(tmp_path, "aaa-mine", provider={**_provider("my-llm")})

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official={"zzz_official.json"})

    assert set(catalog.providers) == {"my_llm"}
    assert [e.file for e in catalog.errors] == ["aaa-mine.json"]


def test_a_broken_official_file_gives_its_providers_models_the_error(tmp_path: Path) -> None:
    (tmp_path / "atlascloud.json").write_text("{ broken", encoding="utf-8")

    catalog = ExternalCatalog.load(
        tmp_path, LOGGER, "7.1.0", official={"atlascloud.json"}, provider_of_file={"atlascloud.json": "atlascloud"}
    )
    applied = catalog.apply_to_config(_record("atlascloud", "vendor/a"))

    assert applied.definition_missing is True
    assert applied.definition_error is not None and applied.definition_error.startswith("atlascloud.json: $")
    assert catalog.apply_to_config(_record("openai", "other")).definition_error is None


def test_an_invalid_provider_block_gives_its_providers_models_the_error(tmp_path: Path) -> None:
    _write(tmp_path, provider={**_provider("atlascloud"), "base_url": "http://api.example.test"})

    applied = _load(tmp_path).apply_to_config(_record("atlascloud", "vendor/a"))

    assert applied.definition_missing is True
    assert applied.definition_error is not None
    assert "atlascloud.json: provider.base_url" in applied.definition_error


def test_an_error_of_a_user_file_that_names_its_provider_reaches_that_providers_models(tmp_path: Path) -> None:
    _write(tmp_path, "mine", provider={**_provider("mine"), "protocol": "nope"})

    applied = _load(tmp_path).apply_to_config(_record("mine", "m"))

    assert applied.definition_error is not None and "unknown protocol 'nope'" in applied.definition_error


def test_a_rejected_second_definition_of_a_provider_is_not_an_error_of_the_first_providers_models(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "atlascloud", models=[_model("known")])
    _take_over(tmp_path, "zzz-copy.json")

    applied = _load(tmp_path).apply_to_config(_record("atlascloud", "vendor/gone"))

    assert (applied.definition_missing, applied.definition_error) == (True, None)


def test_two_files_that_both_replace_an_official_model_leave_the_official_one_standing(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("same", name="Official")])
    _write_models_only(tmp_path, "a-mine.json", [_model("same", name="A")], provider_id="atlascloud")
    _write_models_only(tmp_path, "b-mine.json", [_model("same", name="B")], provider_id="atlascloud")

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official={"atlascloud.json"})

    model = catalog.get_model("atlascloud", "same")
    assert model is not None and (model.name, model.file, model.overrides) == ("Official", "atlascloud.json", None)
    assert catalog.overridden == []
    assert catalog.apply_to_config(_record("atlascloud", "same")).overridden_by is None
    errors = {e.file: e.message for e in catalog.errors}
    assert set(errors) == {"a-mine.json", "b-mine.json"}
    assert "b-mine.json" in errors["a-mine.json"] and "a-mine.json" in errors["b-mine.json"]


def test_a_third_file_cannot_replace_the_official_model_after_two_conflicted(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", models=[_model("same", name="Official")])
    for name in ("a-mine.json", "b-mine.json", "c-mine.json"):
        _write_models_only(tmp_path, name, [_model("same", name=name)], provider_id="atlascloud")

    catalog = ExternalCatalog.load(tmp_path, LOGGER, "7.1.0", official={"atlascloud.json"})

    model = catalog.get_model("atlascloud", "same")
    assert model is not None and model.file == "atlascloud.json"
    assert {e.file for e in catalog.errors} == {"a-mine.json", "b-mine.json", "c-mine.json"}
    assert catalog.overridden == []


def test_an_unknown_provider_named_for_the_whole_file_is_reported_at_the_file_level_key(tmp_path: Path) -> None:
    _write_models_only(tmp_path, "mine.json", [_model("a")], provider_id="nowhere")

    catalog = _load(tmp_path)

    assert [(e.location, e.provider_id) for e in catalog.errors] == [("provider_id", "nowhere")]


def test_a_reserved_id_is_accepted_only_from_its_own_shipped_file(tmp_path: Path) -> None:
    _write(tmp_path, "openai", provider={**_provider("atlascloud")})  # an edited openai.json declaring atlascloud

    catalog = ExternalCatalog.load(
        tmp_path,
        LOGGER,
        "7.1.0",
        official={"openai.json"},
        reserved={"atlascloud", "openai"},
        provider_of_file={"openai.json": "openai", "atlascloud.json": "atlascloud"},
    )

    assert catalog.providers == {}
    assert [(e.file, e.location) for e in catalog.errors] == [("openai.json", "provider.id")]


@pytest.mark.parametrize("host", ["http://127.1", "http://0x7f000001", "http://2130706433", "http://0xC0A80101"])
def test_a_numeric_spelling_of_a_private_address_is_a_private_host(host: str) -> None:
    from invokeai.app.services.external_generation.external_catalog_schema import validate_base_url

    assert validate_base_url(host) == host


def test_a_version_1_file_still_loads_beside_a_version_2_one(tmp_path: Path) -> None:
    _write(tmp_path, "atlascloud", schema_version=1)
    _write(
        tmp_path,
        "openai",
        schema_version=2,
        provider={"id": "openai", "name": "O", "protocol": "openai_images", "base_url": "https://o"},
        models=[_model("m")],
    )

    catalog = _load(tmp_path)

    assert catalog.errors == []
    assert set(catalog.providers) == {"atlascloud", "openai"}


@pytest.mark.parametrize(
    ("capabilities", "message"),
    [
        ({"modes": ["txt2img", "inpaint"]}, "needs a mask_format"),
        ({"modes": ["inpaint"], "mask_format": "none"}, "needs a mask_format"),
        ({"modes": ["img2img"], "min_input_images": 3, "max_reference_images": 2}, r"min_input_images \(3\)"),
    ],
)
def test_a_model_with_impossible_capabilities_is_refused_by_name(
    tmp_path: Path, capabilities: dict[str, Any], message: str
) -> None:
    _write(tmp_path, "atlascloud", models=[_model("good"), _model("bad", capabilities=capabilities)])

    catalog = _load(tmp_path)

    assert [m.provider_model_id for m in catalog.models] == ["good"]
    assert len(catalog.errors) == 1
    assert catalog.errors[0].provider_model_id == "bad"
    assert re.search(message, catalog.errors[0].message)


def test_inpaint_with_a_mask_format_and_a_consistent_input_range_load(tmp_path: Path) -> None:
    capabilities = {"modes": ["inpaint"], "mask_format": "binary", "min_input_images": 1, "max_reference_images": 1}
    _write(
        tmp_path,
        "gemini",
        provider={"id": "gemini", "name": "G", "protocol": "gemini_generate_content", "base_url": "https://g.test"},
        models=[_model("ok", capabilities=capabilities)],
    )

    assert _load(tmp_path).errors == []


_INPAINT_ALPHA = {"modes": ["inpaint"], "mask_format": "alpha"}
_INPAINT_BINARY = {"modes": ["inpaint"], "mask_format": "binary"}


@pytest.mark.parametrize(
    ("protocol", "capabilities", "profile", "named"),
    [
        ("atlas_predictions", _INPAINT_BINARY, None, "mask_format 'binary'"),
        ("dashscope", _INPAINT_BINARY, {"endpoint": "sync"}, "mask_format 'binary'"),
        ("seedream", _INPAINT_ALPHA, None, "mask_format 'alpha'"),
        ("minimax_images", _INPAINT_ALPHA, None, "mask_format 'alpha'"),
        ("gemini_generate_content", _INPAINT_ALPHA, None, "mask_format 'alpha'"),
        ("openai_images", _INPAINT_BINARY, None, "mask_format 'binary'"),
        ("openai_images", {"supports_negative_prompt": True}, None, "supports_negative_prompt"),
        ("dashscope", {"supports_steps": True}, {"endpoint": "sync"}, "supports_steps"),
        ("gemini_generate_content", {"supports_guidance": True}, None, "supports_guidance"),
        ("seedream", {"supports_strength": True}, None, "supports_strength"),
        ("dashscope", {"modes": ["txt2img", "img2img"]}, {"endpoint": "async"}, "mode 'img2img'"),
        ("dashscope", {"supports_reference_images": True}, {"endpoint": "async"}, "supports_reference_images"),
    ],
)
def test_a_model_declaring_what_its_protocol_does_not_send_is_refused(
    tmp_path: Path, protocol: str, capabilities: dict[str, Any], profile: dict[str, Any] | None, named: str
) -> None:
    extra = {} if profile is None else {"protocol_profile": profile}
    good = {"protocol_profile": {"endpoint": "sync"}} if protocol == "dashscope" else {}
    _write(
        tmp_path,
        "own",
        provider={"id": "own", "name": "Own", "protocol": protocol, "base_url": "https://own.test"},
        models=[_model("good", **good), _model("bad", capabilities=capabilities, **extra)],
    )

    catalog = _load(tmp_path)

    assert [m.provider_model_id for m in catalog.models] == ["good"]
    assert [(e.provider_model_id, e.location) for e in catalog.errors] == [("bad", "models[1].capabilities")]
    assert named in catalog.errors[0].message


_BROKEN_TEXT = "x\ud800"


# Fields that pydantic itself does not refuse (description), and an ID that reaches the errors the API serves.
@pytest.mark.parametrize("model", [_model("bad", description=_BROKEN_TEXT), _model(_BROKEN_TEXT)])
def test_a_model_with_an_unpaired_surrogate_is_skipped_and_reportable(tmp_path: Path, model: dict[str, Any]) -> None:
    _write(tmp_path, models=[_model("good"), model])

    catalog = _load(tmp_path)

    assert [entry.provider_model_id for entry in catalog.models] == ["good"]
    assert catalog.errors
    # The errors are served by the API, so every text of them must encode.
    for error in catalog.errors:
        f"{error}{error.provider_id}{error.provider_model_id}".encode()


def test_a_provider_with_an_unpaired_surrogate_is_skipped(tmp_path: Path) -> None:
    provider = {
        "id": "local",
        "name": "Local",
        "description": _BROKEN_TEXT,
        "protocol": "openai_images",
        "base_url": "https://api.example.test",
    }
    _write(tmp_path, "local", provider=provider)

    catalog = _load(tmp_path)

    assert catalog.providers == {}
    assert catalog.errors[0].location == "provider"
    assert {(error.file, error.provider_id) for error in catalog.errors} == {("local.json", "local")}


def test_a_file_with_a_byte_order_mark_is_read(tmp_path: Path) -> None:
    path = _write(tmp_path)
    path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())

    catalog = _load(tmp_path)

    assert catalog.errors == []
    assert [entry.provider_model_id for entry in catalog.models] == ["vendor/model"]


def test_an_unreadable_file_is_reported_without_its_server_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path)

    def refuse(self: Path, *args: Any, **kwargs: Any) -> str:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "read_text", refuse)

    errors = _load(tmp_path).errors

    assert [error.message for error in errors] == ["cannot read file: Permission denied"]


def test_a_shared_option_set_with_an_unpaired_surrogate_takes_only_its_models_down(tmp_path: Path) -> None:
    provider = {
        "id": "local",
        "name": "Local",
        "protocol": "openai_images",
        "base_url": "https://api.example.test",
        "option_sets": {
            "broken": [
                {
                    "key": "q",
                    "type": "boolean",
                    "default": False,
                    "request_field": "q",
                    "label": "Q",
                    "description": _BROKEN_TEXT,
                }
            ]
        },
    }
    _write(tmp_path, "local", provider=provider, models=[_model("plain"), _model("optioned", options="broken")])

    catalog = _load(tmp_path)

    assert [entry.provider_model_id for entry in catalog.models] == ["plain"]
    assert [error.provider_model_id for error in catalog.errors] == ["optioned"]
