import errno
import os
import re
import traceback
from argparse import Namespace
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import yaml

from invokeai.app.services.config.config_default import InvokeAIAppConfig, get_config
from invokeai.app.services.config.external_api_keys import ExternalProviderCredentials, read_env_credentials
from invokeai.app.services.external_generation import credentials
from invokeai.app.services.external_generation.credentials import UNCHANGED, get_credentials, save_credentials
from invokeai.frontend.cli.arg_parser import InvokeAIArgs

ConfigLoader = Callable[..., InvokeAIAppConfig]


@pytest.fixture
def load_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[ConfigLoader]:
    """`get_config()` as the app runs it, for a root holding the given files and an environment with the given
    variables."""
    root = tmp_path / "root"
    root.mkdir()
    for name in [name for name in os.environ if name.upper().startswith("INVOKEAI_EXTERNAL")]:
        monkeypatch.delenv(name)

    def load(
        *, invokeai_yaml: dict | None = None, api_keys_yaml: dict | None = None, env: dict[str, str] | None = None
    ) -> InvokeAIAppConfig:
        if invokeai_yaml is not None:
            (root / "invokeai.yaml").write_text(
                yaml.safe_dump({"schema_version": "4.0.2", "multiuser": True, **invokeai_yaml}), encoding="utf-8"
            )
        if api_keys_yaml is not None:
            (root / "api_keys.yaml").write_text(yaml.safe_dump(api_keys_yaml), encoding="utf-8")
        for name, value in (env or {}).items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(InvokeAIArgs, "args", Namespace(root=str(root), config_file=None))
        monkeypatch.setattr(InvokeAIArgs, "did_parse", True)
        get_config.cache_clear()
        return get_config()

    yield load
    get_config.cache_clear()


# The layers of a provider's key, highest first.
_LAYERS = ["env-new", "env-old", "file-new", "file-old", "yaml"]


def _layer_inputs(present: list[str]) -> dict:
    inputs: dict = {"env": {}}
    if "env-new" in present:
        inputs["env"]["INVOKEAI_EXTERNAL_PROVIDERS__GEMINI__API_KEY"] = "env-new"
    if "env-old" in present:
        inputs["env"]["INVOKEAI_EXTERNAL_GEMINI_API_KEY"] = "env-old"
    if "file-new" in present:
        inputs["api_keys_yaml"] = {"external_providers": {"gemini": {"api_key": "file-new"}}}
    if "file-old" in present:
        inputs["api_keys_yaml"] = {**inputs.get("api_keys_yaml", {}), "external_gemini_api_key": "file-old"}
    if "yaml" in present:
        inputs["invokeai_yaml"] = {"external_gemini_api_key": "yaml"}
    return inputs


@pytest.mark.parametrize("skipped", range(len(_LAYERS)))
def test_the_key_comes_from_the_highest_layer_that_has_one(load_config: ConfigLoader, skipped: int) -> None:
    present = _LAYERS[skipped:]

    config = load_config(**_layer_inputs(present))

    assert get_credentials(config, "gemini").api_key == present[0]


def test_the_base_url_follows_the_same_precedence(load_config: ConfigLoader) -> None:
    config = load_config(
        api_keys_yaml={
            "external_providers": {"gemini": {"base_url": "https://file-new.test"}},
            "external_gemini_base_url": "https://file-old.test",
        },
        env={"INVOKEAI_EXTERNAL_GEMINI_BASE_URL": "https://env-old.test"},
    )
    assert get_credentials(config, "gemini").base_url == "https://env-old.test"

    config = load_config(
        env={
            "INVOKEAI_EXTERNAL_GEMINI_BASE_URL": "https://env-old.test",
            "INVOKEAI_EXTERNAL_PROVIDERS__GEMINI__BASE_URL": "https://env-new.test",
        }
    )
    assert get_credentials(config, "gemini").base_url == "https://env-new.test"


def test_a_key_and_a_base_url_come_from_different_layers_independently(load_config: ConfigLoader) -> None:
    config = load_config(
        api_keys_yaml={"external_providers": {"gemini": {"api_key": "from-file"}}},
        env={"INVOKEAI_EXTERNAL_PROVIDERS__GEMINI__BASE_URL": "https://env.test"},
    )

    assert get_credentials(config, "gemini") == ExternalProviderCredentials(
        api_key="from-file", base_url="https://env.test"
    )


def test_a_provider_the_old_fields_never_knew_is_configured_in_the_new_format(load_config: ConfigLoader) -> None:
    config = load_config(
        api_keys_yaml={"external_providers": {"my-provider": {"api_key": "k"}}},
        env={"INVOKEAI_EXTERNAL_PROVIDERS__OTHER_ONE__API_KEY": "e"},
    )

    assert get_credentials(config, "my-provider").api_key == "k"
    assert get_credentials(config, "other-one").api_key == "e"
    assert get_credentials(config, "nobody").api_key is None


def test_environment_names_match_provider_ids_whatever_their_case_and_separator() -> None:
    credentials = read_env_credentials(
        {
            "INVOKEAI_EXTERNAL_PROVIDERS__My_Provider__API_KEY": "key",
            "invokeai_external_providers__my_provider__base_url": "https://x.test",
            "INVOKEAI_EXTERNAL_PROVIDERS__EMPTY__API_KEY": "  ",
            "INVOKEAI_EXTERNAL_PROVIDERS__NOPE__TOKEN": "x",
            "OTHER": "x",
        }
    )

    assert credentials == {"my_provider": ExternalProviderCredentials(api_key="key", base_url="https://x.test")}


def test_loading_leaves_an_old_format_file_as_it_is(load_config: ConfigLoader, tmp_path: Path) -> None:
    old = {"external_openai_api_key": "sk-old", "external_openai_base_url": "https://proxy.test"}

    config = load_config(api_keys_yaml=old)

    assert get_credentials(config, "openai") == ExternalProviderCredentials(
        api_key="sk-old", base_url="https://proxy.test"
    )
    assert yaml.safe_load((tmp_path / "root" / "api_keys.yaml").read_text()) == old


def test_the_first_save_rewrites_the_file_in_the_new_format_and_moves_the_old_fields(
    load_config: ConfigLoader, tmp_path: Path
) -> None:
    root = tmp_path / "root"
    config = load_config(
        invokeai_yaml={"external_seedream_api_key": "from-yaml", "port": 9191},
        api_keys_yaml={"external_openai_api_key": "sk-old", "external_openai_base_url": "https://proxy.test"},
    )

    save_credentials(config, "gemini", api_key="g-key")

    assert yaml.safe_load((root / "api_keys.yaml").read_text()) == {
        "external_providers": {
            "openai": {"api_key": "sk-old", "base_url": "https://proxy.test"},
            "seedream": {"api_key": "from-yaml", "base_url": None},
            "gemini": {"api_key": "g-key", "base_url": None},
        }
    }
    saved_yaml = yaml.safe_load((root / "invokeai.yaml").read_text())
    assert "external_seedream_api_key" not in saved_yaml and saved_yaml["port"] == 9191
    assert get_credentials(config, "gemini").api_key == "g-key"
    assert get_credentials(config, "openai").api_key == "sk-old"


def test_a_save_changes_only_what_it_is_given(load_config: ConfigLoader, tmp_path: Path) -> None:
    config = load_config(
        api_keys_yaml={"external_providers": {"gemini": {"api_key": "k", "base_url": "https://one.test"}}}
    )

    save_credentials(config, "gemini", base_url="https://two.test")
    assert get_credentials(config, "gemini") == ExternalProviderCredentials(api_key="k", base_url="https://two.test")

    save_credentials(config, "gemini", api_key=UNCHANGED, base_url=None)
    assert get_credentials(config, "gemini") == ExternalProviderCredentials(api_key="k")
    assert yaml.safe_load((tmp_path / "root" / "api_keys.yaml").read_text()) == {
        "external_providers": {"gemini": {"api_key": "k", "base_url": None}}
    }


def test_removing_the_last_credential_removes_the_file(load_config: ConfigLoader, tmp_path: Path) -> None:
    config = load_config(api_keys_yaml={"external_providers": {"gemini": {"api_key": "k"}}})

    save_credentials(config, "gemini", api_key=None)

    assert not (tmp_path / "root" / "api_keys.yaml").exists()
    assert get_credentials(config, "gemini").api_key is None


def test_a_key_that_comes_from_the_environment_is_never_written_to_the_file(
    load_config: ConfigLoader, tmp_path: Path
) -> None:
    config = load_config(env={"INVOKEAI_EXTERNAL_PROVIDERS__GEMINI__API_KEY": "env-secret"})

    save_credentials(config, "openai", api_key="sk-new")

    text = (tmp_path / "root" / "api_keys.yaml").read_text()
    assert "env-secret" not in text and "sk-new" in text
    assert get_credentials(config, "gemini").api_key == "env-secret"


def test_saving_for_a_provider_the_file_spells_differently_keeps_its_spelling(
    load_config: ConfigLoader, tmp_path: Path
) -> None:
    config = load_config(api_keys_yaml={"external_providers": {"My-Provider": {"api_key": "old"}}})

    save_credentials(config, "my-provider", api_key="new")

    assert yaml.safe_load((tmp_path / "root" / "api_keys.yaml").read_text()) == {
        "external_providers": {"My-Provider": {"api_key": "new", "base_url": None}}
    }


def test_a_key_that_is_not_text_is_refused_when_loading(load_config: ConfigLoader) -> None:
    with pytest.raises(RuntimeError, match="must be a string"):
        load_config(api_keys_yaml={"external_providers": {"gemini": {"api_key": 5}}})


def test_the_key_is_not_in_the_repr_of_its_credentials() -> None:
    assert "secret" not in repr(ExternalProviderCredentials(api_key="secret"))


def test_an_external_providers_entry_in_invokeai_yaml_is_the_lowest_layer_and_moves_on_the_first_save(
    load_config: ConfigLoader, tmp_path: Path
) -> None:
    config = load_config(
        invokeai_yaml={
            "external_providers": {"gemini": {"api_key": "from-yaml"}, "openai": {"api_key": "yaml-openai"}}
        },
        api_keys_yaml={"external_providers": {"gemini": {"api_key": "from-file"}}},
    )

    assert get_credentials(config, "gemini").api_key == "from-file"
    assert get_credentials(config, "openai").api_key == "yaml-openai"

    save_credentials(config, "seedream", api_key="s")

    assert yaml.safe_load((tmp_path / "root" / "api_keys.yaml").read_text())["external_providers"] == {
        "gemini": {"api_key": "from-file", "base_url": None},
        "openai": {"api_key": "yaml-openai", "base_url": None},
        "seedream": {"api_key": "s", "base_url": None},
    }
    assert "external_providers" not in (tmp_path / "root" / "invokeai.yaml").read_text()


# Every credential setting of earlier releases, read from the config model itself: a setting that is added there and
# not migrated fails the tests below.
_EARLIER_FIELDS = sorted(
    name for name in InvokeAIAppConfig.model_fields if re.fullmatch(r"external_.+_(api_key|base_url)", name)
)


@pytest.mark.parametrize("file", ["api_keys_yaml", "invokeai_yaml"])
def test_every_earlier_credential_setting_survives_the_first_save(load_config: ConfigLoader, file: str) -> None:
    old = {name: f"https://{name.replace('_', '-')}.test" for name in _EARLIER_FIELDS}
    config = load_config(**{file: old})

    save_credentials(config, "a-provider-of-my-own", api_key="new")

    reloaded = load_config()
    migrated = {}
    for name in _EARLIER_FIELDS:
        provider, kind = re.fullmatch(r"external_(.+)_(api_key|base_url)", name).groups()
        migrated[name] = getattr(get_credentials(reloaded, provider), kind)
    assert migrated == old


@pytest.mark.parametrize("source", ["api_keys_yaml", "invokeai_yaml", "env"])
def test_a_minimax_key_and_base_url_of_an_earlier_release_are_read_and_survive_a_save(
    load_config: ConfigLoader, source: str
) -> None:
    old = {"external_minimax_api_key": "mm", "external_minimax_base_url": "https://minimax.test"}
    values = {
        "env": {f"INVOKEAI_{name.upper()}": value for name, value in old.items()},
        "api_keys_yaml": old,
        "invokeai_yaml": old,
    }
    expected = ExternalProviderCredentials(api_key="mm", base_url="https://minimax.test")

    config = load_config(**{source: values[source]})

    assert get_credentials(config, "minimax") == expected
    # Settled with the other providers, not only reachable through the earlier fields.
    assert config.external_providers["minimax"] == expected

    save_credentials(config, "gemini", api_key="g")

    assert get_credentials(load_config(), "minimax") == expected


def test_keys_in_the_earlier_fields_are_settled_into_external_providers(load_config: ConfigLoader) -> None:
    config = load_config(api_keys_yaml={"external_gemini_api_key": "g", "external_openai_api_key": "o"})

    assert {provider: entry.api_key for provider, entry in config.external_providers.items()} == {
        "gemini": "g",
        "openai": "o",
    }


_FAKE_KEY = "sk-FAKE0123456789"
# Named, so that the source lines of a traceback do not show the digits.
_FAKE_NUMBER = 8675309
_MALFORMED = [
    {"external_providers": {"gemini": _FAKE_KEY}},
    {"external_providers": _FAKE_KEY},
    {"external_providers": {"gemini": {"api_key": [_FAKE_KEY]}}},
    {"external_gemini_api_key": [_FAKE_KEY]},
    # A mistyped setting name, which the config refuses as unknown.
    {"external_gemni_api_key": _FAKE_KEY},
]


def _everything_reported(raised: pytest.ExceptionInfo[BaseException], caplog: pytest.LogCaptureFixture) -> str:
    """The message, the traceback with its causes, and the log."""
    return "".join(traceback.format_exception(raised.value)) + caplog.text


@pytest.mark.parametrize("settings", _MALFORMED)
def test_a_malformed_credential_in_invokeai_yaml_is_not_repeated_in_the_error(
    load_config: ConfigLoader, caplog: pytest.LogCaptureFixture, settings: dict
) -> None:
    with pytest.raises(RuntimeError, match="Failed to load") as raised:
        load_config(invokeai_yaml=settings)

    assert "external_" in str(raised.value)
    assert _FAKE_KEY not in _everything_reported(raised, caplog)


def test_a_numeric_key_is_not_repeated_in_the_error(
    load_config: ConfigLoader, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(RuntimeError) as raised:
        load_config(invokeai_yaml={"external_providers": {"gemini": {"api_key": _FAKE_NUMBER}}})

    assert str(_FAKE_NUMBER) not in _everything_reported(raised, caplog)


@pytest.mark.parametrize(
    "value",
    [
        f'{{"gemini": "{_FAKE_KEY}"}}',
        f'"{_FAKE_KEY}"',
        f'{{"gemini": {{"api_key": ["{_FAKE_KEY}"]}}}}',
        f"{{not json {_FAKE_KEY}",
    ],
)
def test_a_malformed_credential_in_the_environment_is_not_repeated_in_the_error(
    load_config: ConfigLoader, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    with pytest.raises(ValueError) as raised:
        load_config(env={"INVOKEAI_EXTERNAL_PROVIDERS": value})

    assert "external_providers" in str(raised.value)
    assert _FAKE_KEY not in _everything_reported(raised, caplog)


@pytest.mark.parametrize("file", ["api_keys_yaml", "invokeai_yaml"])
def test_a_provider_entry_with_nothing_under_it_is_ignored(load_config: ConfigLoader, file: str) -> None:
    config = load_config(**{file: {"external_providers": {"gemini": None, "openai": {"api_key": "k"}}}})

    assert get_credentials(config, "gemini").is_empty()
    assert get_credentials(config, "openai").api_key == "k"


def test_an_external_providers_setting_with_nothing_under_it_does_not_stop_startup(load_config: ConfigLoader) -> None:
    assert load_config(invokeai_yaml={"external_providers": None}).external_providers == {}


def _behave_like_a_mount_point(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    """Linux refuses to rename over, or unlink, a file that is a mount point (a Docker bind mount of the file)."""
    replace, unlink = os.replace, Path.unlink

    def busy_replace(source: str, target: str) -> None:
        if Path(target) == path:
            raise OSError(errno.EBUSY, "Device or resource busy")
        replace(source, target)

    def busy_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == path:
            raise OSError(errno.EBUSY, "Device or resource busy")
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(os, "replace", busy_replace)
    monkeypatch.setattr(Path, "unlink", busy_unlink)


def test_a_bind_mounted_keys_file_is_written_in_place(
    load_config: ConfigLoader, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(api_keys_yaml={"external_providers": {"gemini": {"api_key": "old"}}})
    path = config.api_keys_file_path
    _behave_like_a_mount_point(monkeypatch, path)

    save_credentials(config, "gemini", api_key="new")

    assert yaml.safe_load(path.read_text())["external_providers"]["gemini"]["api_key"] == "new"
    assert list(path.parent.glob("*.tmp")) == []

    save_credentials(config, "gemini", api_key=None)

    assert path.read_text() == ""
    assert get_credentials(load_config(), "gemini").api_key is None


def test_a_failed_write_to_a_bind_mounted_keys_file_keeps_the_complete_copy(
    load_config: ConfigLoader, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = load_config(api_keys_yaml={"external_providers": {"gemini": {"api_key": "old"}}})
    path = config.api_keys_file_path
    _behave_like_a_mount_point(monkeypatch, path)

    def disk_full(target: Path, content: str) -> None:
        target.write_text("")  # truncated before the write failed
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(credentials, "_write_in_place", disk_full)

    with pytest.raises(OSError) as raised:
        save_credentials(config, "openai", api_key="new")

    [kept] = path.parent.glob("*.tmp")
    assert str(kept) in str(raised.value)
    assert yaml.safe_load(kept.read_text())["external_providers"] == {
        "gemini": {"api_key": "old", "base_url": None},
        "openai": {"api_key": "new", "base_url": None},
    }
