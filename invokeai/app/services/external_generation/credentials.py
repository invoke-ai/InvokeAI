"""The API keys and base-URL overrides of external providers: who resolves them and who writes them.

Protocols, routes and startup ask this module by provider ID. Reading takes what the app config settled at startup
(see `apply_external_credentials` in the config module for the order of precedence). Writing rewrites `api_keys.yaml`
whole, in the current format: the first save moves the earlier-release fields of that file and of `invokeai.yaml` into
it. The whole read-modify-write runs under one lock, shared with the other writers of `invokeai.yaml`.
"""

from __future__ import annotations

import errno
import locale
import os
import tempfile
from pathlib import Path
from threading import Lock

from invokeai.app.services.config.config_default import (
    DefaultInvokeAIAppConfig,
    InvokeAIAppConfig,
    load_and_migrate_config,
)
from invokeai.app.services.config.external_api_keys import (
    LEGACY_CONFIG_FIELDS,
    ExternalProviderCredentials,
    dump_api_keys_file,
    legacy_field,
    normalize_provider_id,
    read_api_keys_file,
)
from invokeai.app.services.external_generation.external_catalog_schema import validate_base_url

# Held by everything that rewrites `invokeai.yaml` or `api_keys.yaml`.
CONFIG_FILES_LOCK = Lock()


class _Unchanged:
    """The default of a save argument that is left as it is (None means: remove)."""


UNCHANGED = _Unchanged()


def get_credentials(config: InvokeAIAppConfig, provider_id: str) -> ExternalProviderCredentials:
    """The provider's API key and base-url override: the settled `external_providers` entry, completed from the
    earlier-release fields (which are all there is for a config that was not loaded from files)."""
    settled = config.external_providers.get(normalize_provider_id(provider_id)) or ExternalProviderCredentials()
    old_key, old_url = legacy_field(provider_id, "api_key"), legacy_field(provider_id, "base_url")
    return ExternalProviderCredentials(
        api_key=settled.api_key or (getattr(config, old_key) if old_key else None) or None,
        base_url=settled.base_url or (getattr(config, old_url) if old_url else None) or None,
    )


def base_url_problem(config: InvokeAIAppConfig, provider_id: str) -> str | None:
    """Why the provider's configured base URL may not be used, or None when it has none or it is fine. A value from the
    environment or a file can break the rule that the settings route enforces. The reason never repeats the URL, which
    may carry credentials."""
    configured = get_credentials(config, provider_id).base_url
    if not configured:
        return None
    try:
        validate_base_url(configured)
    except ValueError as exc:
        return str(exc)
    return None


def save_credentials(
    config: InvokeAIAppConfig,
    provider_id: str,
    *,
    api_key: str | None | _Unchanged = UNCHANGED,
    base_url: str | None | _Unchanged = UNCHANGED,
) -> None:
    """Set (a string) or remove (None) a provider's key and base-url override, in `api_keys.yaml` and in `config`.

    Values from the environment are never written to the file; the running config takes the new value regardless.
    """
    with CONFIG_FILES_LOCK:
        api_keys_path = config.api_keys_file_path
        file = read_api_keys_file(api_keys_path)
        # By normalized provider ID; `spelling` keeps how the file writes each one.
        spelling = {normalize_provider_id(key): key for key in file.providers}
        entries = {normalize_provider_id(key): value for key, value in file.providers.items()}
        for name, value in file.legacy.items():
            _fill(entries, name, value)

        config_path = config.config_file_path
        file_config = load_and_migrate_config(config_path) if config_path.exists() else DefaultInvokeAIAppConfig()
        yaml_legacy = {
            name: value.strip()
            for name in LEGACY_CONFIG_FIELDS
            if isinstance(value := getattr(file_config, name, None), str) and value.strip()
        }
        for name, value in yaml_legacy.items():
            _fill(entries, name, value)
        for provider, credentials in file_config.external_providers.items():
            current = entries.get(normalize_provider_id(provider)) or ExternalProviderCredentials()
            entries[normalize_provider_id(provider)] = ExternalProviderCredentials(
                api_key=current.api_key or credentials.api_key, base_url=current.base_url or credentials.base_url
            )
            spelling.setdefault(normalize_provider_id(provider), provider)

        key = normalize_provider_id(provider_id)
        spelling[key] = spelling.get(key, provider_id)
        updates = {
            name: (value or None)
            for name, value in (("api_key", api_key), ("base_url", base_url))
            if not isinstance(value, _Unchanged)
        }
        entries[key] = (entries.get(key) or ExternalProviderCredentials()).model_copy(update=updates)

        _write_api_keys_file(
            api_keys_path, {spelling.get(name, name): value for name, value in entries.items() if not value.is_empty()}
        )

        if yaml_legacy or file_config.external_providers:
            for name in LEGACY_CONFIG_FIELDS:
                setattr(file_config, name, None)
            file_config.external_providers = {}
            type(file_config).model_validate(file_config.model_dump(exclude_unset=True, exclude_none=True)).write_file(
                config_path, as_example=False
            )

        settled = {**config.external_providers}
        settled[key] = (settled.get(key) or ExternalProviderCredentials()).model_copy(update=updates)
        if settled[key].is_empty():
            del settled[key]
        config.external_providers = settled
        for kind, value in updates.items():
            if old_field := legacy_field(provider_id, kind):
                setattr(config, old_field, value)


def _fill(entries: dict[str, ExternalProviderCredentials], legacy_name: str, value: str) -> None:
    """Move an earlier-release field's value into its provider's entry, unless the entry has one already."""
    kind = "api_key" if legacy_name.endswith("_api_key") else "base_url"
    provider = legacy_name.removeprefix("external_").removesuffix(f"_{kind}")
    entry = entries.get(provider) or ExternalProviderCredentials()
    if getattr(entry, kind) is None:
        entries[provider] = entry.model_copy(update={kind: value})


def _write_api_keys_file(path: Path, providers: dict[str, ExternalProviderCredentials]) -> None:
    """Replace the file with the providers' credentials; remove it when there are none.

    A file that is itself a mount point (a Docker bind mount of `api_keys.yaml`) can be neither replaced nor removed
    (`EBUSY`): it is written in place, and left empty when there are no credentials.
    """
    if not providers:
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            if exc.errno != errno.EBUSY:
                raise
            _write_in_place(path, "")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    keep_temp = False
    try:
        with os.fdopen(handle, "w", encoding=locale.getpreferredencoding()) as temp:
            temp.write(dump_api_keys_file(providers))
            temp.flush()
            os.fsync(temp.fileno())
        try:
            os.replace(temp_name, path)
        except OSError as exc:
            if exc.errno != errno.EBUSY:
                raise
            try:
                _write_in_place(path, dump_api_keys_file(providers))
            except OSError as write_error:
                # The file may be truncated now, so the complete copy is all that is left of the keys.
                keep_temp = True
                raise OSError(
                    write_error.errno,
                    f"{write_error.strerror}; {path.name} may be incomplete, its full content is in {temp_name}",
                ) from write_error
            Path(temp_name).unlink(missing_ok=True)
    except BaseException:
        if not keep_temp:
            Path(temp_name).unlink(missing_ok=True)
        raise


def _write_in_place(path: Path, content: str) -> None:
    with open(path, "w", encoding=locale.getpreferredencoding()) as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())
