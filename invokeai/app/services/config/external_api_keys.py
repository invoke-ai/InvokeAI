"""The file format and environment patterns of external provider credentials.

`api_keys.yaml` holds one entry per provider:

    external_providers:
      gemini: {api_key: "...", base_url: null}

The top-level fields `external_<provider>_api_key` and `external_<provider>_base_url` of earlier releases are still
read. This module only parses and serializes; resolving a provider's credentials and writing them back is owned by
`invokeai.app.services.external_generation.credentials`. It imports nothing of the app config, which imports it.
"""

import locale
import logging
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

# The providers that had credential fields before provider files, one pair each. Providers added since have none.
LEGACY_PROVIDER_IDS = ("alibabacloud", "atlascloud", "gemini", "minimax", "openai", "seedream")
LEGACY_CONFIG_FIELDS = tuple(f"external_{p}_{kind}" for p in LEGACY_PROVIDER_IDS for kind in ("api_key", "base_url"))
_ENV_PATTERN = re.compile(
    r"^INVOKEAI_EXTERNAL_PROVIDERS__(?P<provider>.+?)__(?P<kind>API_KEY|BASE_URL)$", re.IGNORECASE
)


class ExternalProviderCredentials(BaseModel):
    """What an admin configured for one provider."""

    api_key: str | None = Field(default=None, repr=False, description="API key of the provider")
    base_url: str | None = Field(default=None, description="Base URL that replaces the provider's default")

    def is_empty(self) -> bool:
        return self.api_key is None and self.base_url is None


def normalize_provider_id(provider_id: str) -> str:
    """The spelling under which credentials are compared: environment variables cannot carry `-` or lower case."""
    return provider_id.lower().replace("-", "_")


def legacy_field(provider_id: str, kind: str) -> str | None:
    """The earlier-release config field of a provider's `api_key` or `base_url`, when it has one."""
    name = f"external_{normalize_provider_id(provider_id)}_{kind}"
    return name if name in LEGACY_CONFIG_FIELDS else None


@dataclass
class ApiKeysFile:
    """What an `api_keys.yaml` holds, in either format."""

    providers: dict[str, ExternalProviderCredentials] = field(default_factory=dict)
    legacy: dict[str, str] = field(default_factory=dict)

    def credentials(self, provider_id: str) -> ExternalProviderCredentials:
        """The provider's credentials: its entry of the new format, completed from the earlier-release fields."""
        wanted = normalize_provider_id(provider_id)
        entry = next(
            (value for key, value in self.providers.items() if normalize_provider_id(key) == wanted),
            ExternalProviderCredentials(),
        )
        return ExternalProviderCredentials(
            api_key=entry.api_key or self.legacy.get(legacy_field(provider_id, "api_key") or ""),
            base_url=entry.base_url or self.legacy.get(legacy_field(provider_id, "base_url") or ""),
        )


def _string(value: Any, path: Path, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise RuntimeError(f"Failed to load api keys file {path}: value for '{name}' must be a string")
    return value.strip() or None


def read_api_keys_file(path: Path) -> ApiKeysFile:
    """Parse `api_keys.yaml`. A missing file is empty; a malformed one raises `RuntimeError`."""
    if not path.exists():
        return ApiKeysFile()
    with open(path, "rt", encoding=locale.getpreferredencoding()) as file:
        loaded: Any = yaml.safe_load(file)
    if loaded is None:
        return ApiKeysFile()
    if not isinstance(loaded, dict):
        raise RuntimeError(f"Failed to load api keys file {path}: expected a mapping")

    result = ApiKeysFile()
    declared = loaded.get("external_providers")
    if declared is not None:
        if not isinstance(declared, dict):
            raise RuntimeError(f"Failed to load api keys file {path}: 'external_providers' must be a mapping")
        for provider_id, entry in declared.items():
            if entry is None:
                # `gemini:` with nothing under it holds no credential, so skipping it loses nothing.
                logger.warning("Ignoring the empty entry 'external_providers.%s' of %s", provider_id, path)
                continue
            if not isinstance(entry, dict):
                raise RuntimeError(
                    f"Failed to load api keys file {path}: 'external_providers.{provider_id}' must be a mapping"
                )
            credentials = ExternalProviderCredentials(
                api_key=_string(entry.get("api_key"), path, f"external_providers.{provider_id}.api_key"),
                base_url=_string(entry.get("base_url"), path, f"external_providers.{provider_id}.base_url"),
            )
            if not credentials.is_empty():
                result.providers[str(provider_id)] = credentials
    for name in LEGACY_CONFIG_FIELDS:
        value = _string(loaded.get(name), path, name)
        if value is not None:
            result.legacy[name] = value
    return result


def dump_api_keys_file(providers: Mapping[str, ExternalProviderCredentials]) -> str:
    """The new-format file content for the providers that have a credential."""
    return yaml.safe_dump(
        {
            "external_providers": {
                provider_id: {"api_key": credentials.api_key, "base_url": credentials.base_url}
                for provider_id, credentials in providers.items()
                if not credentials.is_empty()
            }
        },
        sort_keys=False,
    )


def read_env_credentials(environ: Mapping[str, str] | None = None) -> dict[str, ExternalProviderCredentials]:
    """The credentials of `INVOKEAI_EXTERNAL_PROVIDERS__<ID>__API_KEY` and `__BASE_URL`, by normalized provider ID.

    The pattern is parsed here rather than through a nested delimiter on the whole app config, which would change
    how every other setting is read from the environment.
    """
    values: dict[str, dict[str, str]] = {}
    for name, value in (os.environ if environ is None else environ).items():
        match = _ENV_PATTERN.match(name)
        if match is None or not value.strip():
            continue
        values.setdefault(normalize_provider_id(match["provider"]), {})[match["kind"].lower()] = value.strip()
    return {provider_id: ExternalProviderCredentials(**entry) for provider_id, entry in values.items()}
