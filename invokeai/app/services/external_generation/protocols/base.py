from __future__ import annotations

from logging import Logger
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_catalog_schema import CatalogProvider
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.external_generation_common import ExternalGenerationRequest


class ExternalProtocolProfile(BaseModel):
    """Per-model settings of one protocol; the catalog stores them as `protocol_profile`."""

    model_config = ConfigDict(extra="forbid")


class ExternalProtocol(ExternalProvider):
    """A wire format. One instance serves one catalog provider, with the API key and base URL from the app config."""

    protocol_id: ClassVar[str]
    Profile: ClassVar[type[ExternalProtocolProfile]] = ExternalProtocolProfile

    def __init__(self, app_config: InvokeAIAppConfig, logger: Logger, provider: CatalogProvider) -> None:
        super().__init__(app_config, logger)
        self.provider_id = provider.id
        self._default_base_url = provider.base_url

    def _api_key(self) -> str | None:
        return getattr(self._app_config, f"external_{self.provider_id}_api_key")

    def _base_url(self) -> str:
        configured = getattr(self._app_config, f"external_{self.provider_id}_base_url")
        return (configured or self._default_base_url).rstrip("/")

    def is_configured(self) -> bool:
        return bool(self._api_key())

    def _profile(self, request: ExternalGenerationRequest) -> Any:
        """The model's catalog profile (an instance of this protocol's `Profile`), or the defaults for a model without one."""
        profile = request.protocol_profile
        return profile if isinstance(profile, self.Profile) else self.Profile()
