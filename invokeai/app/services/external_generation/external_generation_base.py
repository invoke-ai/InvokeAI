from __future__ import annotations

from abc import ABC, abstractmethod
from logging import Logger
from typing import TYPE_CHECKING

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGenerationRequest,
    ExternalGenerationResult,
    ExternalProviderStatus,
)
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig

if TYPE_CHECKING:
    from invokeai.app.services.external_generation.external_catalog import ExternalCatalog
    from invokeai.app.services.external_generation.external_dismissals import ExternalModelDismissals


class ExternalProvider(ABC):
    provider_id: str

    def __init__(self, app_config: InvokeAIAppConfig, logger: Logger) -> None:
        self._app_config = app_config
        self._logger = logger

    @abstractmethod
    def is_configured(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        raise NotImplementedError

    def get_status(self) -> ExternalProviderStatus:
        return ExternalProviderStatus(provider_id=self.provider_id, configured=self.is_configured())


class ExternalGenerationServiceBase(ABC):
    @property
    @abstractmethod
    def catalog(self) -> "ExternalCatalog":
        """The providers and models this service can generate with."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dismissals(self) -> "ExternalModelDismissals":
        """The external models an admin deleted on purpose, which auto-install skips."""
        raise NotImplementedError

    @abstractmethod
    def reload(self, catalog: "ExternalCatalog", providers: dict[str, ExternalProvider]) -> None:
        """Replace the catalog and the providers built from it, together. A generation that already started keeps
        the ones it began with."""
        raise NotImplementedError

    @abstractmethod
    def check_input_images(self, model: ExternalApiModelConfig, count: int) -> None:
        """Raise `ExternalProviderCapabilityError` when `count` input images (init image plus references) exceed the
        model's limit. A node calls it before it loads any image."""
        raise NotImplementedError

    @abstractmethod
    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        raise NotImplementedError

    @abstractmethod
    def get_provider_statuses(self) -> dict[str, ExternalProviderStatus]:
        raise NotImplementedError
