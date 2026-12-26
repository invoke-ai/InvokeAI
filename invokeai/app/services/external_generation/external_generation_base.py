from __future__ import annotations

from abc import ABC, abstractmethod
from logging import Logger
from typing import TYPE_CHECKING, ClassVar

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGenerationRequest,
    ExternalGenerationResult,
    ExternalProviderStatus,
)
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelOption

if TYPE_CHECKING:
    from invokeai.app.services.external_generation.external_catalog import ExternalCatalog


class ExternalProvider(ABC):
    provider_id: str
    # The options to use for a model the catalog does not describe: those the provider's API takes for any of its
    # models, so a custom model ID still gets them.
    uncatalogued_options: ClassVar[tuple[ExternalModelOption, ...]] = ()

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
