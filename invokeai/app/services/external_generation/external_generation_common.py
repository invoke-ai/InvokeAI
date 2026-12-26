from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PIL.Image import Image as PILImageType
from pydantic import BaseModel

from invokeai.app.services.external_generation.errors import ExternalProviderCapabilityError
from invokeai.backend.model_manager.configs.external_api import (
    ExternalApiModelConfig,
    ExternalGenerationMode,
    ExternalModelOption,
)


def check_input_image_count(model: ExternalApiModelConfig, count: int) -> None:
    """Refuse a request whose init image plus references exceed the model's `max_input_images`. Needs only the count,
    so the generic node can call it before it loads any image."""
    limit = model.capabilities.max_input_images
    if limit is not None and count > limit:
        raise ExternalProviderCapabilityError(
            f"{model.name} supports at most {limit} inputs, including the init image, got {count}"
        )


@dataclass(frozen=True)
class ExternalReferenceImage:
    image: PILImageType


@dataclass(frozen=True)
class ExternalGenerationRequest:
    model: ExternalApiModelConfig
    mode: ExternalGenerationMode
    prompt: str
    seed: int | None
    num_images: int
    width: int
    height: int
    image_size: str | None
    init_image: PILImageType | None
    # By the time a protocol sees it, the service has converted the mask to the model's `mask_format`; callers pass
    # Invoke's convention (black regenerates, white keeps).
    mask_image: PILImageType | None
    reference_images: list[ExternalReferenceImage]
    metadata: dict[str, Any] | None
    provider_options: dict[str, Any] | None = None
    # The sampling fields a model may take; the service drops the ones its capabilities do not declare, and rejects
    # values outside the range its panel schema gives.
    negative_prompt: str | None = None
    steps: int | None = None
    guidance: float | None = None
    strength: float | None = None
    # Callers that predate declared options (the provider-specific nodes) send options a model may not declare;
    # those are ignored instead of rejected.
    ignore_unknown_options: bool = False
    # `mode` is "img2img" only because an init image arrived in mode "txt2img"; a refusal then says so.
    mode_from_init_image: bool = False
    # The model's catalog `protocol_profile`, validated by its protocol, and its declared options; the service
    # attaches both, and replaces `provider_options` with the validated effective values.
    protocol_profile: BaseModel | None = None
    declared_options: tuple[ExternalModelOption, ...] = ()


@dataclass(frozen=True)
class ExternalGeneratedImage:
    image: PILImageType
    seed: int | None = None


@dataclass(frozen=True)
class ExternalGenerationResult:
    images: list[ExternalGeneratedImage]
    seed_used: int | None = None
    provider_request_id: str | None = None
    provider_metadata: dict[str, Any] | None = None
    content_filters: dict[str, str] | None = None
    # The option values the request was sent with (declared keys only; null where the provider decides). Set by the
    # service.
    effective_options: dict[str, Any] | None = None
    # Option keys the request carried that the model does not declare; only set for `ignore_unknown_options`.
    ignored_options: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExternalProviderStatus:
    provider_id: str
    configured: bool
    message: str | None = None
