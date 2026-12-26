from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Iterable
from logging import Logger
from typing import TYPE_CHECKING

from PIL import Image
from PIL.Image import Image as PILImageType

from invokeai.app.services.external_generation.errors import (
    ExternalModelDefinitionMissingError,
    ExternalProviderCapabilityError,
    ExternalProviderNotConfiguredError,
    ExternalProviderNotFoundError,
    ExternalProviderRateLimitError,
)
from invokeai.app.services.external_generation.external_dismissals import ExternalModelDismissals
from invokeai.app.services.external_generation.external_generation_base import (
    ExternalGenerationServiceBase,
    ExternalProvider,
)
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
    ExternalProviderStatus,
    check_input_image_count,
)
from invokeai.app.services.external_generation.external_options import resolve_provider_options
from invokeai.app.services.external_generation.image_utils import mask_to_provider_format
from invokeai.backend.model_manager.configs.external_api import ExternalImageSize

if TYPE_CHECKING:
    from invokeai.app.services.external_generation.external_catalog import ExternalCatalog, ExternalCatalogModel
    from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig


_MAX_PROVIDER_SEED = 2**31 - 1
_DEFINITION_DOCS = (
    "https://invoke.ai/users-guide/models/external-models/introduction/#models-that-lose-their-definition"
)


@dataclasses.dataclass(frozen=True)
class _Definitions:
    """The catalog and the providers built from it. Replaced as one, so a request never sees one without the other."""

    catalog: ExternalCatalog
    providers: dict[str, ExternalProvider]


class ExternalGenerationService(ExternalGenerationServiceBase):
    def __init__(
        self,
        providers: dict[str, ExternalProvider],
        logger: Logger,
        *,
        catalog: ExternalCatalog,
        dismissals: ExternalModelDismissals | None = None,
    ) -> None:
        self._definitions = _Definitions(catalog, providers)
        self._logger = logger
        self._dismissals = dismissals or ExternalModelDismissals()

    @property
    def catalog(self) -> ExternalCatalog:
        return self._definitions.catalog

    @property
    def dismissals(self) -> ExternalModelDismissals:
        return self._dismissals

    def reload(self, catalog: ExternalCatalog, providers: dict[str, ExternalProvider]) -> None:
        self._definitions = _Definitions(catalog, providers)

    def check_input_images(self, model: ExternalApiModelConfig, count: int) -> None:
        # A stored record may predate the limit, so the catalog's capabilities decide.
        check_input_image_count(self._definitions.catalog.apply_to_config(model), count)

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        definitions = self._definitions
        catalog_model = self._require_definition(definitions.catalog, request)
        provider = definitions.providers.get(request.model.provider_id)
        if provider is None:
            raise ExternalProviderNotFoundError(f"No external provider registered for '{request.model.provider_id}'")

        if not provider.is_configured():
            raise ExternalProviderNotConfiguredError(f"Provider '{request.model.provider_id}' is missing credentials")

        request = dataclasses.replace(request, model=definitions.catalog.apply_to_config(request.model))
        resize_to_original_inpaint_size = _get_resize_target_for_inpaint(request)
        request = self._bucket_request(request)
        request = self._drop_unsupported_capabilities(request)
        if request.seed is not None and request.seed > _MAX_PROVIDER_SEED:
            # Providers take an int32 seed; Invoke's random seeds go up to 2^32-1. The reduced value is what is sent and
            # what the protocols report back, so recalling the image reproduces it.
            request = dataclasses.replace(request, seed=request.seed % (_MAX_PROVIDER_SEED + 1))

        self._validate_request(request)
        request = self._convert_mask(request)
        declared_options = catalog_model.options
        effective_options = resolve_provider_options(
            declared_options,
            request.provider_options,
            model_name=request.model.name,
            has_image_inputs=request.init_image is not None or bool(request.reference_images),
            ignore_unknown=request.ignore_unknown_options,
        )
        declared_keys = {option.key for option in declared_options}
        ignored = tuple(key for key in request.provider_options or {} if key not in declared_keys)
        request = dataclasses.replace(request, provider_options=effective_options, declared_options=declared_options)
        if catalog_model.profile is not None:
            request = dataclasses.replace(request, protocol_profile=catalog_model.profile)
        result = self._generate_with_retry(provider, request)

        if resize_to_original_inpaint_size is not None:
            width, height = resize_to_original_inpaint_size
            result = _resize_result_images(result, width, height)
        return dataclasses.replace(result, effective_options=effective_options, ignored_options=ignored)

    _MAX_RETRIES = 3
    _DEFAULT_RETRY_DELAY = 10.0
    _MAX_RETRY_DELAY = 60.0

    def _generate_with_retry(
        self, provider: ExternalProvider, request: ExternalGenerationRequest
    ) -> ExternalGenerationResult:
        for attempt in range(self._MAX_RETRIES):
            try:
                return provider.generate(request)
            except ExternalProviderRateLimitError as exc:
                if attempt == self._MAX_RETRIES - 1:
                    raise
                delay = min(exc.retry_after or self._DEFAULT_RETRY_DELAY, self._MAX_RETRY_DELAY)
                self._logger.warning(
                    "Rate limited by %s (attempt %d/%d), retrying in %.0fs",
                    request.model.provider_id,
                    attempt + 1,
                    self._MAX_RETRIES,
                    delay,
                )
                time.sleep(delay)
        raise ExternalProviderRateLimitError("Rate limit exceeded after all retries")

    def get_provider_statuses(self) -> dict[str, ExternalProviderStatus]:
        return {provider_id: provider.get_status() for provider_id, provider in self._definitions.providers.items()}

    def _validate_request(self, request: ExternalGenerationRequest) -> None:
        capabilities = request.model.capabilities

        self._logger.debug(
            "Validating external request provider=%s model=%s mode=%s supported=%s",
            request.model.provider_id,
            request.model.provider_model_id,
            request.mode,
            capabilities.modes,
        )

        if request.mode not in capabilities.modes:
            if request.mode_from_init_image:
                remedy = (
                    "Pass the image in reference_images instead"
                    if capabilities.supports_reference_images
                    else "Remove the init_image"
                )
                raise ExternalProviderCapabilityError(
                    f"{request.model.name} does not take an init image (an init_image in mode 'txt2img' runs as "
                    f"img2img, which the model does not support). {remedy}."
                )
            raise ExternalProviderCapabilityError(f"Mode '{request.mode}' is not supported by {request.model.name}")

        if request.reference_images and not capabilities.supports_reference_images:
            raise ExternalProviderCapabilityError(f"Reference images are not supported by {request.model.name}")

        input_image_count = len(request.reference_images) + (1 if request.init_image is not None else 0)
        check_input_image_count(request.model, input_image_count)
        if capabilities.max_reference_images is not None and input_image_count > capabilities.max_reference_images:
            raise ExternalProviderCapabilityError(
                f"{request.model.name} supports at most {capabilities.max_reference_images} input images "
                "(init image and reference images together)"
            )

        if capabilities.min_input_images is not None and input_image_count < capabilities.min_input_images:
            raise ExternalProviderCapabilityError(
                f"{request.model.name} needs at least {capabilities.min_input_images} input image(s): add an init "
                "image or reference images"
            )

        self._validate_sampling_ranges(request)

        if capabilities.max_images_per_request is not None and request.num_images > capabilities.max_images_per_request:
            raise ExternalProviderCapabilityError(
                f"{request.model.name} supports at most {capabilities.max_images_per_request} images per request"
            )

        if capabilities.max_image_size is not None:
            if request.width > capabilities.max_image_size.width or request.height > capabilities.max_image_size.height:
                raise ExternalProviderCapabilityError(
                    f"{request.model.name} supports a maximum size of {capabilities.max_image_size.width}x{capabilities.max_image_size.height}"
                )

        if capabilities.min_image_pixels is not None and request.width * request.height < capabilities.min_image_pixels:
            raise ExternalProviderCapabilityError(
                f"{request.model.name} requires an image area of at least {capabilities.min_image_pixels:,} pixels"
            )

        if capabilities.max_aspect_ratio is not None and (
            max(request.width, request.height) > capabilities.max_aspect_ratio * min(request.width, request.height)
        ):
            raise ExternalProviderCapabilityError(
                f"{request.model.name} supports an aspect ratio of at most {capabilities.max_aspect_ratio:g}:1"
            )

        if capabilities.allowed_aspect_ratios:
            aspect_ratio = _format_aspect_ratio(request.width, request.height)
            if _declared_ratio(aspect_ratio, capabilities.allowed_aspect_ratios) is None:
                size_ratio = None
                if capabilities.aspect_ratio_sizes:
                    size_ratio = _ratio_for_size(request.width, request.height, capabilities.aspect_ratio_sizes)
                if size_ratio is None or _declared_ratio(size_ratio, capabilities.allowed_aspect_ratios) is None:
                    ratio_label = size_ratio or aspect_ratio
                    raise ExternalProviderCapabilityError(
                        f"{request.model.name} does not support aspect ratio {ratio_label}"
                    )

        if capabilities.max_total_images is not None:
            total_images = input_image_count + request.num_images
            if total_images > capabilities.max_total_images:
                raise ExternalProviderCapabilityError(
                    f"{request.model.name} supports at most {capabilities.max_total_images} images total "
                    f"(reference + init + output), got {total_images}"
                )

        required_modes = capabilities.input_image_required_for or ["img2img", "inpaint"]
        if request.mode in required_modes and request.init_image is None:
            raise ExternalProviderCapabilityError(
                f"Mode '{request.mode}' requires an init image for {request.model.name}"
            )

        if request.mode == "inpaint" and request.mask_image is None:
            raise ExternalProviderCapabilityError(
                f"Mode '{request.mode}' requires a mask image for {request.model.name}"
            )

    def _validate_sampling_ranges(self, request: ExternalGenerationRequest) -> None:
        """Reject a steps, guidance or strength value outside the range the model's panel control declares. A model
        without a range for the field accepts any value."""
        panel_schema = request.model.panel_schema
        controls = {control.name: control for control in panel_schema.generation} if panel_schema else {}
        for name in ("steps", "guidance", "strength"):
            value = getattr(request, name)
            control = controls.get(name)
            if value is None or control is None:
                continue
            low = control.number_input_min if control.number_input_min is not None else control.slider_min
            high = control.number_input_max if control.number_input_max is not None else control.slider_max
            if low is not None and value < low:
                raise ExternalProviderCapabilityError(
                    f"{request.model.name} takes a {name} of at least {low}, got {value}"
                )
            if high is not None and value > high:
                raise ExternalProviderCapabilityError(
                    f"{request.model.name} takes a {name} of at most {high}, got {value}"
                )

    def _convert_mask(self, request: ExternalGenerationRequest) -> ExternalGenerationRequest:
        """Convert the mask from Invoke's convention to the form the model's `mask_format` takes, once, here, so the
        protocols send it as it is. A mask that regenerates nothing is an error before any request."""
        if request.mask_image is None or request.init_image is None:
            return request
        mask = mask_to_provider_format(request.mask_image, request.init_image, request.model.capabilities.mask_format)
        if mask is None:
            raise ExternalProviderCapabilityError(
                f"The mask for {request.model.name} marks nothing to regenerate: paint the area to change black"
            )
        return dataclasses.replace(request, mask_image=mask)

    def _drop_unsupported_capabilities(self, request: ExternalGenerationRequest) -> ExternalGenerationRequest:
        """Silently drop request fields the selected model does not support so workflow-editor runs don't fail
        when users wire them in regardless."""
        capabilities = request.model.capabilities
        updates: dict[str, object] = {}

        if request.seed is not None and not capabilities.supports_seed:
            self._logger.debug(
                "Dropping seed for %s: model does not support seed control",
                request.model.name,
            )
            updates["seed"] = None

        if request.negative_prompt is not None and (
            not capabilities.supports_negative_prompt or not request.negative_prompt.strip()
        ):
            self._logger.debug("Dropping negative prompt for %s: not supported or empty", request.model.name)
            updates["negative_prompt"] = None
        # An init image in `txt2img` (the default mode, which callers that hide it leave in place) means the request
        # edits it: it runs as `img2img` when the model has that mode, and only otherwise is the image, with the
        # strength that depends on it, dropped.
        has_init_image = request.init_image is not None
        if has_init_image and request.mode == "txt2img":
            if "img2img" in capabilities.modes:
                self._logger.debug("Running %s as img2img: the request carries an init image", request.model.name)
                updates["mode"] = "img2img"
            else:
                self._logger.debug("Dropping the init image for %s: it has no img2img mode", request.model.name)
                updates["init_image"] = None
                has_init_image = False
        for name, supported in (
            ("steps", capabilities.supports_steps),
            ("guidance", capabilities.supports_guidance),
            ("strength", capabilities.supports_strength and has_init_image),
        ):
            if getattr(request, name) is not None and not supported:
                self._logger.debug("Dropping %s for %s: not supported here", name, request.model.name)
                updates[name] = None
        if request.mask_image is not None and request.mode != "inpaint":
            self._logger.debug("Dropping the mask for %s: the mode is not inpaint", request.model.name)
            updates["mask_image"] = None

        if updates:
            return dataclasses.replace(request, **updates)
        return request

    def _require_definition(self, catalog: ExternalCatalog, request: ExternalGenerationRequest) -> ExternalCatalogModel:
        """The catalog entry that defines the requested model. A model whose entry needs a newer Invoke, or that no
        entry defines, cannot generate: nothing is sent to a provider for it, and the stored capabilities are never a
        fallback."""
        model = request.model
        required = catalog.locked_version(model.provider_id, model.provider_model_id)
        if required is not None:
            raise ExternalProviderCapabilityError(f"{model.name} requires Invoke {required} or newer")
        entry = catalog.get_model(model.provider_id, model.provider_model_id)
        if entry is None:
            error = catalog.error_for(model.provider_id, model.provider_model_id)
            if error is not None:
                advice = (
                    f" ({error}). Fix that file in the external_models folder of the Invoke root and restart Invoke."
                )
            else:
                if model.provider_id not in catalog.providers:
                    # An entry for the model alone would fail with "unknown provider".
                    advice = (
                        f", because its provider '{model.provider_id}' is not in the catalog. Restore that provider's "
                        "file (Model Manager, API Keys), or put your own provider file back into the external_models "
                        "folder of the Invoke root and restart Invoke."
                    )
                else:
                    advice = (
                        f", so it cannot generate. Add an entry with provider_model_id '{model.provider_model_id}' for "
                        f"provider '{model.provider_id}' to a JSON file of your own in the external_models folder of "
                        "the Invoke root, copying the nearest entry of the provider's official file, then restart "
                        f"Invoke. See {_DEFINITION_DOCS}"
                    )
                advice += " If you already added a file, the Model Manager (API Keys) and the log say what could not be loaded."
            raise ExternalModelDefinitionMissingError(
                f"{model.name} has no definition in the external model catalog{advice}"
            )
        return entry

    def _bucket_request(self, request: ExternalGenerationRequest) -> ExternalGenerationRequest:
        capabilities = request.model.capabilities
        if not capabilities.allowed_aspect_ratios:
            return request

        aspect_ratio = _format_aspect_ratio(request.width, request.height)
        size = None
        if capabilities.aspect_ratio_sizes:
            size = capabilities.aspect_ratio_sizes.get(aspect_ratio)

        if size is not None:
            if request.width == size.width and request.height == size.height:
                return request
            return self._bucket_to_size(request, size.width, size.height, aspect_ratio)

        if aspect_ratio in capabilities.allowed_aspect_ratios:
            return request

        # A ratio allowed only in other terms ("21:9" for a 7:3 request) passes as-is when there is no bucket to move
        # it to; with buckets, the closest-ratio lookup below already reaches the equivalent one.
        if (
            not capabilities.aspect_ratio_sizes
            and _declared_ratio(aspect_ratio, capabilities.allowed_aspect_ratios) is not None
        ):
            return request

        closest = _select_closest_ratio(
            request.width,
            request.height,
            capabilities.allowed_aspect_ratios,
        )
        if closest is None:
            return request

        if not capabilities.aspect_ratio_sizes:
            # Without per-ratio sizes (models sized by a resolution preset), keep the requested pixel
            # area and only correct the ratio, which validation would otherwise reject.
            snapped = _size_for_ratio(closest, request.width * request.height, capabilities.max_image_size)
            if snapped is None:
                return request
            return self._bucket_to_size(request, snapped[0], snapped[1], closest)

        size = capabilities.aspect_ratio_sizes.get(closest)
        if size is None:
            return request

        return self._bucket_to_size(request, size.width, size.height, closest)

    def _bucket_to_size(
        self,
        request: ExternalGenerationRequest,
        width: int,
        height: int,
        ratio: str,
    ) -> ExternalGenerationRequest:
        self._logger.info(
            "Bucketing external request provider=%s model=%s %sx%s -> %sx%s (ratio %s)",
            request.model.provider_id,
            request.model.provider_model_id,
            request.width,
            request.height,
            width,
            height,
            ratio,
        )

        return dataclasses.replace(
            request,
            width=width,
            height=height,
            init_image=_resize_image(request.init_image, width, height, "RGB"),
            mask_image=_resize_image(request.mask_image, width, height, "L"),
        )


def _format_aspect_ratio(width: int, height: int) -> str:
    divisor = _gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def _select_closest_ratio(width: int, height: int, ratios: list[str]) -> str | None:
    ratio = width / height
    parsed: list[tuple[str, float]] = []
    for value in ratios:
        parsed_ratio = _parse_ratio(value)
        if parsed_ratio is not None:
            parsed.append((value, parsed_ratio))
    if not parsed:
        return None
    return min(parsed, key=lambda item: abs(item[1] - ratio))[0]


def _reduce_ratio(ratio: str) -> str:
    """A "W:H" ratio of whole numbers in lowest terms; anything else is returned unchanged."""
    left, _, right = ratio.partition(":")
    if not (left.isdecimal() and right.isdecimal()):
        return ratio
    try:
        width, height = int(left), int(right)
    except ValueError:  # beyond int()'s digit limit
        return ratio
    if width == 0 or height == 0:
        return ratio
    return _format_aspect_ratio(width, height)


def _declared_ratio(aspect_ratio: str, declared: Iterable[str]) -> str | None:
    """The declared ratio equal to `aspect_ratio`, so entries such as "21:9" match a reduced "7:3"."""
    reduced = _reduce_ratio(aspect_ratio)
    return next((ratio for ratio in declared if _reduce_ratio(ratio) == reduced), None)


def _size_for_ratio(ratio: str, area: int, max_size: ExternalImageSize | None = None) -> tuple[int, int] | None:
    """The exact-ratio size whose pixel area is closest to `area` without exceeding `max_size`,
    for a ratio of whole numbers."""
    left_text, _, right_text = ratio.partition(":")
    if not (left_text.isdecimal() and right_text.isdecimal()) or int(left_text) == 0 or int(right_text) == 0:
        return None
    left, right = int(left_text), int(right_text)
    scale = max(1, round(math.sqrt(area / (left * right))))
    if max_size is not None:
        scale = min(scale, max_size.width // left, max_size.height // right)
        if scale < 1:
            return None
    return left * scale, right * scale


def _ratio_for_size(width: int, height: int, sizes: dict[str, ExternalImageSize]) -> str | None:
    for ratio, size in sizes.items():
        if size.width == width and size.height == height:
            return ratio
    return None


def _parse_ratio(value: str) -> float | None:
    if ":" not in value:
        return None
    left, right = value.split(":", 1)
    try:
        numerator = float(left)
        denominator = float(right)
    except ValueError:
        return None
    if denominator == 0:
        return None
    return numerator / denominator


def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _resize_image(image: PILImageType | None, width: int, height: int, mode: str) -> PILImageType | None:
    if image is None:
        return None
    if image.width == width and image.height == height:
        return image
    return image.convert(mode).resize((width, height), Image.Resampling.LANCZOS)


def _get_resize_target_for_inpaint(request: ExternalGenerationRequest) -> tuple[int, int] | None:
    if request.mode != "inpaint" or request.init_image is None:
        return None
    return request.init_image.width, request.init_image.height


def _resize_result_images(result: ExternalGenerationResult, width: int, height: int) -> ExternalGenerationResult:
    resized_images = [
        ExternalGeneratedImage(
            image=generated.image
            if generated.image.width == width and generated.image.height == height
            else generated.image.resize((width, height), Image.Resampling.LANCZOS),
            seed=generated.seed,
        )
        for generated in result.images
    ]
    return ExternalGenerationResult(
        images=resized_images,
        seed_used=result.seed_used,
        provider_request_id=result.provider_request_id,
        provider_metadata=result.provider_metadata,
        content_filters=result.content_filters,
    )
