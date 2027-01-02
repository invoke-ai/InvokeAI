from __future__ import annotations

import io
import time
from typing import Any

import requests
from PIL import Image
from PIL.Image import Image as PILImageType

from invokeai.app.services.external_generation.errors import (
    ExternalProviderCapabilityError,
    ExternalProviderRateLimitError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
)
from invokeai.app.util.ssrf import UnsafeDownloadURLException, build_guarded_session

_DEFAULT_BASE_URL = "https://api.imagine.art/v1"
# Processed uploads are served from this fixed host, even when the API base URL is overridden.
_ASSET_BASE_URL = "https://asset.imagine.art/processed"
_REQUEST_TIMEOUT = 30
_POLL_INTERVAL = 3.0
_POLL_TIMEOUT = 600.0
_UPLOAD_POLL_INTERVAL = 2.0
_UPLOAD_POLL_TIMEOUT = 60.0
_DOWNLOAD_TIMEOUT = 60
_DOWNLOAD_MAX_BYTES = 32 * 1024 * 1024
_MAX_PROMPT_LENGTH = 2000
_MAX_INPUT_IMAGES = 3
# The edit model is the only starter model whose schema takes input images, as public
# https URLs in `image_urls`. Sending that field to a text-to-image model is a 400, so
# input images for any other model are refused before a request goes out.
_EDIT_MODELS = {"imagineart-2.0-edit"}


class ImagineArtProvider(ExternalProvider):
    provider_id = "imagineart"

    def is_configured(self) -> bool:
        return bool(self._app_config.external_imagineart_api_key)

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        api_key = self._app_config.external_imagineart_api_key
        if not api_key:
            raise ExternalProviderRequestError("ImagineArt API key is not configured")

        self._validate(request)
        base_url = (self._app_config.external_imagineart_base_url or _DEFAULT_BASE_URL).rstrip("/")
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        payload: dict[str, object] = {
            "model": request.model.provider_model_id,
            "input": self._build_input(request, base_url, headers),
        }
        submitted = self._request_json("POST", f"{base_url}/image/generate", headers, "image submission", json=payload)
        generation_id = submitted.get("id")
        if not isinstance(generation_id, str) or not generation_id:
            raise ExternalProviderRequestError("ImagineArt image submission response missing generation id")

        completed = (
            submitted
            if submitted.get("status") == "completed"
            else self._poll_generation(base_url, headers, generation_id)
        )
        images = completed.get("images")
        if not isinstance(images, list) or not images:
            raise ExternalProviderRequestError("ImagineArt completed generation contained no images")

        generated: list[ExternalGeneratedImage] = []
        for item in images:
            url = item.get("url") if isinstance(item, dict) else None
            if isinstance(url, str) and url:
                generated.append(ExternalGeneratedImage(image=self._download_image(url)))

        if not generated:
            raise ExternalProviderRequestError("ImagineArt completed generation contained no downloadable images")

        return ExternalGenerationResult(
            images=generated,
            provider_request_id=generation_id,
            provider_metadata={"model": request.model.provider_model_id, "status": "completed"},
        )

    @staticmethod
    def _validate(request: ExternalGenerationRequest) -> None:
        if not request.prompt.strip() or len(request.prompt) > _MAX_PROMPT_LENGTH:
            raise ExternalProviderCapabilityError(f"ImagineArt prompts must be 1-{_MAX_PROMPT_LENGTH} characters")
        if request.num_images != 1:
            raise ExternalProviderCapabilityError("ImagineArt generates one image per request")
        if request.mask_image is not None:
            raise ExternalProviderCapabilityError("ImagineArt does not support inpainting masks")
        input_count = len(request.reference_images) + (1 if request.init_image is not None else 0)
        if request.model.provider_model_id in _EDIT_MODELS:
            if input_count == 0:
                raise ExternalProviderCapabilityError(f"{request.model.name} requires an input image")
            if input_count > _MAX_INPUT_IMAGES:
                raise ExternalProviderCapabilityError(
                    f"{request.model.name} accepts at most {_MAX_INPUT_IMAGES} input images, got {input_count}"
                )
        elif input_count:
            raise ExternalProviderCapabilityError(f"{request.model.name} does not accept input images")

    def _build_input(
        self, request: ExternalGenerationRequest, base_url: str, headers: dict[str, str]
    ) -> dict[str, object]:
        # Only fields in the model's published input schema may be sent; anything else is a 400.
        input_payload: dict[str, object] = {"prompt": request.prompt}
        aspect_ratio = _select_aspect_ratio(
            request.width, request.height, request.model.capabilities.allowed_aspect_ratios
        )
        if aspect_ratio is not None:
            input_payload["aspect_ratio"] = aspect_ratio
        if request.model.provider_model_id in _EDIT_MODELS:
            images = ([request.init_image] if request.init_image is not None else []) + [
                reference.image for reference in request.reference_images
            ]
            input_payload["image_urls"] = [self._upload_image(image, base_url, headers) for image in images]
        return input_payload

    def _upload_image(self, image: PILImageType, base_url: str, headers: dict[str, str]) -> str:
        """Upload a local image as an asset and return its public URL for `image_urls`."""
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="PNG")
        data = buffer.getvalue()

        created = self._request_json(
            "POST",
            f"{base_url}/assets/files/uploads",
            headers,
            "image upload",
            json={"content_type": "image/png", "content_length": len(data)},
        )
        upload_id = created.get("id")
        upload_url = created.get("upload_url")
        if not isinstance(upload_id, str) or not upload_id or not isinstance(upload_url, str) or not upload_url:
            raise ExternalProviderRequestError("ImagineArt image upload response missing id or upload_url")

        # The upload URL is signed storage; the API key must not be sent with the bytes.
        try:
            response = requests.put(
                upload_url, data=data, headers={"Content-Type": "image/png"}, timeout=_DOWNLOAD_TIMEOUT
            )
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(f"ImagineArt image upload failed: {exc}") from exc
        if not response.ok:
            raise ExternalProviderRequestError(f"ImagineArt image upload failed with status {response.status_code}")

        started_at = time.monotonic()
        while True:
            if time.monotonic() - started_at > _UPLOAD_POLL_TIMEOUT:
                raise ExternalProviderRequestError(f"ImagineArt image upload {upload_id} timed out")
            try:
                response = requests.get(
                    f"{base_url}/assets/files/{upload_id}/status", headers=headers, timeout=_REQUEST_TIMEOUT
                )
            except requests.RequestException as exc:
                raise ExternalProviderRequestError(f"ImagineArt image upload polling failed: {exc}") from exc
            # A still-processing upload can briefly answer 500; keep polling until the timeout.
            if response.status_code != 500:
                self._raise_for_error(response, "image upload polling")
                status = str(self._response_data(response, "image upload polling").get("status", ""))
                if status == "finished":
                    return f"{_ASSET_BASE_URL}/{upload_id}"
                if status == "error":
                    raise ExternalProviderRequestError(f"ImagineArt image upload {upload_id} could not be processed")
            time.sleep(_UPLOAD_POLL_INTERVAL)

    def _poll_generation(self, base_url: str, headers: dict[str, str], generation_id: str) -> dict[str, Any]:
        started_at = time.monotonic()
        while True:
            if time.monotonic() - started_at > _POLL_TIMEOUT:
                raise ExternalProviderRequestError(
                    f"ImagineArt generation {generation_id} timed out after {_POLL_TIMEOUT:.0f}s"
                )
            try:
                response = requests.get(
                    f"{base_url}/generations/{generation_id}/status", headers=headers, timeout=_REQUEST_TIMEOUT
                )
            except requests.RequestException as exc:
                raise ExternalProviderRequestError(f"ImagineArt generation polling failed: {exc}") from exc

            if response.status_code == 429:
                # Wait here instead of raising: the service retries a rate-limit error by
                # resubmitting, which would charge for a second generation.
                time.sleep(min(_parse_retry_after(response.headers.get("Retry-After")) or _POLL_INTERVAL, 60.0))
                continue

            self._raise_for_error(response, "generation polling")
            generation = self._response_data(response, "generation polling")
            status = str(generation.get("status", "")).lower()
            if status == "completed":
                return generation
            if status == "failed":
                detail = generation.get("message") or generation.get("error") or "Unknown provider error"
                raise ExternalProviderRequestError(f"ImagineArt generation {generation_id} failed: {detail}")
            self._logger.debug("ImagineArt generation %s status: %s", generation_id, status or "unknown")
            time.sleep(_POLL_INTERVAL)

    def _request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        operation: str,
        json: dict[str, object],
    ) -> dict[str, Any]:
        try:
            response = requests.request(method, url, headers=headers, json=json, timeout=_REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(f"ImagineArt {operation} failed: {exc}") from exc
        self._raise_for_error(response, operation)
        return self._response_data(response, operation)

    @staticmethod
    def _response_data(response: requests.Response, operation: str) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ExternalProviderRequestError(f"ImagineArt {operation} returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ExternalProviderRequestError(f"ImagineArt {operation} response was not a JSON object")
        data = payload.get("data")
        if not isinstance(data, dict):
            raise ExternalProviderRequestError(f"ImagineArt {operation} response missing data")
        return data

    def _raise_for_error(self, response: requests.Response, operation: str) -> None:
        if response.ok:
            return
        if response.status_code == 429:
            raise ExternalProviderRateLimitError(
                f"ImagineArt rate limit exceeded during {operation}",
                retry_after=_parse_retry_after(response.headers.get("Retry-After")),
            )
        detail = ""
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            detail = str(payload.get("message") or payload.get("error") or "")
        api_key = self._app_config.external_imagineart_api_key
        if api_key:
            detail = detail.replace(api_key, "[redacted]")
        suffix = f": {detail}" if detail else ""
        raise ExternalProviderRequestError(f"ImagineArt {operation} failed with status {response.status_code}{suffix}")

    def _download_image(self, url: str) -> PILImageType:
        try:
            with build_guarded_session() as session:
                response = session.get(url, timeout=_DOWNLOAD_TIMEOUT, stream=True)
                with response:
                    if not response.ok:
                        raise ExternalProviderRequestError(
                            f"Failed to download image from ImagineArt (status {response.status_code})"
                        )
                    content_length = response.headers.get("Content-Length")
                    if content_length is not None:
                        try:
                            if int(content_length) > _DOWNLOAD_MAX_BYTES:
                                raise ExternalProviderRequestError(
                                    f"ImagineArt image exceeds {_DOWNLOAD_MAX_BYTES} byte cap"
                                )
                        except ValueError:
                            pass
                    buffer = bytearray()
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        if not chunk:
                            continue
                        buffer.extend(chunk)
                        if len(buffer) > _DOWNLOAD_MAX_BYTES:
                            raise ExternalProviderRequestError(
                                f"ImagineArt image exceeds {_DOWNLOAD_MAX_BYTES} byte cap"
                            )
        except UnsafeDownloadURLException as exc:
            raise ExternalProviderRequestError("ImagineArt returned an unsafe image URL") from exc
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(f"Failed to download image from ImagineArt: {exc}") from exc

        try:
            return Image.open(io.BytesIO(bytes(buffer))).convert("RGB")
        except Exception as exc:
            raise ExternalProviderRequestError("ImagineArt output was not a valid image") from exc


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _select_aspect_ratio(width: int, height: int, allowed: list[str] | None) -> str | None:
    """Pick the allowed aspect ratio closest to the requested dimensions."""
    if width <= 0 or height <= 0 or not allowed:
        return None
    ratio = width / height
    candidates = [(value, _parse_ratio(value)) for value in allowed]
    parsed = [(value, parsed_ratio) for value, parsed_ratio in candidates if parsed_ratio is not None]
    if not parsed:
        return None
    return min(parsed, key=lambda item: abs(item[1] - ratio))[0]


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
