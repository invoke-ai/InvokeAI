from __future__ import annotations

import io
from math import gcd
from typing import Any

import requests
from PIL import Image
from PIL.Image import Image as PILImageType

from invokeai.app.services.external_generation.errors import (
    ExternalProviderRateLimitError,
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_generation_base import ExternalProvider
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
)
from invokeai.app.services.external_generation.image_utils import decode_image_base64, encode_image_base64
from invokeai.app.util.ssrf import UnsafeDownloadURLException, build_guarded_session

_DEFAULT_BASE_URL = "https://openrouter.ai"
_REQUEST_TIMEOUT = 120
_DOWNLOAD_TIMEOUT = 60
_DOWNLOAD_MAX_BYTES = 32 * 1024 * 1024


class OpenRouterProvider(ExternalProvider):
    provider_id = "openrouter"

    def is_configured(self) -> bool:
        return bool(self._app_config.external_openrouter_api_key)

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        api_key = self._app_config.external_openrouter_api_key
        if not api_key:
            raise ExternalProviderRequestError("OpenRouter API key is not configured")

        base_url = _normalize_base_url(self._app_config.external_openrouter_base_url)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = self._build_payload(request)

        try:
            response = requests.post(
                f"{base_url}/api/v1/images",
                headers=headers,
                json=payload,
                timeout=_REQUEST_TIMEOUT,
            )
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(f"OpenRouter image request failed: {exc}") from exc

        if not response.ok:
            if response.status_code == 429:
                retry_after = _parse_retry_after(response.headers.get("retry-after"))
                raise ExternalProviderRateLimitError(
                    f"OpenRouter rate limit exceeded. {f'Retry after {retry_after:.0f}s.' if retry_after else 'Please try again later.'}",
                    retry_after=retry_after,
                )
            detail = _extract_error_detail(response)
            raise ExternalProviderRequestError(
                f"OpenRouter request failed with status {response.status_code}: {detail}"
            )

        try:
            response_payload = response.json()
        except ValueError as exc:
            raise ExternalProviderRequestError("OpenRouter response payload was not valid JSON") from exc

        if not isinstance(response_payload, dict):
            raise ExternalProviderRequestError("OpenRouter response payload was not a JSON object")

        data_items = response_payload.get("data")
        if not isinstance(data_items, list):
            raise ExternalProviderRequestError("OpenRouter response payload missing image data")

        images: list[ExternalGeneratedImage] = []
        for item in data_items:
            if not isinstance(item, dict):
                continue
            encoded = item.get("b64_json")
            if isinstance(encoded, str) and encoded:
                images.append(ExternalGeneratedImage(image=decode_image_base64(encoded), seed=request.seed))
                continue
            image_url = item.get("url")
            if isinstance(image_url, str) and image_url:
                images.append(ExternalGeneratedImage(image=self._download_image(image_url), seed=request.seed))

        if not images:
            raise ExternalProviderRequestError("OpenRouter response contained no images")

        return ExternalGenerationResult(
            images=images,
            seed_used=request.seed,
            provider_request_id=response.headers.get("x-request-id"),
            provider_metadata={"model": request.model.provider_model_id},
        )

    def _build_payload(self, request: ExternalGenerationRequest) -> dict[str, object]:
        capabilities = request.model.capabilities
        payload: dict[str, object] = {
            "model": request.model.provider_model_id,
            "prompt": request.prompt,
            "response_format": "b64_json",
        }

        aspect_ratio = _select_aspect_ratio(request.width, request.height, capabilities.allowed_aspect_ratios)
        if aspect_ratio is not None:
            payload["aspect_ratio"] = aspect_ratio

        if request.image_size and capabilities.resolution_presets:
            payload["resolution"] = request.image_size

        if request.num_images > 1:
            payload["n"] = request.num_images

        if capabilities.supports_seed and request.seed is not None:
            payload["seed"] = request.seed

        input_images: list[PILImageType] = []
        if request.init_image is not None:
            input_images.append(request.init_image)
        input_images.extend(reference.image for reference in request.reference_images)

        if request.mode != "txt2img" and not input_images:
            raise ExternalProviderRequestError(
                f"OpenRouter mode '{request.mode}' requires at least one input image (init image or reference image)"
            )

        if input_images:
            payload["input_references"] = [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encode_image_base64(image)}"},
                }
                for image in input_images
            ]

        return payload

    def _download_image(self, url: str) -> PILImageType:
        try:
            with build_guarded_session() as session:
                response = session.get(url, timeout=_DOWNLOAD_TIMEOUT, stream=True)

                with response:
                    if not response.ok:
                        raise ExternalProviderRequestError(
                            f"Failed to download image from OpenRouter (status {response.status_code})"
                        )

                    content_length = response.headers.get("Content-Length")
                    if content_length is not None:
                        try:
                            if int(content_length) > _DOWNLOAD_MAX_BYTES:
                                raise ExternalProviderRequestError(
                                    f"OpenRouter image exceeds {_DOWNLOAD_MAX_BYTES} byte cap"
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
                                f"OpenRouter image exceeds {_DOWNLOAD_MAX_BYTES} byte cap"
                            )
        except UnsafeDownloadURLException as exc:
            raise ExternalProviderRequestError("OpenRouter returned an unsafe image URL") from exc
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(f"Failed to download image from OpenRouter: {exc}") from exc

        try:
            image = Image.open(io.BytesIO(bytes(buffer)))
            if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
                return image.convert("RGBA")
            return image.convert("RGB")
        except Exception as exc:
            raise ExternalProviderRequestError("OpenRouter output was not a valid image") from exc


def _normalize_base_url(raw: str | None) -> str:
    url = (raw or _DEFAULT_BASE_URL).strip().rstrip("/")
    for suffix in ("/api/v1", "/v1"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
            break
    return url or _DEFAULT_BASE_URL


def _extract_error_detail(response: requests.Response) -> str:
    try:
        payload: Any = response.json()
    except ValueError:
        return response.text
    if isinstance(payload, dict):
        err = payload.get("error")
        if isinstance(err, dict) and isinstance(err.get("message"), str) and err["message"]:
            return err["message"]
        if isinstance(payload.get("message"), str) and payload["message"]:
            return payload["message"]
    return response.text


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _select_aspect_ratio(width: int, height: int, allowed: list[str] | None) -> str | None:
    if width <= 0 or height <= 0:
        return allowed[0] if allowed else None
    divisor = gcd(width, height)
    reduced = f"{width // divisor}:{height // divisor}"
    if not allowed:
        return reduced
    target = width / height
    parsed: list[tuple[str, float]] = []
    for candidate in allowed:
        left, _, right = candidate.partition(":")
        try:
            w_val = float(left)
            h_val = float(right)
        except ValueError:
            continue
        if h_val > 0:
            parsed.append((candidate, w_val / h_val))
    if not parsed:
        return reduced
    return min(parsed, key=lambda item: abs(item[1] - target))[0]
