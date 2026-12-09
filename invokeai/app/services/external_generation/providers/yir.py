from __future__ import annotations

import math
import time
import uuid
from typing import Any

import requests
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
from invokeai.app.services.external_generation.image_utils import decode_image_bytes
from invokeai.app.util.ssrf import UnsafeDownloadURLException, build_guarded_session
from invokeai.version import __version__

_DEFAULT_BASE_URL = "https://gateway.yir.ai"
_REQUEST_TIMEOUT = 30
_POLL_INTERVAL = 3.0
# A job may fall back to another upstream channel after a failed attempt, so it can run longer
# than a single provider call.
_POLL_TIMEOUT = 600.0
_DOWNLOAD_TIMEOUT = 60
_DOWNLOAD_MAX_BYTES = 64 * 1024 * 1024
# Nominal pixel area of each Yir resolution tier (about 1, 4 and 16 megapixels).
_RESOLUTION_AREAS = {"1K": 1024 * 1024, "2K": 2048 * 2048, "4K": 4096 * 4096}
_FAILURE_STATUSES = {"failed", "cancelled"}


class YirProvider(ExternalProvider):
    """Yir routes each job to one of several upstream channels and falls back to another when an attempt fails.

    Every Yir image model takes the same two size parameters, `aspect_ratio` and `resolution`, with the allowed
    values published per model. The starter models declare those values as `allowed_aspect_ratios` and
    `resolution_presets`, so the payload is built from the model's capabilities rather than a per-model table.
    """

    provider_id = "yir"

    def is_configured(self) -> bool:
        return bool(self._app_config.external_yir_api_key)

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        api_key = self._app_config.external_yir_api_key
        if not api_key:
            raise ExternalProviderRequestError("Yir API key is not configured")

        base_url = (self._app_config.external_yir_base_url or _DEFAULT_BASE_URL).rstrip("/")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": f"InvokeAI/{__version__}",
        }

        try:
            response = requests.post(
                f"{base_url}/v1/images/generations",
                # Yir requires an idempotency key on every submission; a fresh one per call is enough because
                # this provider never resubmits the same request.
                headers={**headers, "Idempotency-Key": str(uuid.uuid4())},
                json=self._build_payload(request),
                timeout=_REQUEST_TIMEOUT,
            )
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(f"Yir job submission failed: {exc}") from exc

        if response.status_code == 429:
            raise ExternalProviderRateLimitError(
                f"Yir rate limit exceeded: {_error_message(response)}",
                retry_after=_parse_retry_after(response.headers.get("Retry-After")),
            )
        job = _job_from_response(response, "job submission")
        job_id = job.get("id")
        if not isinstance(job_id, str) or not job_id:
            raise ExternalProviderRequestError("Yir job submission response is missing the job id")

        status = job.get("status")
        if status in _FAILURE_STATUSES:
            raise ExternalProviderRequestError(f"Yir job {job_id} {status}: {_job_error_message(job)}")
        if status != "succeeded":
            job = self._poll_job(base_url, headers, job_id)

        result = job.get("result")
        files = result.get("files") if isinstance(result, dict) else None
        urls = [file["url"] for file in files or [] if isinstance(file, dict) and isinstance(file.get("url"), str)]
        if not urls:
            raise ExternalProviderRequestError(f"Yir job {job_id} succeeded without downloadable images")

        return ExternalGenerationResult(
            images=[ExternalGeneratedImage(image=self._download_image(url)) for url in urls],
            provider_request_id=job_id,
            provider_metadata={"model": job.get("model"), "final_provider": job.get("final_provider")},
        )

    def _build_payload(self, request: ExternalGenerationRequest) -> dict[str, object]:
        capabilities = request.model.capabilities
        parameters: dict[str, object] = {}

        if capabilities.allowed_aspect_ratios:
            parameters["aspect_ratio"] = _closest_aspect_ratio(
                request.width, request.height, capabilities.allowed_aspect_ratios
            )

        presets = capabilities.resolution_presets or []
        resolutions = list(dict.fromkeys(preset.image_size for preset in presets))
        if resolutions:
            # The active UI sends a preset's dimensions without its name, so the tier comes from the preset with those
            # dimensions; dimensions that match no preset take the tier nearest their pixel area.
            preset_resolution = next(
                (p.image_size for p in presets if (p.width, p.height) == (request.width, request.height)), None
            )
            parameters["resolution"] = (
                request.image_size
                if request.image_size in resolutions
                else preset_resolution or _resolution_for_area(request.width * request.height, resolutions)
            )

        # Every starter model generates one image per job; only a custom model may accept more.
        if request.num_images > 1:
            parameters["n"] = request.num_images

        return {
            "model": request.model.provider_model_id,
            "input": {"type": "text", "prompt": request.prompt},
            "parameters": parameters,
        }

    def _poll_job(self, base_url: str, headers: dict[str, str], job_id: str) -> dict[str, Any]:
        job_url = f"{base_url}/v1/jobs/{job_id}"
        deadline = time.monotonic() + _POLL_TIMEOUT

        while time.monotonic() < deadline:
            time.sleep(_POLL_INTERVAL)
            try:
                response = requests.get(job_url, headers=headers, timeout=_REQUEST_TIMEOUT)
            except requests.RequestException as exc:
                # The job keeps running server-side, so a dropped poll is retried rather than abandoning it.
                self._logger.debug("Yir job %s poll failed: %s", job_id, exc)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                self._logger.debug("Yir job %s poll returned status %s", job_id, response.status_code)
                continue

            job = _job_from_response(response, "job polling")
            status = job.get("status")
            if status == "succeeded":
                return job
            if status in _FAILURE_STATUSES:
                raise ExternalProviderRequestError(f"Yir job {job_id} {status}: {_job_error_message(job)}")

        self._cancel_job(base_url, headers, job_id)
        raise ExternalProviderRequestError(f"Yir job {job_id} timed out after {_POLL_TIMEOUT:.0f}s")

    def _cancel_job(self, base_url: str, headers: dict[str, str], job_id: str) -> None:
        """Best effort: stop further fallback attempts of a job this provider no longer waits for."""
        try:
            requests.post(f"{base_url}/v1/jobs/{job_id}/cancel", headers=headers, timeout=_REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            self._logger.warning("Failed to cancel timed-out Yir job %s: %s", job_id, exc)

    def _download_image(self, url: str) -> PILImageType:
        try:
            with build_guarded_session() as session:
                response = session.get(url, timeout=_DOWNLOAD_TIMEOUT, stream=True)
                with response:
                    if not response.ok:
                        raise ExternalProviderRequestError(
                            f"Failed to download image from Yir (status {response.status_code})"
                        )
                    buffer = bytearray()
                    for chunk in response.iter_content(chunk_size=64 * 1024):
                        buffer.extend(chunk)
                        if len(buffer) > _DOWNLOAD_MAX_BYTES:
                            raise ExternalProviderRequestError(f"Yir image exceeds {_DOWNLOAD_MAX_BYTES} byte cap")
        except UnsafeDownloadURLException as exc:
            raise ExternalProviderRequestError("Yir returned an unsafe image URL") from exc
        except requests.RequestException as exc:
            # The exception text carries the signed result URL, which grants access to the image while it is valid,
            # and this message ends up in logs and the queue item's error.
            raise ExternalProviderRequestError(f"Failed to download image from Yir: {type(exc).__name__}") from None

        try:
            return decode_image_bytes(bytes(buffer))
        except Exception as exc:
            raise ExternalProviderRequestError("Yir output was not a valid image") from exc


def _job_from_response(response: requests.Response, operation: str) -> dict[str, Any]:
    if not response.ok:
        raise ExternalProviderRequestError(
            f"Yir {operation} failed with status {response.status_code}: {_error_message(response)}"
        )
    try:
        job = response.json()
    except ValueError as exc:
        raise ExternalProviderRequestError(f"Yir {operation} returned invalid JSON") from exc
    if not isinstance(job, dict):
        raise ExternalProviderRequestError(f"Yir {operation} response was not a JSON object")
    return job


def _error_message(response: requests.Response) -> str:
    """Yir errors arrive as {"error": {"code", "message"}, "request_id"}; keep the code and request id for support."""
    try:
        body = response.json()
    except ValueError:
        return response.text[:500] or "no response body"
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return response.text[:500] or "no response body"
    message = f"{error.get('code', 'unknown error')}: {error.get('message', '')}".rstrip(": ")
    request_id = body.get("request_id")
    return f"{message} (request {request_id})" if request_id else message


def _job_error_message(job: dict[str, Any]) -> str:
    error = job.get("error")
    if not isinstance(error, dict):
        return "no error details"
    return f"{error.get('code', 'unknown error')}: {error.get('message', '')}".rstrip(": ")


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _closest_aspect_ratio(width: int, height: int, allowed: list[str]) -> str:
    """The allowed ratio nearest the requested one on a log scale, so portrait and landscape are treated alike."""
    target = math.log(max(width, 1) / max(height, 1))

    def distance(ratio: str) -> float:
        left, _, right = ratio.partition(":")
        if not (left.isdecimal() and right.isdecimal()) or int(left) == 0 or int(right) == 0:
            return math.inf
        return abs(math.log(int(left) / int(right)) - target)

    return min(allowed, key=distance)


def _resolution_for_area(area: int, resolutions: list[str]) -> str:
    """The tier nearest the requested pixel area on a log scale, among the tiers the model accepts."""
    known = [tier for tier in resolutions if tier in _RESOLUTION_AREAS]
    if not known:
        return resolutions[0]
    return min(known, key=lambda tier: abs(math.log(max(area, 1) / _RESOLUTION_AREAS[tier])))
