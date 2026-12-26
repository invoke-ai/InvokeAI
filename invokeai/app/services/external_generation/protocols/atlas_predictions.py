from __future__ import annotations

import io
import math
import time
from math import gcd
from typing import Any, Literal

import requests
from PIL import Image
from PIL.Image import Image as PILImageType

from invokeai.app.services.external_generation.errors import (
    ExternalProviderRequestError,
)
from invokeai.app.services.external_generation.external_generation_common import (
    ExternalGeneratedImage,
    ExternalGenerationRequest,
    ExternalGenerationResult,
)
from invokeai.app.services.external_generation.external_options import write_request_options
from invokeai.app.services.external_generation.image_utils import encode_image_base64
from invokeai.app.services.external_generation.protocols.base import (
    ExternalProtocol,
    ExternalProtocolProfile,
    rate_limit_error,
)
from invokeai.app.util.ssrf import UnsafeDownloadURLException, build_guarded_session

_REQUEST_TIMEOUT = 30
_UPLOAD_TIMEOUT = 120
_POLL_INTERVAL = 3.0
_POLL_TIMEOUT = 300.0
_DOWNLOAD_TIMEOUT = 60
_DOWNLOAD_MAX_BYTES = 32 * 1024 * 1024
# Nominal pixel area of each Nano Banana resolution tier (about 1, 4 and 16 megapixels).
_RESOLUTION_TIERS = ((1024 * 1024, "1K"), (2048 * 2048, "2K"), (4096 * 4096, "4K"))
_SUCCESS_STATUSES = {"completed", "succeeded"}
_FAILURE_STATUSES = {"canceled", "cancelled", "failed"}

# Size presets spelled the way the upstream models spell them. Note that `portrait_3_4`
# and `portrait_4_3` both describe a 3:4 portrait: the prefix fixes the orientation, not
# the order of the digits. A model that names its presets in the catalog uses those; this
# list is the fallback for an `image_size` model that names none.
_STANDARD_SIZE_PRESETS = (
    "square_hd",
    "square",
    "portrait_3_4",
    "portrait_9_16",
    "landscape_4_3",
    "landscape_16_9",
)


class AtlasPredictionsProfile(ExternalProtocolProfile):
    """Request fields accepted by a single Atlas Cloud image model.

    Atlas Cloud fronts many image models behind one endpoint, but their request schemas differ: output dimensions
    arrive as an explicit "size" string, a named "image_size" preset, or an "aspect_ratio", and batch size is spelled
    "num_images", "n", or is not supported at all. The defaults are the explicit-size schema used by most Atlas Cloud
    image models, so custom installs via `external://atlascloud/<model_id>` keep working.
    """

    size_style: Literal["size", "image_size", "aspect_ratio"] = "size"
    size_presets: tuple[str, ...] = ()
    num_images_field: str | None = "num_images"
    supports_seed: bool = True
    resolution_field: str | None = None
    # Image inputs. `image_field` is the payload field the init and reference images go into (the init image
    # first); `single` sends the first image alone, `list` sends all of them. `data_uri` embeds each image in the
    # request, `upload` first posts each to Atlas Cloud's media storage and sends the URL it returns.
    # A model without `image_field` takes no images.
    image_field: str | None = None
    image_field_style: Literal["single", "list"] = "list"
    image_transport: Literal["data_uri", "upload"] = "data_uri"


class AtlasPredictionsProtocol(ExternalProtocol):
    protocol_id = "atlas_predictions"
    Profile = AtlasPredictionsProfile
    sampling_fields = frozenset({"negative_prompt", "steps", "guidance", "strength"})

    def generate(self, request: ExternalGenerationRequest) -> ExternalGenerationResult:
        self._ensure_configured("Atlas Cloud")

        base_url = self._base_url()
        headers = {"Content-Type": "application/json"}
        payload = self._build_payload(request)

        submit_url = f"{base_url}/api/v1/model/generateImage"
        try:
            response = requests.post(
                submit_url, json=payload, timeout=_REQUEST_TIMEOUT, **self._auth_for(submit_url, headers)
            )
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(f"Atlas Cloud image submission failed: {self._scrub(exc)}") from None
        self._refuse_redirect(response)

        self._raise_for_error(response, "image submission")
        prediction = self._response_data(response, "image submission")
        prediction_id = prediction.get("id")
        if not isinstance(prediction_id, str) or not prediction_id:
            raise ExternalProviderRequestError("Atlas Cloud image submission response missing prediction id")

        poll_url = self._get_poll_url(prediction, base_url, prediction_id)
        completed = self._poll_prediction(poll_url, headers, prediction_id)
        try:
            images = self._collect_images(completed, request.seed)
        except ExternalProviderRequestError as exc:
            # The job is done and billed; its ID is how the user finds the image at Atlas Cloud.
            raise ExternalProviderRequestError(f"Atlas Cloud prediction {prediction_id}: {exc}") from exc

        return ExternalGenerationResult(
            images=images,
            seed_used=request.seed,
            provider_request_id=prediction_id,
            provider_metadata={
                "model": request.model.provider_model_id,
                "status": str(completed.get("status", "succeeded")),
            },
        )

    def _collect_images(self, completed: dict[str, Any], seed: int | None) -> list[ExternalGeneratedImage]:
        """Download the outputs of a completed prediction."""
        output_urls = completed.get("output", completed.get("outputs"))
        if not isinstance(output_urls, list):
            raise ExternalProviderRequestError("Atlas Cloud completed prediction contained no image outputs")

        images: list[ExternalGeneratedImage] = []
        for output_url in output_urls:
            if isinstance(output_url, str) and output_url:
                images.append(ExternalGeneratedImage(image=self._download_image(output_url), seed=seed))

        if not images:
            raise ExternalProviderRequestError("Atlas Cloud completed prediction contained no downloadable images")
        return images

    def _build_payload(self, request: ExternalGenerationRequest) -> dict[str, object]:
        """Build a submission payload using the request fields the target model accepts."""
        model_id = request.model.provider_model_id
        schema = self._profile(request)
        payload: dict[str, object] = {"model": model_id, "prompt": request.prompt}

        if schema.size_style == "size":
            payload["size"] = f"{request.width}*{request.height}"
        elif schema.size_style == "image_size":
            payload["image_size"] = _select_size_preset(request.width, request.height, schema.size_presets)
        else:
            aspect_ratio = _select_aspect_ratio(
                request.width, request.height, request.model.capabilities.allowed_aspect_ratios
            )
            if aspect_ratio is not None:
                payload["aspect_ratio"] = aspect_ratio

        # Resolution presets are named "1K"/"2K"/"4K" in Invoke and lowercase upstream. Clients
        # that send plain dimensions without a preset still get the tier those dimensions need.
        if schema.resolution_field is not None:
            image_size = request.image_size or _resolution_for_dimensions(request.width, request.height)
            payload[schema.resolution_field] = image_size.lower()

        if schema.num_images_field is not None:
            payload[schema.num_images_field] = request.num_images

        if schema.supports_seed and request.seed is not None:
            payload["seed"] = request.seed

        if request.negative_prompt is not None:
            payload["negative_prompt"] = request.negative_prompt
        if request.steps is not None:
            payload["num_inference_steps"] = request.steps
        if request.guidance is not None:
            payload["guidance_scale"] = request.guidance
        if request.strength is not None:
            payload["strength"] = request.strength

        self._write_image_inputs(payload, request, schema)
        write_request_options(payload, request.declared_options, request.provider_options)
        return payload

    def _write_image_inputs(
        self, payload: dict[str, object], request: ExternalGenerationRequest, schema: AtlasPredictionsProfile
    ) -> None:
        """Add the init image and the reference images to the payload as the profile describes."""
        images = [request.init_image] if request.init_image is not None else []
        images.extend(reference.image for reference in request.reference_images)
        if not images:
            return
        if schema.image_field is None:
            raise ExternalProviderRequestError(f"{request.model.name} takes no input images")
        if schema.image_field_style == "single" and len(images) > 1:
            raise ExternalProviderRequestError(f"{request.model.name} takes one input image, got {len(images)}")
        values = [self._image_value(image, schema.image_transport) for image in images]
        payload[schema.image_field] = values[0] if schema.image_field_style == "single" else values

    def _image_value(self, image: PILImageType, transport: str) -> str:
        """The image as a payload value: a data URI, or the URL Atlas Cloud's media storage gave the uploaded PNG."""
        if transport == "data_uri":
            return f"data:image/png;base64,{encode_image_base64(image)}"
        return self._upload_image(image)

    def _upload_image(self, image: PILImageType) -> str:
        """Upload a PNG to Atlas Cloud's media storage and return the URL it answers with. The URL is only sent back
        to Atlas Cloud in a prediction payload, never fetched here."""
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)
        response = self._post(
            f"{self._base_url()}/api/v1/model/uploadMedia",
            files={"file": ("image.png", buffer, "image/png")},
            timeout=_UPLOAD_TIMEOUT,
        )
        self._raise_for_error(response, "image upload")
        uploaded = self._response_data(response, "image upload")
        url = uploaded.get("download_url") or uploaded.get("url")
        if not isinstance(url, str) or not url:
            raise ExternalProviderRequestError("Atlas Cloud image upload response missing the media URL")
        return url

    def _poll_prediction(
        self,
        poll_url: str,
        headers: dict[str, str],
        prediction_id: str,
    ) -> dict[str, Any]:
        job = f"Atlas Cloud prediction {prediction_id}"
        operation = f"polling of prediction {prediction_id}"
        deadline = time.monotonic() + _POLL_TIMEOUT

        while True:
            if time.monotonic() > deadline:
                raise ExternalProviderRequestError(f"{job} timed out after {_POLL_TIMEOUT:.0f}s")

            try:
                response = self._get_job_status(
                    poll_url,
                    job=job,
                    headers=headers,
                    timeout=_REQUEST_TIMEOUT,
                    interval=_POLL_INTERVAL,
                    deadline=deadline,
                )
            except UnsafeDownloadURLException as exc:
                raise ExternalProviderRequestError(f"{job}: Atlas Cloud returned an unsafe prediction URL") from exc

            self._raise_for_error(response, operation)
            prediction = self._response_data(response, operation)
            status = str(prediction.get("status", "")).lower()

            if status in _SUCCESS_STATUSES:
                return prediction
            if status in _FAILURE_STATUSES:
                detail = prediction.get("error") or prediction.get("logs") or "Unknown provider error"
                raise ExternalProviderRequestError(f"Atlas Cloud prediction {prediction_id} failed: {detail}")

            self._logger.debug("Atlas Cloud prediction %s status: %s", prediction_id, status or "unknown")
            time.sleep(_POLL_INTERVAL)

    @staticmethod
    def _get_poll_url(prediction: dict[str, Any], base_url: str, prediction_id: str) -> str:
        urls = prediction.get("urls")
        if isinstance(urls, dict):
            result_url = urls.get("result")
            if isinstance(result_url, str) and result_url:
                if result_url.startswith("/"):
                    return f"{base_url}{result_url}"
                return result_url
        return f"{base_url}/api/v1/model/prediction/{prediction_id}"

    @staticmethod
    def _response_data(response: requests.Response, operation: str) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ExternalProviderRequestError(f"Atlas Cloud {operation} returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ExternalProviderRequestError(f"Atlas Cloud {operation} response was not a JSON object")

        if "data" in payload:
            code = payload.get("code")
            if code not in (None, 0, 200):
                detail = payload.get("message") or payload.get("msg") or "Unknown provider error"
                raise ExternalProviderRequestError(f"Atlas Cloud {operation} failed: {detail}")
            data = payload.get("data")
            if not isinstance(data, dict):
                raise ExternalProviderRequestError(f"Atlas Cloud {operation} response missing data")
            return data
        return payload

    @staticmethod
    def _raise_for_error(response: requests.Response, operation: str) -> None:
        if response.ok:
            return
        if response.status_code == 429:
            raise rate_limit_error(f"Atlas Cloud ({operation})", response)
        raise ExternalProviderRequestError(
            f"Atlas Cloud {operation} failed with status {response.status_code}: {response.text}"
        )

    def _download_image(self, url: str) -> PILImageType:
        try:
            with build_guarded_session() as session:
                response = session.get(url, timeout=_DOWNLOAD_TIMEOUT, stream=True, **self._auth_for(url))

                with response:
                    if not response.ok:
                        raise ExternalProviderRequestError(
                            f"Failed to download image from Atlas Cloud (status {response.status_code})"
                        )

                    content_length = response.headers.get("Content-Length")
                    if content_length is not None:
                        try:
                            if int(content_length) > _DOWNLOAD_MAX_BYTES:
                                raise ExternalProviderRequestError(
                                    f"Atlas Cloud image exceeds {_DOWNLOAD_MAX_BYTES} byte cap"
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
                                f"Atlas Cloud image exceeds {_DOWNLOAD_MAX_BYTES} byte cap"
                            )
        except UnsafeDownloadURLException as exc:
            raise ExternalProviderRequestError("Atlas Cloud returned an unsafe image URL") from exc
        except requests.RequestException as exc:
            raise ExternalProviderRequestError(
                f"Failed to download image from Atlas Cloud: {self._scrub(exc)}"
            ) from None

        try:
            return Image.open(io.BytesIO(bytes(buffer))).convert("RGB")
        except Exception as exc:
            raise ExternalProviderRequestError("Atlas Cloud output was not a valid image") from exc


def _resolution_for_dimensions(width: int, height: int) -> str:
    """The resolution tier nearest the requested pixel area on a log scale, so a non-square
    ~1 MP request stays 1K even when its long edge exceeds 1024 px."""
    area = max(1, width * height)
    return min(_RESOLUTION_TIERS, key=lambda tier: abs(math.log(area / tier[0])))[1]


def _select_size_preset(width: int, height: int, presets: tuple[str, ...]) -> str:
    """Pick the named size preset whose aspect ratio is closest to the requested one."""
    if not presets:
        presets = _STANDARD_SIZE_PRESETS
    if height <= 0 or width <= 0:
        return presets[0]
    ratio = width / height
    return min(presets, key=lambda preset: abs(_preset_ratio(preset) - ratio))


def _preset_ratio(preset: str) -> float:
    """Aspect ratio of a named size preset, e.g. `landscape_16_9` -> 16/9, `portrait_3_4` -> 3/4."""
    parts = preset.split("_")
    numbers = [int(part) for part in parts[1:] if part.isdigit()]
    if len(numbers) != 2:
        return 1.0  # `square` and `square_hd`
    longer, shorter = max(numbers), min(numbers)
    return longer / shorter if parts[0] == "landscape" else shorter / longer


def _select_aspect_ratio(width: int, height: int, allowed: list[str] | None) -> str | None:
    """Pick the closest allowed aspect ratio, falling back to the exact reduced ratio."""
    if width <= 0 or height <= 0:
        return None
    divisor = gcd(width, height)
    exact = f"{width // divisor}:{height // divisor}"
    if not allowed:
        return exact
    ratio = width / height
    candidates = [(value, _parse_ratio(value)) for value in allowed]
    parsed = [(value, parsed_ratio) for value, parsed_ratio in candidates if parsed_ratio is not None]
    if not parsed:
        return exact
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
