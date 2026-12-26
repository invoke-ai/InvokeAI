from __future__ import annotations

import http.client
import json
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from copy import deepcopy
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Callable

from PIL import Image

from invokeai.app.invocations.remote_worker.errors import RemoteInvokeError as RemoteInvokeError
from invokeai.app.invocations.remote_worker.errors import (
    RemoteLocalPreparationError,
    RemoteRetryableError,
    RemoteWorkerAuthenticationError,
)
from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, WorkerDestinationPolicy
from invokeai.app.util.remote_worker_transport import (
    ApprovedHTTPHandler,
    ApprovedHTTPSHandler,
    RequestDeadline,
    check_request_url,
)


class RemoteHTTPError(RemoteInvokeError):
    """An HTTP error returned by the remote server."""

    def __init__(self, status_code: int, path: str, detail: str):
        self.status_code = status_code
        self.response_detail = detail
        super().__init__(f"Remote InvokeAI returned HTTP {status_code} for {path}: {detail[:2000]}")


class RemoteOutcomeUncertainError(RemoteInvokeError):
    """Remote execution may still be active; automatic fallback is unsafe."""


class RemoteEnqueueUncertainError(RemoteOutcomeUncertainError):
    """Remote acceptance could not be established safely."""


class RemoteQueueAdmissionRejectedError(RemoteInvokeError):
    """The worker explicitly admitted no items from this enqueue request."""


class RemoteModelUnavailableError(RemoteInvokeError):
    """A required model could not be resolved on this worker."""


class RemoteModelTransferCapacityError(RemoteInvokeError):
    """The receiver explicitly rejected a transfer due to temporary capacity."""


# The transfer endpoint uses HTTP 422 with a plain detail string. Only known
# pre-admission capacity reasons are safe to retry. Keep legacy receiver
# messages supported; do not infer retryability from substrings or other APIs.
_MODEL_TRANSFER_CAPACITY_REASONS = frozenset(
    {
        "Too many simultaneous model transfer requests",
        "Too many simultaneous directory transfers",
        "Previous transfer cancellation is still being cleaned up; retry shortly",
        "Aggregate model transfer size limit exceeded",
        "Insufficient free disk space while other model transfers reserve storage",
    }
)


# Only fixed receiver messages are safe to display. Never propagate arbitrary
# response text (including validation input, credentials or capability URLs).
_MODEL_TRANSFER_PERMANENT_REASONS = frozenset(
    {
        "Explicit model transfer kind required",
        "Invalid model transfer kind",
        "Invalid model transfer URL",
        "Invalid model transfer host",
        "Invalid model transfer URL path",
        "Invalid model name",
        "Invalid model hash",
        "Invalid model file count",
        "Invalid model file",
        "Invalid model file path",
        "Control character in model file path",
        "Unsafe model file path",
        "Invalid model file size or path",
        "Invalid model file hash",
        "Duplicate model path",
        "Model exceeds transfer size limit",
        "Conflicting model staging paths",
        "Single-file transfers require exactly one non-empty top-level file",
        "An incompatible model transfer is already active",
        "Could not determine available model transfer storage",
        "Insufficient free disk space for model transfer staging and installation",
        "Invalid temporary model transfer port or token path.",
        "Remote Worker destination is not authorized by the administrator.",
        "Remote Worker destination is not authorized in Trusted LAN mode.",
    }
)


# Keep ordinary API payloads small, while allowing large generated media.
_JSON_RESPONSE_LIMIT = 32 * 1024**2
_IMAGE_RESPONSE_LIMIT = 128 * 1024**2
_VIDEO_RESPONSE_LIMIT = 512 * 1024**2
_ERROR_RESPONSE_LIMIT = 2048
_RESPONSE_CHUNK = 1024**2
_MEDIA_REQUEST_DEADLINE_SECONDS = 600.0


def _response_limit(path: str) -> int:
    path = urllib.parse.urlsplit(path).path
    if path.endswith("/full"):
        if path.startswith("/api/v1/images/i/"):
            return _IMAGE_RESPONSE_LIMIT
        if path.startswith("/api/v1/videos/i/"):
            return _VIDEO_RESPONSE_LIMIT
    return _JSON_RESPONSE_LIMIT


def _read_response(
    response: Any,
    limit: int,
    *,
    output: BinaryIO | None = None,
    check_canceled: Callable[[], None] | None = None,
) -> bytes:
    # Stream to the supplied file instead of retaining the response
    # in memory when importing large videos.
    # HTTPResponse.length is None for chunked and close-delimited bodies.
    # Never trust a declared length as the sole size check.
    length = getattr(response, "length", None)
    if type(length) is int and length > limit:
        raise RemoteInvokeError("Remote InvokeAI response exceeds the size limit.")
    result = bytearray()
    received = 0

    if check_canceled is not None:
        check_canceled()

    while True:
        chunk = response.read(min(_RESPONSE_CHUNK, limit - received + 1))

        if check_canceled is not None:
            check_canceled()

        if not chunk:
            break
        received += len(chunk)
        if received > limit:
            raise RemoteInvokeError("Remote InvokeAI response exceeds the size limit.")
        if output is None:
            result.extend(chunk)
        else:
            output.write(chunk)
    if type(length) is int and received != length:
        raise RemoteRetryableError("Remote InvokeAI returned an incomplete response.")
    return bytes(result)


def _read_error_detail(error: urllib.error.HTTPError) -> str:
    try:
        return error.read(_ERROR_RESPONSE_LIMIT).decode("utf-8", errors="replace")
    except Exception:
        return str(error)
    finally:
        error.close()


@dataclass(frozen=True)
class RemoteCredentials:
    email: str
    password: str
    remember_me: bool = True


@dataclass(frozen=True)
class RemoteConfig:
    base_url: str
    user_id: str = ""

    @classmethod
    def from_url(cls, base_url: str, user_id: str = "") -> "RemoteConfig":
        url = base_url.strip().rstrip("/")
        if not url:
            raise RemoteInvokeError("Remote InvokeAI URL is not configured.")
        return cls(base_url=url, user_id=user_id)


def _http_origin(url: str) -> tuple[str, str | None, int | None]:
    parsed = urllib.parse.urlsplit(url)
    port = parsed.port
    if port is None:
        port = {"http": 80, "https": 443}.get(parsed.scheme)
    return parsed.scheme, parsed.hostname, port


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep authenticated requests within the configured worker's origin.
        try:
            target = urllib.parse.urlsplit(newurl)
            same_origin = (
                target.username is None
                and target.password is None
                and _http_origin(req.full_url) == _http_origin(newurl)
            )
        except ValueError:
            same_origin = False
        if not same_origin:
            fp.close()
            raise RemoteInvokeError(
                "Remote InvokeAI redirected to a different or invalid origin; configure the final worker URL."
            )
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            # Skip the unused redirect body and let urllib close the response.
            fp.read = BytesIO().read
        return redirected


class RemoteInvokeClient:
    def __init__(self, config: RemoteConfig, request_timeout_seconds: float = 30.0):
        self.config = config
        self.request_timeout_seconds = request_timeout_seconds
        self._auth_checked = False
        self._multiuser = False
        self._token = ""
        self.authorize_login: Callable[[], None] | None = None

    def _load_credentials(self) -> RemoteCredentials:
        if not self.config.user_id:
            raise RemoteWorkerAuthenticationError("A local user identity is required for remote worker authentication.")

        from invokeai.app.invocations.remote_worker.credential_vault import get_saved_credentials

        # A token can outlive edits to the vault, but a new login must use its current credentials.
        entry = get_saved_credentials(self.config.user_id, self.config.base_url)
        if entry is None:
            raise RemoteWorkerAuthenticationError(
                f"Remote InvokeAI at {self.config.base_url} requires login. "
                "Open Remote Workers, enter this worker's email and password, and save them."
            )
        return RemoteCredentials(
            email=str(entry["email"]),
            password=str(entry["password"]),
            remember_me=bool(entry.get("remember_me", True)),
        )

    def _headers(self, json_body: bool = False, include_auth: bool = True) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if json_body:
            headers["Content-Type"] = "application/json"
        if include_auth and self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request_raw(
        self,
        method: str,
        path: str,
        body: Any = None,
        json_body: bool = False,
        include_auth: bool = True,
        content_type: str | None = None,
        content_length: int | None = None,
        response_path: Path | None = None,
        check_canceled: Callable[[], None] | None = None,
    ) -> bytes:
        from invokeai.app.services.config.config_default import get_config
        from invokeai.app.util.remote_worker_security import (
            require_remote_model_transfer_enabled,
            require_remote_workers_enabled,
        )

        config = get_config()
        try:
            require_remote_workers_enabled(config)
            if method.upper() == "POST" and path == "/api/v1/remote_workers/models/transfer":
                require_remote_model_transfer_enabled(config)
            destination = WorkerDestinationPolicy(
                config.remote_worker_allowed_urls,
                config.remote_worker_hostname_addresses,
                mode=config.remote_worker_security_mode,
            ).authorize(self.config.base_url)
            url = f"{destination.base_url}{path}"
            check_request_url(destination, url)
        except RemoteWorkerPolicyError as exc:
            raise RemoteInvokeError(str(exc)) from exc
        response_limit = _response_limit(path)
        is_media = response_limit != _JSON_RESPONSE_LIMIT or (
            content_type is not None and content_type.startswith("multipart/form-data")
        )

        timeout = self.request_timeout_seconds
        if is_media:
            timeout = max(timeout, _MEDIA_REQUEST_DEADLINE_SECONDS)

        deadline = RequestDeadline(timeout)

        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            ApprovedHTTPHandler(destination, deadline),
            ApprovedHTTPSHandler(destination, deadline),
            _SameOriginRedirectHandler(),
        )
        headers = self._headers(json_body=json_body, include_auth=include_auth)
        if content_type is not None:
            headers["Content-Type"] = content_type
        if content_length is not None:
            headers["Content-Length"] = str(content_length)
        request = urllib.request.Request(
            url=url,
            data=body,
            headers=headers,
            method=method,
        )
        try:
            with deadline:
                try:
                    with opener.open(
                        request,
                        timeout=self.request_timeout_seconds,
                    ) as response:
                        if response_path is None:
                            return _read_response(response, response_limit)

                        with response_path.open("wb") as output:
                            return _read_response(
                                response,
                                response_limit,
                                output=output,
                                check_canceled=check_canceled,
                            )
                except urllib.error.HTTPError as exc:
                    # Read bounded error details while the deadline is
                    # still active. Preserve HTTP status for callers.
                    detail = _read_error_detail(exc)
                    raise urllib.error.HTTPError(
                        exc.url,
                        exc.code,
                        exc.msg,
                        exc.headers,
                        BytesIO(detail.encode("utf-8")),
                    ) from exc
        except TimeoutError as exc:
            raise RemoteInvokeError(f"Remote InvokeAI HTTP request timed out: {exc}") from exc
        except RemoteWorkerPolicyError as exc:
            raise RemoteInvokeError(str(exc)) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc, urllib.error.HTTPError):
                raise
            raise RemoteInvokeError(f"Could not reach remote InvokeAI at {url}: {exc}") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise RemoteInvokeError("Remote InvokeAI HTTP request failed.") from exc

    def _login(self) -> None:
        # Authentication-mode discovery and token expiry may happen long after
        # the caller started the request. Never load or resend saved passwords
        # on behalf of a revoked primary account.
        if self.authorize_login is not None:
            self.authorize_login()
        credentials = self._load_credentials()
        payload = json.dumps(
            {
                "email": credentials.email,
                "password": credentials.password,
                "remember_me": credentials.remember_me,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        if self.authorize_login is not None:
            self.authorize_login()
        try:
            raw = self._request_raw(
                "POST",
                "/api/v1/auth/login",
                body=payload,
                json_body=True,
                include_auth=False,
            )
        except urllib.error.HTTPError as exc:
            detail = _read_error_detail(exc)
            raise RemoteInvokeError(
                f"Remote InvokeAI login failed with HTTP {exc.code} for {self.config.base_url}: {detail[:2000]}"
            ) from exc

        try:
            data = json.loads(raw.decode("utf-8"))
            token = str(data.get("token", "")).strip() if isinstance(data, dict) else ""
        except Exception as exc:
            raise RemoteInvokeError("Remote InvokeAI login returned invalid JSON") from exc
        if not token:
            raise RemoteInvokeError("Remote InvokeAI login succeeded but did not return a token")
        self._token = token

    def _ensure_auth_mode(self) -> None:
        if self._auth_checked:
            if self._multiuser and not self._token:
                self._login()
            return

        # Determine authentication mode from the status response, not endpoint availability.
        try:
            raw = self._request_raw("GET", "/api/v1/auth/status", include_auth=False)
        except urllib.error.HTTPError as exc:
            # A missing status endpoint is treated as single-user mode.
            if exc.code in (404, 405):
                exc.close()
                self._multiuser = False
                self._auth_checked = True
                self._token = ""
                return
            detail = _read_error_detail(exc)
            raise RemoteInvokeError(
                f"Could not determine remote InvokeAI authentication mode: HTTP {exc.code} from "
                f"/api/v1/auth/status: {detail[:2000]}"
            ) from exc

        try:
            status = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise RemoteInvokeError("Remote InvokeAI auth status returned invalid JSON") from exc
        if not isinstance(status, dict) or "multiuser_enabled" not in status:
            raise RemoteInvokeError("Remote InvokeAI auth status did not include the v7 'multiuser_enabled' field")

        self._multiuser = bool(status.get("multiuser_enabled"))
        if self._multiuser and bool(status.get("setup_required")):
            raise RemoteWorkerAuthenticationError(
                f"Remote InvokeAI at {self.config.base_url} has multi-user mode enabled but initial admin setup is still required"
            )
        self._auth_checked = True
        if self._multiuser and not self._token:
            self._login()

    def _request(
        self,
        method: str,
        path: str,
        body: Any = None,
        json_body: bool = False,
        content_type: str | None = None,
        content_length: int | None = None,
        response_path: Path | None = None,
        check_canceled: Callable[[], None] | None = None,
    ) -> bytes:
        self._ensure_auth_mode()
        try:
            return self._request_raw(
                method,
                path,
                body=body,
                json_body=json_body,
                include_auth=True,
                content_type=content_type,
                content_length=content_length,
                response_path=response_path,
                check_canceled=check_canceled,
            )
        except urllib.error.HTTPError as exc:
            # In multi-user mode, a 401 usually means the cached JWT expired. Re-login
            # once and replay the exact request. Do not loop indefinitely on bad credentials.
            if exc.code == 401 and self._multiuser:
                exc.close()
                self._token = ""
                self._login()
                try:
                    return self._request_raw(
                        method,
                        path,
                        body=body,
                        json_body=json_body,
                        include_auth=True,
                        content_type=content_type,
                        content_length=content_length,
                        response_path=response_path,
                        check_canceled=check_canceled,
                    )
                except urllib.error.HTTPError as retry_exc:
                    exc = retry_exc
            detail = _read_error_detail(exc)
            if exc.code in {403, 422} and method.upper() == "POST" and path == "/api/v1/remote_workers/models/transfer":
                try:
                    response = json.loads(detail)
                except json.JSONDecodeError:
                    response = None
                reason = response.get("detail") if isinstance(response, dict) else None
                if exc.code == 422:
                    if isinstance(reason, str):
                        if reason in _MODEL_TRANSFER_CAPACITY_REASONS:
                            raise RemoteModelTransferCapacityError(reason) from None
                        if reason in _MODEL_TRANSFER_PERMANENT_REASONS:
                            raise RemoteModelUnavailableError(f"Model transfer rejected: {reason}") from None
                    # Unknown strings and structured validation input may carry
                    # secrets. Suppress the raw HTTP exception in tracebacks too.
                    raise RemoteModelUnavailableError("Model transfer rejected (HTTP 422).") from None
                # Only explicit receiver policy/role denials are terminal missing-model failures.
                # Preserve generic HTTP errors for unknown responses and other endpoints.
                code = reason.get("code") if isinstance(reason, dict) else None
                if code == "remote_worker_model_transfers_disabled":
                    raise RemoteModelUnavailableError(
                        "Model transfers are disabled on this worker. Ask its administrator to install the model."
                    ) from exc
                if code == "remote_workers_disabled":
                    raise RemoteModelUnavailableError(
                        "Remote Workers are disabled on this worker. Ask its administrator to enable the feature."
                    ) from exc
                if reason == "Admin privileges required":
                    raise RemoteModelUnavailableError(
                        "Installing models requires a worker administrator. Ask them to install the required model."
                    ) from exc
            request_path = urllib.parse.urlsplit(path).path
            if request_path.startswith("/api/v1/queue/") and (
                (method.upper() == "POST" and request_path.endswith("/enqueue_batch"))
                or (method.upper() == "GET" and request_path.endswith("/enqueue_batch/receipt"))
            ):
                raise RemoteHTTPError(exc.code, path, detail) from exc

            raise RemoteInvokeError(f"Remote InvokeAI returned HTTP {exc.code} for {path}: {detail[:2000]}") from exc

    def _request_json_value(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        body = None
        json_body = payload is not None
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        raw = self._request(method, path, body=body, json_body=json_body)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception as exc:
            preview = raw[:500].decode("utf-8", errors="replace")
            raise RemoteInvokeError(f"Expected JSON from remote InvokeAI for {path}, got: {preview}") from exc

    def _request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = self._request_json_value(method, path, payload)
        if not isinstance(data, dict):
            raise RemoteInvokeError(f"Expected a JSON object from remote InvokeAI for {path}")
        return data

    def list_models(self) -> list[dict[str, Any]]:
        data = self._request_json_value("GET", "/api/v2/models/")
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict)]
        if isinstance(data, dict):
            for key in ("models", "items", "data"):
                value = data.get(key)
                if isinstance(value, list):
                    return [x for x in value if isinstance(x, dict)]
        raise RemoteInvokeError("Remote /api/v2/models/ response did not contain a model list")

    def get_model(self, key: str) -> dict[str, Any]:
        encoded = urllib.parse.quote(str(key), safe="")
        return self._request_json("GET", f"/api/v2/models/i/{encoded}")

    def get_model_layout(self, key: str) -> dict[str, Any]:
        """Return the Remote Workers layout signature for one registered model."""
        encoded = urllib.parse.quote(str(key), safe="")
        return self._request_json("GET", f"/api/v1/remote_workers/models/{encoded}/layout")

    def get_model_by_hash(self, model_hash: str) -> dict[str, Any] | None:
        """Return the remote model record with this content hash, or None when it is absent."""
        encoded = urllib.parse.quote(str(model_hash), safe="")
        try:
            return self._request_json("GET", f"/api/v2/models/get_by_hash?hash={encoded}")
        except RemoteInvokeError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise

    def install_model_transfer(self, manifest: dict[str, Any]) -> dict[str, Any]:
        """Submit once; explicit capacity rejections use the queue scheduler's backoff."""
        return self._request_json("POST", "/api/v1/remote_workers/models/transfer", payload=manifest)

    def get_model_transfer_job(self, job_id: int) -> dict[str, Any]:
        return self._request_json("GET", f"/api/v1/remote_workers/diffusers/install/{int(job_id)}")

    def cancel_model_transfer(self, job_id: int) -> None:
        """Stop one guarded transfer, preserving completed installed models."""
        self._request("DELETE", f"/api/v1/remote_workers/diffusers/install/{int(job_id)}")

    @staticmethod
    def _model_payload(detail: dict[str, Any]) -> dict[str, Any]:
        nested = detail.get("model")
        return nested if isinstance(nested, dict) else detail

    def remap_model_identifiers(
        self,
        graph: dict[str, Any],
        missing_model_handler: Callable[[dict[str, Any]], None] | None = None,
        model_match_validator: Callable[[dict[str, Any], dict[str, Any]], bool] | None = None,
    ) -> list[str]:
        """Replace local model keys with the matching remote installation keys.

        Resolve by model hash first. The hash is portable across InvokeAI installs,
        while the database key/UUID is installation-local. Name+base+type remains a
        compatibility fallback for model identifiers without a usable hash.

        If ``missing_model_handler`` is supplied, it is called once for a required model
        that cannot be found remotely. The handler may transfer/install the model; resolution
        is then retried before the graph is rejected.

        ``model_match_validator`` can reject a same-hash candidate when installation-local
        details (such as directory layout) are incompatible with the primary model.
        """
        remote_models = self.list_models()
        details_cache: dict[str, dict[str, Any]] = {}
        messages: list[str] = []
        handled_missing: set[str] = set()

        def detail_for(model: dict[str, Any]) -> dict[str, Any]:
            key = str(model.get("key", ""))
            if not key:
                return model
            if key not in details_cache:
                try:
                    details_cache[key] = self.get_model(key)
                except RemoteInvokeError:
                    details_cache[key] = model
            return details_cache[key]

        def refresh_models() -> None:
            nonlocal remote_models
            remote_models = self.list_models()
            details_cache.clear()

        def identifier_from(detail: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
            detail = self._model_payload(detail)
            result = deepcopy(fallback)
            for k in ("key", "hash", "name", "base", "type", "submodel_type"):
                if k in detail and detail[k] is not None:
                    result[k] = detail[k]
            return result

        def candidate_is_compatible(value: dict[str, Any], detail: dict[str, Any]) -> bool:
            local_hash = str(value.get("hash") or "").strip()
            if model_match_validator is None or not local_hash:
                return True
            return bool(model_match_validator(deepcopy(value), self._model_payload(detail)))

        def resolve(value: dict[str, Any]) -> dict[str, Any] | None:
            local_hash = str(value.get("hash") or "").strip()
            if local_hash:
                # Do not use /get_by_hash here: that endpoint returns only the first
                # record, but multiple installs can legitimately share a weight hash
                # while having different directory layouts.
                for model in remote_models:
                    payload = self._model_payload(model)
                    if str(payload.get("hash") or "").strip() != local_hash:
                        continue
                    detail = detail_for(model)
                    if candidate_is_compatible(value, detail):
                        return detail

            local_name = value.get("name")
            local_base = value.get("base")
            local_type = value.get("type")
            candidates = [
                model
                for model in remote_models
                if self._model_payload(model).get("name") == local_name
                and self._model_payload(model).get("base") == local_base
                and self._model_payload(model).get("type") == local_type
            ]
            verified: list[dict[str, Any]] = []
            for candidate in candidates:
                detail = detail_for(candidate)
                payload = self._model_payload(detail)
                remote_hash = str(payload.get("hash") or "").strip()
                if local_hash and remote_hash and local_hash != remote_hash:
                    continue
                if not candidate_is_compatible(value, detail):
                    continue
                verified.append(detail)

            if len(verified) == 1:
                return verified[0]
            if len(verified) > 1:
                raise RemoteInvokeError(
                    f"Remote worker has multiple matching models named '{local_name}'. "
                    "Hash-based resolution could not disambiguate them."
                )
            return None

        def remap(value: Any) -> Any:
            if isinstance(value, list):
                return [remap(x) for x in value]
            if not isinstance(value, dict):
                return value

            if all(k in value for k in ("key", "name", "base", "type")):
                local_name = str(value.get("name") or value.get("key") or "model")
                local_hash = str(value.get("hash") or "").strip()
                resolved = resolve(value)

                missing_identity = local_hash or str(value.get("key") or local_name)
                if resolved is None and missing_model_handler is not None and missing_identity not in handled_missing:
                    handled_missing.add(missing_identity)
                    missing_model_handler(deepcopy(value))
                    refresh_models()
                    resolved = resolve(value)

                if resolved is None:
                    if local_hash:
                        raise RemoteModelUnavailableError(
                            f"Remote worker does not have required model '{local_name}' with hash {local_hash}"
                        )
                    raise RemoteModelUnavailableError(
                        f"Remote worker does not have required model '{local_name}' "
                        f"(base={value.get('base')}, type={value.get('type')})"
                    )

                old_key = str(value.get("key"))
                mapped = identifier_from(resolved, value)
                new_key = str(mapped.get("key"))
                remote_hash = str(mapped.get("hash") or "").strip()
                if local_hash and remote_hash and local_hash != remote_hash:
                    raise RemoteInvokeError(
                        f"Remote model '{local_name}' resolved to hash {remote_hash}, expected {local_hash}"
                    )
                if new_key != old_key:
                    method = "hash" if local_hash else "name/base/type"
                    messages.append(f"{local_name}: {old_key} -> {new_key} ({method})")
                return mapped

            return {k: remap(v) for k, v in value.items()}

        nodes = graph.get("nodes")
        if not isinstance(nodes, dict):
            raise RemoteInvokeError("Executable graph has no nodes object")
        for node_id, node in list(nodes.items()):
            nodes[node_id] = remap(node)
        return messages

    def cancel_queue_item(self, item_id: int | str, queue_id: str = "default") -> dict[str, Any]:
        """Cancel only this remote queue item, using this client's worker session."""
        queue_path = urllib.parse.quote(queue_id, safe="")
        return self._request_json("PUT", f"/api/v1/queue/{queue_path}/i/{int(item_id)}/cancel")

    def delete_queue_item(self, item_id: int | str, queue_id: str = "default") -> None:
        """Remove one finished worker queue record; do not prune anyone else's history."""
        queue_path = urllib.parse.quote(queue_id, safe="")
        self._request("DELETE", f"/api/v1/queue/{queue_path}/i/{int(item_id)}")

    def get_item(self, item_id: int | str, queue_id: str = "default") -> dict[str, Any]:
        expected_id = int(item_id)
        item = self._request_json("GET", f"/api/v1/queue/{urllib.parse.quote(queue_id)}/i/{expected_id}")
        if type(item.get("item_id")) is not int or item["item_id"] != expected_id or item.get("queue_id") != queue_id:
            raise RemoteInvokeError("Remote response does not match the requested queue item identity")
        return item

    def get_generation_worker_capacity(self) -> int:
        """Return remote generation capacity, or one if the capacity endpoint is unavailable (404/405)."""
        try:
            payload = self._request_json("GET", "/api/v1/remote_workers/capacity")
        except RemoteInvokeError as exc:
            if "HTTP 404" in str(exc) or "HTTP 405" in str(exc):
                return 1
            raise
        count = payload.get("generation_workers")
        if type(count) is not int or not 1 <= count <= 16:
            raise RemoteInvokeError("Remote generation worker capacity was not an integer from 1 to 16")
        return count

    def get_current_item(self, queue_id: str = "default") -> dict[str, Any] | None:
        data = self._request_json_value("GET", f"/api/v1/queue/{urllib.parse.quote(queue_id)}/current")
        if data is None:
            return None
        if not isinstance(data, dict):
            raise RemoteInvokeError("Expected current queue item to be a JSON object or null")
        return data

    def list_progress_previews(self, queue_id: str = "default") -> list[dict[str, Any]]:
        """Return retained progress previews for the authenticated user."""
        data = self._request_json_value("GET", f"/api/v1/queue/{urllib.parse.quote(queue_id)}/previews")
        if not isinstance(data, list):
            raise RemoteInvokeError("Remote progress previews endpoint did not return a JSON list")
        return [entry for entry in data if isinstance(entry, dict)]

    def get_progress_preview(self, item_id: int, queue_id: str = "default") -> dict[str, Any] | None:
        """Return the latest retained progress preview for one remote queue item, if available."""
        wanted = int(item_id)
        for entry in self.list_progress_previews(queue_id=queue_id):
            try:
                if int(entry.get("item_id")) == wanted:
                    return entry
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _enqueue_item_id(result: dict[str, Any]) -> int:
        item_ids = result.get("item_ids")
        if (
            not isinstance(item_ids, list)
            or len(item_ids) != 1
            or type(item_ids[0]) is not int
            or item_ids[0] <= 0
            or result.get("enqueued", 1) != 1
            or result.get("requested", 1) != 1
        ):
            raise RemoteInvokeError("Remote enqueue returned an invalid item identity")
        return item_ids[0]

    def _get_enqueue_receipt_item(self, queue_path: str, idempotency_key: str) -> int | None:
        query = urllib.parse.urlencode({"idempotency_key": idempotency_key})
        path = f"{queue_path}/enqueue_batch/receipt?{query}"

        try:
            receipt = self._request_json("GET", path)
        except RemoteHTTPError as exc:
            if exc.status_code != 404:
                raise

            try:
                detail = json.loads(exc.response_detail)
            except json.JSONDecodeError:
                raise exc

            # A missing route is not evidence of native receipt support.
            if detail == {"detail": "Enqueue receipt not found"}:
                return None
            raise

        return self._enqueue_item_id(receipt)

    def acknowledge_enqueue(self, idempotency_key: str, queue_id: str = "default") -> None:
        queue_path = urllib.parse.quote(queue_id, safe="")
        body = json.dumps(
            {"idempotency_key": idempotency_key},
            separators=(",", ":"),
        ).encode("utf-8")
        self._request(
            "POST",
            f"/api/v1/queue/{queue_path}/enqueue_batch/acknowledge",
            body=body,
            json_body=True,
        )

    def enqueue_graph(
        self,
        graph: dict[str, Any],
        queue_id: str = "default",
        origin: str = "invokeai-remote-worker-node",
        destination: str | None = None,
        workflow: dict[str, Any] | None = None,
        *,
        is_canceled: Callable[[], bool] | None = None,
        idempotency_key: str | None = None,
    ) -> int:
        if idempotency_key is None:
            idempotency_key = f"remote-worker:{secrets.token_hex(16)}"
        batch: dict[str, Any] = {
            "graph": graph,
            "runs": 1,
            "origin": origin,
            "idempotency_key": idempotency_key,
        }
        if destination is not None:
            batch["destination"] = destination
        if workflow is not None:
            batch["workflow"] = workflow

        payload = {"batch": batch}
        queue_path = f"/api/v1/queue/{urllib.parse.quote(queue_id, safe='')}"

        def submit() -> int | None:
            result = self._request_json(
                "POST",
                f"{queue_path}/enqueue_batch",
                payload=payload,
            )
            if result.get("requested") == 1 and result.get("enqueued") == 0 and result.get("item_ids") == []:
                return None
            return self._enqueue_item_id(result)

        # Establish authentication before beginning an ambiguous operation.
        self._ensure_auth_mode()

        try:
            item_id = submit()
        except RemoteHTTPError as exc:
            if exc.status_code == 409:
                try:
                    response = json.loads(exc.response_detail)
                except json.JSONDecodeError:
                    response = None
                # The worker's maintenance guard runs before enqueue admission.
                # Do not classify other conflicts or ambiguous replays as retryable.
                if isinstance(response, dict) and response.get("detail") == "Image storage maintenance is active":
                    raise RemoteQueueAdmissionRejectedError("Remote image storage maintenance is active") from exc
            # These initial responses explicitly reject queue admission.
            if exc.status_code in {400, 401, 403, 404, 405, 409, 422, 429}:
                raise
        except Exception:
            # Unexpected transport failures may also occur after the POST was accepted.
            # Reconcile using the existing receipt path, never a fresh dispatch key.
            pass
        else:
            if item_id is None:
                raise RemoteQueueAdmissionRejectedError("Remote queue did not accept the graph")
            return item_id

        message = (
            "Remote enqueue outcome could not be confirmed. "
            f"Queue: {queue_id}; dispatch key: {idempotency_key}. "
            "Check the worker queue before retrying this job."
        )

        try:
            item_id = self._get_enqueue_receipt_item(queue_path, idempotency_key)
            if item_id is not None:
                return item_id

            # Only a native missing-receipt response permits replay.
            # Reuse the exact prepared graph and dispatch identity.
            if is_canceled is None or not is_canceled():
                try:
                    item_id = submit()
                except RemoteHTTPError as exc:
                    if exc.status_code == 409:
                        raise
                except RemoteInvokeError:
                    pass
                else:
                    if item_id is not None:
                        return item_id

            # A rejection of a replay does not establish that the original
            # request was rejected. Check its receipt again.
            item_id = self._get_enqueue_receipt_item(queue_path, idempotency_key)
            if item_id is not None:
                return item_id

            # Cancellation does not necessarily stop an already submitted
            # native enqueue transaction. Allow one delayed reconciliation,
            # without submitting another graph.
            if is_canceled is not None and is_canceled():
                time.sleep(0.25)
                item_id = self._get_enqueue_receipt_item(queue_path, idempotency_key)
                if item_id is not None:
                    return item_id
        except Exception as exc:
            raise RemoteEnqueueUncertainError(message) from exc

        raise RemoteEnqueueUncertainError(message)

    @staticmethod
    def media_names_from_output(output: Any, media: str) -> list[str]:
        """Read media fields from direct, collection and named workflow outputs."""
        if not isinstance(output, dict):
            return []
        key = f"{media}_name"
        names: dict[str, None] = {}

        def visit(value: Any) -> None:
            if isinstance(value, dict):
                name = value.get(key)
                if isinstance(name, str) and name:
                    names[name] = None
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        for field in (media, f"{media}s", "collection", "values", "value"):
            visit(output.get(field))
        name = output.get(key)
        if isinstance(name, str) and name:
            names[name] = None
        return list(names)

    @staticmethod
    def _extract_media_names(item: dict[str, Any], media: str) -> list[str]:
        session = item.get("session", {})
        results = session.get("results", {}) if isinstance(session, dict) else {}
        if not isinstance(results, dict):
            raise RemoteInvokeError("Remote queue item has no session.results object")
        return list(
            dict.fromkeys(
                name
                for output in results.values()
                for name in RemoteInvokeClient.media_names_from_output(output, media)
            )
        )

    @staticmethod
    def extract_image_names(item: dict[str, Any]) -> list[str]:
        """Return unique image names, including intermediate outputs for cleanup."""
        return RemoteInvokeClient._extract_media_names(item, "image")

    @staticmethod
    def extract_video_names(item: dict[str, Any]) -> list[str]:
        """Return unique video names, including intermediate outputs for cleanup."""
        return RemoteInvokeClient._extract_media_names(item, "video")

    def get_video_metadata(self, video_name: str) -> str | None:
        """Fetch the remote video record metadata before the native local import."""
        encoded_name = urllib.parse.quote(video_name, safe="")
        value = self._request_json_value("GET", f"/api/v1/videos/i/{encoded_name}/metadata")
        if value is None:
            return None
        if not isinstance(value, dict):
            raise RemoteInvokeError(f"Remote video '{video_name}' returned invalid metadata")
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

    def get_video_dto(self, video_name: str) -> dict[str, Any]:
        encoded_name = urllib.parse.quote(video_name, safe="")
        return self._request_json("GET", f"/api/v1/videos/i/{encoded_name}")

    def download_video(
        self,
        video_name: str,
        destination: Path,
        *,
        check_canceled: Callable[[], None] | None = None,
    ) -> None:
        """Stream a remote video into a caller-owned staging file."""
        encoded_name = urllib.parse.quote(video_name, safe="")
        self._request(
            "GET",
            f"/api/v1/videos/i/{encoded_name}/full",
            response_path=destination,
            check_canceled=check_canceled,
        )

    def delete_video(self, video_name: str) -> dict[str, Any]:
        encoded_name = urllib.parse.quote(video_name, safe="")
        return self._request_json("DELETE", f"/api/v1/videos/i/{encoded_name}")

    def upload_input_image(self, image: Image.Image) -> str:
        """Upload an intermediate input image and return its assigned remote name.

        Intermediate inputs are excluded from finished Gallery results.
        """
        png = BytesIO()
        try:
            image.save(png, format="PNG")
        except Exception as exc:
            raise RemoteLocalPreparationError(f"Could not encode source image as PNG: {exc}") from exc
        boundary = f"irw-{secrets.token_hex(16)}"
        prefix = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="remote-input.png"\r\n'
            "Content-Type: image/png\r\n\r\n"
        ).encode("utf-8")
        body = prefix + png.getvalue() + f"\r\n--{boundary}--\r\n".encode("utf-8")
        query = urllib.parse.urlencode({"image_category": "user", "is_intermediate": "true"})
        path = f"/api/v1/images/upload?{query}"
        raw = self._request("POST", path, body=body, content_type=f"multipart/form-data; boundary={boundary}")
        try:
            record = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise RemoteInvokeError("Remote image upload did not return valid JSON") from exc
        remote_name = record.get("image_name") if isinstance(record, dict) else None
        if not isinstance(remote_name, str) or not remote_name:
            raise RemoteInvokeError("Remote image upload did not return image_name")
        return remote_name

    def upload_input_video(self, video_path: Path) -> str:
        """Stream a local source video to the remote as an intermediate input."""
        path = Path(video_path)
        try:
            file_size = path.stat().st_size
        except OSError as exc:
            raise RemoteLocalPreparationError(f"Could not read source video '{path}': {exc}") from exc

        boundary = f"irw-{secrets.token_hex(16)}"
        prefix = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="remote-input.mp4"\r\n'
            "Content-Type: video/mp4\r\n\r\n"
        ).encode("utf-8")
        suffix = f"\r\n--{boundary}--\r\n".encode("utf-8")

        class MultipartVideoBody:
            def __iter__(self):
                yield prefix
                try:
                    with path.open("rb") as source:
                        while chunk := source.read(1024 * 1024):
                            yield chunk
                except OSError as exc:
                    raise RemoteLocalPreparationError(f"Could not read source video '{path}': {exc}") from exc
                yield suffix

        query = urllib.parse.urlencode({"video_category": "user", "is_intermediate": "true"})
        raw = self._request(
            "POST",
            f"/api/v1/videos/upload?{query}",
            body=MultipartVideoBody(),
            content_type=f"multipart/form-data; boundary={boundary}",
            content_length=len(prefix) + file_size + len(suffix),
        )
        try:
            record = json.loads(raw.decode("utf-8"))
        except (UnicodeError, ValueError) as exc:
            raise RemoteInvokeError("Remote video upload did not return valid JSON") from exc
        remote_name = record.get("video_name") if isinstance(record, dict) else None
        if not isinstance(remote_name, str) or not remote_name:
            raise RemoteInvokeError("Remote video upload did not return video_name")
        return remote_name

    def get_image_metadata(self, image_name: str) -> str | None:
        """Fetch the exact image record metadata, not PNG/PIL metadata."""
        encoded_name = urllib.parse.quote(image_name, safe="")
        value = self._request_json_value("GET", f"/api/v1/images/i/{encoded_name}/metadata")
        if value is None:
            return None
        if not isinstance(value, dict):
            raise RemoteInvokeError(f"Remote image '{image_name}' returned invalid metadata")
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

    def get_image_dto(self, image_name: str) -> dict[str, Any]:
        encoded_name = urllib.parse.quote(image_name, safe="")
        return self._request_json("GET", f"/api/v1/images/i/{encoded_name}")

    def delete_image(self, image_name: str) -> dict[str, Any]:
        """Delete an image through InvokeAI's normal image service API.

        This removes the image record and lets InvokeAI clean up its associated
        stored/thumbnail/cache files through the same path the UI uses.
        """
        encoded_name = urllib.parse.quote(image_name, safe="")
        return self._request_json("DELETE", f"/api/v1/images/i/{encoded_name}")

    def download_image(self, image_name: str) -> Image.Image:
        encoded_name = urllib.parse.quote(image_name, safe="")
        raw = self._request("GET", f"/api/v1/images/i/{encoded_name}/full")
        try:
            with Image.open(BytesIO(raw)) as image:
                image.load()
                return image.copy()
        except Exception as exc:
            raise RemoteInvokeError(f"Downloaded remote image '{image_name}' could not be decoded") from exc
