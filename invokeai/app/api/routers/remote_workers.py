"""Remote Worker settings, credentials, availability and model transfer APIs.

Credential status responses expose only the saved indicator and email.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, HTTPException, Query
from fastapi.routing import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from invokeai.app.api.auth_dependencies import (
    TOKEN_REVOKED_DETAIL,
    AdminUserOrDefault,
    CurrentUserOrDefault,
    resolve_authorized_user,
)
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.config.config_default import get_config
from invokeai.app.util.remote_worker_security import (
    RemoteModelTransfersDisabledError,
    RemoteWorkerPolicyError,
    RemoteWorkersDisabledError,
    WorkerDestination,
    WorkerDestinationPolicy,
    canonical_worker_url,
    require_remote_model_transfer_enabled,
    require_remote_workers_enabled,
)


def _require_remote_workers_api_enabled() -> None:
    try:
        require_remote_workers_enabled(get_config())
    except RemoteWorkersDisabledError as exc:
        raise HTTPException(
            status_code=403,
            detail={"code": "remote_workers_disabled", "message": str(exc)},
        ) from exc


def _require_model_transfer_api_enabled() -> None:
    try:
        require_remote_model_transfer_enabled(get_config())
    except RemoteWorkersDisabledError as exc:
        raise HTTPException(status_code=403, detail={"code": "remote_workers_disabled", "message": str(exc)}) from exc
    except RemoteModelTransfersDisabledError as exc:
        raise HTTPException(
            status_code=403, detail={"code": "remote_worker_model_transfers_disabled", "message": str(exc)}
        ) from exc


remote_workers_router = APIRouter(
    prefix="/v1/remote_workers",
    tags=["remote_workers"],
    dependencies=[Depends(_require_remote_workers_api_enabled)],
    responses={403: {"description": "Remote Workers disabled or access forbidden"}},
)


class RemoteWorkerCredentialRequest(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    email: str = Field(min_length=1, max_length=320)
    password: str = Field(min_length=1, max_length=4096)
    remember_me: bool = True


class RemoteWorkerCredentialStatus(BaseModel):
    saved: bool
    email: str | None = None


def _status(user_id: str, url: str) -> RemoteWorkerCredentialStatus:
    from invokeai.app.invocations.remote_worker.credential_vault import get_saved_credentials

    record = get_saved_credentials(user_id, url)
    return RemoteWorkerCredentialStatus(
        saved=record is not None,
        email=str(record["email"]) if record and isinstance(record.get("email"), str) else None,
    )


class RemoteWorkerAvailability(BaseModel):
    status: Literal["online", "offline", "login_required"]


class RemoteWorkersSettings(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    enabled: bool = False
    dispatch_mode: Literal["distributed", "remote_only"] = Field(default="distributed", alias="dispatchMode")
    worker_urls: str = Field(default="", alias="workerUrls", max_length=32768)
    worker_names: dict[str, str] = Field(default_factory=dict, alias="workerNames")
    disabled_worker_urls: list[str] = Field(default_factory=list, alias="disabledWorkerUrls")
    auto_transfer_missing_models: bool = Field(default=True, alias="autoTransferMissingModels")
    keep_remote_copies: bool = Field(default=False, alias="keepRemoteCopies")
    model_transfer_host: str = Field(default="", alias="modelTransferHost", max_length=2048)


class RemoteWorkersSettingsResponse(RemoteWorkersSettings):
    """User preferences plus read-only administrator capability for this server."""

    admin_auto_transfer_enabled: bool = Field(
        alias="adminAutoTransferEnabled",
        description="Whether the administrator permits automatic model transfers on this server.",
    )


def _destination_policy() -> WorkerDestinationPolicy:
    config = get_config()
    return WorkerDestinationPolicy(
        config.remote_worker_allowed_urls,
        config.remote_worker_hostname_addresses,
        mode=config.remote_worker_security_mode,
    )


@remote_workers_router.get("/settings", response_model=RemoteWorkersSettingsResponse)
def get_remote_worker_settings(current_user: CurrentUserOrDefault) -> RemoteWorkersSettingsResponse:
    from invokeai.app.invocations.remote_worker.credential_vault import get_saved_settings

    saved = get_saved_settings(current_user.user_id)
    settings = RemoteWorkersSettings.model_validate(saved) if saved is not None else RemoteWorkersSettings()
    config = get_config()
    # An inactive host override must not enter a new graph or block a preference edit.
    # Reading preferences does not write to the account vault.
    if not config.remote_worker_auto_transfer_enabled:
        settings = settings.model_copy(update={"model_transfer_host": ""})
    return RemoteWorkersSettingsResponse(
        **settings.model_dump(),
        admin_auto_transfer_enabled=config.remote_workers_enabled and config.remote_worker_auto_transfer_enabled,
    )


def _authorize_remote_account(current_user: CurrentUserOrDefault) -> None:
    # Reuse the authenticated token's account and epoch check at the actual
    # operation boundary, rather than trusting an earlier dependency result.
    if get_config().multiuser and resolve_authorized_user(current_user) is None:
        raise HTTPException(status_code=401, detail=TOKEN_REVOKED_DETAIL)


@remote_workers_router.put("/settings", response_model=RemoteWorkersSettings)
def put_remote_worker_settings(
    current_user: CurrentUserOrDefault,
    body: RemoteWorkersSettings,
) -> RemoteWorkersSettings:
    from invokeai.app.invocations.remote_worker.credential_vault import (
        RemoteWorkerStorageLimitError,
        get_saved_settings,
        save_settings,
    )
    from invokeai.app.util.remote_worker_security import resolve_model_transfer_host

    try:
        config = get_config()
        # Disabled preferences may retain previously saved addresses for repair, but
        # must not introduce new unauthorized destinations. Enabling always revalidates.
        saved = get_saved_settings(current_user.user_id) if not body.enabled else None
        previous = RemoteWorkersSettings.model_validate(saved) if saved is not None else RemoteWorkersSettings()
        if not config.remote_worker_auto_transfer_enabled:
            body = body.model_copy(update={"model_transfer_host": ""})
        elif body.model_transfer_host:
            try:
                resolve_model_transfer_host(body.model_transfer_host, config.remote_worker_model_transfer_host)
            except RemoteWorkerPolicyError:
                if body.enabled or body.model_transfer_host != previous.model_transfer_host:
                    raise
        policy = _destination_policy()
        previous_urls = set()
        for url in re.split(r"[,;\n\r]+", previous.worker_urls):
            if url.strip():
                try:
                    previous_urls.add(canonical_worker_url(url))
                except RemoteWorkerPolicyError:
                    # Legacy malformed addresses are never accepted as a valid identity.
                    continue
        for url in re.split(r"[,;\n\r]+", body.worker_urls):
            if url.strip():
                canonical = canonical_worker_url(url)
                try:
                    policy.authorize(canonical)
                except RemoteWorkerPolicyError:
                    if body.enabled or canonical not in previous_urls:
                        raise
    except RemoteWorkerPolicyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        save_settings(
            current_user.user_id,
            body.model_dump(by_alias=True),
            authorize=lambda: _authorize_remote_account(current_user),
        )
    except RemoteWorkerStorageLimitError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return body


# Status probes run outside generation lanes. Never wait for network capacity in an API thread.
_STATUS_PROBE_LIMIT = 8
_STATUS_PROBE_ACCOUNT_LIMIT = 4
_STATUS_CACHE_LIMIT = 256
_STATUS_CACHE_TTL = 2.0
_StatusKey = tuple[str, str, WorkerDestination]


class _StatusProbeBudget:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active: dict[_StatusKey, bool] = {}
        self.cache: OrderedDict[_StatusKey, tuple[float, RemoteWorkerAvailability]] = OrderedDict()

    def invalidate(self, user_id: str) -> None:
        """Forget this account's results after credential changes, including late results."""
        with self.lock:
            for key in list(self.cache):
                if key[0] == user_id:
                    del self.cache[key]
            for key in self.active:
                if key[0] == user_id:
                    self.active[key] = False

    def probe(self, key: _StatusKey, check: Callable[[], RemoteWorkerAvailability]) -> RemoteWorkerAvailability:
        with self.lock:
            cached = self.cache.get(key)
            if cached is not None:
                expires, result = cached
                if expires > time.monotonic():
                    self.cache.move_to_end(key)
                    return result
                del self.cache[key]
            if (
                key in self.active
                or len(self.active) >= _STATUS_PROBE_LIMIT
                or sum(active_key[0] == key[0] for active_key in self.active) >= _STATUS_PROBE_ACCOUNT_LIMIT
            ):
                raise HTTPException(
                    status_code=429,
                    detail={
                        "code": "remote_worker_probe_busy",
                        "message": "Remote Worker status probe busy; retry shortly.",
                    },
                    headers={"Retry-After": "2"},
                )
            self.active[key] = True
        result = None
        try:
            result = check()
            return result
        finally:
            with self.lock:
                cacheable = self.active.pop(key)
                if cacheable and result is not None:
                    self.cache[key] = (time.monotonic() + _STATUS_CACHE_TTL, result)
                    self.cache.move_to_end(key)
                    while len(self.cache) > _STATUS_CACHE_LIMIT:
                        self.cache.popitem(last=False)


_status_probes = _StatusProbeBudget()


@remote_workers_router.get(
    "/status",
    response_model=RemoteWorkerAvailability,
    responses={429: {"description": "Remote Worker status probe budget exhausted"}},
)
def get_remote_worker_status(
    current_user: CurrentUserOrDefault,
    url: str = Query(min_length=1, max_length=2048),
) -> RemoteWorkerAvailability:
    """Probe this user's ability to reach a configured worker using existing InvokeAI APIs.

    Keep the probe short; credentials stay in the primary's per-user vault.
    Do not mistake a reachable worker with rejected credentials for an offline host.
    """
    from invokeai.app.invocations.remote_worker.credential_vault import normalize_url

    _authorize_remote_account(current_user)
    try:
        destination = _destination_policy().authorize(url)
        normalized = normalize_url(url)
    except RemoteWorkerPolicyError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "remote_worker_not_authorized", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # Authorize before every cache hit, using the canonical worker identity.
    user_id = str(current_user.user_id)
    result = _status_probes.probe(
        (user_id, normalized, destination), lambda: _probe_remote_worker(current_user, normalized)
    )
    _authorize_remote_account(current_user)
    return result


def _probe_remote_worker(current_user: CurrentUserOrDefault, normalized: str) -> RemoteWorkerAvailability:
    _authorize_remote_account(current_user)

    from invokeai.app.invocations.remote_worker.remote_client import RemoteConfig, RemoteInvokeClient, RemoteInvokeError

    client = RemoteInvokeClient(
        RemoteConfig.from_url(base_url=normalized, user_id=str(current_user.user_id)),
        request_timeout_seconds=2.5,
    )
    client.authorize_login = lambda: _authorize_remote_account(current_user)
    try:
        client.get_current_item()
        _authorize_remote_account(current_user)
        return RemoteWorkerAvailability(status="online")
    except HTTPException:
        # A revoked primary account is not an offline remote worker.
        raise
    except RemoteInvokeError as exc:
        message = str(exc).lower()
        if any(
            marker in message
            for marker in (
                "requires login",
                "login failed",
                "initial admin setup",
                "http 401",
                "http 403",
                "credentials file",
            )
        ):
            return RemoteWorkerAvailability(status="login_required")
        return RemoteWorkerAvailability(status="offline")
    except Exception:
        # An unreachable worker should never make the primary's status API fail.
        return RemoteWorkerAvailability(status="offline")


class RemoteWorkerCapacity(BaseModel):
    generation_workers: int = Field(ge=1, le=16)


@remote_workers_router.get("/capacity", response_model=RemoteWorkerCapacity)
def get_remote_worker_capacity(current_user: CurrentUserOrDefault) -> RemoteWorkerCapacity:
    """Return configured generation capacity, defaulting to one if the processor lacks a capacity method."""
    processor = ApiDependencies.invoker.services.session_processor
    get_capacity = getattr(processor, "get_generation_worker_capacity", None)
    capacity = get_capacity() if callable(get_capacity) else 1
    return RemoteWorkerCapacity(generation_workers=max(1, min(16, int(capacity))))


@remote_workers_router.get("/credentials", response_model=RemoteWorkerCredentialStatus)
def get_remote_worker_credentials_status(
    current_user: CurrentUserOrDefault,
    url: str = Query(min_length=1, max_length=2048),
) -> RemoteWorkerCredentialStatus:
    try:
        return _status(current_user.user_id, url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@remote_workers_router.put("/credentials", response_model=RemoteWorkerCredentialStatus)
def put_remote_worker_credentials(
    current_user: CurrentUserOrDefault,
    body: RemoteWorkerCredentialRequest,
) -> RemoteWorkerCredentialStatus:
    from invokeai.app.invocations.remote_worker.credential_vault import save_credentials

    try:
        _destination_policy().authorize(body.url)
        save_credentials(
            current_user.user_id,
            body.url,
            body.email,
            body.password,
            body.remember_me,
            authorize=lambda: _authorize_remote_account(current_user),
        )
        _status_probes.invalidate(str(current_user.user_id))
        return _status(current_user.user_id, body.url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@remote_workers_router.delete("/credentials", response_model=RemoteWorkerCredentialStatus)
def remove_remote_worker_credentials(
    current_user: CurrentUserOrDefault,
    url: str = Query(min_length=1, max_length=2048),
) -> RemoteWorkerCredentialStatus:
    from invokeai.app.invocations.remote_worker.credential_vault import delete_credentials

    try:
        delete_credentials(current_user.user_id, url, authorize=lambda: _authorize_remote_account(current_user))
        _status_probes.invalidate(str(current_user.user_id))
        return RemoteWorkerCredentialStatus(saved=False)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class RemoteModelLayout(BaseModel):
    kind: Literal["file", "directory"]
    signature: str


@remote_workers_router.get("/models/{key}/layout", response_model=RemoteModelLayout)
def get_remote_model_layout(current_user: CurrentUserOrDefault, key: str) -> RemoteModelLayout:
    """Return a non-secret signature of one registered model's file layout."""
    from invokeai.app.invocations.remote_worker.model_transfer import model_layout_signature

    services = ApiDependencies.invoker.services
    try:
        config = services.model_manager.store.get_model(key)
    except Exception as exc:
        raise HTTPException(status_code=404, detail="Model not found") from exc

    model_path = Path(str(getattr(config, "path", "") or ""))
    if not model_path.is_absolute():
        model_path = Path(services.configuration.models_path) / model_path
    model_path = model_path.resolve()
    if not model_path.exists():
        raise HTTPException(status_code=404, detail="Model files not found")

    kind, signature = model_layout_signature(model_path)
    return RemoteModelLayout(kind=kind, signature=signature)


@remote_workers_router.post("/models/transfer")
def install_remote_model_transfer(current_admin: AdminUserOrDefault, body: dict[str, Any]) -> dict[str, Any]:
    """Admin-only submission endpoint for the secured file/directory transfer protocol."""
    _require_model_transfer_api_enabled()
    if body.get("kind") not in ("file", "directory"):
        raise HTTPException(status_code=422, detail="Explicit model transfer kind required")

    from invokeai.app.invocations.remote_worker.diffusers_transfer import start_directory_install

    try:
        return start_directory_install(body, ApiDependencies.invoker.services)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@remote_workers_router.get("/diffusers/install/{job_id}")
def get_remote_directory_install(current_admin: AdminUserOrDefault, job_id: int) -> dict[str, Any]:
    """Poll a directory download and normal model installation."""
    from invokeai.app.invocations.remote_worker.diffusers_transfer import get_directory_install_job

    job = get_directory_install_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Directory transfer job not found")
    return job


@remote_workers_router.delete("/diffusers/install/{job_id}")
def cancel_remote_directory_install(current_admin: AdminUserOrDefault, job_id: int) -> dict[str, Any]:
    """Cancel only this temporary download, preserving completed models."""
    from invokeai.app.invocations.remote_worker.diffusers_transfer import cancel_directory_install_job

    job = cancel_directory_install_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Directory transfer job not found")
    return job
