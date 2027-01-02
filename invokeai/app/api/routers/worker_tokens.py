"""Worker tokens: administrators create and revoke them; their holder can check its own."""

from typing import Annotated, Optional, Self

from fastapi import APIRouter, Depends, HTTPException, Path, Response, status
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from invokeai.app.api.auth_dependencies import AdminUserOrDefault, CurrentWorkerToken, require_remote_workers_enabled
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.users.users_common import SYSTEM_USER_ID
from invokeai.app.services.worker_tokens.worker_tokens_common import (
    WorkerTokenAccountNotFoundError,
    WorkerTokenDTO,
    WorkerTokenNotFoundError,
    WorkerTokenPurpose,
)

worker_tokens_router = APIRouter(
    prefix="/v1/worker_tokens", tags=["worker_tokens"], dependencies=[Depends(require_remote_workers_enabled)]
)


class WorkerTokenCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)] = Field(
        description="A name to tell the token from the others."
    )
    purpose: WorkerTokenPurpose = Field(description="What the token may be used for.")
    # 64: the length of the column, which only the database layer may import.
    user_id: Optional[Annotated[str, StringConstraints(min_length=1, max_length=64)]] = Field(
        default=None,
        description="The account a `remote_invoke` token acts for, which must not be an administrator; null for a "
        "`lean_worker` token.",
    )

    @model_validator(mode="after")
    def account_fits_purpose(self) -> Self:
        if (self.user_id is not None) != (self.purpose == "remote_invoke"):
            raise ValueError("A remote_invoke token needs a user_id; a lean_worker token must not have one")
        return self


class WorkerTokenCreated(BaseModel):
    token: str = Field(description="The secret. It is not stored and cannot be shown again.")
    worker_token: WorkerTokenDTO = Field(description="The token that was created.")


def _require_account_for_token(user_id: str) -> None:
    services = ApiDependencies.invoker.services
    if not services.configuration.multiuser:
        raise HTTPException(status_code=409, detail="Single-user mode has no accounts and needs no token")
    if user_id == SYSTEM_USER_ID:
        raise HTTPException(status_code=409, detail="The system account cannot have a worker token")
    user = services.users.get(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    if not user.is_active:
        raise HTTPException(status_code=409, detail="The account is inactive")
    if user.is_admin:
        raise HTTPException(status_code=409, detail="An administrator account cannot have a worker token")


@worker_tokens_router.get("/", operation_id="list_worker_tokens")
def list_worker_tokens(_: AdminUserOrDefault) -> list[WorkerTokenDTO]:
    """Lists every worker token, oldest first."""
    return ApiDependencies.invoker.services.worker_tokens.list()


@worker_tokens_router.post("/", operation_id="create_worker_token", status_code=status.HTTP_201_CREATED)
def create_worker_token(
    _: AdminUserOrDefault, request: WorkerTokenCreateRequest, response: Response
) -> WorkerTokenCreated:
    """Creates a worker token. The response is the only place its secret ever appears."""
    if request.user_id is not None:
        _require_account_for_token(request.user_id)
    try:
        worker_token, token = ApiDependencies.invoker.services.worker_tokens.create(
            request.name, request.purpose, request.user_id
        )
    except WorkerTokenAccountNotFoundError:
        raise HTTPException(status_code=404, detail="User not found")
    response.headers["Cache-Control"] = "no-store"
    return WorkerTokenCreated(token=token, worker_token=worker_token)


@worker_tokens_router.delete(
    "/i/{token_id}", operation_id="revoke_worker_token", status_code=status.HTTP_204_NO_CONTENT
)
def revoke_worker_token(_: AdminUserOrDefault, token_id: str = Path(description="The worker token ID")) -> None:
    """Revokes a worker token by deleting it."""
    try:
        ApiDependencies.invoker.services.worker_tokens.revoke(token_id)
    except WorkerTokenNotFoundError:
        raise HTTPException(status_code=404, detail="Worker token not found")


@worker_tokens_router.get("/self", operation_id="get_own_worker_token")
def get_own_worker_token(worker_token: CurrentWorkerToken) -> WorkerTokenDTO:
    """Returns the worker token the request is made with, as a test of the connection."""
    return worker_token
