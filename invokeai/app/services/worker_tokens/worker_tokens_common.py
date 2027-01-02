from typing import Literal, Optional

from pydantic import BaseModel, Field

# Tells a worker token from a JWT before anything is looked up.
WORKER_TOKEN_PREFIX = "invoke_worker_"

WorkerTokenPurpose = Literal["remote_invoke", "lean_worker"]
"""What a token is for; one does not serve for the other. Only a `remote_invoke` token is bound to an account."""


class WorkerTokenNotFoundError(Exception):
    """Raised when a worker token is not found"""


class WorkerTokenAccountNotFoundError(Exception):
    """Raised when the account a worker token is to be bound to does not exist"""


class WorkerTokenDTO(BaseModel):
    """A worker token, without its secret."""

    id: str = Field(description="The worker token ID.")
    name: str = Field(description="The name of the worker token.")
    purpose: WorkerTokenPurpose = Field(description="What the token may be used for.")
    user_id: Optional[str] = Field(description="The account a `remote_invoke` token acts for; null otherwise.")
    created_at: str = Field(description="When the token was created (UTC).")
    last_used_at: Optional[str] = Field(description="When the token was last used (UTC), accurate to a few minutes.")
