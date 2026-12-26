"""Non-secret metadata for account API keys."""

from dataclasses import dataclass, field
from datetime import datetime

MAX_API_KEY_LIFETIME_DAYS = 365
MAX_RETAINED_API_KEYS = 100


@dataclass(frozen=True)
class ApiKeyMetadata:
    """An account's API key record, without its secret or digest."""

    key_id: str
    user_id: str
    name: str
    key_prefix: str
    created_at: datetime
    expires_at: datetime
    last_used_at: datetime | None
    revoked_at: datetime | None
    # Current account/epoch and not revoked; expiry is evaluated separately at response time.
    is_current: bool


@dataclass(frozen=True)
class CreatedApiKey:
    """One-time disclosure; the secret is deliberately absent from the object representation."""

    metadata: ApiKeyMetadata
    secret: str = field(repr=False)
