"""Account API-key policy. HTTP entry points are responsible for session-only management authorization."""

from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING
from uuid import uuid4

from invokeai.app.services.auth.api_key_common import (
    MAX_API_KEY_LIFETIME_DAYS,
    MAX_RETAINED_API_KEYS,
    ApiKeyMetadata,
    CreatedApiKey,
)
from invokeai.app.services.auth.api_key_utils import generate_api_key, hash_api_key
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.users.users_common import SYSTEM_USER_ID, UserDTO

if TYPE_CHECKING:
    from invokeai.app.services.config.config_default import InvokeAIAppConfig

MAX_ACTIVE_API_KEYS = 20
MAX_API_KEY_CREATIONS_PER_MINUTE = 20
API_KEY_CREATION_WINDOW_SECONDS = 60
MAX_API_KEY_NAME_LENGTH = 128
_LAST_USED_INTERVAL = timedelta(minutes=1)


class StaleApiKeySessionError(PermissionError):
    """The initiating session no longer matches the account's credential epoch."""


class ApiKeyAccountNotFoundError(ValueError):
    """The target is not a manageable account."""


class InvalidApiKeyRequestError(ValueError):
    """Invalid key issuance parameters."""


class ApiKeyLimitError(ValueError):
    """An account has reached its active or retained key limit."""


class ActiveApiKeyError(ValueError):
    """An active credential cannot be removed from history."""


class ApiKeyRateLimitError(ValueError):
    """An account has exhausted its rolling credential creation budget."""


class ApiKeyService:
    """Issue and validate account credentials without minting JWTs or changing session authentication.

    Management callers must pass the epoch from the authenticated session, never one reloaded from the
    account after authenticating. Mutations recheck it under the actor row lock; reads use one snapshot.
    """

    def __init__(self, database: Database, config: "InvokeAIAppConfig") -> None:
        self._database = database
        self._config = config

    @property
    def _queries(self) -> Queries:
        # Like other stateless services, resolve the database only on use. Some
        # InvocationServices test callers supply no database at construction.
        return self._database.queries

    def _enabled(self) -> bool:
        return self._config.multiuser and self._config.api_keys_enabled

    def _require_enabled(self) -> None:
        if not self._enabled():
            raise PermissionError("API keys are disabled")

    @staticmethod
    def _active_account(q: Queries, user_id: str, actor_token_epoch: int) -> UserDTO:
        account = q.users.get(user_id) if user_id != SYSTEM_USER_ID else None
        if account is None or not account.is_active:
            raise PermissionError("An active account is required")
        if account.token_epoch != actor_token_epoch:
            raise StaleApiKeySessionError("Session is no longer valid")
        return account

    @staticmethod
    def _lock_accounts(q: Queries, *user_ids: str) -> None:
        for user_id in sorted(set(user_ids)):
            q.users.lock(user_id)

    @classmethod
    def _authorize_owner(
        cls, q: Queries, actor_id: str, user_id: str, actor_token_epoch: int, *, admin_only: bool = False
    ) -> None:
        actor = cls._active_account(q, actor_id, actor_token_epoch)
        if (admin_only or actor_id != user_id) and not actor.is_admin:
            raise PermissionError("Not authorized to manage this account's API keys")
        if user_id != actor_id and (user_id == SYSTEM_USER_ID or q.users.get(user_id) is None):
            raise ApiKeyAccountNotFoundError("No such account")

    def get_permission(self, actor_id: str, user_id: str, *, actor_token_epoch: int, admin_only: bool = False) -> bool:
        self._require_enabled()

        def read_permission(q: Queries) -> bool:
            self._authorize_owner(q, actor_id, user_id, actor_token_epoch, admin_only=admin_only)
            return q.api_keys.permission(user_id) is True

        return self._queries.run(read_permission, read_only=True)

    def set_permission(self, actor_id: str, user_id: str, allowed: bool, *, actor_token_epoch: int) -> None:
        self._require_enabled()

        def change(q: Queries) -> None:
            self._lock_accounts(q, actor_id, user_id)
            if not self._active_account(q, actor_id, actor_token_epoch).is_admin:
                raise PermissionError("An administrator is required")
            if user_id == SYSTEM_USER_ID or q.users.get(user_id) is None:
                raise ApiKeyAccountNotFoundError("No such account")
            q.api_keys.set_permission(user_id, allowed, datetime.now(timezone.utc))

        self._queries.run(change)

    def create(self, user_id: str, name: str, lifetime_days: int, *, actor_token_epoch: int) -> CreatedApiKey:
        """Create a key for the signed-in account itself, subject to its current permission and limits."""
        self._require_enabled()
        name = name.strip()
        if not name or len(name) > MAX_API_KEY_NAME_LENGTH or not name.isprintable():
            raise InvalidApiKeyRequestError("Invalid API key name")
        max_days = min(self._config.api_keys_max_lifetime_days, MAX_API_KEY_LIFETIME_DAYS)
        if type(lifetime_days) is not int or not 1 <= lifetime_days <= max_days:
            raise InvalidApiKeyRequestError("Invalid API key lifetime")
        secret = generate_api_key()
        digest = hash_api_key(secret)
        if digest is None:
            raise RuntimeError("Failed to generate API key")
        key_id = str(uuid4())

        def issue(q: Queries) -> ApiKeyMetadata:
            q.users.lock(user_id)
            # Use the initiating session's epoch, not a fresh epoch supplied by the account.
            # Password rotation and issuance serialize on this same owner row.
            account = self._active_account(q, user_id, actor_token_epoch)
            if q.api_keys.permission(user_id) is not True:
                raise PermissionError("API key permission is required")
            now = datetime.now(timezone.utc)
            if q.api_keys.count_current(user_id, account.token_epoch, now) >= MAX_ACTIVE_API_KEYS:
                raise ApiKeyLimitError("Active API key limit reached")
            # Serialize the rolling issuance budget with insertion, independent of key status or epoch.
            cutoff = now - timedelta(seconds=API_KEY_CREATION_WINDOW_SECONDS)
            if q.api_keys.count_recent(user_id, cutoff) >= MAX_API_KEY_CREATIONS_PER_MINUTE:
                raise ApiKeyRateLimitError("API key creation rate limit reached")
            # The retained limit (100) exceeds the sum of the active and recent limits (20 + 20).
            # At retention capacity, the oldest inactive key must therefore predate the rate window.
            # Keep recent credential history, not an unbounded audit log. Pruning and insertion
            # share the owner lock and transaction, so a failed issuance cannot discard history.
            retained = q.api_keys.count_all(user_id)
            if retained >= MAX_RETAINED_API_KEYS:
                if retained > MAX_RETAINED_API_KEYS or not q.api_keys.prune_oldest_inactive(
                    user_id, account.token_epoch, now
                ):
                    raise ApiKeyLimitError("Retained API key limit reached")
            q.api_keys.insert(
                key_id=key_id,
                user_id=user_id,
                name=name,
                key_hash=digest,
                key_prefix=secret[:12],
                created_at=now,
                expires_at=now + timedelta(days=lifetime_days),
                token_epoch=account.token_epoch,
            )
            metadata = q.api_keys.get(user_id, key_id)
            if metadata is None:
                raise RuntimeError("Failed to retrieve created API key")
            return metadata

        return CreatedApiKey(metadata=self._queries.run(issue), secret=secret)

    def list_keys(
        self,
        actor_id: str,
        user_id: str,
        limit: int = 100,
        offset: int = 0,
        *,
        actor_token_epoch: int,
        admin_only: bool = False,
    ) -> list[ApiKeyMetadata]:
        self._require_enabled()

        def listing(q: Queries) -> list[ApiKeyMetadata]:
            self._authorize_owner(q, actor_id, user_id, actor_token_epoch, admin_only=admin_only)
            return q.api_keys.page(user_id, limit, offset)

        return self._queries.run(listing, read_only=True)

    def revoke(
        self, actor_id: str, user_id: str, key_id: str, *, actor_token_epoch: int, admin_only: bool = False
    ) -> bool:
        self._require_enabled()

        def revoke_key(q: Queries) -> bool:
            self._lock_accounts(q, actor_id, user_id)
            self._authorize_owner(q, actor_id, user_id, actor_token_epoch, admin_only=admin_only)
            return q.api_keys.revoke(user_id, key_id, datetime.now(timezone.utc))

        return self._queries.run(revoke_key)

    def remove_history(
        self, actor_id: str, user_id: str, key_id: str, *, actor_token_epoch: int, admin_only: bool = False
    ) -> bool:
        """Remove an inactive key from management history without deleting its issuance record."""
        self._require_enabled()

        def remove(q: Queries) -> bool:
            self._lock_accounts(q, actor_id, user_id)
            self._authorize_owner(q, actor_id, user_id, actor_token_epoch, admin_only=admin_only)
            metadata = q.api_keys.get(user_id, key_id)
            if metadata is None:
                return False
            now = datetime.now(timezone.utc)
            if metadata.is_current and metadata.expires_at > now:
                raise ActiveApiKeyError("Active API keys must be revoked before removal")
            # Make removal permanent even if expiry becomes future-dated after a clock correction.
            if metadata.revoked_at is None and not q.api_keys.revoke(user_id, key_id, now):
                raise RuntimeError("Failed to revoke inactive API key")
            if not q.api_keys.remove_history(user_id, key_id, now):
                raise RuntimeError("Failed to remove API key history")
            return True

        return self._queries.run(remove)

    def authenticate(self, secret: str) -> UserDTO | None:
        """Return the live account for a valid key, not a session token. Database failures propagate closed."""
        if not self._enabled() or (digest := hash_api_key(secret)) is None:
            return None
        # A single read is the authentication decision when no usage write is due. A revocation
        # committed after that read cannot cancel a request that was already authorized.
        snapshot = self._queries.run(
            lambda q: q.api_keys.authentication_snapshot(digest, datetime.now(timezone.utc)), read_only=True
        )
        if snapshot is None:
            return None
        account, key_id, last_used, expires_at = snapshot
        # Time sampled before the SELECT can precede the database snapshot. Reject conservatively
        # if expiry was reached while reading, rather than combining old time with a newer role.
        now = datetime.now(timezone.utc)
        if expires_at <= now:
            return None
        if last_used is not None and last_used > now - _LAST_USED_INTERVAL:
            return account

        def validate(q: Queries) -> UserDTO | None:
            # Revalidate after taking the owner lock: the initial read is not authorization for a write.
            q.users.lock(account.user_id)
            now = datetime.now(timezone.utc)
            current = q.api_keys.authentication_snapshot(digest, now)
            if current is None:
                return None
            live_account, live_key_id, live_last_used, live_expires_at = current
            now = datetime.now(timezone.utc)
            if live_expires_at <= now or live_account.user_id != account.user_id or live_key_id != key_id:
                return None
            cutoff = now - _LAST_USED_INTERVAL
            if live_last_used is None or live_last_used <= cutoff:
                q.api_keys.record_use(live_account.user_id, key_id, live_account.token_epoch, now, cutoff)
            return live_account

        return self._queries.run(validate)
