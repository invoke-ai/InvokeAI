import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Optional

from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.errors import ForeignKeyViolation, TransientDatabaseError
from invokeai.app.services.shared.database.queries import Queries
from invokeai.app.services.shared.database.types import timestamp_text
from invokeai.app.services.worker_tokens.worker_tokens_common import (
    WORKER_TOKEN_PREFIX,
    WorkerTokenAccountNotFoundError,
    WorkerTokenDTO,
    WorkerTokenNotFoundError,
    WorkerTokenPurpose,
)
from invokeai.app.util.misc import uuid_string
from invokeai.backend.util.logging import InvokeAILogger

# How stale `last_used_at` may get, so that a polling client does not write on every request.
LAST_USED_INTERVAL = timedelta(minutes=5)


def _token_hash(token: str) -> str:
    # The token is 256 random bits, so it needs no slow password hash.
    return hashlib.sha256(token.encode()).hexdigest()


class WorkerTokensService:
    def __init__(self, database: Database) -> None:
        self._queries = database.queries
        self._logger = InvokeAILogger.get_logger(self.__class__.__name__)

    def create(self, name: str, purpose: WorkerTokenPurpose, user_id: Optional[str]) -> tuple[WorkerTokenDTO, str]:
        """Creates a token and returns it with its secret, which is not stored and cannot be had again."""
        token = WORKER_TOKEN_PREFIX + secrets.token_urlsafe(32)
        token_id = uuid_string()
        try:
            created_at = self._queries.worker_tokens.insert(token_id, name, purpose, user_id, _token_hash(token))
        except ForeignKeyViolation as error:
            # The account is the only foreign key: it was deleted since the caller looked it up.
            raise WorkerTokenAccountNotFoundError(f"User {user_id} not found") from error
        worker_token = WorkerTokenDTO(
            id=token_id, name=name, purpose=purpose, user_id=user_id, created_at=created_at, last_used_at=None
        )
        self._logger.info(f"Created worker token {token_id}: name={name!r} purpose={purpose} user_id={user_id!r}")
        return worker_token, token

    def revoke(self, token_id: str) -> None:
        def delete(q: Queries) -> Optional[WorkerTokenDTO]:
            worker_token = q.worker_tokens.get(token_id)
            return worker_token if q.worker_tokens.delete(token_id) else None

        revoked = self._queries.run(delete)
        if revoked is None:
            raise WorkerTokenNotFoundError(f"Worker token with id {token_id} not found")
        self._logger.info(
            f"Revoked worker token {token_id}: name={revoked.name!r} purpose={revoked.purpose} "
            f"user_id={revoked.user_id!r}"
        )

    def authenticate(self, token: str) -> Optional[WorkerTokenDTO]:
        """The token this secret belongs to, if any. Whether its account may still act is the caller's to decide."""
        if not token.startswith(WORKER_TOKEN_PREFIX):
            return None
        worker_token = self._queries.worker_tokens.get_by_hash(_token_hash(token))
        if worker_token is None:
            return None
        now = datetime.now(timezone.utc)
        stale_before = timestamp_text(now - LAST_USED_INTERVAL)
        if worker_token.last_used_at is None or worker_token.last_used_at < stale_before:
            used_at = timestamp_text(now)
            try:
                self._queries.worker_tokens.set_last_used(worker_token.id, used_at, stale_before)
            except TransientDatabaseError as error:
                # Only bookkeeping: a busy database must not refuse a valid token.
                self._logger.debug(f"Could not record the use of worker token {worker_token.id}: {error}")
            else:
                worker_token = worker_token.model_copy(update={"last_used_at": used_at})
        return worker_token

    # Last, because the name hides the builtin `list` from annotations below it.
    def list(self) -> list[WorkerTokenDTO]:
        """Every token, oldest first."""
        return self._queries.worker_tokens.all()
