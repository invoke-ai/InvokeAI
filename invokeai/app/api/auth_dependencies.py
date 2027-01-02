"""FastAPI dependencies for authentication."""

from typing import TYPE_CHECKING, Annotated

from fastapi import Cookie, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.token_service import TokenData, verify_token
from invokeai.app.services.users.users_common import SYSTEM_USER_ID
from invokeai.app.services.worker_tokens.worker_tokens_common import (
    WORKER_TOKEN_PREFIX,
    WorkerTokenDTO,
    WorkerTokenPurpose,
)
from invokeai.backend.util.logging import logging

if TYPE_CHECKING:
    from invokeai.app.services.users.users_common import UserDTO

logger = logging.getLogger(__name__)

# HTTP Bearer token security scheme
security = HTTPBearer(auto_error=False)
MEDIA_TOKEN_COOKIE = "invokeai_media_token"
# Deliberately indistinguishable from an ordinary expiry to a client: a token that fails
# the epoch check is simply no longer valid, and saying *why* would tell a holder of a
# stolen token that the account's password was just rotated.
TOKEN_REVOKED_DETAIL = "Invalid or expired authentication token"


def _usable_account(user_id: str) -> "UserDTO | None":
    """The account a credential may act for: not the internal `system` one, existing and active. Every kind of token
    is held to this."""
    # `system` owns everything carried over from before multiuser support, and is not a
    # login account: `UserService.authenticate` refuses it and the migration clears any
    # password left on the row. Neither of those reaches a token that was *already issued*
    # — on an instance that set a password through the old `PATCH /auth/users/system` hole
    # and logged in before it was closed, the JWT survives the upgrade, and nothing else
    # here would reject it: the row is deliberately kept active and its epoch still
    # matches, so the sliding-window middleware would renew it indefinitely. Refusing the
    # id is what actually ends those sessions, and it holds for databases that applied an
    # earlier revision of the migration too.
    #
    # Single-user mode, where everything legitimately runs as `system`, never reaches here:
    # its dependencies synthesize the TokenData and return before resolving anything (see
    # `get_current_user_or_default`, `get_current_media_user_or_default`, and
    # `_identify_video_upload_user`). So this refuses only real, minted tokens.
    if user_id == SYSTEM_USER_ID:
        return None
    user = ApiDependencies.invoker.services.users.get(user_id)
    if user is None or not user.is_active:
        return None
    return user


def resolve_authorized_user(token_data: TokenData) -> "UserDTO | None":
    """Return the account a verified JWT still grants access to, or None.

    Every entry point that accepts a JWT must go through this: the REST dependencies below,
    the Socket.IO handshake, the sliding-window refresh and the upload gate. The rules were
    once repeated at each call site, and a check missing from one copy is no check at all on
    that path. Worker tokens are not JWTs; `_authenticate_worker_token` checks those.

    A token is honored when all four hold:

    - it does not claim the internal ``system`` account,
    - the account still exists,
    - it is active,
    - and the token carries the account's current revocation epoch. Any mismatch counts
      as revoked: the token was not issued from the record as it now stands. Tokens
      predating the claim decode to 0 and so remain valid against a record that has never
      been bumped, which is why upgrading logs nobody out.

    Raises whatever the user service raises; callers that must fail closed should catch.
    """
    user = _usable_account(token_data.user_id)
    if user is None or token_data.token_epoch != user.token_epoch:
        return None
    return user


def _validate_token(token: str, invalid_detail: str) -> TokenData:
    token_data = verify_token(token)
    if token_data is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=invalid_detail)

    user = resolve_authorized_user(token_data)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")
    return _db_derived_token_data(token_data, user)


def _db_derived_token_data(token_data: TokenData, user: "UserDTO") -> TokenData:
    """Build TokenData whose authorization fields come from the database record.

    The JWT proves *identity* only. Authorization (``is_admin``) must reflect the
    current database state on every request; otherwise a demoted administrator
    keeps admin rights until their token expires — and sliding-window refresh
    would renew that stale claim indefinitely. A promoted user symmetrically
    gains admin rights on their next request without re-login.

    The epoch is carried through from the record so a refreshed token stays valid
    (callers only reach here once ``_token_epoch_is_current`` has passed).
    """
    return TokenData(
        user_id=user.user_id,
        email=user.email,
        is_admin=user.is_admin,
        remember_me=token_data.remember_me,
        token_epoch=user.token_epoch,
    )


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> TokenData:
    """Get current authenticated user from Bearer token.

    Note: This function accesses ApiDependencies.invoker.services.users directly,
    which is the established pattern in this codebase. The ApiDependencies.invoker
    is initialized in the FastAPI lifespan context before any requests are handled.

    Args:
        credentials: The HTTP authorization credentials containing the Bearer token

    Returns:
        TokenData containing user information from the token

    Raises:
        HTTPException: If token is missing, invalid, or expired (401 Unauthorized)
    """
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = credentials.credentials
    token_data = verify_token(token)

    if token_data is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired authentication token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    # Verify the token still grants access: user exists, is active, epoch is current.
    user = resolve_authorized_user(token_data)

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User account is inactive or does not exist",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return _db_derived_token_data(token_data, user)


def get_current_user_or_default(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> TokenData:
    """Get current authenticated user from Bearer token, or return a default system user if not authenticated.

    This dependency is useful for endpoints that should work in both single-user and multiuser modes.

    When multiuser mode is disabled, this always returns a system user with admin privileges,
    allowing unrestricted access to all operations.

    When multiuser mode is enabled, authentication is required and this function validates the token,
    returning authenticated user data or raising 401 Unauthorized if no valid credentials are provided.

    Args:
        credentials: The HTTP authorization credentials containing the Bearer token

    Returns:
        TokenData containing user information from the token, or system user in single-user mode

    Raises:
        HTTPException: 401 Unauthorized if in multiuser mode and credentials are missing, invalid, or user is inactive
    """
    # Get configuration to check if multiuser is enabled
    config = ApiDependencies.invoker.services.configuration

    # In single-user mode (multiuser=False), always return system user with admin privileges
    if not config.multiuser:
        return TokenData(user_id="system", email="system@system.invokeai", is_admin=True)

    # Multiuser mode is enabled - validate credentials
    if credentials is None:
        # In multiuser mode, authentication is required
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")

    token = credentials.credentials
    token_data = verify_token(token)

    if token_data is None:
        # Invalid token in multiuser mode - reject
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    # Verify the token still grants access: user exists, is active, epoch is current.
    user = resolve_authorized_user(token_data)

    if user is None:
        # Missing, inactive, or revoked in multiuser mode - reject
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found or inactive")

    return _db_derived_token_data(token_data, user)


def get_current_media_user_or_default(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
    media_token: Annotated[str | None, Cookie(alias=MEDIA_TOKEN_COOKIE)] = None,
) -> TokenData:
    """Authenticate media requests with a Bearer token or the path-scoped login cookie."""
    if not ApiDependencies.invoker.services.configuration.multiuser:
        return TokenData(user_id="system", email="system@system.invokeai", is_admin=True)
    token = credentials.credentials if credentials is not None else media_token
    if token is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    return _validate_token(token, "Invalid or expired token")


def _worker_token_refusal(status_code: int, code: str, message: str) -> HTTPException:
    """Why a worker token is refused. The code lets a client tell a broken connection from a refused request."""
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def require_remote_workers_enabled() -> None:
    """Refuse the request unless the server lets other machines connect with worker tokens."""
    if not ApiDependencies.invoker.services.configuration.remote_workers_enabled:
        raise _worker_token_refusal(
            status.HTTP_403_FORBIDDEN, "remote_workers_disabled", "Remote workers are disabled on this server"
        )


def _authenticate_worker_token(
    token: str, purpose: WorkerTokenPurpose | None
) -> "tuple[WorkerTokenDTO, UserDTO | None]":
    """The worker token and, if it is bound to one, its account. Every worker token is honored here or not at all.
    With `purpose`, only a token for that purpose is."""
    require_remote_workers_enabled()
    worker_token = ApiDependencies.invoker.services.worker_tokens.authenticate(token)
    if worker_token is None:
        raise _worker_token_refusal(status.HTTP_401_UNAUTHORIZED, "worker_token_invalid", "Invalid worker token")
    if purpose is not None and worker_token.purpose != purpose:
        raise _worker_token_refusal(
            status.HTTP_403_FORBIDDEN, "worker_token_wrong_purpose", f"This worker token is not for {purpose}"
        )
    if worker_token.user_id is None:
        return worker_token, None
    user = _usable_account(worker_token.user_id)
    if user is None:
        raise _worker_token_refusal(
            status.HTTP_401_UNAUTHORIZED, "worker_token_account_unavailable", "User not found or inactive"
        )
    # Not only on creation, since an account can be promoted later. A job the token queues runs as the account, with
    # whatever the account's administrator flag allows inside a job.
    if user.is_admin:
        raise _worker_token_refusal(
            status.HTTP_403_FORBIDDEN,
            "worker_token_account_is_admin",
            "Worker tokens do not work for administrator accounts",
        )
    return worker_token, user


def get_current_worker_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> WorkerTokenDTO:
    """Authenticate a worker token of either purpose, in single-user mode too."""
    if credentials is None:
        raise _worker_token_refusal(status.HTTP_401_UNAUTHORIZED, "worker_token_invalid", "Authentication required")
    return _authenticate_worker_token(credentials.credentials, purpose=None)[0]


def get_current_user_or_remote_invoke(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> TokenData:
    """`get_current_user_or_default`, for a route that also takes a `remote_invoke` worker token, which acts for its
    account."""
    if (
        credentials is None
        or not credentials.credentials.startswith(WORKER_TOKEN_PREFIX)
        or not ApiDependencies.invoker.services.configuration.multiuser
    ):
        return get_current_user_or_default(credentials)
    _, user = _authenticate_worker_token(credentials.credentials, purpose="remote_invoke")
    assert user is not None  # The database binds every `remote_invoke` token to an account.
    return TokenData(user_id=user.user_id, email=user.email, is_admin=False)


def get_current_media_user_or_remote_invoke(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
    media_token: Annotated[str | None, Cookie(alias=MEDIA_TOKEN_COOKIE)] = None,
) -> TokenData:
    """`get_current_media_user_or_default`, for a route that also takes a `remote_invoke` worker token. It counts
    as a bearer token only, never as the media cookie."""
    if credentials is not None and credentials.credentials.startswith(WORKER_TOKEN_PREFIX):
        return get_current_user_or_remote_invoke(credentials)
    return get_current_media_user_or_default(credentials, media_token)


def require_admin(
    current_user: Annotated[TokenData, Depends(get_current_user)],
) -> TokenData:
    """Require admin role for the current user.

    Stays `async def`, unlike the dependencies it builds on: this only reads a field off the
    already-resolved token data. Declaring it `def` would buy a threadpool round-trip per admin
    request and nothing else. The `users.get` that can block lives in `get_current_user`, which
    is synchronous for that reason.

    Args:
        current_user: The current authenticated user's token data

    Returns:
        The token data if user is an admin

    Raises:
        HTTPException: If user does not have admin privileges (403 Forbidden)
    """
    if not current_user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin privileges required")
    return current_user


def require_admin_or_default(
    current_user: Annotated[TokenData, Depends(get_current_user_or_default)],
) -> TokenData:
    """Require admin role for the current user, or return default system admin in single-user mode.

    `async def` for the same reason as `require_admin`: it does no blocking work of its own.

    This dependency is useful for admin-only endpoints that should work in both single-user and multiuser modes.

    When multiuser mode is disabled, this always returns a system user with admin privileges.
    When multiuser mode is enabled, this validates that the authenticated user has admin privileges.

    Args:
        current_user: The current authenticated user's token data (or default system user)

    Returns:
        The token data if user is an admin (or system user in single-user mode)

    Raises:
        HTTPException: If user does not have admin privileges (403 Forbidden) in multiuser mode
    """
    if not current_user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin privileges required")
    return current_user


# Type aliases for convenient use in route dependencies
CurrentUser = Annotated[TokenData, Depends(get_current_user)]
CurrentUserOrDefault = Annotated[TokenData, Depends(get_current_user_or_default)]
CurrentMediaUserOrDefault = Annotated[TokenData, Depends(get_current_media_user_or_default)]
CurrentUserOrRemoteInvoke = Annotated[TokenData, Depends(get_current_user_or_remote_invoke)]
CurrentMediaUserOrRemoteInvoke = Annotated[TokenData, Depends(get_current_media_user_or_remote_invoke)]
CurrentWorkerToken = Annotated[WorkerTokenDTO, Depends(get_current_worker_token)]
AdminUser = Annotated[TokenData, Depends(require_admin)]
AdminUserOrDefault = Annotated[TokenData, Depends(require_admin_or_default)]
