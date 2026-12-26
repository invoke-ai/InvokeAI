"""FastAPI dependencies for authentication."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated

from fastapi import Cookie, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.api_key_utils import API_KEY_PREFIX
from invokeai.app.services.auth.token_service import TokenData, verify_token
from invokeai.app.services.shared.database.errors import DatabaseError, TransientDatabaseError
from invokeai.app.services.users.users_common import SYSTEM_USER_ID
from invokeai.backend.util.logging import logging

if TYPE_CHECKING:
    from invokeai.app.services.users.users_common import UserDTO

logger = logging.getLogger(__name__)


class _UnambiguousBearer(HTTPBearer):
    async def __call__(self, request: Request) -> HTTPAuthorizationCredentials | None:
        headers = request.headers.getlist("authorization")
        if len(headers) > 1 or any("," in header for header in headers):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Ambiguous authentication credentials",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await super().__call__(request)


# Keep the existing Bearer OpenAPI scheme name for generated clients.
security = _UnambiguousBearer(auto_error=False, scheme_name="HTTPBearer")
MEDIA_TOKEN_COOKIE = "invokeai_media_token"
# Deliberately indistinguishable from an ordinary expiry to a client: a token that fails
# the epoch check is simply no longer valid, and saying *why* would tell a holder of a
# stolen token that the account's password was just rotated.
TOKEN_REVOKED_DETAIL = "Invalid or expired authentication token"


@dataclass(frozen=True)
class ApiKeyPrincipal:
    """Live account authorization from an API key, not JWT session data.

    Keep this distinct from TokenData: a key grants account permissions for an API
    request, not the right to create or refresh a browser session.
    """

    user_id: str
    email: str | None
    is_admin: bool
    token_epoch: int


def resolve_api_key_user(token: str) -> ApiKeyPrincipal | None:
    """Resolve only API-key credentials; never verify JWTs or mint session tokens.

    The service owns format, configuration, account and credential eligibility checks.
    Database failures propagate rather than being treated as an invalid credential.
    """
    if not token.startswith(API_KEY_PREFIX):
        return None
    user = ApiDependencies.invoker.services.api_keys.authenticate(token)
    if user is None:
        return None
    return ApiKeyPrincipal(
        user_id=user.user_id,
        email=user.email,
        is_admin=user.is_admin,
        token_epoch=user.token_epoch,
    )


def resolve_authorized_user(token_data: TokenData) -> "UserDTO | None":
    """Return the account a verified JWT still grants access to, or None.

    This is the single place that decides whether a syntactically valid JWT is still
    honored. JWT authentication paths must go through it: the REST dependencies below,
    the Socket.IO handshake, and the video-upload ASGI gate. API keys use their own
    account and credential validation path.

    A JWT is honored when all four hold:

    - it does not claim the internal ``system`` account,
    - the account still exists,
    - it is active,
    - and the token carries the account's current revocation epoch. Any mismatch counts
      as revoked: the token was not issued from the record as it now stands. JWTs
      predating the claim decode to 0 and so remain valid against a record that has never
      been bumped.

    Raises whatever the user service raises; callers that must fail closed should catch.
    """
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
    if token_data.user_id == SYSTEM_USER_ID:
        return None
    user = ApiDependencies.invoker.services.users.get(token_data.user_id)
    if user is None or not user.is_active:
        return None
    if token_data.token_epoch != user.token_epoch:
        return None
    return user


def _validate_token(token: str, invalid_detail: str) -> TokenData:
    # Cookie authentication remains JWT-only, even when API keys are enabled.
    token_data = None if token.startswith(API_KEY_PREFIX) else verify_token(token)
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


def get_session_user(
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
    token_data = None if token.startswith(API_KEY_PREFIX) else verify_token(token)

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


def get_session_user_or_default(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> TokenData:
    """Resolve a JWT session, or return the default system user in single-user mode.

    Explicit API-key credentials are rejected in both modes. An API key cannot establish
    a JWT session.

    When multiuser mode is disabled, other requests retain the existing default system
    user with admin privileges. In multiuser mode, a valid JWT for an active account
    with a current revocation epoch is required.

    Args:
        credentials: The HTTP authorization credentials containing the Bearer token

    Returns:
        TokenData for the authorized JWT session, or the system user in single-user mode

    Raises:
        HTTPException: 401 Unauthorized for explicit API-key credentials in either mode,
            or missing or unauthorized JWT credentials in multiuser mode.
    """
    # Get configuration to check if multiuser is enabled
    config = ApiDependencies.invoker.services.configuration

    # An explicit API key cannot become a session, including in single-user mode.
    if credentials is not None and credentials.credentials.startswith(API_KEY_PREFIX):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    # Preserve anonymous single-user access and the existing JWT behaviour.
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


AuthenticatedUser = TokenData | ApiKeyPrincipal


def authentication_database_failure(error: DatabaseError) -> HTTPException:
    """Keep upstream retry semantics without exposing credential-bearing diagnostics.

    Used by the REST dependency and the ASGI admission gate, which runs outside
    the route exception handlers. Never attach or log the original exception.
    """
    if isinstance(error, TransientDatabaseError):
        logger.warning("Authentication database is busy")
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The database is busy; try again",
            headers={"Retry-After": "1"},
        )
    logger.error("Authentication database failure")
    return HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Authentication unavailable")


def _require_api_key_user(token: str) -> ApiKeyPrincipal:
    try:
        principal = resolve_api_key_user(token)
    except DatabaseError as error:
        # Do not interpret a database failure as an invalid key or try JWT fallback.
        principal = None
        failure = authentication_database_failure(error)
    else:
        failure = None
    if failure is not None:
        # Raise after leaving the handler so the caught diagnostic is not chained.
        raise failure
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=TOKEN_REVOKED_DETAIL,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> AuthenticatedUser:
    """Authenticate REST access with a JWT or an account API key, without session conversion."""
    if credentials is not None and credentials.credentials.startswith(API_KEY_PREFIX):
        return _require_api_key_user(credentials.credentials)
    return get_session_user(credentials)


def get_current_user_or_default(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> AuthenticatedUser:
    """General REST authentication, preserving unauthenticated single-user mode."""
    # An explicit key is a request for account authentication, not anonymous system access.
    if credentials is not None and credentials.credentials.startswith(API_KEY_PREFIX):
        return _require_api_key_user(credentials.credentials)
    return get_session_user_or_default(credentials)


def get_current_media_user_or_default(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
    media_token: Annotated[str | None, Cookie(alias=MEDIA_TOKEN_COOKIE)] = None,
) -> AuthenticatedUser:
    """Authenticate media using a Bearer credential or the JWT-only login cookie.

    An explicit Authorization header takes precedence: invalid or unsupported
    credentials must not silently fall back to a valid browser session cookie.
    """
    if credentials is not None and credentials.credentials.startswith(API_KEY_PREFIX):
        return _require_api_key_user(credentials.credentials)
    if not ApiDependencies.invoker.services.configuration.multiuser:
        return TokenData(user_id="system", email="system@system.invokeai", is_admin=True)
    # HTTPBearer(auto_error=False) returns None both for absent and unusable headers.
    # Only the former may use the browser cookie.
    if credentials is None and "authorization" in request.headers:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=TOKEN_REVOKED_DETAIL,
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = credentials.credentials if credentials is not None else media_token
    if token is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")
    return _validate_token(token, "Invalid or expired token")


def require_admin(
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user)],
) -> AuthenticatedUser:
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
    current_user: Annotated[AuthenticatedUser, Depends(get_current_user_or_default)],
) -> AuthenticatedUser:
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


async def require_session_admin(current_user: Annotated[TokenData, Depends(get_session_user)]) -> TokenData:
    """Require a JWT session and the current administrator role for account management."""
    if not current_user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin privileges required")
    return current_user


# General REST access accepts either mechanism; session endpoints must use the explicit session aliases.
CurrentUser = Annotated[AuthenticatedUser, Depends(get_current_user)]
CurrentUserOrDefault = Annotated[AuthenticatedUser, Depends(get_current_user_or_default)]
CurrentMediaUserOrDefault = Annotated[AuthenticatedUser, Depends(get_current_media_user_or_default)]
AdminUser = Annotated[AuthenticatedUser, Depends(require_admin)]
AdminUserOrDefault = Annotated[AuthenticatedUser, Depends(require_admin_or_default)]
SessionUser = Annotated[TokenData, Depends(get_session_user)]
SessionUserOrDefault = Annotated[TokenData, Depends(get_session_user_or_default)]
SessionAdmin = Annotated[TokenData, Depends(require_session_admin)]
