"""Authentication endpoints."""

import secrets
import string
from datetime import timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Path, Request, Response, status
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from invokeai.app.api.auth_dependencies import (
    MEDIA_TOKEN_COOKIE,
    AdminUser,
    CurrentUser,
    CurrentUserOrDefault,
    security,
)
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.proxy_identity import (
    ProxyIdentity,
    external_identity_of,
    is_proxy_auth_enabled,
    proxy_identity_names_account,
    proxy_identity_names_user,
    proxy_identity_of,
)
from invokeai.app.api.routers.oidc_auth import clear_ticket_cookie
from invokeai.app.services.auth.oidc import is_oidc_enabled
from invokeai.app.services.auth.token_service import (
    TokenData,
    create_access_token,
    get_token_remaining_seconds,
)
from invokeai.app.services.users.users_common import (
    LAST_ADMIN_DETAIL,
    PROXY_PROVIDER,
    SYSTEM_USER_ID,
    SYSTEM_USER_PROTECTED_DETAIL,
    IdentityAlreadyLinkedError,
    IdentityNotFoundError,
    LoginIdentifier,
    OptionalEmail,
    OptionalPlainText,
    OptionalUsername,
    PlainText,
    SingleUserWork,
    SingleUserWorkTransfer,
    UserCreateRequest,
    UserDTO,
    UserIdentityDTO,
    UserNotFoundError,
    UserUpdateRequest,
    emails_equal_ignoring_ascii_case,
    trim_identity_value,
)

auth_router = APIRouter(prefix="/v1/auth", tags=["authentication"])

# Token expiration constants (in days)
TOKEN_EXPIRATION_NORMAL = 1  # 1 day for normal login
TOKEN_EXPIRATION_REMEMBER_ME = 7  # 7 days for "remember me" login


class IdentityMismatchDetail(BaseModel):
    """A machine-readable refusal; `code` is what clients branch on."""

    code: Literal["identity_mismatch"] = Field(description="Machine-readable reason")
    message: str = Field(description="English sentence for logs and API users")


class IdentityMismatchResponse(BaseModel):
    """403 body when the proxy's identity names another account than the credentials do."""

    detail: IdentityMismatchDetail


class IdentityMismatch(HTTPException):
    """403 `identity_mismatch`: the proxy names a different account than the sign-in is for."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "code": "identity_mismatch",
                "message": "The sign-in proxy names a different account than this sign-in is for.",
            },
        )


def check_identity_binding(request: Request, user_id: str | None, email: str | None) -> None:
    """Refuse a sign-in as the account `user_id` with `email` (`user_id` None: one about to be created) while the
    trusted proxy says the request is somebody else's."""
    identity = proxy_identity_of(request.scope)
    if identity is not None and not proxy_identity_names_account(
        identity, user_id=user_id, email=email, users=ApiDependencies.invoker.services.users
    ):
        raise IdentityMismatch()


def mint_session(request: Request, response: Response, user: UserDTO, *, remember_me: bool) -> "LoginResponse":
    """Start a session for `user`: the access token (in the body) and the media cookie."""
    expires_delta = timedelta(days=TOKEN_EXPIRATION_REMEMBER_ME if remember_me else TOKEN_EXPIRATION_NORMAL)
    token = create_access_token(
        TokenData(
            user_id=user.user_id,
            email=user.email,
            is_admin=user.is_admin,
            remember_me=remember_me,
            token_epoch=user.token_epoch,
        ),
        expires_delta,
    )
    _set_media_cookie(request, response, token, int(expires_delta.total_seconds()))
    return LoginResponse(token=token, user=user, expires_in=int(expires_delta.total_seconds()))


def _identifier_changes(request: BaseModel, current: UserDTO | None = None) -> dict[str, Any]:
    """The username and email changes a PATCH body asks for, as `UserUpdateRequest` takes them: a field left out stays,
    one sent as null (or blank) is cleared, one with a value is set. With `current`, only what differs from it."""
    changes: dict[str, Any] = {}
    for name in ("username", "email"):
        if name not in request.model_fields_set:
            continue
        value = getattr(request, name)
        if current is not None and value == getattr(current, name):
            continue
        changes.update({f"clear_{name}": True} if value is None else {name: value})
    return changes


def _assert_proxy_still_names(request: Request, user: UserDTO, new_email: str | None, *, is_admin: bool) -> None:
    """Refuse changing one's own email while the proxy names the account by the old one: the session would end in the
    account's loss, as the next sign-in finds no account for the proxy's email and creates a new, non-admin one."""
    identity = proxy_identity_of(request.scope)
    if (
        identity is not None
        and new_email != user.email
        and not proxy_identity_names_user(
            identity, user.model_copy(update={"email": new_email}), ApiDependencies.invoker.services.users
        )
    ):
        how = (
            "Change it with invoke-usermod --new-email together with the address at your identity provider."
            if is_admin
            else "Ask an administrator to change it, together with the address at your identity provider."
        )
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Single sign-on identifies you by this email, so changing it here would lock you out of this "
            f"account. {how}",
        )


def _issue_replacement_token(http_request: Request, response: Response, user: UserDTO, remember_me: bool) -> None:
    """Hand the caller a token minted under the user's *current* revocation epoch.

    A password change bumps the epoch, which kills every token issued before it —
    including the one that authenticated the request making the change. Without a
    replacement, changing a password would sign the caller out of their own session, and
    the sliding-window middleware cannot fill the gap: it correctly refuses to refresh a
    token whose epoch is already stale. It does leave an already-set header alone, so
    what we write here survives.
    """
    expires_delta = timedelta(days=TOKEN_EXPIRATION_REMEMBER_ME if remember_me else TOKEN_EXPIRATION_NORMAL)
    replacement = create_access_token(
        TokenData(
            user_id=user.user_id,
            email=user.email,
            is_admin=user.is_admin,
            remember_me=remember_me,
            token_epoch=user.token_epoch,
        ),
        expires_delta,
    )
    response.headers["X-Refreshed-Token"] = replacement
    _set_media_cookie(http_request, response, replacement, int(expires_delta.total_seconds()))


class LoginRequest(BaseModel):
    """Request body for user login."""

    # `email` is what clients that predate usernames send.
    identifier: LoginIdentifier = Field(
        validation_alias=AliasChoices("identifier", "email"),
        description="Username or email address. An identifier with an @ is an email, any other a username.",
    )
    password: PlainText = Field(description="User password")
    remember_me: bool = Field(default=False, description="Whether to extend session duration")


class LoginResponse(BaseModel):
    """Response from successful login."""

    token: str = Field(description="JWT access token")
    user: UserDTO = Field(description="User information")
    expires_in: int = Field(description="Token expiration time in seconds")


class SetupRequest(BaseModel):
    """Request body for initial admin setup. The account needs a username or an email."""

    model_config = ConfigDict(extra="forbid")

    email: OptionalEmail = Field(default=None, description="Admin email address")
    username: OptionalUsername = Field(default=None, description="Admin username")
    password: PlainText = Field(description="Admin password")


class SetupResponse(BaseModel):
    """Response from successful admin setup."""

    success: bool = Field(description="Whether setup was successful")
    user: UserDTO = Field(description="Created admin user information")


class LogoutResponse(BaseModel):
    """Response from logout."""

    success: bool = Field(description="Whether logout was successful")


class MediaCookieResponse(BaseModel):
    """Response from refreshing the media cookie."""

    success: bool = Field(description="Whether the media cookie was set (always true in single-user mode)")


def _media_cookie_path(request: Request) -> str:
    """Public path prefix the media cookie is scoped to.

    Behind a sub-path reverse proxy the browser sees routes under e.g. `/invoke/api/v1`,
    so the cookie path must include the proxy prefix (advertised via `root_path` by
    SubPathASGIMiddleware) or browsers will omit the cookie from media requests.
    """
    return request.scope.get("root_path", "") + "/api/v1"


def _set_media_cookie(request: Request, response: Response, token: str, max_age_seconds: int) -> None:
    """Set the HttpOnly cookie that authenticates <video>/<img> media requests.

    Media elements can't send Authorization headers, so the image and video media routes
    accept the JWT via this path-scoped cookie instead. Shared by login and
    /media-cookie so the cookie attributes can't drift between the two.
    """
    response.set_cookie(
        MEDIA_TOKEN_COOKIE,
        token,
        max_age=max_age_seconds,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="lax",
        path=_media_cookie_path(request),
    )


class SetupIdentity(BaseModel):
    """Who the sign-in proxy says is setting the instance up; prefills the setup form."""

    subject: str = Field(description="The proxy's id for the person, or their email in email mode")
    email: str | None = Field(default=None, description="The person's email, when the proxy sent a valid one")
    name: str | None = Field(default=None, description="The name the proxy reports for the person")
    by_email: bool = Field(description="Whether the email is the account key, so the administrator must use it")


class SetupStatusResponse(BaseModel):
    """Response for setup status check."""

    setup_required: bool = Field(description="Whether initial setup is required")
    multiuser_enabled: bool = Field(description="Whether multiuser mode is enabled")
    strict_password_checking: bool = Field(description="Whether strict password requirements are enforced")
    admin_email: str | None = Field(default=None, description="Email of the first active admin user, if it has one")
    has_single_user_work: bool = Field(
        default=False,
        description="Whether work made in single-user mode exists, which the administrator created at setup receives; only during setup",
    )
    proxy_auth_enabled: bool = Field(default=False, description="Whether people sign in through a trusted auth proxy")
    proxy_logout_url: str | None = Field(
        default=None, description="Where to send people on sign-out when a sign-in proxy is used"
    )
    oidc_enabled: bool = Field(default=False, description="Whether people can sign in with an OpenID Connect provider")
    oidc_display_name: str | None = Field(
        default=None, description="Name of the OpenID Connect provider for the sign-in button"
    )
    setup_identity: SetupIdentity | None = Field(
        default=None, description="The proxy's identity of the request; only during setup"
    )


@auth_router.get("/status", response_model=SetupStatusResponse)
def get_setup_status(request: Request) -> SetupStatusResponse:
    """Check if initial administrator setup is required.

    Returns:
        SetupStatusResponse indicating whether setup is needed and multiuser mode status
    """
    config = ApiDependencies.invoker.services.configuration

    proxy_enabled = is_proxy_auth_enabled(config)
    proxy_logout_url = config.proxy_auth_logout_url if proxy_enabled else None
    oidc_enabled = is_oidc_enabled(config)
    oidc_display_name = config.oidc_display_name if oidc_enabled else None

    # If multiuser is disabled, setup is never required
    if not config.multiuser:
        return SetupStatusResponse(
            setup_required=False,
            multiuser_enabled=False,
            strict_password_checking=config.strict_password_checking,
            admin_email=None,
        )

    # In multiuser mode, check if an admin exists
    user_service = ApiDependencies.invoker.services.users
    setup_required = not user_service.has_admin()

    # Only expose admin_email and has_single_user_work during initial setup, to avoid leaking
    # them on public deployments and querying for them on every app load.
    admin = user_service.get_first_admin() if setup_required else None
    admin_email = admin.email if admin else None
    has_single_user_work = setup_required and user_service.has_single_user_work()

    return SetupStatusResponse(
        setup_required=setup_required,
        multiuser_enabled=True,
        strict_password_checking=config.strict_password_checking,
        admin_email=admin_email,
        has_single_user_work=has_single_user_work,
        proxy_auth_enabled=proxy_enabled,
        proxy_logout_url=proxy_logout_url,
        oidc_enabled=oidc_enabled,
        oidc_display_name=oidc_display_name,
        setup_identity=_setup_identity(proxy_identity_of(request.scope)) if setup_required else None,
    )


def _setup_identity(identity: ProxyIdentity | None) -> SetupIdentity | None:
    if identity is None:
        return None
    external = external_identity_of(identity)
    return SetupIdentity(
        subject=external.subject,
        email=external.email,
        name=external.name,
        by_email=external.by_email,
    )


@auth_router.post("/login", response_model=LoginResponse, responses={403: {"model": IdentityMismatchResponse}})
def login(
    login_request: Annotated[LoginRequest, Body(description="Login credentials")],
    request: Request,
    response: Response,
) -> LoginResponse:
    """Authenticate user and return access token.

    Args:
        request: Login credentials (username or email, and password)

    Returns:
        LoginResponse containing JWT token and user information

    Raises:
        HTTPException: 401 if credentials are invalid or user is inactive
        HTTPException: 403 if multiuser mode is disabled
    """
    config = ApiDependencies.invoker.services.configuration

    # Check if multiuser is enabled
    if not config.multiuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Multiuser mode is disabled. Authentication is not required in single-user mode.",
        )

    user_service = ApiDependencies.invoker.services.users
    # Credentials first, so a caller without them learns nothing from the binding's answer; only a sign-in that
    # passes both is recorded.
    user = user_service.verify_credentials(login_request.identifier, login_request.password)

    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username, email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="User account is disabled")

    check_identity_binding(request, user.user_id, user.email)
    user = user_service.record_login(user)
    clear_ticket_cookie(config, response)
    return mint_session(request, response, user, remember_me=login_request.remember_me)


@auth_router.post("/logout", response_model=LogoutResponse)
def logout(
    current_user: CurrentUser,
    request: Request,
    response: Response,
) -> LogoutResponse:
    """Logout current user.

    Currently a no-op since we use stateless JWT tokens. For token invalidation in
    future implementations, consider:
    - Token blacklist: Store invalidated tokens in Redis/database with expiration
    - Token versioning: Add version field to user record, increment on logout
    - Short-lived tokens: Use refresh token pattern with token rotation
    - Session storage: Track active sessions server-side for revocation

    Args:
        current_user: The authenticated user (validates token)

    Returns:
        LogoutResponse indicating success
    """
    # TODO: Implement token invalidation when server-side session management is added
    # For now, this is a no-op since we use stateless JWT tokens
    response.delete_cookie(MEDIA_TOKEN_COOKIE, path=_media_cookie_path(request))
    clear_ticket_cookie(ApiDependencies.invoker.services.configuration, response)
    return LogoutResponse(success=True)


@auth_router.post("/media-cookie", response_model=MediaCookieResponse)
def refresh_media_cookie(
    request: Request,
    response: Response,
    _current_user: CurrentUserOrDefault,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(security)],
) -> MediaCookieResponse:
    """Re-issue the media cookie from a valid Bearer token.

    The media cookie is normally set at login, but a session can hold a valid JWT
    without it — the session may predate the cookie's introduction, or the cookie
    may have been cleared while the JWT (in client storage) survived. Media
    elements can't send Authorization headers, so such sessions silently fail to
    load videos (black player) while every other API call works. The frontend
    calls this on app load so an existing session self-heals without re-login.

    The cookie's lifetime is clamped to the presented token's remaining validity —
    it is the same JWT, so a longer-lived cookie would just yield 401s after
    expiry anyway.

    Returns:
        MediaCookieResponse indicating the cookie was set. In single-user mode the
        media routes don't require authentication, so this is a successful no-op.

    Raises:
        HTTPException: 401 if the Bearer token is missing, invalid, or expired, or
        the user no longer exists or is inactive (raised by the auth dependency).
    """
    config = ApiDependencies.invoker.services.configuration
    if not config.multiuser:
        return MediaCookieResponse(success=True)

    # CurrentUserOrDefault has already validated the Bearer token (signature, expiry,
    # user exists and is active) — in multiuser mode it 401s otherwise, so credentials
    # cannot be None here. The raw token is still needed as the cookie value.
    if credentials is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required")

    token = credentials.credentials
    remaining = get_token_remaining_seconds(token)
    if remaining is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid or expired token")

    _set_media_cookie(request, response, token, remaining)
    return MediaCookieResponse(success=True)


@auth_router.get("/me", response_model=UserDTO)
def get_current_user_info(
    current_user: CurrentUser,
) -> UserDTO:
    """Get current authenticated user's information.

    Args:
        current_user: The authenticated user's token data

    Returns:
        UserDTO containing user information

    Raises:
        HTTPException: 404 if user is not found (should not happen normally)
    """
    user_service = ApiDependencies.invoker.services.users
    user = user_service.get(current_user.user_id)

    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    return user


@auth_router.post("/setup", response_model=SetupResponse, responses={403: {"model": IdentityMismatchResponse}})
def setup_admin(
    request: Annotated[SetupRequest, Body(description="Admin account details")],
    http_request: Request,
) -> SetupResponse:
    """Set up initial administrator account.

    This endpoint can only be called once, when no admin user exists. It creates
    the first admin user for the system, who receives the work made in single-user mode.

    Args:
        request: Admin account details (username and/or email, password)

    Returns:
        SetupResponse containing the created admin user

    Raises:
        HTTPException: 400 if admin already exists or password is weak
        HTTPException: 403 if multiuser mode is disabled
    """
    config = ApiDependencies.invoker.services.configuration

    # Check if multiuser is enabled
    if not config.multiuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Multiuser mode is disabled. Admin setup is not required in single-user mode.",
        )

    user_service = ApiDependencies.invoker.services.users

    # Check if any admin exists
    if user_service.has_admin():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrator account already configured",
        )

    # Behind a sign-in proxy the administrator is the person it names: in email mode that is the account's email, in
    # ID mode the new account is linked to the proxy's id.
    link = None
    identity = proxy_identity_of(http_request.scope)
    if identity is not None:
        external = external_identity_of(identity)
        if external.by_email:
            if (
                external.email is None
                or request.email is None
                or not emails_equal_ignoring_ascii_case(external.email, request.email)
            ):
                raise IdentityMismatch()
        else:
            link = external

    # Create admin user - this will validate password strength
    try:
        user_data = UserCreateRequest(
            email=request.email,
            username=request.username,
            password=request.password,
            is_admin=True,
        )
        user = user_service.create_admin(user_data, strict_password_checking=config.strict_password_checking, link=link)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    return SetupResponse(success=True, user=user)


def _require_multiuser() -> None:
    if not ApiDependencies.invoker.services.configuration.multiuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Work from single-user mode can be transferred only in multiuser mode.",
        )


@auth_router.get("/single-user-work", response_model=SingleUserWork)
def get_single_user_work(current_user: AdminUser) -> SingleUserWork:
    """What a transfer would move to the calling administrator from the internal `system` account, by kind. Requires
    admin privileges."""
    _require_multiuser()
    return ApiDependencies.invoker.services.users.single_user_work(current_user.user_id)


@auth_router.post("/single-user-work/transfer", response_model=SingleUserWorkTransfer)
def transfer_single_user_work(current_user: AdminUser) -> SingleUserWorkTransfer:
    """Move the work of single-user mode from the internal `system` account to the calling administrator; what moved,
    and what stayed with `system` because the administrator already uses its key (a wildcard name, say).

    Nothing moves while a job of `system`'s is running (409): it reads and saves as its owner. Saved interface state
    stays with `system`. Before switching back to single-user mode, `invoke-usermod --user <username or email>
    --return-to-single-user` returns an account's work to `system`. Repeating it moves only what `system` received
    since. Requires admin privileges.
    """
    _require_multiuser()
    try:
        return ApiDependencies.invoker.services.users.transfer_single_user_work(current_user.user_id)[0]
    except PermissionError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(e)) from e


# ---------------------------------------------------------------------------
# User management models
# ---------------------------------------------------------------------------

_PASSWORD_ALPHABET = string.ascii_letters + string.digits + string.punctuation


class AdminUserCreateRequest(BaseModel):
    """Request body for admin to create a new user. The account needs a username or an email."""

    model_config = ConfigDict(extra="forbid")

    email: OptionalEmail = Field(default=None, description="User email address")
    username: OptionalUsername = Field(default=None, description="Username")
    password: OptionalPlainText = Field(
        default=None, description="User password; may be omitted only while sign-in through a proxy is enabled"
    )
    is_admin: bool = Field(default=False, description="Whether user should have admin privileges")


class AdminUserUpdateRequest(BaseModel):
    """Request body for admin to update any user. A field left out stays as it is; `username` and `email` sent as
    null (or blank) are cleared, if the account keeps the other."""

    model_config = ConfigDict(extra="forbid")

    email: OptionalEmail = Field(default=None, description="New email address; null clears it")
    username: OptionalUsername = Field(default=None, description="New username; null clears it")
    password: OptionalPlainText = Field(default=None, description="New password")
    is_admin: bool | None = Field(default=None, description="Whether user should have admin privileges")
    is_active: bool | None = Field(default=None, description="Whether user account should be active")


class LinkProxyIdentityRequest(BaseModel):
    """Request body for an administrator to link a sign-in proxy's id to an account."""

    subject: str = Field(description="The id the proxy sends for the person")


class UserProfileUpdateRequest(BaseModel):
    """Request body for a user to update their own profile."""

    model_config = ConfigDict(extra="forbid")

    username: OptionalUsername = Field(default=None, description="New username; null clears it")
    email: OptionalEmail = Field(default=None, description="New email address; null clears it")
    current_password: OptionalPlainText = Field(
        default=None, description="Current password (required to change the password, username or email)"
    )
    new_password: OptionalPlainText = Field(default=None, description="New password")


class GeneratePasswordResponse(BaseModel):
    """Response containing a generated password."""

    password: str = Field(description="Generated strong password")


# ---------------------------------------------------------------------------
# User management endpoints
# ---------------------------------------------------------------------------


@auth_router.get("/generate-password", response_model=GeneratePasswordResponse)
def generate_password(
    current_user: CurrentUser,
) -> GeneratePasswordResponse:
    """Generate a strong random password.

    Returns a cryptographically secure random password of 16 characters
    containing uppercase, lowercase, digits, and punctuation.
    """
    # Ensure the generated password always meets strength requirements:
    # at least one uppercase, one lowercase, one digit, one special char.
    while True:
        password = "".join(secrets.choice(_PASSWORD_ALPHABET) for _ in range(16))
        if (
            any(c.isupper() for c in password)
            and any(c.islower() for c in password)
            and any(c.isdigit() for c in password)
        ):
            return GeneratePasswordResponse(password=password)


@auth_router.get("/users", response_model=list[UserDTO])
def list_users(
    current_user: AdminUser,
) -> list[UserDTO]:
    """List all users. Requires admin privileges.

    The internal 'system' user (created for backward compatibility) is excluded
    from the results since it cannot be managed through this interface.

    Returns:
        List of all real users (system user excluded)
    """
    user_service = ApiDependencies.invoker.services.users
    return [u for u in user_service.list_users() if u.user_id != SYSTEM_USER_ID]


@auth_router.post("/users", response_model=UserDTO, status_code=status.HTTP_201_CREATED)
def create_user(
    request: Annotated[AdminUserCreateRequest, Body(description="New user details")],
    current_user: AdminUser,
) -> UserDTO:
    """Create a new user. Requires admin privileges.

    Args:
        request: New user details

    Returns:
        The created user

    Raises:
        HTTPException: 400 if it has neither username nor email, either already exists, or password is weak
    """
    user_service = ApiDependencies.invoker.services.users
    config = ApiDependencies.invoker.services.configuration
    if request.password is None and not is_proxy_auth_enabled(config):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A password is required unless sign-in through a proxy is configured",
        )
    try:
        user_data = UserCreateRequest(
            email=request.email,
            username=request.username,
            password=request.password,
            is_admin=request.is_admin,
        )
        return user_service.create(user_data, strict_password_checking=config.strict_password_checking)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@auth_router.get("/users/{user_id}", response_model=UserDTO)
def get_user(
    user_id: Annotated[str, Path(description="User ID")],
    current_user: AdminUser,
) -> UserDTO:
    """Get a user by ID. Requires admin privileges.

    Args:
        user_id: The user ID

    Returns:
        The user

    Raises:
        HTTPException: 404 if user not found
    """
    user_service = ApiDependencies.invoker.services.users
    user = user_service.get(user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user


@auth_router.patch("/users/{user_id}", response_model=UserDTO)
def update_user(
    user_id: Annotated[str, Path(description="User ID")],
    request: Annotated[AdminUserUpdateRequest, Body(description="User fields to update")],
    current_user: AdminUser,
    http_request: Request,
    response: Response,
) -> UserDTO:
    """Update a user. Requires admin privileges.

    Resetting a password revokes the target's existing sessions. An admin resetting
    their own password receives a replacement token in ``X-Refreshed-Token`` so they
    are not signed out by their own action.

    Args:
        user_id: The user ID
        request: Fields to update

    Returns:
        The updated user

    Raises:
        HTTPException: 400 if password is weak, if the change would remove the last
            administrator, or if it targets the protected system account
        HTTPException: 404 if user not found
    """
    user_service = ApiDependencies.invoker.services.users
    config = ApiDependencies.invoker.services.configuration
    before = user_service.get(user_id)
    # Match `get_user`/`delete_user`, which 404 for an unknown id. Without this the request
    # falls through to the service's `ValueError("User ... not found")` and the route's
    # `except ValueError` reports it as a 400, contradicting this endpoint's own contract.
    if before is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    # The system user owns everything migrated from before multiuser support. Deactivating
    # it would strand that content: its queue items stop at the dequeue gate, and reads and
    # saves against system-owned media raise PermissionError. Promoting it or giving it a
    # password is refused for a different reason — see `_assert_system_user_protected`,
    # which is the backstop this friendly message fronts.
    if user_id == SYSTEM_USER_ID and (
        request.is_active is False
        or request.is_admin is True
        or request.password is not None
        or {"username", "email"} & request.model_fields_set
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=SYSTEM_USER_PROTECTED_DETAIL,
        )

    # Demoting or deactivating the last administrator is irreversible: authorization is
    # derived from the database on every request, so the caller loses admin access
    # immediately and no authenticated path back exists. It would also drop `has_admin()`
    # to zero, which re-opens the unauthenticated `/auth/setup` endpoint to any caller.
    # `delete_user` guards the same invariant.
    if (
        before.is_admin
        and before.is_active
        and (request.is_admin is False or request.is_active is False)
        and user_service.count_admins() <= 1
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=LAST_ADMIN_DETAIL,
        )

    if "email" in request.model_fields_set and user_id == current_user.user_id:
        _assert_proxy_still_names(http_request, before, request.email, is_admin=True)

    try:
        changes = UserUpdateRequest(
            **_identifier_changes(request),
            password=request.password,
            is_admin=request.is_admin,
            is_active=request.is_active,
        )
        # For one's own account, refused if the token's epoch is no longer the account's: a reset since the request
        # was authenticated must neither be overwritten nor answered with a token of the new epoch.
        updated = user_service.update(
            user_id,
            changes,
            strict_password_checking=config.strict_password_checking,
            expected_token_epoch=current_user.token_epoch if user_id == current_user.user_id else None,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    # Authorization state changed — notify live connections (open sockets, the
    # session processor) so demotion/deactivation takes effect immediately
    # instead of persisting until reconnect or token expiry. A password reset bumps
    # the epoch without touching is_admin/is_active, and must drop the target's open
    # sockets too, so it is part of this condition.
    if (
        before.is_admin != updated.is_admin
        or before.is_active != updated.is_active
        or before.token_epoch != updated.token_epoch
    ):
        ApiDependencies.invoker.services.events.emit_user_access_changed(
            user_id=updated.user_id,
            is_admin=updated.is_admin,
            is_active=updated.is_active,
            token_epoch=updated.token_epoch,
        )

    # An admin resetting their *own* password or email would otherwise lock themselves out: the
    # epoch bump kills the token that authenticated this request, and the sliding-window
    # middleware correctly refuses to refresh a revoked one. Mirror what /auth/me does.
    # An admin who deactivated themselves in the same request gets nothing: the token
    # would be rejected on its next use anyway, and setting the media cookie for an
    # account this request just disabled advertises a session that does not exist.
    if updated.token_epoch != before.token_epoch and updated.user_id == current_user.user_id and updated.is_active:
        _issue_replacement_token(http_request, response, updated, current_user.remember_me)

    return updated


@auth_router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(
    user_id: Annotated[str, Path(description="User ID")],
    current_user: AdminUser,
) -> None:
    """Delete a user. Requires admin privileges.

    Admins can delete any user including other admins, but cannot delete the last
    remaining admin, nor the internal system user.

    Args:
        user_id: The user ID

    Raises:
        HTTPException: 400 if attempting to delete the last admin or the system user
        HTTPException: 404 if user not found
    """
    user_service = ApiDependencies.invoker.services.users
    user = user_service.get(user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    # The system user owns every board, image, and workflow migrated from before multiuser
    # support. Deleting it orphans all of that content: reads and saves against it raise
    # PermissionError and its queued items are rejected at dequeue. The last-admin guard
    # below does not cover it — the system row is deliberately not an admin.
    if user_id == SYSTEM_USER_ID:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=SYSTEM_USER_PROTECTED_DETAIL,
        )

    # Prevent deleting the last active admin. Same wording as the service backstop: this
    # pre-check can lose a race and let the service reject the delete instead, and one
    # endpoint should not report one condition two different ways.
    if user.is_admin and user.is_active and user_service.count_admins() <= 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=LAST_ADMIN_DETAIL,
        )

    fonts = getattr(ApiDependencies.invoker.services, "fonts", None)
    font_storage_paths: tuple[str, ...] = ()
    if fonts is not None:
        try:
            font_storage_paths = fonts.prepare_user_cleanup(user_id)
        except Exception:
            # The user deletion must still proceed; a later startup sweep can reclaim files
            # if the pre-delete snapshot could not be read.
            ApiDependencies.invoker.services.logger.warning(
                "Unable to snapshot fonts before deleting user %s", user_id, exc_info=True
            )

    try:
        user_service.delete(user_id)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    # A deleted user must lose live access just like a deactivated one.
    ApiDependencies.invoker.services.events.emit_user_access_changed(user_id=user_id, is_admin=False, is_active=False)

    # Cleanup is best effort. The account is already gone, and a storage or filesystem
    # failure must not prevent the revocation event above from reaching live sessions.
    if fonts is not None:
        try:
            fonts.cleanup_user(user_id, font_storage_paths)
        except Exception:
            ApiDependencies.invoker.services.logger.warning(
                "Unable to clean up fonts after deleting user %s", user_id, exc_info=True
            )


@auth_router.get("/me/identities", response_model=list[UserIdentityDTO])
def list_own_identities(current_user: CurrentUser) -> list[UserIdentityDTO]:
    """The caller's identities at external sign-in providers. Read-only: an administrator links and unlinks them."""
    return ApiDependencies.invoker.services.users.list_identities(current_user.user_id)


def _require_user(user_id: str) -> UserDTO:
    user = ApiDependencies.invoker.services.users.get(user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    return user


@auth_router.get("/users/{user_id}/identities", response_model=list[UserIdentityDTO])
def list_user_identities(
    user_id: Annotated[str, Path(description="User ID")],
    current_user: AdminUser,
) -> list[UserIdentityDTO]:
    """The user's identities at external sign-in providers. Requires admin privileges."""
    _require_user(user_id)
    return ApiDependencies.invoker.services.users.list_identities(user_id)


@auth_router.post("/users/{user_id}/identities", response_model=UserIdentityDTO, status_code=status.HTTP_201_CREATED)
def link_user_proxy_identity(
    user_id: Annotated[str, Path(description="User ID")],
    request: Annotated[LinkProxyIdentityRequest, Body(description="The proxy id to link")],
    current_user: AdminUser,
) -> UserIdentityDTO:
    """Link a sign-in proxy's id to the user, so that person signs in to this account. Requires admin privileges.

    Raises:
        HTTPException: 400 for the protected system account or an empty id
        HTTPException: 404 if the user is not found
        HTTPException: 409 if the id is already linked to an account
    """
    user_service = ApiDependencies.invoker.services.users
    try:
        return user_service.link_identity(user_id, PROXY_PROVIDER, trim_identity_value(request.subject))
    except UserNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found") from e
    except IdentityAlreadyLinkedError as e:
        owner = user_service.get(e.owner_id) if e.owner_id else None
        detail = (
            f"This ID is already linked to {owner.username or owner.email or owner.user_id}"
            if owner is not None
            else str(e)
        )
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail) from e
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@auth_router.delete("/users/{user_id}/identities/{identity_id}", status_code=status.HTTP_204_NO_CONTENT)
def unlink_user_identity(
    user_id: Annotated[str, Path(description="User ID")],
    identity_id: Annotated[str, Path(description="Identity ID")],
    current_user: AdminUser,
    http_request: Request,
) -> None:
    """Unlink an identity from the user. This ends the user's sessions. Requires admin privileges.

    Raises:
        HTTPException: 404 if the user has no such identity
        HTTPException: 409 if it is the identity this very request signs in with
    """
    user_service = ApiDependencies.invoker.services.users
    # Unlinking the identity one is signed in with would strand the caller: the proxy then names nobody.
    caller_identity = proxy_identity_of(http_request.scope)
    if caller_identity is not None and not caller_identity.by_email and user_id == current_user.user_id:
        own = next((i for i in user_service.list_identities(user_id) if i.identity_id == identity_id), None)
        if own is not None and own.provider == PROXY_PROVIDER and own.subject == caller_identity.subject:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="You are signed in with this identity. Another administrator, or "
                "invoke-usermod --unlink-identity, can remove it.",
            )
    try:
        user_service.unlink_identity(user_id, identity_id)
    except IdentityNotFoundError as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    updated = user_service.get(user_id)
    if updated is not None:
        ApiDependencies.invoker.services.events.emit_user_access_changed(
            user_id=updated.user_id,
            is_admin=updated.is_admin,
            is_active=updated.is_active,
            token_epoch=updated.token_epoch,
        )


@auth_router.patch("/me", response_model=UserDTO)
def update_current_user(
    request: Annotated[UserProfileUpdateRequest, Body(description="Profile fields to update")],
    current_user: CurrentUser,
    http_request: Request,
    response: Response,
) -> UserDTO:
    """Update the current user's own profile.

    To change the password, both ``current_password`` and ``new_password`` must
    be provided. Changing the username or email (setting a different value, or
    clearing one) also needs ``current_password``; resending the stored value does
    not. The current password is verified before the change is applied.

    A password change, or a change of the email, signs out the account's *other* sessions: it bumps the
    revocation epoch, invalidating every previously issued token. This response
    carries a replacement token in ``X-Refreshed-Token`` so the caller stays
    signed in.

    Args:
        request: Profile fields to update
        current_user: The authenticated user
        http_request: The HTTP request, used to scope the replacement media cookie
        response: The HTTP response, used to return the replacement token

    Returns:
        The updated user

    Raises:
        HTTPException: 400 if current password is incorrect or new password is weak
        HTTPException: 404 if user not found
        HTTPException: 409 if a sign-in proxy names the account by its email and the change would end that match
    """
    user_service = ApiDependencies.invoker.services.users
    config = ApiDependencies.invoker.services.configuration

    user = user_service.get(current_user.user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    # Only what differs from the stored values (after normalization) is a change.
    identifier_changes = _identifier_changes(request, user)
    if "email" in identifier_changes or "clear_email" in identifier_changes:
        _assert_proxy_still_names(http_request, user, identifier_changes.get("email"), is_admin=current_user.is_admin)

    # The current password proves the caller holds the account, not just a token, for what signs in or recovers it.
    if request.new_password is not None or identifier_changes:
        if not user.has_password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="This account has no password; ask an administrator to set one",
            )
        if not request.current_password:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is required to set a new password"
                if request.new_password is not None
                else "Current password is required to change your username or email",
            )
        if not user_service.verify_password(user.user_id, request.current_password):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Current password is incorrect",
            )

    try:
        changes = UserUpdateRequest(**identifier_changes, password=request.new_password)
        # Refused if the password or email changed since `user` was read: the check of the current password above
        # would no longer hold, and the replacement token below would outlive a reset.
        updated = user_service.update(
            current_user.user_id,
            changes,
            strict_password_checking=config.strict_password_checking,
            expected_token_epoch=user.token_epoch,
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e)) from e

    if updated.token_epoch != user.token_epoch:
        # Drop the account's other live sockets. They authenticated under the superseded
        # epoch and would otherwise keep streaming this user's events even though every
        # HTTP request from those sessions is now rejected. The account stays active, so
        # the epoch — not is_active — is what marks them.
        ApiDependencies.invoker.services.events.emit_user_access_changed(
            user_id=updated.user_id,
            is_admin=updated.is_admin,
            is_active=updated.is_active,
            token_epoch=updated.token_epoch,
        )
        _issue_replacement_token(http_request, response, updated, current_user.remember_me)

    return updated
