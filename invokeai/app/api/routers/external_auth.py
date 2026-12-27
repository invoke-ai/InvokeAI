"""Sign-in through an external identity: the identity a trusted auth proxy vouches for, exchanged for a session."""

from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response, status
from pydantic import BaseModel, Field

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api.proxy_identity import ProxyIdentity, external_identity_of, proxy_identity_of
from invokeai.app.api.routers.auth import LoginResponse, mint_session
from invokeai.app.services.users.users_common import (
    ExternalIdentity,
    ExternalLinkRefused,
    ExternalSignInCode,
    ExternalSignInRefused,
    LoginIdentifier,
    PlainText,
)

external_auth_router = APIRouter(prefix="/v1/auth/external", tags=["authentication"])


class ExternalAuthErrorDetail(BaseModel):
    code: Literal[
        "no_identity",
        "setup_required",
        "cross_site",
        "not_linkable",
        "invalid_credentials",
        "inactive",
        "already_linked",
    ] = Field(description="Machine-readable reason")
    message: str = Field(description="English sentence for logs and API users")


class ExternalAuthError(BaseModel):
    """Body of a refused external sign-in or link request that names no identity."""

    detail: ExternalAuthErrorDetail


class ExternalIdentityInfo(BaseModel):
    """The identity a refused sign-in was for."""

    provider: str
    subject: str
    email: str | None = None
    name: str | None = None


class ExternalSignInRefusalDetail(BaseModel):
    code: ExternalSignInCode = Field(description="Machine-readable reason")
    message: str = Field(description="English sentence for logs and API users")
    identity: ExternalIdentityInfo
    can_link: bool = Field(
        description="Whether the person can link the identity to their account with username or email and password"
    )


class ExternalSignInRefusal(BaseModel):
    """403 body when the identity may not sign in."""

    detail: ExternalSignInRefusalDetail


class ExternalSessionRequest(BaseModel):
    """Request body of the session exchange; the identity comes from the proxy, not from the body."""


class ExternalLinkRequest(BaseModel):
    """Credentials of the account to link the request's identity to."""

    identifier: LoginIdentifier = Field(description="Username or email of the existing account")
    password: PlainText = Field(description="Password of the existing account")


def _error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def reject_cross_site(request: Request) -> None:
    """Refuse a request a browser sends from another site; requests from clients that send neither header, like curl,
    pass. The JSON body (a missing Content-Type gets 422) makes every cross-origin browser call preflighted, and the
    preflight fails for any origin CORS does not admit.

    Fetch Metadata decides when the browser sends it. Browsers do not send it from older Safari (before 16.4) nor from
    any page that is not potentially trustworthy, which includes plain HTTP at any address but localhost. There the
    `Origin` header is compared with `Host` and the request's scheme (which follows a trusted `X-Forwarded-Proto`), but only for origins CORS admits (`allow_origins`, matched like
    Starlette's CORSMiddleware): for any other origin the preflight already refuses, and comparing would reject every
    sign-in behind a proxy that rewrites `Host` (nginx without the port, an upstream address).
    """
    site = request.headers.get("sec-fetch-site")
    if site is not None:
        if site not in ("same-origin", "none"):
            raise _error(status.HTTP_403_FORBIDDEN, "cross_site", "Cross-site requests are not allowed here.")
        return
    origin = request.headers.get("origin")
    if origin is None:
        return
    allowed = ApiDependencies.invoker.services.configuration.allow_origins
    if "*" not in allowed and origin not in allowed:
        return
    parts = urlsplit(origin)
    netloc = parts.netloc.lower()
    if (
        not netloc
        or netloc != request.headers.get("host", "").lower()
        # Default ports are not in the header: only the scheme tells `http://host` from `https://host`.
        or parts.scheme.lower() != request.url.scheme
    ):
        raise _error(status.HTTP_403_FORBIDDEN, "cross_site", "Cross-site requests are not allowed here.")


def _require_identity(request: Request) -> ProxyIdentity:
    identity = proxy_identity_of(request.scope)
    if identity is None:
        raise _error(
            status.HTTP_401_UNAUTHORIZED, "no_identity", "The sign-in proxy did not identify you on this request."
        )
    return identity


_SIGN_IN_MESSAGES: dict[str, str] = {
    "not_linked": "This sign-in is not linked to an account.",
    "no_account": "There is no account for this email.",
    "email_missing": "The sign-in proxy did not send a usable email address.",
    "no_identifier": "The sign-in proxy sent no valid email address, and its name cannot be used as a username "
    "(it is invalid or already taken).",
    "email_unverified": "The email address of this sign-in is not verified.",
    "email_conflict": "An account with this email exists that this sign-in is not linked to.",
    "username_conflict": "An account whose username is this sign-in's name or ID exists that this sign-in is not "
    "linked to.",
    "inactive": "This account is disabled.",
}


def _refusal(code: ExternalSignInCode, identity: ExternalIdentity, can_link: bool) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail={
            "code": code,
            "message": _SIGN_IN_MESSAGES[code],
            "identity": {
                "provider": identity.provider,
                "subject": identity.subject,
                "email": identity.email,
                "name": identity.name,
            },
            "can_link": can_link,
        },
    )


@external_auth_router.post(
    "/session",
    response_model=LoginResponse,
    dependencies=[Depends(reject_cross_site)],
    responses={
        401: {"model": ExternalAuthError},
        403: {"model": ExternalSignInRefusal | ExternalAuthError},
        409: {"model": ExternalAuthError},
    },
)
def create_external_session(
    body: Annotated[ExternalSessionRequest, Body(description="Empty; the identity is the proxy's")],
    request: Request,
    response: Response,
) -> LoginResponse:
    """Start a session for the person the sign-in proxy identified on this request.

    Raises:
        HTTPException: 401 `no_identity` when the request carries no identity from a trusted proxy
        HTTPException: 409 `setup_required` while no administrator exists
        HTTPException: 403 with the sign-in refusal (`not_linked`, `no_account`, ...) when the identity may not sign in
    """
    identity = _require_identity(request)
    config = ApiDependencies.invoker.services.configuration
    users = ApiDependencies.invoker.services.users
    if not users.has_admin():
        raise _error(
            status.HTTP_409_CONFLICT, "setup_required", "The instance has no administrator yet; set it up first."
        )

    external = external_identity_of(identity)
    try:
        user = users.sign_in_external(external, auto_create=config.proxy_auth_auto_create)
    except ExternalSignInRefused as e:
        raise _refusal(e.code, e.identity, e.can_link) from e
    return mint_session(request, response, user, remember_me=False)


@external_auth_router.post(
    "/link",
    response_model=LoginResponse,
    dependencies=[Depends(reject_cross_site)],
    responses={
        400: {"model": ExternalAuthError},
        401: {"model": ExternalAuthError},
        403: {"model": ExternalAuthError},
        409: {"model": ExternalAuthError},
    },
)
def link_external_identity(
    body: Annotated[ExternalLinkRequest, Body(description="Credentials of the account to link")],
    request: Request,
    response: Response,
) -> LoginResponse:
    """Link the request's identity to the account these credentials open, then start a session for it.

    Raises:
        HTTPException: 401 `no_identity` or `invalid_credentials`
        HTTPException: 400 `not_linkable` when the proxy names accounts by email: there is nothing to link
        HTTPException: 403 `inactive`
        HTTPException: 409 `already_linked` when the identity belongs to another account
    """
    identity = _require_identity(request)
    users = ApiDependencies.invoker.services.users
    try:
        user = users.link_external(external_identity_of(identity), body.identifier, body.password)
    except ExternalLinkRefused as e:
        if e.code == "not_linkable":
            raise _error(
                status.HTTP_400_BAD_REQUEST,
                e.code,
                "The sign-in proxy names accounts by email; there is nothing to link.",
            ) from e
        if e.code == "invalid_credentials":
            raise _error(status.HTTP_401_UNAUTHORIZED, e.code, "Incorrect username, email or password.") from e
        if e.code == "inactive":
            raise _error(status.HTTP_403_FORBIDDEN, e.code, "This account is disabled.") from e
        raise _error(status.HTTP_409_CONFLICT, e.code, "This sign-in is already linked to another account.") from e
    return mint_session(request, response, user, remember_me=False)
