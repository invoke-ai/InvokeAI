"""Sign-in with an OpenID Connect provider: the redirect to the provider and its callback.

Every outcome is a 302 with `Cache-Control: no-store`: the web UI's service worker stores navigations answered 200 as
the app shell. The callback leaves the verified identity behind a ticket (see `ticket_cookie`); the web UI
then exchanges it for a session at `POST /auth/external/session`.
"""

import hmac
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import RedirectResponse

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.auth.oidc import (
    TICKET_LIFETIME_SECONDS,
    OidcError,
    OidcService,
    flow_cookie,
    is_oidc_enabled,
    oidc_root_url,
    ticket_cookie,
)
from invokeai.app.services.auth.token_service import (
    OIDC_FLOW_LIFETIME,
    OidcFlowData,
    create_oidc_flow_token,
    verify_oidc_flow_token,
)
from invokeai.app.services.config.config_default import InvokeAIAppConfig

oidc_auth_router = APIRouter(prefix="/v1/auth/oidc", tags=["authentication"])


def set_ticket_cookie(config: InvokeAIAppConfig, response: Response, handle: str) -> None:
    cookie = ticket_cookie(config)
    response.set_cookie(
        cookie.name,
        handle,
        max_age=TICKET_LIFETIME_SECONDS,
        httponly=True,
        secure=cookie.secure,
        samesite="lax",
        path=cookie.path,
    )


def clear_ticket_cookie(config: InvokeAIAppConfig, response: Response) -> None:
    """Expire the ticket cookie; does nothing when OpenID Connect is not configured."""
    if not is_oidc_enabled(config):
        return
    cookie = ticket_cookie(config)
    response.delete_cookie(cookie.name, httponly=True, secure=cookie.secure, samesite="lax", path=cookie.path)


def _clear_flow_cookie(config: InvokeAIAppConfig, response: Response) -> None:
    cookie = flow_cookie(config)
    response.delete_cookie(cookie.name, httponly=True, secure=cookie.secure, samesite="lax", path=cookie.path)


def _redirect(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=status.HTTP_302_FOUND, headers={"Cache-Control": "no-store"})


def _require_oidc() -> OidcService:
    oidc = ApiDependencies.invoker.services.oidc
    if oidc is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="OpenID Connect sign-in is not configured")
    return oidc


def _failure(config: InvokeAIAppConfig, code: str, *, keep_flow: bool = False) -> RedirectResponse:
    response = _redirect(f"{oidc_root_url(config)}#/login?oidc_error={quote(code)}")
    if not keep_flow:
        _clear_flow_cookie(config, response)
    return response


@oidc_auth_router.get(
    "/start",
    status_code=status.HTTP_302_FOUND,
    responses={302: {"description": "Redirect to the provider, or back to the login page when it is unavailable"}},
)
def start_oidc_sign_in() -> Response:
    """Send the browser to the OpenID Connect provider to sign in."""
    oidc = _require_oidc()
    config = ApiDependencies.invoker.services.configuration
    try:
        authorization = oidc.begin()
    except OidcError as e:
        ApiDependencies.invoker.services.logger.warning(f"OpenID Connect sign-in could not start: {e}")
        return _failure(config, e.code)
    response = _redirect(authorization.url)
    cookie = flow_cookie(config)
    response.set_cookie(
        cookie.name,
        create_oidc_flow_token(
            OidcFlowData(
                state=authorization.state, nonce=authorization.nonce, code_verifier=authorization.code_verifier
            )
        ),
        max_age=int(OIDC_FLOW_LIFETIME.total_seconds()),
        httponly=True,
        secure=cookie.secure,
        samesite="lax",
        path=cookie.path,
    )
    return response


@oidc_auth_router.get(
    "/callback",
    status_code=status.HTTP_302_FOUND,
    responses={302: {"description": "Redirect to the login page: `?oidc=complete` or `?oidc_error=<code>`"}},
)
def finish_oidc_sign_in(
    request: Request,
    code: Annotated[str | None, Query(description="Authorization code from the provider")] = None,
    state: Annotated[str | None, Query(description="State of the sign-in, as sent to the provider")] = None,
    error: Annotated[str | None, Query(description="Error the provider reports")] = None,
) -> Response:
    """Receive the provider's response, verify it and leave the identity behind a ticket for the session exchange."""
    oidc = _require_oidc()
    config = ApiDependencies.invoker.services.configuration
    logger = ApiDependencies.invoker.services.logger

    cookie = request.cookies.get(flow_cookie(config).name)
    flow = verify_oidc_flow_token(cookie) if cookie else None
    if flow is None:
        return _failure(config, "expired")
    # The state comes first: only the browser that started this sign-in knows it, so a link that sends the person here
    # with `?error=...` is not taken for the provider's answer.
    if state is None or not hmac.compare_digest(state.encode("utf-8"), flow.state.encode("utf-8")):
        # Not the answer to this sign-in: a link from another site must not end the one in progress.
        return _failure(config, "state_mismatch", keep_flow=True)
    if error is not None:
        # The value is the provider's, or whoever sent the person here: no line breaks into the log.
        logger.info(
            f"OpenID Connect provider reported the error '{''.join(c for c in error[:100] if c.isprintable())}'"
        )
        return _failure(config, "denied")
    if not code:
        return _failure(config, "token_exchange_failed")

    try:
        identity = oidc.complete(code, nonce=flow.nonce, code_verifier=flow.code_verifier)
    except OidcError as e:
        logger.warning(f"OpenID Connect sign-in failed ({e.code}): {e}")
        return _failure(config, e.code)

    response = _redirect(f"{oidc_root_url(config)}#/login?oidc=complete")
    _clear_flow_cookie(config, response)
    set_ticket_cookie(config, response, oidc.tickets.add(identity))
    return response
