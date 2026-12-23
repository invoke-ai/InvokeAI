"""Per-request InvokeAI authentication for MCP requests."""

import asyncio
from dataclasses import dataclass, field
from typing import Any

from fastapi import HTTPException
from fastapi.responses import JSONResponse
from mcp.server.mcpserver import Context
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.requests import ClientDisconnect, Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from invokeai.app.api.auth_dependencies import get_current_user_or_default, security
from invokeai.app.api.request_capacity import RequestCapacity
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.users.users_common import SYSTEM_USER_ID

MCP_USER_SCOPE_KEY = "invokeai_mcp_user"


@dataclass(frozen=True, slots=True)
class MCPAuthMiddleware:
    """Resolve request identity before dispatch through a private ASGI callable."""

    _app: ASGIApp
    # The SDK buffers up to 4 MiB before it can tell us which tool the client requested.
    _requests: RequestCapacity = field(default_factory=lambda: RequestCapacity(8, 2))
    # Legacy GET streams can stay open indefinitely and must not consume tool request slots.
    _streams: RequestCapacity = field(default_factory=lambda: RequestCapacity(8, 2))

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return
        state: dict[str, Any] = scope.setdefault("state", {})
        state.pop(MCP_USER_SCOPE_KEY, None)
        request = Request(scope, receive)
        close = {"Connection": "close"} if scope.get("http_version", "1.1").startswith("1.") else {}
        try:
            credentials = await security(request)
            token_data = await run_in_threadpool(get_current_user_or_default, credentials)
        except HTTPException as error:
            response = JSONResponse({"detail": error.detail}, status_code=error.status_code, headers=error.headers)
            response.headers.update(close)
            if error.status_code == 401:
                response.headers.setdefault("WWW-Authenticate", "Bearer")
            await response(scope, receive, send)
            return

        state[MCP_USER_SCOPE_KEY] = token_data
        user_id = None if token_data.user_id == SYSTEM_USER_ID else token_data.user_id
        capacity = self._streams if request.method == "GET" else self._requests
        if capacity.claim(user_id) is not None:
            response = JSONResponse({"detail": "MCP busy"}, status_code=429, headers={"Retry-After": "5", **close})
            return await response(scope, receive, send)

        # Bound the SDK's body read only. A completed upload may legitimately take longer to convert.
        try:
            async with asyncio.timeout(120) as deadline:

                async def read_body() -> Message:
                    message = await receive()
                    if message["type"] == "http.disconnect" and deadline.when() is not None:
                        raise ClientDisconnect
                    if message["type"] == "http.request" and not message.get("more_body", False):
                        deadline.reschedule(None)
                    return message

                async def close_if_early(message: Message) -> None:
                    if message["type"] == "http.response.start" and deadline.when() is not None:
                        MutableHeaders(scope=message).update(close)
                    await send(message)

                await self._app(scope, read_body, close_if_early)
        except ClientDisconnect:
            if deadline.when() is None:
                raise
            await JSONResponse({"detail": "Incomplete request"}, status_code=400, headers=close)(scope, receive, send)
        except TimeoutError:
            if not deadline.expired():
                raise
            await JSONResponse({"detail": "Request timed out"}, status_code=408, headers=close)(scope, receive, send)
        finally:
            capacity.release(user_id)


def require_mcp_user(ctx: Context[Any, Request]) -> TokenData:
    """Get the identity resolved by the HTTP middleware, failing closed without it."""
    try:
        token_data = ctx.request_context.request.scope["state"][MCP_USER_SCOPE_KEY]
    except (AttributeError, KeyError, TypeError) as error:
        raise PermissionError("Authenticated MCP request required") from error
    if not isinstance(token_data, TokenData):
        raise PermissionError("Authenticated MCP request required")
    return token_data
