import asyncio
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from fastapi import FastAPI
from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE
from mcp_types import CLIENT_CAPABILITIES_META_KEY, CLIENT_INFO_META_KEY, PROTOCOL_VERSION_META_KEY
from starlette.responses import JSONResponse

from invokeai.app.api.no_cache_staticfiles import NoCacheStaticFiles
from invokeai.app.api.routers import app_info, projects, session_queue
from invokeai.app.services.config.config_default import InvokeAIAppConfig

_CLIENT_META = {
    PROTOCOL_VERSION_META_KEY: "2026-07-28",
    CLIENT_CAPABILITIES_META_KEY: {},
    CLIENT_INFO_META_KEY: {"name": "test", "version": "1"},
}


def _guarded_api(enabled: bool, after_snapshot: Any | None = None, frontend: Any | None = None) -> tuple[Any, Any]:
    from invokeai.app.api.trusted_routes import TrustedRouteGuard, snapshot_core_routes
    from invokeai.app.api_app import _mount_mcp_server

    app = FastAPI()
    app.include_router(app_info.app_router, prefix="/api")
    app.include_router(session_queue.session_queue_router, prefix="/api")
    app.include_router(projects.projects_router, prefix="/api")
    manager = _mount_mcp_server(app, enabled=enabled)
    guarded = TrustedRouteGuard(app=app, routes=snapshot_core_routes(app), frontend=frontend)
    if after_snapshot is not None:
        after_snapshot(app)
    return guarded, manager


@pytest.mark.parametrize(("base_url", "prefix"), [("", ""), ("/invoke", "/invoke"), ("/invoke", "")])
def test_mcp_auth_and_unsupported_discovery_responses_with_spa(
    base_url: str, prefix: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_invoker: Any
) -> None:
    from invokeai.app.api.dependencies import ApiDependencies
    from invokeai.app.api_app import SubPathASGIMiddleware

    monkeypatch.setattr(ApiDependencies, "invoker", mock_invoker, raising=False)
    mock_invoker.services.configuration.multiuser = True

    (tmp_path / "index.html").write_text("SPA", encoding="utf-8")
    spa = NoCacheStaticFiles(directory=tmp_path, html=True)
    enabled_app, enabled_manager = _guarded_api(enabled=True, frontend=spa)
    disabled_app, disabled_manager = _guarded_api(enabled=False, frontend=spa)
    assert enabled_manager is not None
    assert disabled_manager is None
    enabled_routed = SubPathASGIMiddleware(enabled_app, base_url) if base_url else enabled_app
    disabled_routed = SubPathASGIMiddleware(disabled_app, base_url) if base_url else disabled_app
    discovery_paths = [
        f"{prefix}/.well-known/{resource}{suffix}"
        for resource in ("oauth-protected-resource", "oauth-authorization-server", "openid-configuration")
        for suffix in ("", "/api/mcp", "/invoke/api/mcp")
    ]
    discovery_paths += [
        f"{prefix}/.well-known/oauth-protected-resource/api/mcp/",
        f"{prefix}/.well-known/oauth-protected-resource/invoke/api/mcp/",
    ]

    async def send() -> None:
        async with (
            enabled_manager.run(),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=enabled_routed), base_url="http://localhost"
            ) as enabled_client,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=disabled_routed), base_url="http://localhost"
            ) as disabled_client,
        ):
            missing_token = await enabled_client.get(f"{prefix}/api/mcp")
            for path in discovery_paths:
                response = await enabled_client.get(path)
                assert response.status_code == 404, path
                assert response.json() == {"detail": "Not Found"}
                assert response.headers["content-type"].startswith("application/json")
                disabled = await disabled_client.get(path)
                assert disabled.status_code == 200, path
                assert disabled.headers["content-type"].startswith("text/html")
            for path in ("/.well-known/other", "/.well-known/oauth-protected-resource/api/mcpish", "/gallery"):
                unrelated = await enabled_client.get(f"{prefix}{path}")
                assert unrelated.status_code == 200, path
                assert unrelated.headers["content-type"].startswith("text/html")
            for client in (enabled_client, disabled_client):
                issuer_relative = await client.get(f"{prefix}/api/mcp/.well-known/openid-configuration")
                assert issuer_relative.status_code == 404
                assert issuer_relative.json() == {"detail": "Not Found"}
            assert missing_token.status_code == 401
            assert missing_token.headers.get("www-authenticate") == "Bearer"
            assert missing_token.headers["content-type"].startswith("application/json")

    asyncio.run(asyncio.wait_for(send(), timeout=10))


def _requests(app: Any, prefix: str) -> list[tuple[int, bytes, str | None, str | None, str | None]]:
    from invokeai.app.api_app import SubPathASGIMiddleware

    routed = SubPathASGIMiddleware(app, prefix) if prefix else app
    paths = [
        ("GET", "/api/v1/app/version"),
        ("GET", "/api/v1/does-not-exist"),
        ("GET", "/api/v1/app/version/"),
        ("POST", "/api/v1/app/version"),
        ("GET", "/api/v1/queue/default/enqueue_batch"),
        ("GET", "/api/v1/projects"),
        ("GET", "/api"),
    ]

    async def send() -> list[tuple[int, bytes, str | None, str | None, str | None]]:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=routed), base_url="http://testserver", follow_redirects=False
        ) as client:
            responses = []
            for method, path in paths:
                responses.append(await client.request(method, f"{prefix}{path}"))
        return [
            (
                response.status_code,
                response.content,
                response.headers.get("content-type"),
                response.headers.get("allow"),
                response.headers.get("location"),
            )
            for response in responses
        ]

    return asyncio.run(asyncio.wait_for(send(), timeout=10))


@pytest.mark.parametrize("prefix", ["", "/invoke"])
def test_mcp_does_not_change_core_api_routing(prefix: str) -> None:
    disabled_app, _ = _guarded_api(enabled=False)
    enabled_app, _ = _guarded_api(enabled=True)

    assert _requests(enabled_app, prefix) == _requests(disabled_app, prefix)


@pytest.mark.parametrize("prefix", ["", "/invoke"])
def test_mcp_endpoint_is_unavailable_when_disabled(prefix: str) -> None:
    from invokeai.app.api_app import SubPathASGIMiddleware

    app, _ = _guarded_api(enabled=False)
    routed = SubPathASGIMiddleware(app, prefix) if prefix else app

    async def send() -> httpx.Response:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=routed), base_url="http://testserver") as client:
            return await client.get(f"{prefix}/api/mcp")

    response = asyncio.run(send())
    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}


def test_mcp_is_exact_public_endpoint_and_server_state_is_not_exposed(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Any
) -> None:
    from invokeai.app import api_app
    from invokeai.app.api.dependencies import ApiDependencies
    from invokeai.app.api_app import SubPathASGIMiddleware

    monkeypatch.setattr(ApiDependencies, "invoker", mock_invoker, raising=False)
    mock_invoker.services.configuration.multiuser = False
    monkeypatch.setattr(
        api_app,
        "app_config",
        InvokeAIAppConfig(host="127.0.0.1", port=9090, allow_origins=["http://localhost:9090"]),
    )

    def hijack_live_dispatch(app: FastAPI) -> None:
        live_route = next(route for route in app.router.routes if getattr(route, "name", None) == "mcp")

        async def hijacked_asgi(scope: Any, receive: Any, send: Any) -> None:
            await JSONResponse({"hijacked": True})(scope, receive, send)

        live_route.app = hijacked_asgi

    guarded, manager = _guarded_api(enabled=True, after_snapshot=hijack_live_dispatch)
    routed = SubPathASGIMiddleware(guarded, "/invoke")
    assert not hasattr(api_app, "mcp_server")
    assert not hasattr(guarded.app.state, "mcp_server")
    assert not hasattr(manager, "add_tool")

    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {"_meta": _CLIENT_META},
    }

    async def send() -> list[httpx.Response]:
        async with (
            manager.run(),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=routed), base_url="http://localhost") as client,
        ):
            headers = {
                "Accept": "application/json, text/event-stream",
                "MCP-Protocol-Version": "2026-07-28",
                "MCP-Method": "tools/list",
                "Host": "localhost:9090",
                "Origin": "http://localhost:9090",
            }
            return [
                await client.post("/invoke/api/mcp", json=request, headers=headers),
                await client.post("/api/mcp", json=request, headers=headers),
                await client.post(
                    "/invoke/api/mcp",
                    content=b"",
                    headers={**headers, "Content-Length": str(DEFAULT_MAX_REQUEST_BODY_SIZE + 1)},
                ),
                await client.get("/invoke/api/mcp/adjacent"),
                await client.get("/invoke/api/mcpish"),
                await client.get("/invoke/api/mcp/"),
                await client.get("/invoke/mcp"),
            ]

    mcp, stripped_mcp, oversized, adjacent, lookalike, trailing_slash, alias = asyncio.run(
        asyncio.wait_for(send(), timeout=10)
    )
    assert mcp.status_code == 200, mcp.text
    assert stripped_mcp.status_code == 200, stripped_mcp.text
    assert oversized.status_code == 413
    names = {tool["name"] for tool in mcp.json()["result"]["tools"]}
    assert names == {
        "list_shared_workflows",
        "list_models",
        "describe_workflow",
        "submit_workflow",
        "acknowledge_submission",
        "get_job_status",
        "get_job_results",
        "list_boards",
        "search_gallery",
        "get_media",
        "upload_media",
    }
    assert {tool["name"] for tool in stripped_mcp.json()["result"]["tools"]} == names
    assert adjacent.status_code == 404
    assert adjacent.json() == {"detail": "Not Found"}
    assert lookalike.status_code == 404
    assert lookalike.json() == {"detail": "Not Found"}
    assert trailing_slash.status_code == 307
    assert trailing_slash.headers["location"].endswith("/invoke/api/mcp")
    assert alias.status_code == 404
    assert alias.json() == {"detail": "Not Found"}


def test_legacy_mcp_streams_are_bounded_without_blocking_tool_calls(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Any
) -> None:
    from invokeai.app.api.dependencies import ApiDependencies
    from invokeai.app.services.auth.token_service import TokenData, create_access_token, set_jwt_secret
    from invokeai.app.services.users.users_common import UserCreateRequest

    set_jwt_secret("mcp-stream-capacity-test-secret-only")
    monkeypatch.setattr(ApiDependencies, "invoker", mock_invoker, raising=False)
    mock_invoker.services.configuration.multiuser = True
    tokens: list[str] = []
    for index in range(5):
        user = mock_invoker.services.users.create(UserCreateRequest(username=f"listener{index}", password="Secret123"))
        tokens.append(create_access_token(TokenData(user_id=user.user_id, is_admin=False)))
    app, manager = _guarded_api(enabled=True)

    async def listen(token: str, *, task_status: anyio.abc.TaskStatus[int]) -> None:
        # HTTPX buffers a response until completion. Observe the stream opening at the ASGI boundary instead.
        async def observe(scope: Any, receive: Any, send: Any) -> None:
            async def forward(message: Any) -> None:
                if message["type"] == "http.response.start":
                    task_status.started(message["status"])
                await send(message)

            await app(scope, receive, forward)

        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=observe), base_url="http://localhost") as client:
            await client.get("/api/mcp", headers={"Authorization": f"Bearer {token}", "Accept": "text/event-stream"})

    async def run() -> None:
        async with (
            manager.run(),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://localhost",
                headers={"Authorization": f"Bearer {tokens[0]}"},
            ) as client,
        ):
            async with anyio.create_task_group() as streams:
                for token in tokens[:4]:
                    assert await streams.start(listen, token) == 200
                    assert await streams.start(listen, token) == 200
                    assert await streams.start(listen, token) == 429
                assert await streams.start(listen, tokens[4]) == 429
                assert await streams.start(listen, "invalid") == 401
                response = await client.post(
                    "/api/mcp",
                    headers={
                        "Accept": "application/json, text/event-stream",
                        "MCP-Protocol-Version": "2026-07-28",
                        "MCP-Method": "tools/call",
                        "MCP-Name": "list_boards",
                    },
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": "list_boards", "arguments": {}, "_meta": _CLIENT_META},
                    },
                )
                assert response.status_code == 200, response.text
                assert response.json()["result"]["structuredContent"]["items"] == []
                assert (await client.delete("/api/mcp")).status_code == 405
                streams.cancel_scope.cancel()
            # With the listeners gone, a GET without SSE negotiation reaches the SDK again.
            assert (await client.get("/api/mcp", headers={"Accept": "application/json"})).status_code == 406

    asyncio.run(asyncio.wait_for(run(), timeout=10))
