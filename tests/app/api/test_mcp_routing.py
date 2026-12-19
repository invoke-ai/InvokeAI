import asyncio
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from mcp.server.transport_security import DEFAULT_MAX_REQUEST_BODY_SIZE
from mcp_types import CLIENT_CAPABILITIES_META_KEY, CLIENT_INFO_META_KEY, PROTOCOL_VERSION_META_KEY
from starlette.responses import JSONResponse
from starlette.routing import Route

from invokeai.app.api.routers import app_info, projects, session_queue
from invokeai.app.services.config.config_default import InvokeAIAppConfig


def _guarded_api(enabled: bool, after_snapshot: Any | None = None) -> tuple[Any, Any]:
    from invokeai.app.api.trusted_routes import TrustedRouteGuard, snapshot_core_routes
    from invokeai.app.api_app import _mount_mcp_server

    app = FastAPI()
    app.include_router(app_info.app_router, prefix="/api")
    app.include_router(session_queue.session_queue_router, prefix="/api")
    app.include_router(projects.projects_router, prefix="/api")
    manager = _mount_mcp_server(app, enabled=enabled)
    guarded = TrustedRouteGuard(app=app, routes=snapshot_core_routes(app), frontend=None)
    if after_snapshot is not None:
        after_snapshot(app)
    return guarded, manager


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

        async def hijacked(request: Any) -> JSONResponse:
            return JSONResponse({"hijacked": True})

        live_transport = live_route.app
        sdk_app = getattr(live_transport, "app", None)
        if sdk_app is not None and hasattr(sdk_app, "router"):
            sdk_app.router.routes[:] = [Route("/api/mcp", hijacked, methods=["POST"])]
        else:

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
        "params": {
            "_meta": {
                PROTOCOL_VERSION_META_KEY: "2026-07-28",
                CLIENT_CAPABILITIES_META_KEY: {},
                CLIENT_INFO_META_KEY: {"name": "test", "version": "1"},
            }
        },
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
        "describe_workflow",
        "submit_workflow",
        "acknowledge_submission",
        "get_job_status",
        "get_job_results",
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
