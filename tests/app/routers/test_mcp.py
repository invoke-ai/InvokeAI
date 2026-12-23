"""The MCP endpoint and its tools: authentication, per-user authorization, and the generate correlation."""

import io
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import anyio
import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from invokeai.app.api.mcp import tools
from invokeai.app.api.routers import gallery_events, recall_parameters
from invokeai.app.api.routers import images as images_router
from invokeai.app.api.routers import videos as videos_router
from invokeai.app.api.routers.recall_parameters import RecallParameter
from invokeai.app.api.routers.video_recall import VideoRecallParameter
from invokeai.app.api.sockets import SocketIO
from invokeai.app.api_app import app, mcp_endpoint
from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.primitives import ImageInvocation, ImageOutput
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.board_access.board_access_common import GeneralAccess
from invokeai.app.services.board_images.board_images_default import BoardImagesService
from invokeai.app.services.events.events_common import (
    GalleryChangedEvent,
    RecallParametersUpdatedEvent,
    UserAccessChangedEvent,
    VideoRecallRequestedEvent,
)
from invokeai.app.services.image_files.image_files_disk import DiskImageFileStorage
from invokeai.app.services.image_records.image_records_common import ImageCategory, ResourceOrigin
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_records.model_records_base import UnknownModelException
from invokeai.app.services.session_queue.session_queue_common import Batch, BatchDatum, SessionQueueItemNotFoundError
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.graph import Graph
from invokeai.app.services.urls.urls_default import LocalUrlService
from invokeai.app.services.users.users_common import UserUpdateRequest
from invokeai.app.services.video_files.video_files_disk import DiskVideoFileStorage
from invokeai.app.services.videos.videos_default import VideoService
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowWithoutID
from invokeai.backend.model_manager.taxonomy import ModelType
from tests.app.routers.conftest import MockApiDependencies, _auth
from tests.app.services.session_queue.test_session_queue_status_user_scoping import _insert_queue_item
from tests.fixtures.sqlite_database import sqlite_cursor_of

_MODULES = (
    "invokeai.app.api.mcp.tools",
    "invokeai.app.api.routers.recall_parameters",
    "invokeai.app.api.routers.video_recall",
    "invokeai.app.api.routers.session_queue",
    "invokeai.app.api.routers.image_move_maintenance",
    "invokeai.app.api.routers.boards",
    "invokeai.app.api.routers.gallery",
    "invokeai.app.api.routers._access",
    "invokeai.app.api.routers.board_images",
    "invokeai.app.api.routers.images",
    "invokeai.app.api.routers.videos",
    "invokeai.app.api.routers.projects",
    "invokeai.app.api.routers.gallery_events",
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def services(
    monkeypatch: pytest.MonkeyPatch, mock_invoker: Invoker, mock_sqlite_database: Database, enable_multiuser: Any
) -> Any:
    queue = SessionQueue(mock_sqlite_database)
    queue.start(mock_invoker)
    mock_invoker.services.session_queue = queue
    mock_invoker.services.image_moves = MagicMock()
    mock_invoker.services.image_moves.is_maintenance_active.return_value = False
    for module in _MODULES:
        monkeypatch.setattr(f"{module}.ApiDependencies", MockApiDependencies(mock_invoker))
    monkeypatch.setattr(tools, "POLL_INTERVAL_S", 0.01)
    return mock_invoker.services


def _user(client: TestClient, token: str) -> TokenData:
    me = client.get("/api/v1/auth/me", headers=_auth(token)).json()
    return TokenData(user_id=me["user_id"], email=me["email"], is_admin=me["is_admin"])


@pytest.fixture
def user1(client: TestClient, user1_token: str) -> TokenData:
    return _user(client, user1_token)


@pytest.fixture
def user2(client: TestClient, user2_token: str) -> TokenData:
    return _user(client, user2_token)


def _rpc(method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}


MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}


def test_an_unauthenticated_request_is_refused_before_any_tool(client: TestClient, services: Any) -> None:
    call = _rpc("tools/call", {"name": "list_models", "arguments": {}})
    assert client.post("/api/v1/mcp", json=call, headers=MCP_HEADERS).status_code == 401
    bad_token = {**MCP_HEADERS, "Authorization": "Bearer not-a-token"}
    assert client.post("/api/v1/mcp", json=call, headers=bad_token).status_code == 401
    services.model_manager.store.search_by_attr.assert_not_called()


def test_a_browser_request_is_refused(client: TestClient, services: Any, user1_token: str) -> None:
    headers = {**MCP_HEADERS, **_auth(user1_token), "Origin": "http://evil.example"}
    response = client.post("/api/v1/mcp", json=_rpc("tools/list", {}), headers=headers)
    assert response.status_code == 403


@pytest.mark.anyio
async def test_a_tool_called_over_http_acts_as_the_token_user(
    services: Any, user1_token: str, user1: TokenData
) -> None:
    services.model_manager.store.search_by_attr.return_value = [
        SimpleNamespace(name="Juggernaut", key="k1", base="sdxl", type="main", format="diffusers", description="d")
    ]
    async with mcp_endpoint.run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            headers = {**MCP_HEADERS, **_auth(user1_token)}
            listed = await http.post(
                "/api/v1/mcp", json=_rpc("tools/call", {"name": "list_models", "arguments": {}}), headers=headers
            )
            recalled = await http.post(
                "/api/v1/mcp",
                json=_rpc(
                    "tools/call",
                    {"name": "set_image_parameters", "arguments": {"parameters": {"positive_prompt": "a fox"}}},
                ),
                headers=headers,
            )

    assert listed.status_code == 200
    assert listed.json()["result"]["structuredContent"]["result"][0]["key"] == "k1"
    assert recalled.status_code == 200, recalled.text
    assert not recalled.json()["result"]["isError"]
    [event] = [e for e in services.events.events if isinstance(e, RecallParametersUpdatedEvent)]
    assert (event.user_id, event.parameters, event.invoke_id) == (user1.user_id, {"positive_prompt": "a fox"}, None)


@pytest.mark.anyio
async def test_a_tool_refuses_arguments_it_does_not_take(services: Any, user1_token: str) -> None:
    flattened = {
        "generate_image": ({"positive_prompt": "a fox", "seed": 1234}, "positive_prompt"),
        "set_image_parameters": ({"parameters": {"loras": [{"model_name": "L", "strength": 0.5}]}}, "strength"),
        "run_workflow": ({"workflow_id": "w", "field_overrides": {}, "prompt": "a fox"}, "prompt"),
    }
    async with mcp_endpoint.run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            headers = {**MCP_HEADERS, **_auth(user1_token)}
            listed = (await http.post("/api/v1/mcp", json=_rpc("tools/list", {}), headers=headers)).json()["result"]
            results = {
                name: (
                    await http.post(
                        "/api/v1/mcp", json=_rpc("tools/call", {"name": name, "arguments": arguments}), headers=headers
                    )
                ).json()["result"]
                for name, (arguments, _) in flattened.items()
            }

    for name, (_, key) in flattened.items():
        assert results[name]["isError"], results[name]
        text = results[name]["content"][0]["text"]
        assert key in text and "Extra inputs are not permitted" in text, text
    assert services.events.events == []
    # Clients see the rule in each tool's schema.
    assert all(tool["inputSchema"]["additionalProperties"] is False for tool in listed["tools"])


def _tabs(*registered: tuple[str, str], unregistered: tuple[tuple[str, str], ...] = ()) -> SocketIO:
    """A socket server with (sid, user id) sockets connected; `registered` ones offered as focused invoke targets."""
    socketio = SocketIO(FastAPI())
    socketio._sio.emit = AsyncMock()
    socketio._sio.call = AsyncMock(return_value=None)  # every tab answers the ping
    for sid, user_id in (*unregistered, *registered):
        socketio._socket_users[sid] = {"user_id": user_id, "is_admin": False, "token_epoch": 0}
    for sid, _ in registered:
        socketio._socket_users[sid]["invoke_target"] = (True, next(socketio._invoke_target_order))
    return socketio


async def _invoke_id(services: Any) -> str:
    """The invoke id of the request the tab is sent, once it is sent."""
    while not services.events.events:
        await anyio.sleep(0.01)
    [event] = services.events.events
    assert event.invoke_id is not None
    return event.invoke_id


def _model(name: str, base: str = "sdxl") -> dict[str, Any]:
    return {"key": f"{name.lower()}-key", "hash": "h", "name": name, "base": base, "type": "main"}


async def _enqueue_generation(
    services: Any, user_id: str, invoke_id: str, metadata: dict[str, Any], prompt: str, seeds: list[int]
) -> list[int]:
    """Queue a batch shaped like the editor's: the seed and the expanded prompt reach `core_metadata` by edges, and
    the batch varies the seed per item."""
    graph = Graph.model_validate(
        {
            "id": "g",
            "nodes": {
                "seed": {"id": "seed", "type": "integer", "value": 0},
                "positive_prompt": {"id": "positive_prompt", "type": "string", "value": prompt},
                "core_metadata": {"id": "core_metadata", "type": "core_metadata", **metadata},
            },
            "edges": [
                {
                    "source": {"node_id": "seed", "field": "value"},
                    "destination": {"node_id": "core_metadata", "field": "seed"},
                },
                {
                    "source": {"node_id": "positive_prompt", "field": "value"},
                    "destination": {"node_id": "core_metadata", "field": "positive_prompt"},
                },
            ],
        }
    )
    batch = Batch(
        graph=graph,
        origin=f"webv2:p:p1:q:{invoke_id}",
        data=[[BatchDatum(node_path="seed", field_name="value", items=seeds)]],
    )
    result = await services.session_queue.enqueue_batch("default", batch, False, user_id=user_id)
    return result.item_ids


@pytest.mark.anyio
async def test_generate_without_an_editor_tab_points_to_run_workflow(services: Any, user1: TokenData) -> None:
    # A socket that never registered (a page without the editor) cannot queue the generation.
    tabs = _tabs(unregistered=(("login-page", user1.user_id),))
    with pytest.raises(tools.McpToolError, match="run_workflow"):
        await tools.generate_image(user1, tabs, RecallParameter(positive_prompt="a fox"))
    assert services.events.events == []


@pytest.mark.anyio
async def test_generate_returns_the_settings_its_queued_items_run_with(
    services: Any, user1: TokenData, user2: TokenData
) -> None:
    services.model_manager.store.search_by_attr.return_value = [SimpleNamespace(key="sdxl-key")]
    tabs = _tabs(("tab", user1.user_id), ("other-account", user2.user_id), ("signed-out-tab", user1.user_id))
    tabs._socket_users["signed-out-tab"]["revoked"] = True
    tab_adjusted = [{"field": "vae_model", "reason": "unresolved: nope"}]
    metadata = {"model": _model("SDXL"), "width": 1000, "height": 776, "steps": 12, "cfg_scale": 6.5}

    async def browser_tab() -> list[int]:
        invoke_id = await _invoke_id(services)
        # The template expanded the prompt; Iterations=3 from the requested seed stepped it per item.
        queued = await _enqueue_generation(services, user1.user_id, invoke_id, metadata, "photo of a fox", [42, 43, 44])
        # Another account's item for the same request, and another request's, are not this request's.
        theirs = _insert_queue_item(services.session_queue, user_id=user2.user_id, origin=f"webv2:p:p1:q:{invoke_id}")
        _insert_queue_item(services.session_queue, user_id=user1.user_id, origin="webv2:p:p1:q:other")
        # A socket whose session was revoked cannot answer, even for its own account.
        await tabs._handle_invoke_failed("signed-out-tab", {"invoke_id": invoke_id, "reason": "busy"})
        report = {"invoke_id": invoke_id, "item_ids": [*queued, theirs], "adjusted": tab_adjusted}
        await tabs._handle_invoke_queued("tab", report)
        # Another account's socket cannot answer this account's request.
        await tabs._handle_invoke_queued("other-account", {"invoke_id": invoke_id, "item_ids": [theirs]})
        return queued

    queued: dict[str, Any] = {}

    async def generate() -> None:
        parameters = RecallParameter(
            model="sdxl-key", positive_prompt="a fox", seed=42, steps=12, width=1001, height=776, vae_model="nope"
        )
        queued.update(await tools.generate_image(user1, tabs, parameters))

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(generate)
            item_ids = await browser_tab()

    assert queued["item_ids"] == item_ids
    assert queued["requested"]["width"] == 1001
    # Read from the queued graphs, first-queued item first: the expanded prompt, the seeds, and the model by name.
    assert queued["effective"] == {
        "model": "SDXL",
        "positive_prompt": "photo of a fox",
        "seed": 42,
        "width": 1000,
        "height": 776,
        "steps": 12,
        "cfg_scale": 6.5,
    }
    assert queued["seeds"] == [42, 43, 44]
    # What the tab adjusted, then what ran differently from the request; the model asked for by key is the one that ran.
    assert queued["adjusted"] == [
        *tab_adjusted,
        {"field": "positive_prompt", "reason": "requested 'a fox', used 'photo of a fox'"},
        {"field": "width", "reason": "requested 1001, used 1000"},
    ]
    assert services.client_state_persistence.get_by_key(user1.user_id, "recall_steps") == "12"
    assert tabs._invoke_outcomes == {}


@pytest.mark.anyio
async def test_generate_returns_the_reason_the_tab_gives_at_once(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData, user2: TokenData
) -> None:
    tabs = _tabs(("tab", user1.user_id), ("other-account", user2.user_id))
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 10.0)

    async def browser_tab() -> None:
        invoke_id = await _invoke_id(services)
        await tabs._handle_invoke_failed("other-account", {"invoke_id": invoke_id, "reason": "busy"})
        skipped = [{"field": "vae_model", "reason": "unresolved"}]
        await tabs._handle_invoke_failed("tab", {"invoke_id": invoke_id, "reason": "not_applied", "skipped": skipped})
        await tabs._handle_invoke_failed("tab", {"invoke_id": invoke_id, "reason": "busy"})

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(browser_tab)
            with pytest.raises(tools.McpToolError, match=r"could not be used.*Not usable: vae_model \(unresolved\)"):
                await tools.generate_image(user1, tabs, RecallParameter(vae_model="nope"))
    # Reports are kept only while a request waits on them.
    assert tabs._invoke_outcomes == {}
    await tabs._handle_invoke_failed("tab", {"invoke_id": "mcp-unknown", "reason": "invalid"})
    assert tabs._invoke_outcomes == {}


@pytest.mark.anyio
async def test_a_generate_the_tab_cannot_receive_fails_at_once(services: Any, user1: TokenData) -> None:
    tabs = _tabs(("tab", user1.user_id))

    async def tab_closes() -> None:
        invoke_id = await _invoke_id(services)
        await tabs._handle_disconnect("tab")
        event = RecallParametersUpdatedEvent.build("default", user1.user_id, {}, invoke_id=invoke_id)
        await tabs._handle_queue_event(("recall_parameters_updated", event))

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(tab_closes)
            with pytest.raises(tools.McpToolError, match="editor tab closed"):
                await tools.generate_image(user1, tabs, RecallParameter())


@pytest.mark.anyio
async def test_a_generate_the_tab_has_not_confirmed_can_be_found_by_its_invoke_id(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData, user2: TokenData
) -> None:
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.05)
    result = await tools.generate_image(user1, _tabs(("tab", user1.user_id)), RecallParameter())
    invoke_id = result["invoke_id"]
    assert result["status"] == "unconfirmed"
    assert f"wait_for_result(invoke_id='{invoke_id}')" in result["detail"]
    assert "most likely closed" not in result["detail"]
    not_queued = await tools.wait_for_result(user1, invoke_id=invoke_id, timeout_s=0.05)
    assert not_queued["status"] == "not_queued" and "may still queue it after reconnecting" in not_queued["detail"]

    # The tab queues it late. Only the account's own items with that exact id count.
    first = _insert_queue_item(services.session_queue, user_id=user1.user_id, origin=f"webv2:p:p1:q:{invoke_id}")
    mine = _insert_queue_item(services.session_queue, user_id=user1.user_id, origin=f"webv2:p:p1:q:{invoke_id}")
    _insert_queue_item(services.session_queue, user_id=user2.user_id, origin=f"webv2:p:p1:q:{invoke_id}")
    _insert_queue_item(services.session_queue, user_id=user1.user_id, origin=f"webv2:p:p1:q:{invoke_id.upper()}")
    _insert_queue_item(services.session_queue, user_id=user1.user_id, origin=f"webv2:p:p1:q:{invoke_id}-retry")
    found = await tools.wait_for_result(user1, invoke_id=invoke_id, timeout_s=0)
    # It waits on the newest of them.
    assert (found["item_id"], found["item_ids"], found["status"]) == (mine, [first, mine], "pending")
    # The id is matched literally, never as a pattern.
    assert tools.find_invoked_items(user1, "%") == []
    with pytest.raises(tools.McpToolError, match="exactly one"):
        await tools.wait_for_result(user1, mine, invoke_id=invoke_id)


@pytest.mark.anyio
async def test_a_generate_whose_tab_closes_meanwhile_says_so(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.2)
    tabs = _tabs(("tab", user1.user_id))

    async def close_the_tab() -> None:
        await _invoke_id(services)
        await tabs._handle_unregister_invoke_target("tab")  # the tab's pagehide

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(close_the_tab)
            result = await tools.generate_image(user1, tabs, RecallParameter())
    assert result["status"] == "unconfirmed"
    assert "most likely closed" in result["detail"] and "run_workflow" in result["detail"]


@pytest.mark.anyio
async def test_generate_image_sends_its_results_where_asked_and_only_to_a_board_the_user_may_add_to(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData, user2: TokenData
) -> None:
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.01)
    tabs = _tabs(("tab", user1.user_id))
    mine = tools.create_board(user1, "Cats")["board_id"]
    theirs = tools.create_board(user2, "Private")["board_id"]

    for destination in (mine, "canvas", "none", None):
        services.events.events.clear()
        await tools.generate_image(user1, tabs, RecallParameter(), destination=destination)
        [event] = services.events.events
        assert event.parameters.get("invoke_destination") == destination

    services.events.events.clear()
    with pytest.raises(HTTPException) as refused:
        await tools.generate_image(user1, tabs, RecallParameter(), destination=theirs)
    assert refused.value.status_code == 403
    assert services.events.events == []
    # A plain recall carries no destination, even right after a generation that had one.
    assert "invoke_destination" not in tools.set_image_parameters(user1, RecallParameter(seed=1))["parameters"]


@pytest.mark.anyio
async def test_generate_image_says_when_an_out_of_date_tab_ignored_the_destination(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    tabs = _tabs(("tab", user1.user_id))

    async def old_tab_queues() -> None:
        invoke_id = await _invoke_id(services)
        _insert_queue_item(services.session_queue, user_id=user1.user_id, origin=f"webv2:p:p1:q:{invoke_id}")
        tabs._record_invoke_outcome(
            user1.user_id,
            invoke_id,
            {"item_ids": [1], "adjusted": [{"field": "invoke_destination", "reason": "unsupported"}]},
        )

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(old_tab_queues)
            result = await tools.generate_image(user1, tabs, RecallParameter(), destination="canvas")
    assert [skip for skip in result["adjusted"] if skip["field"] in ("destination", "invoke_destination")] == [
        {"field": "destination", "reason": "ignored: the editor tab is out of date; ask the user to reload it"}
    ]


@pytest.mark.anyio
async def test_a_generate_whose_report_is_lost_returns_the_queued_items(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    tabs = _tabs(("tab", user1.user_id))
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.3)

    services.model_manager.store.search_by_attr.return_value = [SimpleNamespace(key="sdxl-key")]

    async def browser_tab() -> None:
        invoke_id = await _invoke_id(services)
        # The tab ran another model than the one asked for, and its report never arrives.
        await _enqueue_generation(services, user1.user_id, invoke_id, {"model": _model("SD1", "sd-1")}, "a fox", [5])

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(browser_tab)
            result = await tools.generate_image(user1, tabs, RecallParameter(model="sdxl-key"))
    assert len(result["item_ids"]) == 1 and "status" not in result
    assert result["effective"]["model"] == "SD1" and "seeds" not in result
    assert result["adjusted"] == [{"field": "model", "reason": "requested 'sdxl-key', used 'SD1'"}]


@pytest.mark.anyio
async def test_generate_video_reads_frames_media_and_loras_from_the_queued_graph(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    _save_image(services, "first.png", user1.user_id)
    tabs = _tabs(("tab", user1.user_id))
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.3)
    metadata = {
        "model": _model("Wan", "wan"),
        "vae": _model("WanVAE", "wan"),
        "num_frames": 49,
        "fps": 16,
        "first_frame_image": {"image_name": "first.png"},
        "minimax_h3_references": [{"kind": "image", "image_name": "ref.png", "detail": "max"}],
        "loras": [{"model": _model("Motion", "wan"), "weight": 0.5}],
        "ref_images": [{"config": {"image": {"original": {"image": {"image_name": "orig.png"}}}}}],
    }

    async def browser_tab() -> None:
        invoke_id = await _invoke_id(services)
        await _enqueue_generation(services, user1.user_id, invoke_id, metadata, "a heron", [3])

    parameters = VideoRecallParameter(num_frames=50, fps=16, first_frame_image={"image_name": "first.png"})
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(browser_tab)
            result = await tools.generate_video(user1, tabs, parameters)
    assert result["effective"] == {
        "model": "Wan",
        "vae": "WanVAE",
        "loras": [{"model": "Motion", "weight": 0.5}],
        "reference_images": ["orig.png"],
        "minimax_h3_references": ["ref.png"],
        "positive_prompt": "a heron",
        "seed": 3,
        "num_frames": 49,
        "fps": 16,
        "first_frame_image": "first.png",
    }
    assert result["adjusted"] == [{"field": "num_frames", "reason": "requested 50, used 49"}]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "base, slots",
    [
        ("ltx-2", ["ltx2_component_source", "ltx2_text_encoder_model"]),
        (
            "minimax-h3",
            [
                "minimax_h3_component_source",
                "minimax_h3_hybrid_base_model",
                "minimax_h3_text_encoder_model",
                "minimax_h3_transformer_model",
            ],
        ),
        ("wan", ["vae", "wan_component_source", "wan_t5_encoder_model", "wan_transformer_low_noise"]),
    ],
)
async def test_generate_video_reports_a_component_model_only_when_another_one_ran(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData, base: str, slots: list[str]
) -> None:
    # Resolving names to installed models is the recall route's; here the tab ran what each case records.
    monkeypatch.setattr(
        tools, "apply_video_recall_parameters", lambda *_: SimpleNamespace(model_dump=lambda **_: {"skipped": []})
    )
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.01)
    invoke_id = "mcp-00000000-0000-0000-0000-000000000000"
    monkeypatch.setattr(tools.uuid, "uuid4", lambda: invoke_id.removeprefix("mcp-"))
    tabs = _tabs(("tab", user1.user_id))
    metadata = {"model": _model("Main", base), **{slot: _model(slot.upper(), base) for slot in slots}}
    await _enqueue_generation(services, user1.user_id, invoke_id, metadata, "a fox", [1])

    for named_by in ("name", "key"):
        parameters = VideoRecallParameter(**{slot: metadata[slot][named_by] for slot in slots})
        result = await tools.generate_video(user1, tabs, parameters)
        assert {slot: result["effective"][slot] for slot in slots} == {slot: slot.upper() for slot in slots}
        assert result["adjusted"] == []

    result = await tools.generate_video(user1, tabs, VideoRecallParameter(**dict.fromkeys(slots, "Other")))
    assert result["adjusted"] == [
        {"field": slot, "reason": f"requested 'Other', used '{slot.upper()}'"}
        for slot in VideoRecallParameter.model_fields
        if slot in slots
    ]


def test_a_recorded_refiner_model_is_named_in_effective() -> None:
    effective = tools._effective("image", {"refiner_model": _model("Refiner", "sdxl-refiner")}, {"refiner_model"})
    assert effective["refiner_model"] == "Refiner"
    assert tools._differences({"refiner_model": "refiner-key"}, effective) == []


@pytest.mark.anyio
async def test_effective_leaves_out_values_computed_at_run_time_and_items_deleted_meanwhile(
    services: Any, user1: TokenData
) -> None:
    # LTX-2 auto duration: the duration head computes the frame count at run time; the node's static value is a cap.
    # A resize's output image shares its input's field name but is not that image.
    graph = Graph.model_validate(
        {
            "id": "g",
            "nodes": {
                "duration": {
                    "id": "duration",
                    "type": "ltx2_duration",
                    "duration_head": {"key": "dh", "hash": "h", "name": "DH", "base": "ltx-2", "type": "main"},
                    "max_num_frames": 241,
                },
                "resize": {"id": "resize", "type": "img_resize", "image": {"image_name": "in.png"}},
                "core_metadata": {
                    "id": "core_metadata",
                    "type": "core_metadata",
                    "num_frames": 241,
                    "fps": 24,
                    "ref_images": [{"config": None}, "bad"],
                },
            },
            "edges": [
                {
                    "source": {"node_id": "duration", "field": "num_frames"},
                    "destination": {"node_id": "core_metadata", "field": "num_frames"},
                },
                {
                    "source": {"node_id": "resize", "field": "image"},
                    "destination": {"node_id": "core_metadata", "field": "first_frame_image"},
                },
            ],
        }
    )
    batch = Batch(graph=graph, origin="webv2:p:p1:q:mcp-ltx")
    [deleted] = (await services.session_queue.enqueue_batch("default", batch, False, user_id=user1.user_id)).item_ids
    [kept] = (await services.session_queue.enqueue_batch("default", batch, False, user_id=user1.user_id)).item_ids
    services.session_queue.delete_queue_item(deleted)
    read = tools.read_effective("video", [deleted, kept], {"num_frames", "fps", "first_frame_image"})
    assert read == {
        "effective": {"fps": 24, "reference_images": [None, None], "_aliases": {}},
        "seeds": [None, None],
        "computed_at_run_time": ["num_frames", "first_frame_image"],
    }
    assert tools._differences({"num_frames": 121}, read["effective"]) == []


def _edge(source: str, source_field: str, field: str) -> dict[str, Any]:
    return {"source": {"node_id": source, "field": source_field}, "destination": {"node_id": "meta", "field": field}}


@pytest.mark.anyio
async def test_effective_leaves_out_literals_fed_at_run_time_and_fields_fed_twice(
    services: Any, user1: TokenData
) -> None:
    nodes = {
        "rand": {"id": "rand", "type": "rand_int", "low": 0, "high": 1000},
        "seed": {"id": "seed", "type": "integer", "value": 0},
        "a": {"id": "a", "type": "float", "value": 1.5},
        "b": {"id": "b", "type": "float", "value": 2.5},
        "steps": {"id": "steps", "type": "integer", "value": 30},
        "meta": {"id": "meta", "type": "core_metadata"},
    }
    edges = [
        # The seed literal holds a placeholder: a random number replaces it when the graph runs.
        {"source": {"node_id": "rand", "field": "value"}, "destination": {"node_id": "seed", "field": "value"}},
        _edge("seed", "value", "seed"),
        # Two values reach one field: neither is the value.
        _edge("a", "value", "cfg_scale"),
        _edge("b", "value", "cfg_scale"),
        _edge("steps", "value", "steps"),
    ]
    graph = Graph.model_validate({"id": "g", "nodes": nodes, "edges": edges})
    batch = Batch(graph=graph, origin="webv2:p:p1:q:mcp-fed")
    [item] = (await services.session_queue.enqueue_batch("default", batch, False, user_id=user1.user_id)).item_ids
    read = tools.read_effective("image", [item], {"seed", "cfg_scale", "steps"})
    assert read == {"effective": {"steps": 30, "_aliases": {}}, "computed_at_run_time": ["seed", "cfg_scale"]}

    # With two metadata nodes there is no telling which one the output carries.
    nodes = {"meta": {"id": "meta", "type": "core_metadata"}, "other": {"id": "other", "type": "core_metadata"}}
    graph = Graph.model_validate({"id": "g", "nodes": nodes, "edges": []})
    batch = Batch(graph=graph, origin="webv2:p:p1:q:mcp-two")
    [item] = (await services.session_queue.enqueue_batch("default", batch, False, user_id=user1.user_id)).item_ids
    assert tools.read_effective("image", [item], {"steps"}) == {
        "effective": None,
        "effective_error": "ValueError: graph has several metadata nodes",
    }


@pytest.mark.anyio
async def test_seeds_stay_aligned_with_item_ids_when_an_item_is_deleted(services: Any, user1: TokenData) -> None:
    ids = await _enqueue_generation(services, user1.user_id, "mcp-mid", {"steps": 9}, "fox", [11, 22, 33])
    services.session_queue.delete_queue_item(ids[1])
    assert tools.read_effective("image", ids, {"seed", "steps"})["seeds"] == [11, None, 33]
    services.session_queue.delete_queue_item(ids[0])
    read = tools.read_effective("image", ids, {"seed", "steps", "positive_prompt"})
    assert read["effective"]["seed"] == 33 and read["seeds"] == [None, None, 33]
    # Items that differ in more than the seed are listed one per item id, null where deleted.
    ids = await _enqueue_generation(services, user1.user_id, "mcp-mixed", {"steps": 9}, "fox", [1, 2])
    other = await _enqueue_generation(services, user1.user_id, "mcp-mixed", {"steps": 4}, "fox", [3])
    services.session_queue.delete_queue_item(ids[1])
    read = tools.read_effective("image", [*ids, *other], {"steps"})
    assert [item and item["steps"] for item in read["effective_per_item"]] == [9, None, 4]


@pytest.mark.anyio
async def test_a_generate_whose_settings_cannot_be_read_still_returns_its_items(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    tabs = _tabs(("tab", user1.user_id))
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.3)
    monkeypatch.setattr(tools, "_effective", lambda *_: 1 / 0)

    async def browser_tab() -> None:
        invoke_id = await _invoke_id(services)
        await _enqueue_generation(services, user1.user_id, invoke_id, {"model": _model("SDXL")}, "a fox", [5])

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(browser_tab)
            result = await tools.generate_image(user1, tabs, RecallParameter(seed=7))
    assert result["invoke_id"].startswith("mcp-") and len(result["item_ids"]) == 1
    assert result["effective"] is None and result["effective_error"] == "ZeroDivisionError: division by zero"


@pytest.mark.anyio
async def test_generate_refuses_a_model_that_does_not_resolve_and_stores_nothing(
    services: Any, user1: TokenData
) -> None:
    services.model_manager.store.search_by_attr.return_value = []
    with pytest.raises(HTTPException, match="model 'Nope'") as refused:
        await tools.generate_image(user1, _tabs(("tab", user1.user_id)), RecallParameter(model="Nope", steps=7))
    assert refused.value.status_code == 422
    assert services.events.events == []
    assert services.client_state_persistence.get_by_key(user1.user_id, "recall_steps") is None
    # Without a generation the same request applies what resolved and lists the rest.
    applied = tools.set_image_parameters(user1, RecallParameter(model="Nope", steps=7))
    assert applied["unresolved"] == ["model 'Nope'"] and applied["parameters"] == {"steps": 7}
    assert services.client_state_persistence.get_by_key(user1.user_id, "recall_steps") == "7"


def test_image_models_are_named_by_the_key_list_models_returns(services: Any, user1: TokenData) -> None:
    installed = {
        "main-key": SimpleNamespace(key="main-key", type=ModelType.Main),
        "lora-key": SimpleNamespace(key="lora-key", type=ModelType.LoRA),
    }

    def get_model(key: str) -> Any:
        if key not in installed:
            raise UnknownModelException(key)
        return installed[key]

    services.model_manager.store.get_model.side_effect = get_model
    services.model_manager.store.search_by_attr.return_value = []
    applied = tools.set_image_parameters(
        user1, RecallParameter(model="main-key", loras=[{"model_name": "lora-key"}, {"model_name": "main-key"}])
    )
    assert applied["parameters"]["model"] == "main-key"
    assert [lora["model_key"] for lora in applied["parameters"]["loras"]] == ["lora-key"]
    # A key of another type is not a match.
    assert applied["unresolved"] == ["1 of 2 loras"]
    # Not a key: found by name.
    services.model_manager.store.search_by_attr.return_value = [installed["main-key"]]
    assert tools.set_image_parameters(user1, RecallParameter(model="SDXL"))["parameters"]["model"] == "main-key"


def test_a_plain_recall_stores_its_parameters_before_resolving_them(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    def fail(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("resolution failed")

    monkeypatch.setattr(recall_parameters, "resolve_model_name_to_key", fail)
    with pytest.raises(HTTPException):
        tools.set_image_parameters(user1, RecallParameter(model="Any", steps=7))
    assert services.client_state_persistence.get_by_key(user1.user_id, "recall_steps") == "7"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "parameters",
    [
        RecallParameter(denoise_strength=0.5),
        RecallParameter(control_layers=[{"model_name": "canny", "image_name": "edges.png"}]),
    ],
)
async def test_generate_refuses_canvas_settings_before_preprocessing_any_control_image(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData, parameters: RecallParameter
) -> None:
    preprocess = MagicMock()
    monkeypatch.setattr(recall_parameters, "resolve_control_models", preprocess)
    with pytest.raises(HTTPException, match="canvas-only") as refused:
        await tools.generate_image(user1, _tabs(("tab", user1.user_id)), parameters)
    assert refused.value.status_code == 422
    preprocess.assert_not_called()
    assert services.events.events == []


@pytest.mark.anyio
async def test_a_strict_generate_queues_without_canvas_resets_and_reports_a_missing_lora(
    services: Any, user1: TokenData
) -> None:
    services.model_manager.store.search_by_attr.return_value = []
    tabs = _tabs(("tab", user1.user_id))

    async def browser_tab() -> None:
        invoke_id = await _invoke_id(services)
        item_id = _insert_queue_item(services.session_queue, user_id=user1.user_id, origin=f"webv2:p:p1:q:{invoke_id}")
        await tabs._handle_invoke_queued("tab", {"invoke_id": invoke_id, "item_ids": [item_id], "effective": {}})

    parameters = RecallParameter(positive_prompt="a fox", loras=[{"model_name": "Gone"}])
    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(browser_tab)
            result = await tools.generate_image(user1, tabs, parameters, strict=True)
    [event] = services.events.events
    # A strict reset of the canvas would be a canvas edit, which a generation never makes.
    assert "control_layers" not in event.parameters and "denoise_strength" not in event.parameters
    assert event.parameters["loras"] == [] and event.parameters["positive_prompt"] == "a fox"
    assert len(result["item_ids"]) == 1
    assert result["adjusted"] == [{"field": "1 of 1 loras", "reason": "not found on the server"}]


@pytest.mark.anyio
async def test_wait_for_result_reports_an_item_deleted_before_its_final_read(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    item_id = _insert_queue_item(services.session_queue, user_id=user1.user_id)
    _finish(services.session_queue, item_id, "completed")
    reads = iter([{"item_id": item_id, "status": "pending"}])

    def read_once(user: TokenData, read_id: int) -> dict[str, Any]:
        # The first read sees it pending; it is gone before the read after it finished.
        try:
            return next(reads)
        except StopIteration:
            raise SessionQueueItemNotFoundError(f"No queue item with id {read_id}") from None

    monkeypatch.setattr(tools, "get_queue_item_result", read_once)
    assert await tools.wait_for_result(user1, item_id, timeout_s=1) == {"item_id": item_id, "status": "deleted"}


@pytest.mark.anyio
async def test_generate_video_refuses_only_a_missing_model_or_medium(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.05)
    services.model_manager.store.get_model.side_effect = UnknownModelException("unknown")
    services.model_manager.store.search_by_attr.return_value = []
    tabs = _tabs(("tab", user1.user_id))
    for parameters, refused in [
        (VideoRecallParameter(model="Gone"), "model"),
        (VideoRecallParameter(first_frame_image={"image_name": "gone.png"}), "first_frame_image"),
    ]:
        with pytest.raises(HTTPException, match=refused):
            await tools.generate_video(user1, tabs, parameters)
    assert services.events.events == []
    # A missing LoRA changes the video less than a missing model or medium: it generates, and reports the LoRA.
    result = await tools.generate_video(user1, tabs, VideoRecallParameter(loras=[{"model_name": "Gone"}], steps=8))
    assert result["status"] == "unconfirmed" and len(services.events.events) == 1


@pytest.mark.anyio
async def test_generate_video_refuses_media_another_requested_medium_overrides(services: Any, user1: TokenData) -> None:
    _save_image(services, "frame.png", user1.user_id)
    _save_image(services, "ref.png", user1.user_id)
    parameters = VideoRecallParameter(
        first_frame_image={"image_name": "frame.png"},
        minimax_h3_references=[{"kind": "image", "image_name": "ref.png"}],
    )
    with pytest.raises(HTTPException, match="first_frame_image \\(excluded by minimax_h3_references\\)") as refused:
        await tools.generate_video(user1, _tabs(("tab", user1.user_id)), parameters)
    assert refused.value.status_code == 422
    assert services.events.events == []


@pytest.mark.anyio
async def test_waits_stop_once_the_account_is_deactivated(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    item_id = _insert_queue_item(services.session_queue, user_id=user1.user_id)
    services.users.update(user1.user_id, UserUpdateRequest(is_active=False))
    with anyio.fail_after(5):
        with pytest.raises(tools.McpToolError, match="no longer authorized"):
            await tools.wait_for_result(user1, item_id, timeout_s=30)
        with pytest.raises(tools.McpToolError, match="no longer authorized"):
            await tools.generate_image(user1, _tabs(("tab", user1.user_id)), RecallParameter())


@pytest.mark.anyio
async def test_a_wait_reads_the_result_with_the_role_the_account_has_now(
    services: Any, user1: TokenData, user2: TokenData
) -> None:
    services.users.update(user2.user_id, UserUpdateRequest(is_admin=True))
    admin = tools.reauthorize(user2)
    assert admin.is_admin
    item_id = _insert_queue_item(services.session_queue, user_id=user1.user_id)

    async def demote_then_finish() -> None:
        await anyio.sleep(0.05)
        services.users.update(user2.user_id, UserUpdateRequest(is_admin=False))
        await anyio.sleep(0.05)
        _finish(services.session_queue, item_id, "completed")

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(demote_then_finish)
            with pytest.raises(HTTPException) as refused:
                await tools.wait_for_result(admin, item_id, timeout_s=5)
    assert refused.value.status_code == 403


@pytest.mark.anyio
async def test_wait_for_result_reports_an_item_deleted_mid_wait(services: Any, user1: TokenData) -> None:
    item_id = _insert_queue_item(services.session_queue, user_id=user1.user_id)

    async def delete_soon() -> None:
        await anyio.sleep(0.05)
        services.session_queue.delete_queue_item(item_id)

    with anyio.fail_after(5):
        async with anyio.create_task_group() as tg:
            tg.start_soon(delete_soon)
            result = await tools.wait_for_result(user1, item_id, timeout_s=5)
    assert result == {"item_id": item_id, "status": "deleted"}


@pytest.mark.anyio
async def test_an_invoke_goes_to_the_latest_focused_editor_tab() -> None:
    socketio = _tabs()
    for sid, user_id in (("old-tab", "owner"), ("admin-tab", "admin"), ("new-tab", "owner"), ("viewer", "owner")):
        socketio._socket_users[sid] = {"user_id": user_id, "is_admin": user_id == "admin", "token_epoch": 0}
    await socketio._handle_register_invoke_target("old-tab", {"focused": True})
    await socketio._handle_register_invoke_target("admin-tab", {"focused": True})
    await socketio._handle_register_invoke_target("new-tab", {"focused": True})
    assert socketio.invoke_target_sid("owner") == "new-tab"
    # A background tab that reconnects registers unfocused and does not take over.
    await socketio._handle_register_invoke_target("old-tab", {"focused": False})
    assert socketio.invoke_target_sid("owner") == "new-tab"
    # Focus registers again; a socket that never registered (no editor) is never picked.
    await socketio._handle_register_invoke_target("old-tab", {"focused": True})
    assert socketio.invoke_target_sid("owner") == "old-tab"
    await socketio._handle_unregister_invoke_target("old-tab")
    assert socketio.invoke_target_sid("owner") == "new-tab"
    await socketio._handle_disconnect("new-tab")
    assert socketio.invoke_target_sid("owner") is None
    assert socketio.invoke_target_sid("admin") == "admin-tab"


@pytest.mark.anyio
async def test_a_tab_that_does_not_answer_the_ping_is_dropped_for_the_next(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData
) -> None:
    from socketio.exceptions import TimeoutError as SocketIOTimeoutError

    monkeypatch.setattr(tools, "ENQUEUE_TIMEOUT_S", 0.01)
    # The closed tab registered last, so it is preferred; its unregister was lost.
    socketio = _tabs(("live", user1.user_id), ("closed", user1.user_id))
    pinged: list[str] = []

    async def call(event: str, data: Any, to: str, timeout: float) -> None:
        pinged.append(to)
        if to == "closed":
            raise SocketIOTimeoutError()

    socketio._sio.call = call
    await tools.generate_image(user1, socketio, RecallParameter())
    assert pinged == ["closed", "live"]
    assert "invoke_target" not in socketio._socket_users["closed"]
    # The request goes to the target chosen when the event is emitted.
    assert socketio.invoke_target_sid(user1.user_id) == "live"

    # With no tab answering, it refuses before anything is sent, saying a tab is registered but silent.
    socketio._socket_users["live"].pop("invoke_target")
    socketio._socket_users["closed"]["invoke_target"] = (True, next(socketio._invoke_target_order))
    services.events.events.clear()
    with pytest.raises(tools.McpToolError, match="did not answer"):
        await tools.generate_image(user1, socketio, RecallParameter())
    assert services.events.events == []


@pytest.mark.anyio
async def test_the_ping_keeps_a_tab_that_registered_again_and_never_loops_past_the_tabs_it_started_with() -> None:
    from socketio.exceptions import TimeoutError as SocketIOTimeoutError

    socketio = _tabs(("tab", "owner"))
    pings = 0

    async def call(event: str, data: Any, to: str, timeout: float) -> None:
        nonlocal pings
        pings += 1
        # The tab registers again (a focus) while the ping is out, then the ping times out.
        await socketio._handle_register_invoke_target(to, {"focused": True})
        raise SocketIOTimeoutError()

    socketio._sio.call = call
    assert await socketio.confirm_invoke_target("owner") is None
    assert pings == 1
    # Its newer registration is not the one the ping went unanswered for.
    assert socketio.invoke_target_sid("owner") == "tab"


@pytest.mark.anyio
async def test_a_revoked_socket_stops_being_an_invoke_target(monkeypatch: pytest.MonkeyPatch) -> None:
    socketio = _tabs(("tab", "owner"))
    # The password change moved the account to epoch 1, revoking the socket's session.
    record = SimpleNamespace(user_id="owner", is_admin=False, is_active=True, token_epoch=1)
    users = SimpleNamespace(get=lambda _user_id: record)
    invoker = SimpleNamespace(services=SimpleNamespace(configuration=SimpleNamespace(multiuser=True), users=users))
    monkeypatch.setattr("invokeai.app.api.dependencies.ApiDependencies", SimpleNamespace(invoker=invoker))
    seen: list[str | None] = []

    async def disconnect(sid: str) -> None:
        # The socket is still connected while it flushes the disconnect, and may still try to register.
        await socketio._handle_register_invoke_target(sid, {"focused": True})
        seen.append(socketio.invoke_target_sid("owner"))

    socketio._sio.disconnect = disconnect
    event = UserAccessChangedEvent.build("owner", is_admin=False, is_active=True, token_epoch=1)
    await socketio._handle_user_access_changed(("user_access_changed", event))
    assert seen == [None]


def _save_image(
    services: Any, name: str, user_id: str, is_intermediate: bool = False, session_id: str | None = None
) -> None:
    services.image_records.save(
        image_name=name,
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=10,
        height=10,
        has_workflow=False,
        is_intermediate=is_intermediate,
        user_id=user_id,
        session_id=session_id,
    )


def _finish(
    queue: SessionQueue, item_id: int, status: str, results: dict[str, Any] | None = None, inputs: tuple[Any, ...] = ()
) -> None:
    item = queue.get_queue_item(item_id)
    session = item.session
    for node in inputs:
        session.graph.add_node(node)
    session.results = results or {}
    with sqlite_cursor_of(queue) as cursor:
        cursor.execute(
            "UPDATE session_queue SET status = ?, session = ?, error_type = ?, error_message = ? WHERE item_id = ?",
            (
                status,
                session.model_dump_json(warnings=False, exclude_none=True),
                "OOM" if status == "failed" else None,
                "out of memory" if status == "failed" else None,
                item_id,
            ),
        )


@pytest.mark.anyio
async def test_wait_for_result_returns_final_outputs_to_the_owner_only(
    services: Any, user1: TokenData, user2: TokenData
) -> None:
    queue = services.session_queue
    item_id = _insert_queue_item(queue, user_id=user1.user_id)
    session_id = queue.get_queue_item(item_id).session_id
    _save_image(services, "final.png", user1.user_id, session_id=session_id)
    _save_image(services, "step.png", user1.user_id, is_intermediate=True, session_id=session_id)
    # An edit's source image, named by the graph, passes through an image node's output.
    _save_image(services, "source.png", user1.user_id, session_id="earlier")
    # A cached decode returns the image an earlier session saved: still this job's output.
    _save_image(services, "cached.png", user1.user_id, session_id="earlier")
    image = ImageOutput(image=ImageField(image_name="final.png"), width=10, height=10)
    intermediate = ImageOutput(image=ImageField(image_name="step.png"), width=10, height=10)
    source = ImageOutput(image=ImageField(image_name="source.png"), width=10, height=10)
    cached = ImageOutput(image=ImageField(image_name="cached.png"), width=10, height=10)
    _finish(
        queue,
        item_id,
        "completed",
        {"source": source, "decode": intermediate, "save": image, "again": cached},
        inputs=(ImageInvocation(id="source", image=ImageField(image_name="source.png")),),
    )
    failed_id = _insert_queue_item(queue, user_id=user1.user_id)
    _finish(queue, failed_id, "failed")

    assert await tools.wait_for_result(user1, item_id, timeout_s=1) == {
        "item_id": item_id,
        "status": "completed",
        "images": ["final.png", "cached.png"],
        "videos": [],
    }
    failed = await tools.wait_for_result(user1, failed_id, timeout_s=1)
    assert failed["error"] == {"type": "OOM", "message": "out of memory"}
    with pytest.raises(HTTPException) as refused:
        await tools.wait_for_result(user2, item_id, timeout_s=1)
    assert refused.value.status_code == 403


@pytest.mark.anyio
async def test_wait_for_result_returns_a_running_item_at_its_timeout(services: Any, user1: TokenData) -> None:
    item_id = _insert_queue_item(services.session_queue, user_id=user1.user_id)
    assert (await tools.wait_for_result(user1, item_id, timeout_s=0.05))["status"] == "pending"


def _workflow(
    services: Any,
    owner: TokenData,
    is_public: bool = False,
    node_type: str = "add",
    name: str = "Add",
    form: dict[str, Any] | None = None,
    extra_nodes: list[dict[str, Any]] | None = None,
    edges: list[dict[str, Any]] | None = None,
    exposed: list[tuple[str, str]] | None = None,
) -> str:
    workflow = WorkflowWithoutID(
        name=name,
        author="",
        description="",
        version="1.0.0",
        contact="",
        tags="",
        notes="",
        exposedFields=[{"nodeId": n, "fieldName": f} for n, f in (exposed or [("add", "b")])],
        meta={"version": "3.0.0", "category": "user"},
        nodes=[
            {
                "id": "add",
                "type": "invocation",
                "data": {
                    "id": "add",
                    "type": node_type,
                    "label": "Sum",
                    "inputs": {"a": {"value": 1}, "b": {"label": "Second", "value": 2}},
                },
            },
            *(extra_nodes or []),
        ],
        edges=edges or [],
        form=form,
    )
    return services.workflow_records.create(workflow, user_id=owner.user_id, is_public=is_public).workflow_id


@pytest.mark.anyio
async def test_run_workflow_queues_a_readable_workflow_with_its_overrides(
    services: Any, user1: TokenData, user2: TokenData
) -> None:
    workflow_id = _workflow(services, user1)

    queued = await tools.run_workflow(user1, workflow_id, {"add.b": 40})

    [item_id] = queued["item_ids"]
    item = services.session_queue.get_queue_item(item_id)
    assert item.user_id == user1.user_id
    # Written into the node, so the workflow saved with the output shows it too.
    assert item.session.graph.nodes["add"].b == 40
    assert item.workflow is not None
    [node] = [node for node in item.workflow.nodes if node["id"] == "add"]
    # The field keeps its name and label, without which the saved workflow does not load.
    assert node["data"]["inputs"]["b"] == {"label": "Second", "value": 40}
    with pytest.raises(HTTPException) as refused:
        await tools.run_workflow(user2, workflow_id, {})
    assert refused.value.status_code == 403
    shared_id = _workflow(services, user1, is_public=True)
    assert (await tools.run_workflow(user2, shared_id, {}))["item_ids"]


def test_workflows_are_listed_and_described_as_the_library_shows_them(
    services: Any, user1: TokenData, user2: TokenData
) -> None:
    form = {
        "rootElementId": "root",
        "elements": {
            "root": {"id": "root", "type": "container", "data": {"children": ["field-b"]}},
            "field-b": {
                "id": "field-b",
                "type": "node-field",
                "data": {"fieldIdentifier": {"nodeId": "add", "fieldName": "b"}},
            },
        },
    }
    mine = _workflow(services, user1, name="Mine", form=form)
    shared = _workflow(services, user2, name="Shared", is_public=True)
    hidden = _workflow(services, user2, name="Hidden")

    listed = {workflow["name"]: workflow["workflow_id"] for workflow in tools.list_workflows(user1)}
    assert listed.get("Mine") == mine and listed.get("Shared") == shared and "Hidden" not in listed
    assert [workflow["name"] for workflow in tools.list_workflows(user1, query="Shar")] == ["Shared"]

    described = tools.get_workflow(user1, mine)
    # Only the form's field, keyed as run_workflow takes it.
    assert described["fields"] == [
        {"override": "add.b", "label": "Second", "node": "Sum", "description": None, "value": 2}
    ]
    assert "needs_workflow_editor" not in described
    # Not listed: a field another node feeds, and one whose node is gone; run_workflow refuses both.
    source = {"id": "seed", "type": "invocation", "data": {"id": "seed", "type": "integer", "inputs": {"value": {}}}}
    edge = {"id": "e", "source": "seed", "sourceHandle": "value", "target": "add", "targetHandle": "a"}
    wired = _workflow(
        services, user1, extra_nodes=[source], edges=[edge], exposed=[("add", "a"), ("add", "b"), ("gone", "b")]
    )
    assert [field["override"] for field in tools.get_workflow(user1, wired)["fields"]] == ["add.b"]
    with pytest.raises(HTTPException) as refused:
        tools.get_workflow(user1, hidden)
    assert refused.value.status_code == 403
    generator = _workflow(services, user1, node_type="integer_generator")
    assert tools.get_workflow(user1, generator)["needs_workflow_editor"] == "uses integer_generator"


def test_boards_are_managed_with_the_board_routes_access_rules(
    services: Any, user1: TokenData, user2: TokenData
) -> None:
    board = tools.create_board(user1, "Cats")
    assert board["is_mine"] and board["general_access"] == "restricted"
    board_id = board["board_id"]
    assert board_id not in [b["board_id"] for b in tools.list_boards(user2)]
    with pytest.raises(HTTPException) as refused:
        tools.update_board(user2, board_id, name="Mine now")
    assert refused.value.status_code == 403

    # Sharing is the owner's alone; a viewer sees the board but cannot change it.
    assert tools.update_board(user1, board_id, general_access=GeneralAccess.Viewer)["general_access"] == "viewer"
    [shared] = tools.list_boards(user2, query="cat")
    assert shared["board_id"] == board_id and not shared["is_mine"]
    for changes in ({"name": "Dogs"}, {"general_access": GeneralAccess.Contributor}):
        with pytest.raises(HTTPException) as refused:
            tools.update_board(user2, board_id, **changes)
        assert refused.value.status_code == 403
    with pytest.raises(HTTPException) as refused:
        tools.delete_board(user2, board_id)
    assert refused.value.status_code == 403
    with pytest.raises(tools.McpToolError, match="Nothing to change"):
        tools.update_board(user1, board_id)

    renamed = tools.update_board(user1, board_id, name="Tabbies", archived=True)
    assert (renamed["name"], renamed["archived"]) == ("Tabbies", True)
    assert board_id not in [b["board_id"] for b in tools.list_boards(user1)]
    assert board_id in [b["board_id"] for b in tools.list_boards(user1, include_archived=True)]
    assert tools.delete_board(user1, board_id)["board_id"] == board_id
    assert board_id not in [b["board_id"] for b in tools.list_boards(user1, include_archived=True)]


def test_an_admin_sees_which_boards_only_admin_rights_open(
    services: Any, client: TestClient, admin_token: str, user1: TokenData
) -> None:
    admin = _user(client, admin_token)
    board_id = tools.create_board(user1, "Cats")["board_id"]
    [listed] = [board for board in tools.list_boards(admin) if board["board_id"] == board_id]
    assert listed["admin_override"] is True
    assert "admin_override" not in tools.list_boards(user1)[0]


def test_search_gallery_lists_only_what_the_caller_may_see(services: Any, user1: TokenData, user2: TokenData) -> None:
    services.urls = SimpleNamespace(
        get_image_url=lambda name, thumbnail=False: f"/{name}", get_video_url=lambda name, thumbnail=False: f"/{name}"
    )
    board_id = tools.create_board(user1, "Private")["board_id"]
    _save_image(services, "mine.png", user1.user_id)
    services.board_image_records.add_image_to_board(board_id, "mine.png")
    _save_image(services, "theirs.png", user2.user_id)

    found = tools.search_gallery(user1)
    assert found["total"] == 1 and [item["name"] for item in found["items"]] == ["mine.png"]
    assert [item["name"] for item in tools.search_gallery(user1, board_id=board_id)["items"]] == ["mine.png"]
    assert tools.search_gallery(user1, search_term="no such prompt")["total"] == 0
    with pytest.raises(HTTPException) as refused:
        tools.search_gallery(user2, board_id=board_id)
    assert refused.value.status_code == 403


def test_a_board_moves_between_the_library_and_its_owners_projects(
    services: Any, user1: TokenData, user2: TokenData
) -> None:
    board_id = tools.create_board(user1, "Cats")["board_id"]
    project_id = services.project_records.create(user1.user_id, "Mine", {}).project_id
    others = services.project_records.create(user2.user_id, "Theirs", {}).project_id
    assert [project["project_id"] for project in tools.list_projects(user1)] == [project_id]

    assert tools.update_board(user1, board_id, project_id=project_id)["project_id"] == project_id
    assert tools.update_board(user1, board_id, project_id=tools.LIBRARY)["project_id"] is None
    with pytest.raises(HTTPException) as refused:
        tools.update_board(user1, board_id, project_id=others)
    assert refused.value.status_code == 404
    tools.update_board(user1, board_id, general_access=GeneralAccess.Contributor)
    with pytest.raises(HTTPException) as refused:
        tools.update_board(user2, board_id, project_id=others)
    assert refused.value.status_code == 403


def _save_video(services: Any, name: str, user_id: str) -> None:
    services.video_records.save(
        video_name=name,
        video_origin=ResourceOrigin.INTERNAL,
        video_category=ImageCategory.GENERAL,
        width=10,
        height=10,
        duration=1.0,
        fps=24.0,
        has_workflow=False,
        user_id=user_id,
    )


def test_media_is_moved_and_starred_with_the_item_routes_access_rules(
    services: Any, mock_invoker: Invoker, user1: TokenData, user2: TokenData
) -> None:
    services.board_images = BoardImagesService()
    services.board_images.start(mock_invoker)
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    services.urls = SimpleNamespace(
        get_image_url=lambda name, thumbnail=False: f"/{name}", get_video_url=lambda name, thumbnail=False: f"/{name}"
    )
    board_id = tools.create_board(user1, "Cats")["board_id"]
    _save_image(services, "mine.png", user1.user_id)
    _save_image(services, "theirs.png", user2.user_id)
    _save_video(services, "mine.mp4", user1.user_id)
    _save_video(services, "theirs.mp4", user2.user_id)

    moved = tools.move_to_board(user1, board_id, ["mine.png", "theirs.png"], ["mine.mp4", "theirs.mp4"])
    assert moved == {
        "images": {"done": ["mine.png"], "not_done": ["theirs.png"]},
        "videos": {"done": ["mine.mp4"], "not_done": ["theirs.mp4"]},
    }
    assert services.board_image_records.get_board_for_image("mine.png") == board_id
    assert services.board_video_records.get_board_for_video("mine.mp4") == board_id
    assert services.board_image_records.get_board_for_image("theirs.png") is None
    # Another account cannot move media onto a board it may not add to, even its own.
    with pytest.raises(HTTPException) as refused:
        tools.move_to_board(user2, board_id, ["theirs.png"], [])
    assert refused.value.status_code == 403
    assert tools.move_to_board(user2, board_id, [], ["theirs.mp4"])["videos"]["done"] == []

    starred = tools.set_starred(user1, True, ["mine.png", "theirs.png"], ["mine.mp4", "theirs.mp4"])
    assert starred["images"] == {"done": ["mine.png"], "not_done": ["theirs.png"]}
    assert starred["videos"] == {"done": ["mine.mp4"], "not_done": ["theirs.mp4"]}
    assert services.image_records.get("mine.png").starred and not services.image_records.get("theirs.png").starred
    assert tools.set_starred(user1, False, ["mine.png"], [])["images"]["done"] == ["mine.png"]

    removed = tools.move_to_board(user1, "none", ["mine.png"], ["mine.mp4"])
    assert removed["images"]["done"] == ["mine.png"] and removed["videos"]["done"] == ["mine.mp4"]
    assert services.board_image_records.get_board_for_image("mine.png") is None


def _announced(services: Any) -> list[tuple[list[str], bool, set[str]]]:
    """The gallery changes announced since the last call: boards, whether everyone sees them, and who else does."""
    events = [event for event in services.events.events if isinstance(event, GalleryChangedEvent)]
    services.events.events.clear()
    return [(event.board_ids, event._everyone, set(event._audience_user_ids)) for event in events]


def test_gallery_changes_are_announced_to_those_who_could_see_the_boards(
    services: Any, mock_invoker: Invoker, disk_images: DiskImageFileStorage, user1: TokenData, user2: TokenData
) -> None:
    services.board_images = BoardImagesService()
    services.board_images.start(mock_invoker)
    services.urls = SimpleNamespace(get_image_url=lambda name, thumbnail=False: f"/{name}")
    disk_images.save(Image.new("RGB", (4, 4)), "mine.png")
    _save_image(services, "mine.png", user1.user_id)
    services.events.events.clear()

    board_id = tools.create_board(user1, "Cats")["board_id"]
    assert _announced(services) == [([board_id], False, {user1.user_id})]
    tools.move_to_board(user1, board_id, ["mine.png"], [])
    assert sorted(_announced(services)) == sorted([([board_id], False, {user1.user_id}), (["none"], False, set())])
    tools.set_starred(user1, True, ["mine.png"], [])
    assert _announced(services) == [([board_id], False, {user1.user_id})]
    # Nothing changed, nothing announced.
    tools.set_starred(user1, True, ["missing.png"], [])
    assert _announced(services) == []

    tools.update_board(user1, board_id, general_access=GeneralAccess.Viewer)
    assert _announced(services) == [([board_id], True, {user1.user_id})]
    # Those who could see it before it was made private refresh too, so it leaves their galleries.
    tools.update_board(user1, board_id, general_access=GeneralAccess.Restricted)
    assert _announced(services) == [([board_id], True, {user1.user_id})]

    # A move from a private board to a public one announces each board to its own audience only.
    public_id = tools.create_board(user1, "Public")["board_id"]
    tools.update_board(user1, public_id, general_access=GeneralAccess.Viewer)
    _announced(services)
    tools.move_to_board(user1, public_id, ["mine.png"], [])
    assert sorted(_announced(services)) == sorted([([public_id], True, set()), ([board_id], False, {user1.user_id})])

    tools.delete_board(user1, board_id)
    assert _announced(services) == [([board_id], False, {user1.user_id}), (["none"], False, set())]
    tools.delete_media(user1, ["mine.png"], [])
    assert _announced(services) == [([public_id], True, set())]


def _deletions(services: Any) -> list[tuple[list[str], bool, list[str], list[str], bool]]:
    """Each gallery change since the last call: boards, whether deleted, deleted images and videos, sent to everyone."""
    events = [event for event in services.events.events if isinstance(event, GalleryChangedEvent)]
    services.events.events.clear()
    return [(e.board_ids, e.board_deleted, e.deleted_image_names, e.deleted_video_names, e._everyone) for e in events]


def test_deletions_name_the_deleted_media_to_its_own_boards_audience(
    monkeypatch: pytest.MonkeyPatch,
    services: Any,
    mock_invoker: Invoker,
    disk_images: DiskImageFileStorage,
    tmp_path: Path,
    user1: TokenData,
) -> None:
    services.board_images = BoardImagesService()
    services.board_images.start(mock_invoker)
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    services.video_files = DiskVideoFileStorage(tmp_path / "videos")
    services.video_files.start(mock_invoker)
    private, public, gone = (tools.create_board(user1, name)["board_id"] for name in ("Private", "Public", "Gone"))
    tools.update_board(user1, public, general_access=GeneralAccess.Viewer)
    placed = {"a.png": private, "b.png": public, "c.png": gone, "d.png": gone, "e.png": gone, "f.png": gone}
    for name, board_id in placed.items():
        disk_images.save(Image.new("RGB", (4, 4)), name)
        _save_image(services, name, user1.user_id)
        services.board_image_records.add_image_to_board(board_id, name)
    for name, board_id in (("a.mp4", private), ("c.mp4", gone)):
        _save_video(services, name, user1.user_id)
        services.board_video_records.add_video_to_board(board_id, name)
    _deletions(services)

    tools.delete_media(user1, ["a.png", "b.png", "missing.png"], ["a.mp4"])
    assert _deletions(services) == [
        ([private], False, ["a.png"], [], False),
        ([public], False, ["b.png"], [], True),
        ([private], False, [], ["a.mp4"], False),
    ]

    # A board larger than one event's worth of names arrives in several.
    monkeypatch.setattr(gallery_events, "MAX_DELETED_NAMES_PER_EVENT", 3)
    tools.delete_board(user1, gone, delete_media=True)
    first, second, unboarded = _deletions(services)
    assert first[:2] == second[:2] == ([gone], True)
    assert (len(first[2]), len(second[2])) == (3, 1)
    assert sorted(first[2] + second[2]) == ["c.png", "d.png", "e.png", "f.png"]
    assert (first[3], second[3]) == (["c.mp4"], [])
    assert unboarded == (["none"], False, [], [], False)

    # Its media kept, a deleted board names none of it.
    kept = tools.create_board(user1, "Kept")["board_id"]
    _deletions(services)
    tools.delete_board(user1, kept)
    assert _deletions(services) == [([kept], True, [], [], False), (["none"], False, [], [], False)]


def test_an_admins_deletion_reaches_each_owner_and_only_as_it_was_seen_before(
    services: Any,
    mock_invoker: Invoker,
    disk_images: DiskImageFileStorage,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    user1: TokenData,
    user2: TokenData,
) -> None:
    services.board_images = BoardImagesService()
    services.board_images.start(mock_invoker)
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    services.video_files = DiskVideoFileStorage(tmp_path / "videos")
    services.video_files.start(mock_invoker)
    admin = TokenData(user_id="the-admin", email="the-admin@test.com", is_admin=True)
    # user2's items stayed on user1's boards when user2 lost access to them.
    lost, gone = (tools.create_board(user1, name)["board_id"] for name in ("Lost", "Gone"))
    placed = {"u1.png": (user1, None), "u2.png": (user2, None), "l1.png": (user1, lost), "l2.png": (user2, lost)}
    for name, (owner, board_id) in {**placed, "g2.png": (user2, gone)}.items():
        disk_images.save(Image.new("RGB", (4, 4)), name)
        _save_image(services, name, owner.user_id)
        if board_id is not None:
            services.board_image_records.add_image_to_board(board_id, name)
    _save_video(services, "u2.mp4", user2.user_id)
    services.events.events.clear()

    def routed() -> list[tuple[list[str], list[str], list[str], bool, tuple[str, ...]]]:
        events = [event for event in services.events.events if isinstance(event, GalleryChangedEvent)]
        services.events.events.clear()
        return [
            (e.board_ids, e.deleted_image_names, e.deleted_video_names, e._everyone, e._audience_user_ids)
            for e in events
        ]

    # The board opens to everyone while its media is being deleted: they never could see it, and are not told of it.
    delete_many = services.images.delete_many

    def opened_meanwhile(names: list[str]) -> Any:
        outcome = delete_many(names)
        tools.update_board(user1, lost, general_access=GeneralAccess.Viewer)
        services.events.events.clear()
        return outcome

    monkeypatch.setattr(services.images, "delete_many", opened_meanwhile)
    tools.delete_media(admin, list(placed), ["u2.mp4"])
    assert routed() == [
        (["none"], ["u1.png", "u2.png"], [], False, ()),
        (["none"], ["u1.png"], [], False, (user1.user_id,)),
        (["none"], ["u2.png"], [], False, (user2.user_id,)),
        ([lost], ["l1.png", "l2.png"], [], False, (user1.user_id,)),
        ([lost], ["l2.png"], [], False, (user2.user_id,)),
        (["none"], [], ["u2.mp4"], False, ()),
        (["none"], [], ["u2.mp4"], False, (user2.user_id,)),
    ]

    monkeypatch.setattr(services.images, "delete_many", delete_many)
    # An item whose board cannot be read is deleted unnamed, and costs no other item its name.
    for name in ("v1.png", "v2.png"):
        disk_images.save(Image.new("RGB", (4, 4)), name)
        _save_image(services, name, user2.user_id)
    services.events.events.clear()
    board_of = services.board_image_records.get_board_for_image
    unread = ["v1.png"]

    def board_of_or_locked(name: str) -> Any:
        if name in unread:
            unread.remove(name)
            raise RuntimeError("database is locked")
        return board_of(name)

    monkeypatch.setattr(services.board_image_records, "get_board_for_image", board_of_or_locked)
    tools.delete_media(admin, ["v1.png", "v2.png"], [])
    assert not any(services.image_records.exists(name) for name in ("v1.png", "v2.png"))
    assert routed() == [
        (["none"], ["v2.png"], [], False, ()),
        (["none"], ["v2.png"], [], False, (user2.user_id,)),
    ]

    tools.delete_board(admin, gone, delete_media=True)
    assert routed() == [
        ([gone], ["g2.png"], [], False, (user1.user_id,)),
        ([gone], ["g2.png"], [], False, (user2.user_id,)),
        (["none"], [], [], False, ()),
    ]


@pytest.mark.parametrize("kind", ["image", "video"])
def test_single_and_uncategorized_deletions_name_the_media(
    kind: str,
    services: Any,
    mock_invoker: Invoker,
    disk_images: DiskImageFileStorage,
    tmp_path: Path,
    user1: TokenData,
) -> None:
    services.board_images = BoardImagesService()
    services.board_images.start(mock_invoker)
    services.videos = VideoService()
    services.videos.start(mock_invoker)
    services.video_files = DiskVideoFileStorage(tmp_path / "videos")
    services.video_files.start(mock_invoker)
    services.urls = LocalUrlService()
    for name in ("one", "two"):
        if kind == "image":
            disk_images.save(Image.new("RGB", (4, 4)), name)
            _save_image(services, name, user1.user_id)
        else:
            _save_video(services, name, user1.user_id)
    services.events.events.clear()

    if kind == "image":
        images_router.delete_image(current_user=user1, image_name="one")
        images_router.delete_uncategorized_images(current_user=user1)
        assert _deletions(services) == [(["none"], False, [name], [], False) for name in ("one", "two")]
    else:
        videos_router.delete_video(current_user=user1, video_name="one")
        videos_router.delete_uncategorized_videos(current_user=user1)
        assert _deletions(services) == [(["none"], False, [], [name], False) for name in ("one", "two")]


@pytest.mark.anyio
async def test_a_gallery_change_reaches_only_those_who_can_see_it(monkeypatch: pytest.MonkeyPatch) -> None:
    socketio = _tabs()
    monkeypatch.setattr(socketio, "_is_multiuser_enabled", lambda: True)

    async def routed(everyone: bool, audience: tuple[str, ...]) -> dict[str, Any]:
        socketio._sio.emit.reset_mock()
        event = GalleryChangedEvent.build("alice", ["b1"], everyone, audience)
        await socketio._handle_gallery_changed(("gallery_changed", event))
        [call] = socketio._sio.emit.call_args_list
        assert call.kwargs["data"] == {
            "board_ids": ["b1"],
            "board_deleted": False,
            "deleted_image_names": [],
            "deleted_video_names": [],
            "user_id": "alice",
            "timestamp": event.timestamp,
        }
        return call.kwargs

    assert "room" not in await routed(True, ())
    assert (await routed(False, ("bob", "alice")))["room"] == ["user:alice", "admin", "user:bob"]
    monkeypatch.setattr(socketio, "_is_multiuser_enabled", lambda: False)
    assert (await routed(False, ()))["room"] == "admin"


def test_delete_media_deletes_only_what_the_caller_may_delete(
    services: Any, disk_images: DiskImageFileStorage, user1: TokenData, user2: TokenData
) -> None:
    for name, owner in (("mine.png", user1), ("theirs.png", user2)):
        disk_images.save(Image.new("RGB", (4, 4)), name)
        _save_image(services, name, owner.user_id)

    deleted = tools.delete_media(user1, ["mine.png", "theirs.png", "gone.png"], [])
    assert deleted == {"images": {"done": ["mine.png"], "not_done": ["theirs.png", "gone.png"]}}
    assert not services.image_records.exists("mine.png") and services.image_records.exists("theirs.png")


@pytest.mark.anyio
async def test_gallery_tools_refuse_out_of_bounds_arguments(services: Any, user1_token: str) -> None:
    async with mcp_endpoint.run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            headers = {**MCP_HEADERS, **_auth(user1_token)}
            calls = {
                "search_gallery": {"limit": 100000},
                "create_board": {"name": "x" * 301},
                "delete_media": {"image_names": ["x"] * 1001},
                "list_workflows": {"query": "x" * 4001},
                "search_gallery_by_content": {"query": "x" * 501},
            }
            results = {
                name: (
                    await http.post(
                        "/api/v1/mcp", json=_rpc("tools/call", {"name": name, "arguments": arguments}), headers=headers
                    )
                ).json()["result"]
                for name, arguments in calls.items()
            }
    assert all(result["isError"] for result in results.values()), results


@pytest.mark.anyio
async def test_run_workflow_refuses_an_override_of_a_missing_field(services: Any, user1: TokenData) -> None:
    source = {"id": "seed", "type": "invocation", "data": {"id": "seed", "type": "integer", "inputs": {"value": {}}}}
    edge = {"id": "e", "source": "seed", "sourceHandle": "value", "target": "add", "targetHandle": "a"}
    workflow_id = _workflow(services, user1, extra_nodes=[source], edges=[edge], exposed=[("add", "a"), ("add", "b")])
    for path in ("add.nope", "gone.b"):
        with pytest.raises(tools.McpToolError, match="get_workflow lists them"):
            await tools.run_workflow(user1, workflow_id, {path: 1})
    with pytest.raises(tools.McpToolError, match="another node"):
        await tools.run_workflow(user1, workflow_id, {"add.a": 1})
    with pytest.raises(tools.McpToolError, match="node_id"):
        await tools.run_workflow(user1, workflow_id, {"add": 1})
    assert services.session_queue.get_queue_status("default", user_id=user1.user_id).total == 0


@pytest.mark.anyio
async def test_run_workflow_takes_a_model_by_name_or_key(services: Any, user1: TokenData) -> None:
    sd1 = SimpleNamespace(key="sd1-key", hash="blake3:abc", name="SD", base="sd-1", type="main")
    # Same name, but neither fits the loader's field (main models for SD 1 and 2).
    vae = SimpleNamespace(key="vae-key", hash="blake3:def", name="SD", base="sd-1", type="vae")
    sdxl = SimpleNamespace(key="sdxl-key", hash="blake3:123", name="SD", base="sdxl", type="main")
    installed = {model.key: model for model in (sd1, vae, sdxl)}
    store = services.model_manager.store

    def get_model(key: str) -> Any:
        if key not in installed:
            raise UnknownModelException(key)
        return installed[key]

    store.get_model.side_effect = get_model
    store.search_by_attr.side_effect = lambda model_name=None, **_: [
        model for model in installed.values() if model.name == model_name
    ]
    loader = {
        "id": "loader",
        "type": "invocation",
        "data": {"id": "loader", "type": "main_model_loader", "inputs": {"model": {"value": None}}},
    }
    workflow_id = _workflow(services, user1, extra_nodes=[loader], exposed=[("loader", "model")])
    expected = {"key": "sd1-key", "hash": "blake3:abc", "name": "SD", "base": "sd-1", "type": "main"}

    for reference in ("SD", "sd1-key", {"key": "sd1-key"}):
        [item_id] = (await tools.run_workflow(user1, workflow_id, {"loader.model": reference}))["item_ids"]
        model = services.session_queue.get_queue_item(item_id).session.graph.nodes["loader"].model
        assert model.model_dump(exclude={"submodel_type"}) == expected, reference
    with pytest.raises(tools.McpToolError, match="no installed model"):
        await tools.run_workflow(user1, workflow_id, {"loader.model": "Nope"})
    for wrong in ("vae-key", "sdxl-key"):
        with pytest.raises(tools.McpToolError, match="does not fit"):
            await tools.run_workflow(user1, workflow_id, {"loader.model": wrong})
    installed["sd1-copy"] = SimpleNamespace(**{**vars(sd1), "key": "sd1-copy"})
    with pytest.raises(tools.McpToolError, match="2 models"):
        await tools.run_workflow(user1, workflow_id, {"loader.model": "SD"})


@pytest.fixture
def disk_images(services: Any, mock_invoker: Invoker, tmp_path: Path) -> DiskImageFileStorage:
    """The real image file service: it caches the image objects it hands out."""
    storage = DiskImageFileStorage(tmp_path / "outputs")
    storage.start(mock_invoker)
    services.image_files = storage
    return storage


@pytest.mark.anyio
async def test_run_workflow_refuses_generator_nodes(services: Any, user1: TokenData) -> None:
    workflow_id = _workflow(services, user1, node_type="integer_generator")
    with pytest.raises(tools.McpToolError, match="workflow editor.*integer_generator"):
        await tools.run_workflow(user1, workflow_id, {})


@pytest.mark.anyio
async def test_wait_for_result_is_capped(monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData) -> None:
    monkeypatch.setattr(tools, "MAX_WAIT_S", 0.05)
    item_id = _insert_queue_item(services.session_queue, user_id=user1.user_id)
    with anyio.fail_after(5):
        assert (await tools.wait_for_result(user1, item_id, timeout_s=3600))["status"] == "pending"


def test_importing_the_app_leaves_the_root_logger_alone() -> None:
    # A fresh interpreter: under pytest the root logger already has handlers, which hides a basicConfig call.
    script = (
        "import logging; root = logging.getLogger(); before = (list(root.handlers), root.level); "
        "import invokeai.app.api_app; assert (list(root.handlers), root.level) == before, (root.handlers, root.level)"
    )
    subprocess.run([sys.executable, "-c", script], check=True, capture_output=True, timeout=300)


def test_get_image_preview_is_scaled_and_limited_to_viewers(
    services: Any, disk_images: DiskImageFileStorage, user1: TokenData, user2: TokenData
) -> None:
    original = Image.new("RGBA", (3000, 1500), (0, 0, 0, 0))
    original.paste((250, 10, 10, 255), (0, 0, 1500, 1500))
    disk_images.save(original, "big.png")
    _save_image(services, "big.png", user1.user_id)
    cached = disk_images.get("big.png")

    preview = Image.open(io.BytesIO(tools.get_image_preview(user1, "big.png", max_size=512)))

    assert (preview.format, preview.size) == ("JPEG", (512, 256))
    # Transparent pixels show on neutral grey, not black.
    assert all(abs(channel - 128) < 8 for channel in preview.getpixel((400, 128)))
    assert preview.getpixel((100, 128))[0] > 200
    # The cached image every other reader gets is untouched.
    assert disk_images.get("big.png") is cached and (cached.size, cached.mode) == ((3000, 1500), "RGBA")
    with pytest.raises(HTTPException) as refused:
        tools.get_image_preview(user2, "big.png")
    assert refused.value.status_code == 403


@pytest.mark.parametrize("mode", ["I;16", "I;16B", "LA"])
def test_get_image_preview_reads_16_bit_and_greyscale_alpha_images(
    monkeypatch: pytest.MonkeyPatch, services: Any, user1: TokenData, mode: str
) -> None:
    # Mid-grey: a plain conversion to 8 bits clips every 16-bit value above 255 to white.
    source = Image.new(mode, (1200, 600), 32768 if mode.startswith("I") else (128, 255))
    _save_image(services, "deep.png", user1.user_id)
    monkeypatch.setattr(services.images, "get_pil_image", lambda _name: source)

    preview = Image.open(io.BytesIO(tools.get_image_preview(user1, "deep.png", max_size=256)))

    assert preview.size == (256, 128)
    assert abs(preview.getpixel((32, 64))[0] - 128) < 8


@pytest.mark.anyio
async def test_an_invoking_recall_reaches_only_the_owners_target_socket() -> None:
    socketio = _tabs(("new-tab", "owner"), ("admin-tab", "admin"), unregistered=(("viewer", "owner"),))
    invoking = RecallParametersUpdatedEvent.build("default", "owner", {"steps": 4}, invoke_id="mcp-1")
    video = VideoRecallRequestedEvent.build(
        "default", "owner", "parameters", "recall", parameters={}, invoke_id="mcp-2"
    )

    await socketio._handle_queue_event(("recall_parameters_updated", invoking))
    await socketio._handle_queue_event(("video_recall_requested", video))
    await socketio._handle_queue_event(("recall_parameters_updated", invoking.model_copy(update={"user_id": "gone"})))

    assert [(call.kwargs["event"], call.kwargs["to"]) for call in socketio._sio.emit.await_args_list] == [
        ("recall_parameters_updated", "new-tab"),
        ("video_recall_requested", "new-tab"),
    ]
