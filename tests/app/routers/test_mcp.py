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
from invokeai.app.api.routers import recall_parameters
from invokeai.app.api.routers.recall_parameters import RecallParameter
from invokeai.app.api.routers.video_recall import VideoRecallParameter
from invokeai.app.api.sockets import SocketIO
from invokeai.app.api_app import app, mcp_endpoint
from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.auth.token_service import TokenData
from invokeai.app.services.events.events_common import (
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
from invokeai.app.services.users.users_common import UserUpdateRequest
from invokeai.app.services.workflow_records.workflow_records_common import WorkflowWithoutID
from tests.app.routers.conftest import MockApiDependencies, _auth
from tests.app.services.session_queue.test_session_queue_status_user_scoping import _insert_queue_item
from tests.fixtures.sqlite_database import sqlite_cursor_of

_MODULES = (
    "invokeai.app.api.mcp.tools",
    "invokeai.app.api.routers.recall_parameters",
    "invokeai.app.api.routers.video_recall",
    "invokeai.app.api.routers.session_queue",
    "invokeai.app.api.routers.image_move_maintenance",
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
    assert client.post("/mcp", json=call, headers=MCP_HEADERS).status_code == 401
    bad_token = {**MCP_HEADERS, "Authorization": "Bearer not-a-token"}
    assert client.post("/mcp", json=call, headers=bad_token).status_code == 401
    services.model_manager.store.search_by_attr.assert_not_called()


def test_a_browser_request_is_refused(client: TestClient, services: Any, user1_token: str) -> None:
    headers = {**MCP_HEADERS, **_auth(user1_token), "Origin": "http://evil.example"}
    response = client.post("/mcp", json=_rpc("tools/list", {}), headers=headers)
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
                "/mcp", json=_rpc("tools/call", {"name": "list_models", "arguments": {}}), headers=headers
            )
            recalled = await http.post(
                "/mcp",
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
            listed = (await http.post("/mcp", json=_rpc("tools/list", {}), headers=headers)).json()["result"]
            results = {
                name: (
                    await http.post(
                        "/mcp", json=_rpc("tools/call", {"name": name, "arguments": arguments}), headers=headers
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


def _save_image(services: Any, name: str, user_id: str, is_intermediate: bool = False) -> None:
    services.image_records.save(
        image_name=name,
        image_origin=ResourceOrigin.INTERNAL,
        image_category=ImageCategory.GENERAL,
        width=10,
        height=10,
        has_workflow=False,
        is_intermediate=is_intermediate,
        user_id=user_id,
    )


def _finish(queue: SessionQueue, item_id: int, status: str, results: dict[str, Any] | None = None) -> None:
    item = queue.get_queue_item(item_id)
    session = item.session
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
    _save_image(services, "final.png", user1.user_id)
    _save_image(services, "step.png", user1.user_id, is_intermediate=True)
    item_id = _insert_queue_item(queue, user_id=user1.user_id)
    image = ImageOutput(image=ImageField(image_name="final.png"), width=10, height=10)
    intermediate = ImageOutput(image=ImageField(image_name="step.png"), width=10, height=10)
    _finish(queue, item_id, "completed", {"decode": intermediate, "save": image})
    failed_id = _insert_queue_item(queue, user_id=user1.user_id)
    _finish(queue, failed_id, "failed")

    assert await tools.wait_for_result(user1, item_id, timeout_s=1) == {
        "item_id": item_id,
        "status": "completed",
        "images": ["final.png"],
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


def _workflow(services: Any, owner: TokenData, is_public: bool = False, node_type: str = "add") -> str:
    workflow = WorkflowWithoutID(
        name="Add",
        author="",
        description="",
        version="1.0.0",
        contact="",
        tags="",
        notes="",
        exposedFields=[],
        meta={"version": "3.0.0", "category": "user"},
        nodes=[
            {
                "id": "add",
                "type": "invocation",
                "data": {"id": "add", "type": node_type, "inputs": {"a": {"value": 1}, "b": {"value": 2}}},
            }
        ],
        edges=[],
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
    assert [(v.node_path, v.field_name, v.value) for v in item.field_values or []] == [("add", "b", 40)]
    with pytest.raises(HTTPException) as refused:
        await tools.run_workflow(user2, workflow_id, {})
    assert refused.value.status_code == 403
    shared_id = _workflow(services, user1, is_public=True)
    assert (await tools.run_workflow(user2, shared_id, {}))["item_ids"]


@pytest.mark.anyio
async def test_run_workflow_refuses_an_override_of_a_missing_field(services: Any, user1: TokenData) -> None:
    workflow_id = _workflow(services, user1)
    with pytest.raises(Exception, match="not found"):
        await tools.run_workflow(user1, workflow_id, {"add.nope": 1})
    with pytest.raises(tools.McpToolError, match="node_id"):
        await tools.run_workflow(user1, workflow_id, {"add": 1})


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
