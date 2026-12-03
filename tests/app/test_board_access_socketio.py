"""Who hears that a board's access changed, and what they are told."""

from types import SimpleNamespace
from typing import Optional
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import FastAPI

from invokeai.app.api.sockets import SocketIO
from invokeai.app.services.board_access.board_access_common import BoardAudience
from invokeai.app.services.events.events_common import BoardAccessChangedEvent


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def _route(
    monkeypatch: pytest.MonkeyPatch,
    event: BoardAccessChangedEvent,
    multiuser: bool = True,
    audience: Optional[BoardAudience] = None,
) -> list:
    board_access = MagicMock()
    board_access.audience.return_value = audience
    invoker = SimpleNamespace(
        services=SimpleNamespace(configuration=SimpleNamespace(multiuser=multiuser), board_access=board_access)
    )
    monkeypatch.setattr("invokeai.app.api.dependencies.ApiDependencies", SimpleNamespace(invoker=invoker))
    socketio = SocketIO(FastAPI())
    socketio._sio.emit = AsyncMock()

    await socketio._handle_board_access_event((event.__event_name__, event))

    return [call.kwargs for call in socketio._sio.emit.await_args_list]


def test_board_access_changes_are_registered_with_the_socket_handler() -> None:
    SocketIO(FastAPI())

    from fastapi_events.handlers.local import local_handler

    assert any(
        getattr(handler, "__func__", handler).__name__ == "_handle_board_access_event"
        for handler in local_handler._registry.get("board_access_changed", [])
    )


@pytest.mark.anyio
async def test_a_member_change_on_a_restricted_board_reaches_admins_its_audience_and_the_removed_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event = BoardAccessChangedEvent.build("board-1", affected_user_ids=["removed-1"])

    emits = await _route(monkeypatch, event, audience=BoardAudience(everyone=False, user_ids=("owner-1", "member-1")))

    assert len(emits) == 1
    assert set(emits[0]["room"]) == {"user:removed-1", "admin", "user:owner-1", "user:member-1"}
    # Only the board is named: who was affected stays on the server.
    assert {key: value for key, value in emits[0]["data"].items() if key != "timestamp"} == {"board_id": "board-1"}


@pytest.mark.anyio
async def test_a_general_access_change_is_broadcast(monkeypatch: pytest.MonkeyPatch) -> None:
    emits = await _route(
        monkeypatch,
        BoardAccessChangedEvent.build("board-1", everyone=True),
        audience=BoardAudience(everyone=False, user_ids=("owner-1",)),
    )

    assert len(emits) == 1 and "room" not in emits[0]


@pytest.mark.anyio
async def test_single_user_mode_tells_the_admin_room(monkeypatch: pytest.MonkeyPatch) -> None:
    emits = await _route(monkeypatch, BoardAccessChangedEvent.build("board-1", ["member-1"]), multiuser=False)

    assert [emit["room"] for emit in emits] == ["admin"]
