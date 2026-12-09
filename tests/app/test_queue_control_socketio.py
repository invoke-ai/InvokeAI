"""Socket routing of the batch-control events: a batch's new order is private to its owner and the admins; the
processor's state, which names no account, reaches every member of the queue."""

from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI

from invokeai.app.api.sockets import SocketIO
from invokeai.app.services.events.events_common import BatchOrderChangedEvent, QueueProcessorStatusChangedEvent


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.mark.anyio
async def test_batch_order_changed_reaches_only_the_owner_and_admins() -> None:
    socketio = SocketIO(FastAPI())
    socketio._sio.emit = AsyncMock()
    event = BatchOrderChangedEvent(queue_id="default", batch_id="batch-1", user_id="owner-1", priority=3)

    await socketio._handle_queue_event(("batch_order_changed", event))

    socketio._sio.emit.assert_awaited_once_with(
        event="batch_order_changed", data=event.model_dump(mode="json"), room=["user:owner-1", "admin"]
    )


@pytest.mark.anyio
async def test_processor_status_changed_reaches_the_whole_queue_room() -> None:
    socketio = SocketIO(FastAPI())
    socketio._sio.emit = AsyncMock()
    event = QueueProcessorStatusChangedEvent(
        queue_id="default", is_started=False, is_processing=True, pause_after=False
    )

    await socketio._handle_queue_event(("queue_processor_status_changed", event))

    socketio._sio.emit.assert_awaited_once_with(
        event="queue_processor_status_changed", data=event.model_dump(mode="json"), room="queue:default"
    )
