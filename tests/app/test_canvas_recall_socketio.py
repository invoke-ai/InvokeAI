"""Editor targeting, delivery and report handling for canvas recalls on the socket server.

Sockets are entered into `_socket_users` the way `_handle_connect` leaves them; registrations, unregistrations and
reports go through the same handlers the `register_editor`, `unregister_editor` and `canvas_recall_result` messages
reach.
"""

import asyncio
import math
from typing import Any, Callable, Optional
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI

from invokeai.app.api.sockets import (
    MAX_PENDING_CANVAS_RECALLS_PER_USER,
    CanvasRecallOutcome,
    SocketIO,
    TooManyPendingCanvasRecallsError,
)
from invokeai.app.services.events.events_common import (
    CanvasRecallControlLayer,
    CanvasRecallInpaintMask,
    CanvasRecallLayerUpdate,
    CanvasRecallRasterLayer,
    CanvasRecallRequestedEvent,
)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def socket_io() -> SocketIO:
    socket_io = SocketIO(FastAPI())
    socket_io._sio.emit = AsyncMock()
    return socket_io


def _connect(socket_io: SocketIO, sid: str, user_id: str) -> None:
    socket_io._socket_users[sid] = {"user_id": user_id, "is_admin": False, "token_epoch": 0, "authenticated": True}


async def _register(
    socket_io: SocketIO, sid: str, focused: bool, last_focused_at: Any = None, features: Any = None
) -> None:
    """Register as the editor; `features` is omitted, as by a tab that predates them, when None."""
    data: dict[str, Any] = {"focused": focused, "last_focused_at": last_focused_at}
    if features is not None:
        data["features"] = features
    await socket_io._handle_register_editor(sid, data)


def _event(socket_io: SocketIO, user_id: str = "alice", **layers: Any) -> CanvasRecallRequestedEvent:
    return CanvasRecallRequestedEvent.build(
        queue_id="default",
        user_id=user_id,
        request_id=socket_io.reserve_canvas_recall(user_id),
        layout_edit=True,
        mode="append",
        fit_viewport=False,
        **layers,
    )


def _layered_event(socket_io: SocketIO) -> CanvasRecallRequestedEvent:
    """A recall adding two layers and removing up to two."""
    raster = CanvasRecallRasterLayer(image_name="a.png", width=8, height=8, x=0, y=0, scale_x=1, scale_y=1)
    mask = CanvasRecallInpaintMask(image_name="m.png", width=8, height=8, x=0, y=0)
    return _event(socket_io, raster_layers=[raster], inpaint_masks=[mask], remove_layer_ids=["old-1", "old-2"])


def _control_event(socket_io: SocketIO) -> CanvasRecallRequestedEvent:
    """A recall adding a raster layer and two control layers."""
    raster = CanvasRecallRasterLayer(image_name="a.png", width=8, height=8, x=0, y=0, scale_x=1, scale_y=1)
    control = CanvasRecallControlLayer(
        image_name="c.png", width=8, height=8, x=0, y=0, scale_x=1, scale_y=1, model_key="canny"
    )
    return _event(socket_io, raster_layers=[raster], control_layers=[control, control])


def _update_event(socket_io: SocketIO) -> CanvasRecallRequestedEvent:
    """A recall that only updates two existing layers."""
    return _event(
        socket_io,
        update_layers=[
            CanvasRecallLayerUpdate(id="region", is_hidden=True),
            CanvasRecallLayerUpdate(id="control", is_enabled=False),
        ],
    )


async def _send(
    socket_io: SocketIO, event: CanvasRecallRequestedEvent, timeout: float = 5.0
) -> "asyncio.Task[CanvasRecallOutcome]":
    """Start delivering the recall and return once it has been emitted, so a report can follow."""
    task = asyncio.create_task(socket_io.deliver_canvas_recall(event, timeout))
    while socket_io._canvas_recalls[event.request_id].sid is None and not task.done():
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    return task


class TestTargeting:
    @pytest.mark.anyio
    async def test_the_focused_tab_wins_over_a_newer_background_tab(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "working", "alice")
        _connect(socket_io, "background", "alice")
        await _register(socket_io, "working", focused=True, last_focused_at=1_000)
        await _register(socket_io, "background", focused=False, last_focused_at=2_000)

        assert socket_io.editor_target_sid("alice") == "working"

    @pytest.mark.anyio
    @pytest.mark.parametrize("background_last_focused_at", [None, 1_000], ids=["never-focused", "focused-earlier"])
    async def test_a_blurred_editor_keeps_the_recall_from_a_background_tab_that_reconnects_later(
        self, socket_io: SocketIO, background_last_focused_at: Optional[int]
    ) -> None:
        _connect(socket_io, "editor", "alice")
        _connect(socket_io, "background", "alice")
        await _register(socket_io, "editor", focused=True, last_focused_at=2_000)
        # The user switches to the application calling the API; then the background tab reconnects.
        await _register(socket_io, "editor", focused=False, last_focused_at=2_000)
        await _register(socket_io, "background", focused=False, last_focused_at=background_last_focused_at)

        assert socket_io.editor_target_sid("alice") == "editor"

    @pytest.mark.anyio
    async def test_the_most_recently_focused_tab_wins(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "first", "alice")
        _connect(socket_io, "second", "alice")
        await _register(socket_io, "second", focused=False, last_focused_at=2_000)
        await _register(socket_io, "first", focused=False, last_focused_at=1_000)

        assert socket_io.editor_target_sid("alice") == "second"

    @pytest.mark.anyio
    async def test_without_focus_times_the_latest_registration_wins(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "older", "alice")
        _connect(socket_io, "newer", "alice")
        await _register(socket_io, "older", focused=False)
        await _register(socket_io, "newer", focused=False)

        assert socket_io.editor_target_sid("alice") == "newer"

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "last_focused_at",
        [True, "3000", -1, math.inf, math.nan, [3_000]],
        ids=["bool", "string", "negative", "infinite", "nan", "list"],
    )
    async def test_an_unusable_focus_time_counts_as_never_focused(
        self, socket_io: SocketIO, last_focused_at: Any
    ) -> None:
        _connect(socket_io, "focused-once", "alice")
        _connect(socket_io, "bad-time", "alice")
        await _register(socket_io, "focused-once", focused=False, last_focused_at=0)
        await _register(socket_io, "bad-time", focused=False, last_focused_at=last_focused_at)

        assert socket_io.editor_target_sid("alice") == "focused-once"

    @pytest.mark.anyio
    async def test_only_registered_sockets_of_the_user_are_targets(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "not-an-editor", "alice")
        _connect(socket_io, "bobs-tab", "bob")
        await _register(socket_io, "bobs-tab", focused=True)
        await _register(socket_io, "never-connected", focused=True)

        assert socket_io.editor_target_sid("alice") is None
        assert "never-connected" not in socket_io._socket_users

    @pytest.mark.anyio
    async def test_a_disconnected_tab_stops_being_the_target(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "staying", "alice")
        _connect(socket_io, "leaving", "alice")
        await _register(socket_io, "staying", focused=False)
        await _register(socket_io, "leaving", focused=True)

        await socket_io._handle_disconnect("leaving", "transport close")

        assert socket_io.editor_target_sid("alice") == "staying"

    @pytest.mark.anyio
    async def test_a_tab_that_leaves_the_editor_stops_being_the_target(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "staying", "alice")
        _connect(socket_io, "leaving", "alice")
        await _register(socket_io, "staying", focused=False)
        await _register(socket_io, "leaving", focused=True)

        await socket_io._handle_unregister_editor("leaving")
        await socket_io._handle_unregister_editor("never-connected")

        assert socket_io.editor_target_sid("alice") == "staying"
        assert "leaving" in socket_io._socket_users


class TestDelivery:
    @pytest.mark.anyio
    async def test_the_recall_is_emitted_to_the_target_sid_only(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "target", "alice")
        _connect(socket_io, "other", "alice")
        await _register(socket_io, "other", focused=False)
        await _register(socket_io, "target", focused=True)
        event = _event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result("target", {"request_id": event.request_id, "status": "applied"})

        assert (await task).status == "applied"
        socket_io._sio.emit.assert_awaited_once_with(
            "canvas_recall_requested", data=event.model_dump(mode="json"), to="target"
        )

    @pytest.mark.anyio
    async def test_no_editor_sends_nothing(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "not-an-editor", "alice")

        outcome = await socket_io.deliver_canvas_recall(_event(socket_io), 5.0)

        assert outcome == CanvasRecallOutcome(status="no_editor")
        socket_io._sio.emit.assert_not_awaited()

    @pytest.mark.anyio
    async def test_an_unanswered_recall_is_unconfirmed(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)

        outcome = await socket_io.deliver_canvas_recall(_event(socket_io), 0.01)

        assert outcome == CanvasRecallOutcome(status="unconfirmed", reason="timeout")

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        ("leave", "reason"),
        [
            (lambda socket_io: socket_io._handle_disconnect("tab", "transport close"), "editor_disconnected"),
            (lambda socket_io: socket_io._handle_unregister_editor("tab"), "editor_closed"),
        ],
        ids=["disconnect", "unregister"],
    )
    async def test_the_target_going_away_settles_the_recall_as_unconfirmed(
        self, socket_io: SocketIO, leave: Callable[[SocketIO], Any], reason: str
    ) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _event(socket_io)

        task = await _send(socket_io, event)
        await leave(socket_io)

        assert await asyncio.wait_for(task, 1.0) == CanvasRecallOutcome(status="unconfirmed", reason=reason)

    @pytest.mark.anyio
    async def test_a_failure_reported_before_unregistering_stands(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result(
            "tab", {"request_id": event.request_id, "status": "failed", "reason": "editor_closed"}
        )
        await socket_io._handle_unregister_editor("tab")

        assert await task == CanvasRecallOutcome(status="failed", reason="editor_closed")


class TestEditorFeatures:
    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "features",
        [None, [], ["something_else"], "control_layers", [["control_layers"]]],
        ids=["omitted", "empty", "unknown-feature", "not-a-list", "nested"],
    )
    async def test_a_control_layer_recall_to_a_tab_without_the_feature_fails_unsent(
        self, socket_io: SocketIO, features: Any
    ) -> None:
        _connect(socket_io, "able", "alice")
        _connect(socket_io, "outdated", "alice")
        await _register(socket_io, "able", focused=False, features=["control_layers"])
        await _register(socket_io, "outdated", focused=True, features=features)

        outcome = await socket_io.deliver_canvas_recall(_control_event(socket_io), 5.0)

        # The tab the user is in would drop the field; another tab is not used instead.
        assert outcome == CanvasRecallOutcome(status="failed", reason="editor_outdated")
        socket_io._sio.emit.assert_not_awaited()

    @pytest.mark.anyio
    async def test_a_recall_without_control_layers_still_reaches_a_tab_without_features(
        self, socket_io: SocketIO
    ) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _layered_event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result("tab", {"request_id": event.request_id, "status": "applied"})

        assert (await task).status == "applied"
        socket_io._sio.emit.assert_awaited_once()

    @pytest.mark.anyio
    async def test_the_feature_counts_among_unknown_ones_and_lasts_until_the_tab_reregisters(
        self, socket_io: SocketIO
    ) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True, features=["future_feature", 7, "control_layers"])
        event = _control_event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result("tab", {"request_id": event.request_id, "status": "applied"})
        assert (await task).status == "applied"

        # Re-registering (e.g. after a reload to an older build) replaces what the tab supports.
        await _register(socket_io, "tab", focused=True)
        outcome = await socket_io.deliver_canvas_recall(_control_event(socket_io), 5.0)
        assert outcome == CanvasRecallOutcome(status="failed", reason="editor_outdated")

    @pytest.mark.anyio
    async def test_only_the_first_registered_features_are_read(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True, features=["padding"] * 100 + ["control_layers"])

        outcome = await socket_io.deliver_canvas_recall(_control_event(socket_io), 5.0)

        assert outcome == CanvasRecallOutcome(status="failed", reason="editor_outdated")

    @pytest.mark.anyio
    async def test_a_layer_update_to_a_tab_without_the_feature_fails_unsent(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "outdated", "alice")
        await _register(socket_io, "outdated", focused=True, features=["control_layers"])

        outcome = await socket_io.deliver_canvas_recall(_update_event(socket_io), 5.0)

        assert outcome == CanvasRecallOutcome(status="failed", reason="editor_outdated")
        socket_io._sio.emit.assert_not_awaited()


class TestReservations:
    @pytest.mark.anyio
    async def test_reservations_per_user_are_capped_until_released(self, socket_io: SocketIO) -> None:
        held = [socket_io.reserve_canvas_recall("alice") for _ in range(MAX_PENDING_CANVAS_RECALLS_PER_USER)]

        with pytest.raises(TooManyPendingCanvasRecallsError):
            socket_io.reserve_canvas_recall("alice")
        socket_io.reserve_canvas_recall("bob")
        socket_io.release_canvas_recall(held[0])
        socket_io.reserve_canvas_recall("alice")


class TestReports:
    @pytest.mark.anyio
    async def test_the_first_report_wins(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result(
            "tab", {"request_id": event.request_id, "status": "failed", "reason": "project_mismatch"}
        )
        await socket_io._handle_canvas_recall_result(
            "tab", {"request_id": event.request_id, "status": "applied", "layers_added": 3}
        )

        assert await task == CanvasRecallOutcome(status="failed", reason="project_mismatch")

    @pytest.mark.anyio
    async def test_a_report_from_any_other_socket_is_ignored(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        _connect(socket_io, "alices-other-tab", "alice")
        _connect(socket_io, "bobs-tab", "bob")
        await _register(socket_io, "tab", focused=True)
        event = _event(socket_io)

        task = await _send(socket_io, event, timeout=0.05)
        for sid in ("bobs-tab", "alices-other-tab", "unknown-sid"):
            await socket_io._handle_canvas_recall_result(sid, {"request_id": event.request_id, "status": "applied"})

        assert (await task).status == "unconfirmed"

    @pytest.mark.anyio
    async def test_a_reserved_recall_cannot_be_settled_before_it_is_sent(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _event(socket_io)

        await socket_io._handle_canvas_recall_result("tab", {"request_id": event.request_id, "status": "failed"})

        assert (await socket_io.deliver_canvas_recall(event, 0.01)).status == "unconfirmed"

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "report",
        [
            lambda _: "applied",
            lambda _: {"status": "applied"},
            lambda request_id: {"request_id": request_id, "status": "unconfirmed"},
            lambda request_id: {"request_id": request_id, "status": "applied", "layers_added": True},
            lambda request_id: {"request_id": request_id, "status": "applied", "layers_added": -1},
            lambda request_id: {"request_id": request_id, "status": "failed", "reason": 42},
        ],
        ids=["not-an-object", "no-request-id", "unreportable-status", "bool-count", "negative-count", "reason-type"],
    )
    async def test_a_malformed_report_is_ignored(self, socket_io: SocketIO, report: Callable[[str], Any]) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _event(socket_io)

        task = await _send(socket_io, event, timeout=0.05)
        await socket_io._handle_canvas_recall_result("tab", report(event.request_id))

        assert (await task).status == "unconfirmed"

    @pytest.mark.anyio
    async def test_a_long_reason_is_truncated(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result(
            "tab", {"request_id": event.request_id, "status": "failed", "reason": "x" * 1000, "layers_added": None}
        )

        assert (await task).reason == "x" * 200

    @pytest.mark.anyio
    async def test_an_applied_report_carries_its_layer_ids_and_removals(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _layered_event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result(
            "tab",
            {
                "request_id": event.request_id,
                "status": "applied",
                "layers_added": 2,
                "layer_ids": ["new-raster", "new-mask"],
                "layers_removed": 1,
            },
        )

        assert await task == CanvasRecallOutcome(
            status="applied", layers_added=2, layer_ids=("new-raster", "new-mask"), layers_removed=1
        )

    @pytest.mark.anyio
    async def test_a_failed_report_carries_no_layer_ids(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _layered_event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result(
            "tab",
            {
                "request_id": event.request_id,
                "status": "failed",
                "reason": "error",
                "layer_ids": ["x"],
                "layers_removed": 2,
            },
        )

        assert await task == CanvasRecallOutcome(status="failed", reason="error")

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "claim",
        [
            {"layer_ids": "new-raster"},
            {"layer_ids": ["a", "b", "c"]},
            {"layer_ids": ["a", "a"]},
            {"layer_ids": ["a", ""]},
            {"layer_ids": ["a", 7]},
            {"layer_ids": ["x" * 256]},
            {"layers_removed": 3},
            {"layers_removed": -1},
            {"layers_removed": True},
        ],
        ids=[
            "ids-not-a-list",
            "more-ids-than-layers",
            "duplicate-ids",
            "empty-id",
            "non-string-id",
            "long-id",
            "more-removed-than-asked",
            "negative-removed",
            "bool-removed",
        ],
    )
    async def test_an_applied_report_claiming_more_than_was_asked_is_ignored(
        self, socket_io: SocketIO, claim: dict[str, Any]
    ) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True)
        event = _layered_event(socket_io)

        task = await _send(socket_io, event, timeout=0.05)
        await socket_io._handle_canvas_recall_result(
            "tab", {"request_id": event.request_id, "status": "applied", "layers_added": 2, **claim}
        )

        assert (await task).status == "unconfirmed"

    @pytest.mark.anyio
    @pytest.mark.parametrize("reported", [3, 4], ids=["every-layer", "one-too-many"])
    async def test_control_layers_count_towards_the_layer_ids_a_report_may_claim(
        self, socket_io: SocketIO, reported: int
    ) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True, features=["control_layers"])
        event = _control_event(socket_io)
        layer_ids = [f"layer-{index}" for index in range(reported)]

        task = await _send(socket_io, event, timeout=0.05)
        await socket_io._handle_canvas_recall_result(
            "tab", {"request_id": event.request_id, "status": "applied", "layers_added": 3, "layer_ids": layer_ids}
        )

        assert (await task).status == ("applied" if reported == 3 else "unconfirmed")


class TestLayerUpdateReports:
    @pytest.mark.anyio
    async def test_an_applied_report_carries_the_updated_count_and_missing_ids(self, socket_io: SocketIO) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True, features=["update_layers"])
        event = _update_event(socket_io)

        task = await _send(socket_io, event)
        await socket_io._handle_canvas_recall_result(
            "tab",
            {"request_id": event.request_id, "status": "applied", "layers_updated": 1, "layers_missing": ["control"]},
        )

        assert await task == CanvasRecallOutcome(status="applied", layers_updated=1, layers_missing=("control",))

    @pytest.mark.anyio
    @pytest.mark.parametrize(
        "claim",
        [
            {},
            {"layers_updated": 1},
            {"layers_updated": 3},
            {"layers_updated": -1, "layers_missing": ["region", "control", "x"]},
            {"layers_updated": True, "layers_missing": ["control"]},
            {"layers_updated": 1, "layers_missing": ["elsewhere"]},
            {"layers_updated": 0, "layers_missing": ["region", "region"]},
            {"layers_updated": 1, "layers_missing": "control"},
            {"layers_updated": 1, "layers_missing": [7]},
        ],
        ids=[
            "unreported",
            "one-unaccounted",
            "more-than-asked",
            "negative",
            "bool",
            "unrequested-missing-id",
            "duplicate-missing-id",
            "missing-not-a-list",
            "missing-not-a-string",
        ],
    )
    async def test_a_report_not_accounting_for_every_update_is_ignored(
        self, socket_io: SocketIO, claim: dict[str, Any]
    ) -> None:
        _connect(socket_io, "tab", "alice")
        await _register(socket_io, "tab", focused=True, features=["update_layers"])
        event = _update_event(socket_io)

        task = await _send(socket_io, event, timeout=0.05)
        await socket_io._handle_canvas_recall_result(
            "tab", {"request_id": event.request_id, "status": "applied", **claim}
        )

        assert (await task).status == "unconfirmed"
