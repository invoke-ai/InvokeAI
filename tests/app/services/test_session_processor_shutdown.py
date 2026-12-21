import asyncio
import sys
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from invokeai.app.services.invocation_stats.invocation_stats_common import GESStatsNotFoundError
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.session_processor.session_processor_default import DefaultSessionRunner
from invokeai.app.services.session_queue.session_queue_common import Batch
from invokeai.app.services.session_queue.session_queue_default import SessionQueue
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.graph import Graph
from invokeai.backend.util.devices import TorchDevice
from tests.app.services import workflow_call_test_utils as workflow_call_tests
from tests.test_nodes import PromptTestInvocation


def test_run_node_propagates_keyboard_interrupt(monkeypatch) -> None:
    workflow_call_tests.test_run_node_propagates_keyboard_interrupt(monkeypatch)


@pytest.mark.skipif(
    sys.platform == "win32",
    reason=(
        "On Windows os.kill(pid, SIGINT) ends the process via TerminateProcess instead of raising KeyboardInterrupt, "
        "so the test passes even when the runner swallows interrupts."
    ),
)
def test_run_node_does_not_swallow_sigint_in_subprocess() -> None:
    workflow_call_tests.test_run_node_does_not_swallow_sigint_in_subprocess()


def test_on_after_run_session_does_not_complete_incomplete_session(monkeypatch) -> None:
    workflow_call_tests.test_on_after_run_session_does_not_complete_incomplete_session(monkeypatch)


@pytest.mark.parametrize(
    ("clear", "logging_fails"),
    [
        pytest.param(False, False, id="cancel-all"),
        pytest.param(True, False, id="clear-queue"),
        pytest.param(False, True, id="cancel-all-logging-failure"),
        pytest.param(True, True, id="clear-queue-logging-failure"),
    ],
)
def test_canceled_session_logs_and_releases_statistics(
    mock_invoker: Invoker,
    mock_sqlite_database: Database,
    monkeypatch: pytest.MonkeyPatch,
    clear: bool,
    logging_fails: bool,
) -> None:
    services = mock_invoker.services
    queue = SessionQueue(mock_sqlite_database)
    services.session_queue = queue
    queue.start(mock_invoker)

    graph = Graph()
    node = PromptTestInvocation(id="prompt", prompt="test")
    graph.add_node(node)
    asyncio.run(queue.enqueue_batch("default", Batch(graph=graph), prepend=False))

    item = queue.dequeue()
    assert item is not None

    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        services,
        "model_manager",
        SimpleNamespace(load=SimpleNamespace(ram_cache=SimpleNamespace())),
    )

    stats = services.performance_statistics
    stats.start(mock_invoker)

    with stats.collect_stats(node, item.session.id):
        pass

    stats.get_stats(item.session.id)

    messages: list[str] = []
    monkeypatch.setattr(
        "invokeai.app.services.invocation_stats.invocation_stats_default.logger.info",
        messages.append,
    )

    if clear:
        queue.clear("default")
    else:
        queue.cancel_by_queue_id("default")

    runner = DefaultSessionRunner()
    runner.start(services, Event())
    if logging_fails:

        def fail_logging(graph_execution_state_id: str) -> None:
            assert graph_execution_state_id == item.session.id
            raise RuntimeError("simulated statistics logging failure")

        monkeypatch.setattr(stats, "log_stats", fail_logging)

        with pytest.raises(RuntimeError, match="simulated statistics logging failure"):
            runner._on_after_run_session(item)
    else:
        runner._on_after_run_session(item)
        assert any(f"Graph stats: {item.session.id}" in message for message in messages)

    with pytest.raises(GESStatsNotFoundError):
        stats.get_stats(item.session.id)
