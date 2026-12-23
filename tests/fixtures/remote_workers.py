"""Opt-in Remote Workers fixtures shared through the root test configuration."""

from collections.abc import Callable, Iterator
from types import SimpleNamespace

import pytest


@pytest.fixture
def remote_transfer_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Enable Remote Worker model transfers for tests that request it."""
    from invokeai.app.services.config import config_default

    config = config_default.DefaultInvokeAIAppConfig(
        remote_workers_enabled=True,
        remote_worker_auto_transfer_enabled=True,
    )
    monkeypatch.setattr(config_default, "get_config", lambda: config)


@pytest.fixture
def remote_sender_transfer_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the sender's active model transfer tasks."""
    from invokeai.app.invocations.remote_worker import model_transfer_state

    monkeypatch.setattr(model_transfer_state, "_TRANSFER_TASKS", {})
    monkeypatch.setattr(model_transfer_state, "_TRANSFER_SEQUENCE", 0)


@pytest.fixture
def remote_receiver_job_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Isolate the receiver's model installation jobs."""
    from invokeai.app.invocations.remote_worker import diffusers_transfer

    monkeypatch.setattr(diffusers_transfer, "_JOBS", {})
    monkeypatch.setattr(diffusers_transfer, "_ACTIVE_HASHES", {})
    monkeypatch.setattr(diffusers_transfer, "_CANCEL_EVENTS", {})
    monkeypatch.setattr(diffusers_transfer, "_NEXT_JOB_ID", 0)


@pytest.fixture
def remote_scheduler_services(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """Isolate scheduler state and stop worker pools during teardown."""
    from unittest.mock import Mock

    from invokeai.app.invocations.remote_worker import worker_pool as pool

    monkeypatch.setattr(pool, "_SCHEDULERS", {})
    monkeypatch.setattr(pool, "_POOLS", {})
    service = SimpleNamespace(
        configuration=SimpleNamespace(multiuser=False),
        session_queue=SimpleNamespace(
            _remote_worker_stopping=False,
            get_recoverable_remote_worker_item_ids=Mock(return_value=[]),
        ),
        logger=Mock(),
    )
    yield service
    pool.stop_remote_worker_pools(service)


@pytest.fixture
def remote_scheduler_wait_idle() -> Callable[[SimpleNamespace], None]:
    """Wait for the real scheduler to retire its idle state."""
    import time

    from invokeai.app.invocations.remote_worker import worker_pool as pool

    def wait_idle(service: SimpleNamespace) -> None:
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with pool._POOL_LOCK:
                if id(service.session_queue) not in pool._SCHEDULERS:
                    return
            time.sleep(0.005)
        pytest.fail("scheduler failed to become idle")

    return wait_idle
