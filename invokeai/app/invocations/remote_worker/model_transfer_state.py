from __future__ import annotations

import threading
from dataclasses import dataclass, field

from invokeai.app.util.remote_worker_security import canonical_worker_url


@dataclass(frozen=True)
class ModelTransferNotification:
    queue_id: str
    user_id: str
    item_id: int
    claim_sequence: int
    attempt_id: str


@dataclass
class ModelTransferTask:
    remote_url: str
    model_hash: str
    cancel_requested: threading.Event = field(default_factory=threading.Event)
    shared_lock: threading.Lock = field(default_factory=threading.Lock)
    notification: ModelTransferNotification | None = None


_LOCK = threading.Lock()
_TRANSFER_TASKS: dict[int, ModelTransferTask] = {}
_TRANSFER_SEQUENCE = 0


def register_model_transfer(remote_url: str, model_hash: str) -> tuple[int, ModelTransferTask]:
    """Register one generation participating in a possibly shared worker-side model install."""
    global _TRANSFER_SEQUENCE
    remote_url = canonical_worker_url(remote_url)
    task = ModelTransferTask(remote_url=remote_url, model_hash=model_hash)

    with _LOCK:
        task.shared_lock = next(
            (
                active.shared_lock
                for active in _TRANSFER_TASKS.values()
                if active.remote_url == remote_url and active.model_hash == model_hash
            ),
            task.shared_lock,
        )
        _TRANSFER_SEQUENCE += 1
        transfer_id = _TRANSFER_SEQUENCE
        _TRANSFER_TASKS[transfer_id] = task

    return transfer_id, task


def set_model_transfer_notification(transfer_id: int, notification: ModelTransferNotification | None) -> None:
    with _LOCK:
        task = _TRANSFER_TASKS.get(transfer_id)
        if task is not None:
            task.notification = notification


def get_active_model_transfer_attempt(queue_id: str, user_id: str, item_id: int, claim_sequence: int) -> str | None:
    """Return the live logical attempt for this exact queue claim, never a shared install's identity."""
    with _LOCK:
        attempts = [
            notification.attempt_id
            for task in _TRANSFER_TASKS.values()
            if not task.cancel_requested.is_set()
            and (notification := task.notification) is not None
            and notification.queue_id == queue_id
            and notification.user_id == user_id
            and notification.item_id == item_id
            and notification.claim_sequence == claim_sequence
        ]
        return attempts[0] if len(attempts) == 1 else None


def unregister_model_transfer(transfer_id: int) -> None:
    with _LOCK:
        _TRANSFER_TASKS.pop(transfer_id, None)


def another_generation_needs_model(task: ModelTransferTask) -> bool:
    """Preserve a shared install while another live generation still requires it."""
    with _LOCK:
        return any(
            other is not task
            and not other.cancel_requested.is_set()
            and other.remote_url == task.remote_url
            and other.model_hash == task.model_hash
            for other in _TRANSFER_TASKS.values()
        )
