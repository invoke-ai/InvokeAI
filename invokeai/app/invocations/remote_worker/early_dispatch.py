from __future__ import annotations

from typing import Any

AUTOMATIC_REMOTE_WORKER_NODE_ID = "__irw_remote_worker_dispatch__"
AUTOMATIC_REMOTE_WORKER_NODE_TYPE = "irw_builtin_remote_worker_dispatch"


def schedule_automatic_remote_dispatches(*, batch: Any, item_ids: list[int], services: Any) -> bool:
    """Start the backend worker pool for an automatic Remote Workers batch."""
    if not any(node.get_type() == AUTOMATIC_REMOTE_WORKER_NODE_TYPE for node in batch.graph.nodes.values()):
        return False

    from invokeai.app.invocations.remote_worker.worker_pool import schedule_remote_worker_pools

    schedule_remote_worker_pools(item_ids, services)
    return True
