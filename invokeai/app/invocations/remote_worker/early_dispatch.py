from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

AUTOMATIC_REMOTE_WORKER_NODE_ID = "__irw_remote_worker_dispatch__"
AUTOMATIC_REMOTE_WORKER_NODE_TYPE = "irw_builtin_remote_worker_dispatch"


def invocation_type(node: Any) -> str:
    if isinstance(node, dict):
        return str(node.get("type") or "")
    get_type = getattr(node, "get_type", None)
    if callable(get_type):
        try:
            return str(get_type())
        except Exception:
            pass
    return str(getattr(node, "type", "") or "")


def find_automatic_remote_dispatch(graph: Any) -> Any | None:
    """Recognize persisted dispatch graphs without importing the worker runtime."""
    nodes = graph.nodes
    if not isinstance(nodes, dict):
        return None
    direct = nodes.get(AUTOMATIC_REMOTE_WORKER_NODE_ID)
    if direct is not None and invocation_type(direct) == AUTOMATIC_REMOTE_WORKER_NODE_TYPE:
        return direct
    return next((node for node in nodes.values() if invocation_type(node) == AUTOMATIC_REMOTE_WORKER_NODE_TYPE), None)


def iter_queued_remote_only_items(queue: Any, user_id: str, item_ids: Iterable[int]) -> Iterator[Any]:
    """Recognize outstanding Remote Only roots without loading the worker runtime."""
    from invokeai.app.services.session_queue.session_queue_common import SessionQueueItemNotFoundError

    for item_id in item_ids:
        try:
            item = queue.get_queue_item(item_id)
        except SessionQueueItemNotFoundError:
            continue
        if item.user_id != user_id or item.status not in {"pending", "waiting"}:
            continue
        if getattr(item.session, "waiting_workflow_call", None) is not None:
            continue
        try:
            helper = find_automatic_remote_dispatch(item.session.graph)
        except Exception:
            continue
        mode = helper.get("dispatch_mode") if isinstance(helper, dict) else getattr(helper, "dispatch_mode", None)
        if mode == "Remote Only":
            yield item


def strip_automatic_remote_worker_nodes(graph: dict[str, Any]) -> bool:
    """Remove internal dispatch settings and incident edges from a serialized graph copy."""
    nodes = graph.get("nodes")
    if not isinstance(nodes, dict):
        return False
    removed = {
        node_id
        for node_id, node in nodes.items()
        if isinstance(node, dict) and node.get("type") == AUTOMATIC_REMOTE_WORKER_NODE_TYPE
    }
    if not removed:
        return False
    for node_id in removed:
        del nodes[node_id]
    edges = graph.get("edges")
    if isinstance(edges, list):
        kept_edges = []
        for edge in edges:
            if not isinstance(edge, dict):
                kept_edges.append(edge)
                continue
            source = edge.get("source") if isinstance(edge.get("source"), dict) else {}
            destination = edge.get("destination") if isinstance(edge.get("destination"), dict) else {}
            if str(source.get("node_id")) in removed or str(destination.get("node_id")) in removed:
                continue
            kept_edges.append(edge)
        graph["edges"] = kept_edges
    return True


def schedule_automatic_remote_dispatches(*, batch: Any, item_ids: list[int], services: Any) -> bool:
    """Start the backend worker pool for an automatic Remote Workers batch."""
    if find_automatic_remote_dispatch(batch.graph) is None:
        return False

    from invokeai.app.invocations.remote_worker.worker_pool import schedule_remote_worker_pools

    schedule_remote_worker_pools(item_ids, services)
    return True
