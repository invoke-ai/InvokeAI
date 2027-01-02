"""Keep account-specific dispatch settings out of portable media provenance."""

import json
import re
from typing import Any

from invokeai.app.invocations.remote_worker.early_dispatch import (
    AUTOMATIC_REMOTE_WORKER_NODE_TYPE,
    strip_automatic_remote_worker_nodes,
)

# JSON may escape any ASCII character in the dispatch type. Recognize that exact
# marker without parsing unrelated native JSON containing Unicode escapes.
_ESCAPED_DISPATCH_TYPE = re.compile(
    "".join(rf"(?:{re.escape(char)}|\\u(?i:{ord(char):04x}))" for char in AUTOMATIC_REMOTE_WORKER_NODE_TYPE)
)


def _object(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _strip_workflow_helpers(workflow: dict[str, Any]) -> bool:
    """Remove hidden helper nodes and their editor references from a workflow copy."""
    nodes = workflow.get("nodes")
    if not isinstance(nodes, list):
        return False
    helpers = [
        node
        for node in nodes
        if isinstance(node, dict)
        and (
            node.get("type") == AUTOMATIC_REMOTE_WORKER_NODE_TYPE
            or (
                node.get("type") == "invocation"
                and _object(node.get("data")).get("type") == AUTOMATIC_REMOTE_WORKER_NODE_TYPE
            )
        )
    ]
    if not helpers:
        return False
    removed = {str(node.get("id")) for node in helpers}
    workflow["nodes"] = [node for node in nodes if node not in helpers]
    if isinstance(workflow.get("edges"), list):
        workflow["edges"] = [
            edge
            for edge in workflow["edges"]
            if str(_object(edge).get("source")) not in removed and str(_object(edge).get("target")) not in removed
        ]
    if isinstance(workflow.get("exposedFields"), list):
        workflow["exposedFields"] = [
            field for field in workflow["exposedFields"] if str(_object(field).get("nodeId")) not in removed
        ]
    elements = _object(workflow.get("form")).get("elements")
    if isinstance(elements, dict):
        fields = set()
        for element_id, element in elements.items():
            element = _object(element)
            identifier = _object(_object(element.get("data")).get("fieldIdentifier"))
            if element.get("type") == "node-field" and str(identifier.get("nodeId")) in removed:
                fields.add(element_id)
        for element_id in fields:
            del elements[element_id]
        for element in elements.values():
            data = _object(_object(element).get("data"))
            children = data.get("children")
            if isinstance(children, list):
                data["children"] = [child for child in children if str(child) not in fields]
    return True


def portable_media_provenance(value: str | None) -> str | None:
    """Strip only structured Remote Worker helpers, preserving ordinary provenance verbatim.

    Media creation receives serialized copies, not the execution snapshot used by
    dispatch/restart. Both locally generated and imported media use this boundary.
    A malformed payload that advertises the internal helper is not safe to publish.
    """
    if value is None or (
        AUTOMATIC_REMOTE_WORKER_NODE_TYPE not in value
        and ("\\u" not in value or _ESCAPED_DISPATCH_TYPE.search(value) is None)
    ):
        return value
    try:
        payload = json.loads(value)
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return value
    changed = strip_automatic_remote_worker_nodes(payload) or _strip_workflow_helpers(payload)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) if changed else value
