"""Portable metadata must not retain per-account Remote Worker dispatch settings."""

import json

import pytest

from invokeai.app.invocations.remote_worker.early_dispatch import AUTOMATIC_REMOTE_WORKER_NODE_TYPE
from invokeai.app.util.remote_worker_privacy import portable_media_provenance


def test_portable_graph_removes_helper_and_only_incident_edges():
    helper = {"id": "helper", "type": AUTOMATIC_REMOTE_WORKER_NODE_TYPE, "remote_url": "http://private.test"}
    other = {"id": "ordinary", "type": "example", "remote_url": "user-authored value"}
    keep = {"source": {"node_id": "ordinary"}, "destination": {"node_id": "next"}}
    drop = {"source": {"node_id": "helper"}, "destination": {"node_id": "ordinary"}}
    original = {"nodes": {"helper": helper, "ordinary": other, "next": {"id": "next"}}, "edges": [keep, drop]}
    serialized = json.dumps(original)
    cleaned = json.loads(portable_media_provenance(serialized))
    assert cleaned == {"nodes": {"ordinary": other, "next": {"id": "next"}}, "edges": [keep]}
    assert json.loads(serialized) == original


def test_portable_editor_workflow_removes_private_helper_references():
    helper = {
        "id": "helper",
        "type": "invocation",
        "data": {"type": AUTOMATIC_REMOTE_WORKER_NODE_TYPE, "inputs": {"remote_url": {"value": "http://private.test"}}},
    }
    ordinary = {"id": "ordinary", "type": "invocation", "data": {"type": "ordinary"}}
    private_field = {"nodeId": "helper", "fieldName": "remote_url"}
    public_field = {"nodeId": "ordinary", "fieldName": "prompt"}
    root = {"type": "container", "data": {"children": ["private", "public"]}}
    private = {"type": "node-field", "data": {"fieldIdentifier": private_field, "settings": {"secret": "private"}}}
    public = {"type": "node-field", "data": {"fieldIdentifier": public_field}}
    workflow = {
        "nodes": [helper, ordinary],
        "edges": [{"source": "helper", "target": "ordinary"}],
        "exposedFields": [private_field, public_field],
        "form": {"rootElementId": "root", "elements": {"root": root, "private": private, "public": public}},
        "notes": "preserve author notes",
    }
    cleaned = json.loads(portable_media_provenance(json.dumps(workflow)))
    assert cleaned["nodes"] == [ordinary]
    assert cleaned["edges"] == []
    assert cleaned["exposedFields"] == [public_field]
    assert cleaned["form"]["elements"] == {
        "root": {"type": "container", "data": {"children": ["public"]}},
        "public": public,
    }
    assert cleaned["notes"] == workflow["notes"]


@pytest.mark.parametrize(
    "value",
    [None, ' {"nodes": {}, "edges": []} ', "legacy non-json", '{"prompt": "irw_builtin_remote_worker_dispatch"}'],
)
def test_ordinary_provenance_is_preserved_verbatim(value):
    assert portable_media_provenance(value) == value


def test_malformed_provenance_with_internal_helper_is_not_published():
    assert portable_media_provenance('{"nodes": {"helper": {"type": "irw_builtin_remote_worker_dispatch"') is None


def test_ordinary_unicode_provenance_does_not_need_json_parsing(monkeypatch):
    raw = r'{ "nodes": {}, "edges": [], "notes": "\u2603 \u0061" }'
    with monkeypatch.context() as patch:
        patch.setattr(json, "loads", lambda *args, **kwargs: pytest.fail("ordinary provenance parsed"))
        assert portable_media_provenance(raw) == raw


@pytest.mark.parametrize("fully_escaped", [False, True])
def test_escaped_dispatch_type_is_removed_and_malformed_provenance_is_refused(fully_escaped):
    marker = AUTOMATIC_REMOTE_WORKER_NODE_TYPE
    escaped = "".join(f"\\u{ord(char):04X}" for char in marker) if fully_escaped else r"\u0069" + marker[1:]
    raw = '{"nodes":{"helper":{"type":"' + escaped + '","remote_url":"http://private.test"}},"edges":[]}'
    assert json.loads(portable_media_provenance(raw)) == {"nodes": {}, "edges": []}
    assert portable_media_provenance(raw[:-1]) is None
