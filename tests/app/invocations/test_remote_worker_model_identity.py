"""The model registry, not submitted graph fields, identifies transferable models."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from invokeai.app.invocations.remote_worker.model_transfer import (
    ModelTransferError,
    enrich_model_identifier_hashes,
    resolve_local_model_file,
)


@pytest.fixture
def local_model(tmp_path):
    path = tmp_path / "registered.safetensors"
    path.write_bytes(b"registered model")
    record = SimpleNamespace(path=path.name, name="Registered model", hash="sha256:registered")
    store = SimpleNamespace(get_model=Mock(return_value=record))
    services = SimpleNamespace(
        configuration=SimpleNamespace(models_path=tmp_path), model_manager=SimpleNamespace(store=store)
    )
    identifier = {"key": "local-key", "name": "Graph model", "base": "sdxl", "type": "main"}
    return services, record, identifier, path


@pytest.mark.parametrize("supplied", [None, "", "sha256:registered"])
def test_transfer_resolves_registered_identity(local_model, supplied):
    services, record, identifier, path = local_model
    if supplied is not None:
        identifier["hash"] = supplied
    identifier["path"] = "untrusted.safetensors"
    model = resolve_local_model_file(services, identifier)
    assert model.path == path.resolve()
    assert model.name == record.name
    assert model.hash == record.hash


def test_transfer_rejects_conflicting_hash(local_model):
    services, _, identifier, _ = local_model
    identifier["hash"] = "sha256:other"
    with pytest.raises(ModelTransferError, match="does not match the registered local model"):
        resolve_local_model_file(services, identifier)


def test_submitted_hash_cannot_replace_missing_recorded_hash(local_model):
    services, record, identifier, _ = local_model
    record.hash = ""
    identifier["hash"] = "sha256:other"
    with pytest.raises(ModelTransferError, match="no recorded model hash"):
        resolve_local_model_file(services, identifier)


def test_graph_enrichment_fills_legacy_hash_and_preserves_matching_hash(local_model):
    services, record, identifier, _ = local_model
    matching = {**identifier, "hash": record.hash}
    graph = {"nodes": {"node": {"models": [identifier, matching]}}}
    assert enrich_model_identifier_hashes(graph, services) == 1
    assert identifier["hash"] == matching["hash"] == record.hash
    assert enrich_model_identifier_hashes(graph, services) == 0


def test_graph_enrichment_rejects_conflicting_hash_even_after_matching_reference(local_model):
    services, record, identifier, _ = local_model
    matching = {**identifier, "hash": record.hash}
    conflicting = {**identifier, "hash": "sha256:other"}
    graph = {"nodes": {"node": {"models": [matching, conflicting]}}}
    with pytest.raises(ModelTransferError, match="does not match the registered local model"):
        enrich_model_identifier_hashes(graph, services)


def test_unavailable_record_is_not_authority_for_transfer(local_model):
    services, _, identifier, _ = local_model
    services.model_manager.store.get_model.side_effect = KeyError("missing")
    graph = {"nodes": {"node": {"model": identifier}}}
    assert enrich_model_identifier_hashes(graph, services) == 0
    assert "hash" not in identifier
    with pytest.raises(ModelTransferError, match="Could not read local model record"):
        resolve_local_model_file(services, identifier)
