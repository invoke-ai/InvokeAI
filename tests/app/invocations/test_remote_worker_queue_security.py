from types import SimpleNamespace

import pytest

from invokeai.app.invocations.remote_worker import worker_pool as pool
from invokeai.app.util.remote_worker_security import WorkerDestinationPolicy

APPROVED = "http://192.168.1.100:9090/Invoke"
DENIED = "http://192.168.1.101:9090"


@pytest.fixture(autouse=True)
def destination_policy(monkeypatch):
    policy = WorkerDestinationPolicy([APPROVED], {})
    monkeypatch.setattr(pool, "_destination_policy", lambda: policy)


def _helper(mode, primary=APPROVED, additional=""):
    return SimpleNamespace(
        type=pool._AUTOMATIC_NODE_TYPE,
        dispatch_mode=mode,
        remote_url=primary,
        additional_remote_urls=additional,
    )


def _batch(helper, *, edges=(), data=()):
    nodes = {"helper": helper}
    graph = SimpleNamespace(nodes=nodes, edges=edges, get_node=nodes.__getitem__)
    return SimpleNamespace(graph=graph, data=data)


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_approved_batch_admitted(mode):
    pool.validate_remote_worker_batch(_batch(_helper(mode)))


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
@pytest.mark.parametrize(
    "primary,additional", [(DENIED, ""), (APPROVED, DENIED), (APPROVED.lower(), ""), (APPROVED + "//", "")]
)
def test_unapproved_batch_rejected(mode, primary, additional):
    with pytest.raises(pool.RemoteWorkerConfigurationError):
        pool.validate_remote_worker_batch(_batch(_helper(mode, primary, additional)))


def test_empty_distributed_remains_local():
    pool.validate_remote_worker_batch(_batch(_helper("Distributed", "")))


def test_empty_remote_only_rejected():
    with pytest.raises(pool.RemoteWorkerConfigurationError, match="at least one"):
        pool.validate_remote_worker_batch(_batch(_helper("Remote Only", "")))


def test_batch_parameter_cannot_change_helper():
    batch = _batch(_helper("Distributed"), data=[[SimpleNamespace(node_path="helper")]])
    with pytest.raises(pool.RemoteWorkerConfigurationError, match="Batch parameters"):
        pool.validate_remote_worker_batch(batch)


def test_graph_edge_cannot_change_helper():
    edge = SimpleNamespace(destination=SimpleNamespace(node_id="helper", field="remote_url"))
    with pytest.raises(pool.RemoteWorkerConfigurationError, match="Graph inputs"):
        pool.validate_remote_worker_batch(_batch(_helper("Distributed"), edges=[edge]))


def test_duplicate_helpers_rejected():
    batch = _batch(_helper("Distributed"))
    batch.graph.nodes["other"] = _helper("Remote Only")
    with pytest.raises(pool.RemoteWorkerConfigurationError, match="Only one"):
        pool.validate_remote_worker_batch(batch)


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_revoked_worker_filtered_without_changing_mode(mode):
    item = SimpleNamespace(session=SimpleNamespace(graph=_batch(_helper(mode, DENIED)).graph))
    settings = pool._settings_for_queue_item(item)
    assert settings is not None
    assert settings.mode == mode
    assert settings.workers == ()


def test_persisted_job_retains_only_approved_workers():
    item = SimpleNamespace(session=SimpleNamespace(graph=_batch(_helper("Remote Only", DENIED, APPROVED)).graph))
    settings = pool._settings_for_queue_item(item)
    assert settings is not None
    assert [worker.url for worker in settings.workers] == [APPROVED]
    assert settings.workers[0].slot == 2


def test_worker_identity_preserves_base_path_case():
    urls = pool._split_urls("http://WORKER/Invoke", "http://worker:80/Invoke/,http://worker/invoke")
    assert len(urls) == 2
    assert pool._worker_key(urls[0]) != pool._worker_key(urls[1])
    assert pool._worker_key(urls[0]) == pool._worker_key("http://worker:80/Invoke/")


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_trusted_lan_queue_admission_without_allowlist(monkeypatch, mode):
    monkeypatch.setattr(pool, "_destination_policy", lambda: WorkerDestinationPolicy([], {}, mode="trusted_lan"))
    pool.validate_remote_worker_batch(_batch(_helper(mode, DENIED)))
    with pytest.raises(pool.RemoteWorkerConfigurationError):
        pool.validate_remote_worker_batch(_batch(_helper(mode, "http://8.8.8.8:9090")))


@pytest.mark.parametrize("mode", ["Distributed", "Remote Only"])
def test_graph_transfer_host_requires_admin_approval(monkeypatch, mode):
    from invokeai.app.services.config import config_default
    from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig

    config = DefaultInvokeAIAppConfig()
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    helper = _helper(mode)
    helper.model_transfer_host = "192.168.1.200"
    with pytest.raises(pool.RemoteWorkerConfigurationError, match="not authorized"):
        pool.validate_remote_worker_batch(_batch(helper))
    config.remote_worker_model_transfer_host = "192.168.1.200"
    pool.validate_remote_worker_batch(_batch(helper))
