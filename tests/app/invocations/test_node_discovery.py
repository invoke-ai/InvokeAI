"""Every node module on disk must actually have been imported, and importing them all must stay cheap and quiet.

The walker itself is exercised against a synthetic tree in
`tests/backend/util/test_module_discovery.py`. What is left to check here is that this package's
real layout agrees with it — the realistic mistake being a new architecture folder that never got an
`__init__.py`, which is not a package and therefore contributes no nodes at all.

Calling `load_all_modules()` here rather than reading a module-level dict is the point of the
split: the package body must stay cheap so that `import invokeai.invocation_api` -- the first
import in the node-pack guide -- does not pull in this tree and close an import cycle.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

from invokeai.app.invocations import load_all_modules
from invokeai.app.invocations._legacy_module_compatibility import LEGACY_MODULE_MAP

PACKAGE = "invokeai.app.invocations"
REMOTE_RUNTIME_MODULES = {
    f"{PACKAGE}.remote_worker.{name}"
    for name in (
        "credential_vault",
        "diffusers_transfer",
        "model_transfer",
        "model_transfer_state",
        "remote_client",
        "remote_media",
        "worker_pool",
    )
}


def test_every_node_module_on_disk_was_imported() -> None:
    root = Path(__file__).parents[3] / "invokeai" / "app" / "invocations"
    on_disk = {
        f"{PACKAGE}." + p.relative_to(root).with_suffix("").as_posix().replace("/", ".")
        for p in root.rglob("*.py")
        if not any(part.startswith("_") for part in p.relative_to(root).parts)
    }
    assert on_disk - set(LEGACY_MODULE_MAP) - REMOTE_RUNTIME_MODULES == set(load_all_modules()), (
        "walker and filesystem disagree"
    )
    # Exclusions are implementation modules, not a way to omit registered nodes.
    for name in REMOTE_RUNTIME_MODULES:
        source = root / (name.removeprefix(PACKAGE + ".").replace(".", "/") + ".py")
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef):
                for decorator in node.decorator_list:
                    target = decorator.func if isinstance(decorator, ast.Call) else decorator
                    assert not (isinstance(target, ast.Name) and target.id in {"invocation", "invocation_output"}), (
                        f"Excluded module registers a node: {name}"
                    )
                    assert not (
                        isinstance(target, ast.Attribute) and target.attr in {"invocation", "invocation_output"}
                    ), f"Excluded module registers a node: {name}"


@pytest.fixture(scope="module")
def fresh_load() -> subprocess.CompletedProcess[str]:
    """Load every node module in a fresh interpreter, once for all tests here: a cold start costs about ten seconds."""
    program = (
        "import sys\n"
        "from invokeai.app.invocations import load_all_modules\n"
        "load_all_modules()\n"
        "loaded = sorted(m for m in sys.modules if m.startswith('transformers.models.qwen3_5'))\n"
        "assert not loaded, loaded\n"
        "print('OK')\n"
    )
    return subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=300)


@pytest.mark.platform_independent
def test_loading_every_node_module_leaves_transformers_qwen3_5_unloaded(
    fresh_load: subprocess.CompletedProcess[str],
) -> None:
    """Every app start loads every node module, so their module-level imports run at boot.

    transformers' Qwen3.5 modeling costs about 0.25 s there, and it imports the `causal_conv1d` and `fla` kernels
    whenever they are installed: a wheel built against another torch would stop the server from starting. Nodes that
    run Qwen3.5 (Anima's and MOSS-Image's prompt nodes) import it when they run. Indirect imports count as well:
    diffusers' FLUX.3 prompt-upsampler module loads it, which is why FLUX.3's layout code ports the box helpers it
    needs. A fresh interpreter, because this one has imported far more.
    """
    assert fresh_load.returncode == 0, f"stderr:\n{fresh_load.stderr[-3000:]}"
    assert "OK" in fresh_load.stdout


@pytest.mark.platform_independent
def test_loading_every_node_module_logs_no_default_factory_warning(
    fresh_load: subprocess.CompletedProcess[str],
) -> None:
    """`InputField` warns about `default_factory` while the class body runs, so a core node passing one warns at every
    app start. Only the log shows it: `InputField` turns the factory into a plain default, so the node's field and
    schema come out the same. A fresh interpreter, because this one has imported the node modules already.
    """
    assert '"default_factory" is not supported' not in fresh_load.stderr


@pytest.mark.platform_independent
def test_disabled_remote_runtime_is_not_required_by_native_api(tmp_path: Path) -> None:
    """Cold API import, schema generation and native enqueue must survive an unavailable remote implementation."""
    program = f"""
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

blocked = {sorted(REMOTE_RUNTIME_MODULES)!r}
attempted = []

class BlockRemoteRuntime:
    def find_spec(self, fullname, path=None, target=None):
        if fullname in blocked:
            attempted.append(fullname)
            raise ImportError("Remote runtime unavailable: " + fullname)
        return None

sys.meta_path.insert(0, BlockRemoteRuntime())
from fastapi.testclient import TestClient
from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.api_app import app
from invokeai.app.invocations.baseinvocation import InvocationRegistry
from invokeai.app.invocations.remote_worker.errors import RemoteInvokeError, RemoteWorkerConfigurationError
from invokeai.app.services.config.config_default import get_config
from invokeai.app.services.session_queue.session_queue_common import Batch, EnqueueBatchResult
from invokeai.app.services.shared.graph import Graph

config = get_config()
assert not config.remote_workers_enabled
assert not config.multiuser
invoker = MagicMock()
invoker.services.configuration = config
invoker.services.image_moves.is_maintenance_active.return_value = False
ApiDependencies.invoker = invoker
client = TestClient(app)
try:
    schemas = app.openapi()["components"]["schemas"]
    assert "AAARemoteWorkerDispatchInvocation" in schemas
    assert "RemoteWorkerDispatchOutput" in schemas
    assert "/api/v1/remote_workers/settings" in app.openapi()["paths"]
    assert InvocationRegistry.get_invocation_for_type("irw_builtin_remote_worker_dispatch") is not None
    assert InvocationRegistry.get_output_for_type("irw_builtin_remote_worker_dispatch_output") is not None

    # Persisted dispatch graphs remain readable, but a disabled Distributed helper is a no-op
    # and a Remote Only helper must never execute locally.
    graph = Graph.model_validate({{"nodes": {{"dispatch": {{"id": "dispatch", "type": "irw_builtin_remote_worker_dispatch"}}}}}})
    dispatch = graph.nodes["dispatch"]
    context = SimpleNamespace(_services=invoker.services)
    assert dispatch.invoke(context).started is False
    remote_only = dispatch.model_copy(update={{"dispatch_mode": "Remote Only"}})
    try:
        remote_only.invoke(context)
    except RemoteInvokeError:
        pass
    else:
        raise AssertionError("Remote Only helper ran locally")

    batch = Batch(graph=Graph())
    enqueue = AsyncMock(return_value=EnqueueBatchResult(
        queue_id="default", enqueued=1, requested=1, batch=batch, priority=0, item_ids=[1],
    ))
    invoker.services.session_queue.enqueue_batch = enqueue
    response = client.post("/api/v1/queue/default/enqueue_batch", json={{"batch": batch.model_dump(mode="json"), "prepend": False}})
    assert response.status_code == 200, response.text
    assert response.json()["item_ids"] == [1]
    enqueue.assert_awaited_once()
    enqueue.side_effect = RemoteWorkerConfigurationError("Invalid remote configuration")
    response = client.post("/api/v1/queue/default/enqueue_batch", json={{"batch": batch.model_dump(mode="json"), "prepend": False}})
    assert response.status_code == 400, response.text
    response = client.get("/api/v1/remote_workers/settings")
    assert response.status_code == 403, response.text
    assert response.json()["detail"]["code"] == "remote_workers_disabled"
finally:
    client.close()
assert not attempted, attempted
assert not set(blocked).intersection(sys.modules)
print("OK")
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        env={
            **os.environ,
            "INVOKEAI_ROOT": str(tmp_path),
            "INVOKEAI_MULTIUSER": "false",
            "INVOKEAI_REMOTE_WORKERS_ENABLED": "false",
        },
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout[-3000:]}\nstderr:\n{result.stderr[-3000:]}"
    assert "OK" in result.stdout
