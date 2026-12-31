"""The session runner scopes the shared invocation cache to each queue item's owner in multiuser mode."""

import pytest

from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache
from invokeai.invocation_api import BaseModelType, InputField, ModelIdentifierField, ModelType, invocation
from tests.app.services.workflow_call_test_utils import _build_queue_item, _build_workflow_runner
from tests.test_invocation_cache_memory import CACHE_SCOPE_NODE_CLASSES, CacheScopeRecorderInvocation


# Node classes cover the default cache path and overrides that reach the cache through the dispatch
# services argument or through context._services, so run_node must scope both.
@pytest.mark.parametrize("node_class", CACHE_SCOPE_NODE_CLASSES)
@pytest.mark.parametrize("multiuser,expected_calls", [(True, ["alice", "bob"]), (False, ["alice"])])
def test_runner_scopes_cache_entries_to_the_queue_owner_only_in_multiuser(
    monkeypatch: pytest.MonkeyPatch,
    multiuser: bool,
    expected_calls: list[str],
    node_class: type[CacheScopeRecorderInvocation],
) -> None:
    runner, events, _ = _build_workflow_runner(monkeypatch)
    services = runner._services
    services.configuration.node_cache_size = 5
    services.configuration.multiuser = multiuser
    services.invocation_cache = MemoryInvocationCache(max_cache_size=5)
    CacheScopeRecorderInvocation.calls.clear()

    outputs = []
    for user_id in ("alice", "bob"):
        invocation = node_class(id=f"node-{user_id}", prompt="p")
        queue_item = _build_queue_item(invocation)
        queue_item.user_id = user_id
        runner.run_node(invocation=invocation, queue_item=queue_item)
        outputs.append(events.completed[-1][2].prompt)

    assert events.errors == []
    assert CacheScopeRecorderInvocation.calls == expected_calls
    # Single-user mode keeps sharing: bob's run is served alice's cached output.
    assert outputs == [f"p for {user}" for user in (["alice", "bob"] if multiuser else ["alice", "alice"])]


@invocation("test_global_revision_paid_node", version="1.0.0")
class GlobalRevisionPaidInvocation(CacheScopeRecorderInvocation):
    wait_for_cache_revision = True
    model: ModelIdentifierField = InputField(description="Provider model")


@invocation("test_model_revision_paid_node", version="1.0.0")
class ModelRevisionPaidInvocation(GlobalRevisionPaidInvocation):
    def cache_revision_model_key(self) -> str | None:
        return self.model.key


@pytest.mark.parametrize(
    ("node_class", "calls_after_unrelated_edit"),
    [(GlobalRevisionPaidInvocation, 4), (ModelRevisionPaidInvocation, 2)],
    ids=["global-default", "model-opt-in"],
)
def test_paid_node_pack_cache_reuses_results_per_user_and_model_revision(
    monkeypatch: pytest.MonkeyPatch,
    node_class: type[GlobalRevisionPaidInvocation],
    calls_after_unrelated_edit: int,
) -> None:
    # Keep the real context builder so paid dispatch can use its cancellation check.
    with monkeypatch.context() as runner_patch:
        runner, events, _ = _build_workflow_runner(runner_patch)
    services = runner._services
    services.configuration.node_cache_size = 8
    services.configuration.multiuser = True
    cache = services.invocation_cache = MemoryInvocationCache(max_cache_size=8)
    calls = CacheScopeRecorderInvocation.calls
    calls.clear()
    model = ModelIdentifierField(
        key="provider-model",
        hash="hash",
        name="Provider model",
        base=BaseModelType.External,
        type=ModelType.ExternalImageGenerator,
    )

    def run(user_id: str) -> None:
        invocation = node_class(id=f"node-{user_id}", prompt="p", model=model)
        queue_item = _build_queue_item(invocation)
        queue_item.user_id = user_id
        runner.run_node(invocation=invocation, queue_item=queue_item)
        assert events.errors == []
        assert events.completed[-1][1] is queue_item
        assert events.completed[-1][2].prompt == f"p for {user_id}"

    run("alice")
    run("bob")
    run("alice")
    assert calls == ["alice", "bob"]

    cache.begin_update(model_key="unrelated-model")
    cache.end_update(changed=True, model_key="unrelated-model")
    run("alice")
    run("bob")
    assert len(calls) == calls_after_unrelated_edit

    cache.begin_update(model_key=model.key)
    cache.end_update(changed=True, model_key=model.key)
    run("alice")
    run("bob")
    run("bob")
    assert calls[calls_after_unrelated_edit:] == ["alice", "bob"]
