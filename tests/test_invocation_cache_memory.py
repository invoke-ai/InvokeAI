# pyright: reportPrivateUsage=false
from contextlib import suppress
from threading import Event, Thread
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import pytest

from invokeai.app.invocations.baseinvocation import BaseInvocation, invocation, services_for_queue_user
from invokeai.app.invocations.fields import ImageField, InputField
from invokeai.app.invocations.primitives import ImageOutput
from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache
from invokeai.app.services.shared.invocation_context import InvocationContext
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
from tests.test_nodes import PromptTestInvocation, PromptTestInvocationOutput


def test_invocation_cache_memory_max_cache_size():
    cache = MemoryInvocationCache()
    assert cache._max_cache_size == 0
    output_1 = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)
    cache.save(1, output_1)
    assert cache.get(1) is None
    assert cache._hits == 0
    assert cache._misses == 0  # TODO: when cache size is zero, should we consider it a miss?
    assert len(cache._cache) == 0


def test_invocation_cache_memory_creates_deterministic_keys():
    hash1 = MemoryInvocationCache.create_key(PromptTestInvocation(prompt="foo"))
    hash2 = MemoryInvocationCache.create_key(PromptTestInvocation(prompt="foo"))
    hash3 = MemoryInvocationCache.create_key(PromptTestInvocation(prompt="bar"))

    assert hash1 == hash2
    assert hash1 != hash3


def test_invocation_cache_memory_adds_invocation():
    output_1 = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)
    output_2 = ImageOutput(image=ImageField(image_name="bar"), width=512, height=512)
    cache = MemoryInvocationCache(max_cache_size=5)
    cache.save(1, output_1)
    cache.save(2, output_2)
    assert cache.get(1) == output_1
    assert cache.get(2) == output_2


def test_invocation_cache_memory_tracks_hits():
    output_1 = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)
    cache = MemoryInvocationCache(max_cache_size=5)
    cache.save(1, output_1)
    cache.get(1)  # hit
    cache.get(1)  # hit
    cache.get(1)  # hit
    cache.get(2)  # miss
    cache.get(2)  # miss
    assert cache._hits == 3
    assert cache._misses == 2


def test_invocation_cache_memory_is_lru():
    output_1 = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)
    output_2 = ImageOutput(image=ImageField(image_name="bar"), width=512, height=512)
    output_3 = ImageOutput(image=ImageField(image_name="baz"), width=512, height=512)
    cache = MemoryInvocationCache(max_cache_size=2)
    cache.save(1, output_1)
    cache.save(2, output_2)
    cache.save(3, output_3)
    assert cache.get(1) is None
    assert cache.get(2) == output_2
    assert cache.get(3) == output_3
    assert len(cache._cache) == 2
    assert list(cache._cache.keys()) == [2, 3]
    cache.get(2)
    assert list(cache._cache.keys()) == [3, 2]


def test_model_revision_tracking_is_bounded_by_cached_outputs_and_active_work():
    cache = MemoryInvocationCache(max_cache_size=1)
    output = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)

    def cache_output(model_key: str) -> None:
        with cache.try_stable_revision(model_key) as revision:
            assert isinstance(revision, tuple)
            cache.save((revision, "output"), output)

    cache_output("cached")
    for index in range(20):
        key = f"deleted-{index}"
        cache.begin_update(model_key=key)
        cache.end_update(changed=True, model_key=key)
    assert set(cache._model_revisions) == {"cached"}

    with cache.try_stable_revision("active") as revision:
        cache_output("replacement")
        assert set(cache._model_revisions) == {"active", "replacement"}
        cache.clear()
        assert set(cache._model_revisions) == {"active"}
    del revision
    assert not cache._model_revisions


def test_record_update_advances_output_revision_after_stable_read_finishes():
    cache = MemoryInvocationCache()
    read_started = Event()
    release_read = Event()
    update_started = Event()
    update_finished = Event()

    def read_output() -> None:
        with cache.stable_revision() as revision:
            assert revision == 0
            read_started.set()
            assert release_read.wait(2)

    def update_record() -> None:
        update_started.set()
        cache.begin_update()
        cache.end_update(changed=True)
        update_finished.set()

    reader = Thread(target=read_output)
    writer = Thread(target=update_record)
    reader.start()
    assert read_started.wait(2)
    writer.start()
    assert update_started.wait(2)
    assert not update_finished.is_set()
    release_read.set()
    reader.join(2)
    writer.join(2)

    assert update_finished.is_set()
    with cache.stable_revision() as revision:
        assert revision == 1


def test_invocation_finishing_after_record_update_does_not_save_old_output(monkeypatch: pytest.MonkeyPatch):
    cache = MemoryInvocationCache(max_cache_size=4)
    entered = Event()
    release = Event()
    calls = 0
    original_invoke = PromptTestInvocation.invoke

    def invoke(invocation: PromptTestInvocation, context: InvocationContext) -> PromptTestInvocationOutput:
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(2)
        return original_invoke(invocation, context)

    monkeypatch.setattr(PromptTestInvocation, "invoke", invoke)
    services = SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=4),
        invocation_cache=cache,
        intermediates=SimpleNamespace(),
        logger=MagicMock(),
    )
    invocation = PromptTestInvocation(prompt="storage A")
    result: list[PromptTestInvocationOutput] = []
    worker = Thread(target=lambda: result.append(invocation.invoke_internal(SimpleNamespace(), services)))
    worker.start()
    assert entered.wait(2)

    cache.begin_update()
    cache.end_update(changed=True)
    release.set()
    worker.join(2)
    assert not worker.is_alive()
    assert result == [PromptTestInvocationOutput(prompt="storage A")]

    invocation.invoke_internal(SimpleNamespace(), services)
    invocation.invoke_internal(SimpleNamespace(), services)
    assert calls == 2


def test_media_validation_keeps_cached_hit_stable_until_hold_finishes():
    cache = MemoryInvocationCache(max_cache_size=4)
    invocation = PromptTestInvocation(prompt="cached")
    cached_output = ImageOutput(image=ImageField(image_name="cached.png"), width=512, height=512)
    cache.save(hash((0, cache.create_key(invocation))), cached_output)
    hold_started = Event()
    release_hold = Event()
    update_started = Event()
    update_finished = Event()

    def hold_cached_media(session_id: str, references) -> bool:
        assert session_id == "session"
        assert references.images == {"cached.png"}
        hold_started.set()
        assert release_hold.wait(2)
        return True

    services = SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=4),
        invocation_cache=cache,
        intermediates=SimpleNamespace(hold_cached_media=hold_cached_media),
        logger=MagicMock(),
    )
    context = SimpleNamespace(_data=SimpleNamespace(queue_item=SimpleNamespace(session_id="session")))
    result: list[object] = []
    reader = Thread(target=lambda: result.append(invocation.invoke_internal(context, services)))

    def update() -> None:
        update_started.set()
        cache.begin_update()
        cache.end_update(changed=True)
        update_finished.set()

    reader.start()
    assert hold_started.wait(2)
    writer = Thread(target=update)
    writer.start()
    assert update_started.wait(2)
    with cache._settings:
        assert cache._settings.wait_for(lambda: cache._revision.writers == 1, timeout=2)
    assert not update_finished.is_set()
    release_hold.set()
    reader.join(2)
    writer.join(2)

    assert result == [cached_output]
    assert update_finished.is_set()


def test_overlapping_record_updates_keep_output_reads_blocked_until_both_finish():
    cache = MemoryInvocationCache()
    updates_started = [Event(), Event()]
    release_updates = [Event(), Event()]
    reader_started = Event()
    reader_finished = Event()

    def update(index: int) -> None:
        cache.begin_update()
        updates_started[index].set()
        assert release_updates[index].wait(2)
        cache.end_update(changed=True)

    def read() -> None:
        with cache.stable_revision():
            reader_started.set()
        reader_finished.set()

    writers = [Thread(target=update, args=(index,)) for index in range(2)]
    for writer in writers:
        writer.start()
    assert all(event.wait(2) for event in updates_started)
    reader = Thread(target=read)
    reader.start()
    assert not reader_started.is_set()
    release_updates[0].set()
    assert not reader_started.is_set()
    release_updates[1].set()
    for writer in writers:
        writer.join(2)
    reader.join(2)

    assert reader_finished.is_set()
    with cache.stable_revision() as revision:
        assert revision == 2


def test_nested_stable_read_can_finish_while_a_writer_waits():
    cache = MemoryInvocationCache()
    outer_read_started = Event()
    nested_read_finished = Event()
    release_outer_read = Event()
    writer_started = Event()
    writer_finished = Event()

    def read() -> None:
        with cache.stable_revision() as revision:
            assert revision == 0
            outer_read_started.set()
            assert writer_started.wait(2)
            with cache.stable_revision() as nested_revision:
                assert nested_revision == revision
            nested_read_finished.set()
            assert release_outer_read.wait(2)

    def update() -> None:
        writer_started.set()
        cache.begin_update()
        cache.end_update(changed=True)
        writer_finished.set()

    reader = Thread(target=read)
    reader.start()
    assert outer_read_started.wait(2)
    writer = Thread(target=update)
    writer.start()
    with cache._settings:
        assert cache._settings.wait_for(lambda: cache._revision.writers == 1, timeout=2)
    assert nested_read_finished.wait(2)
    assert not writer_finished.is_set()
    release_outer_read.set()
    reader.join(2)
    writer.join(2)

    assert writer_finished.is_set()
    with cache.stable_revision() as revision:
        assert revision == 1


def test_try_stable_revision_fails_fast_for_other_readers_and_reenters_for_current_reader():
    cache = MemoryInvocationCache()
    writer_finished = Event()
    tried = Event()
    try_revisions: list[int | None] = []

    def update() -> None:
        cache.begin_update()
        cache.end_update(changed=True)
        writer_finished.set()

    with cache.stable_revision() as revision:
        writer = Thread(target=update)
        writer.start()
        with cache._settings:
            assert cache._settings.wait_for(lambda: cache._revision.writers == 1, timeout=2)

        def try_read() -> None:
            with cache.try_stable_revision() as try_revision:
                try_revisions.append(try_revision)
            tried.set()

        reader = Thread(target=try_read)
        reader.start()
        assert tried.wait(timeout=2)
        reader.join(timeout=2)
        assert not reader.is_alive()
        assert try_revisions == [None]

        with cache.try_stable_revision() as nested_revision:
            assert nested_revision == revision
        assert not writer_finished.is_set()

    writer.join(timeout=2)
    assert not writer.is_alive()
    assert writer_finished.is_set()
    with cache.stable_revision() as new_revision:
        assert new_revision == revision + 1


def test_invocation_cache_memory_disables_and_enables():
    output_1 = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)
    output_2 = ImageOutput(image=ImageField(image_name="bar"), width=512, height=512)
    cache = MemoryInvocationCache(max_cache_size=2)
    cache.save(1, output_1)
    cache.disable()
    assert cache.get(1) is None
    cache.save(2, output_2)
    assert cache.get(2) is None
    assert len(cache._cache) == 1
    assert cache._hits == 0
    assert cache._misses == 0
    cache.enable()
    cache.save(2, output_2)
    assert cache.get(2) is output_2
    assert len(cache._cache) == 2
    assert cache._hits == 1
    assert cache._misses == 0


def test_invocation_cache_memory_deletes_by_match():
    # The _delete_by_match method attempts to log but the logger is not set up in the test environment
    with suppress(AttributeError):
        cache = MemoryInvocationCache(max_cache_size=5)
        output_1 = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)
        output_2 = ImageOutput(image=ImageField(image_name="bar"), width=512, height=512)
        output_3 = ImageOutput(image=ImageField(image_name="baz"), width=512, height=512)
        cache.save(1, output_1)
        cache.save(2, output_2)
        cache.save(3, output_3)
        cache._delete_by_match("bar")
        assert cache.get(1) == output_1
        assert cache.get(2) is None
        assert cache.get(3) == output_3
        assert len(cache._cache) == 2
        assert list(cache._cache.keys()) == [1, 3]
        cache._delete_by_match("foo")
        assert cache.get(1) is None
        assert cache.get(2) is None
        assert cache.get(3) == output_3
        assert len(cache._cache) == 1
        assert list(cache._cache.keys()) == [3]
        cache._delete_by_match("baz")
        assert cache.get(1) is None
        assert cache.get(2) is None
        assert cache.get(3) is None
        assert len(cache._cache) == 0
        assert list(cache._cache.keys()) == []
        # shouldn't raise on empty cache
        cache._delete_by_match("foo")


def test_invocation_cache_memory_clears():
    cache = MemoryInvocationCache(max_cache_size=5)
    output_1 = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)
    output_2 = ImageOutput(image=ImageField(image_name="bar"), width=512, height=512)
    output_3 = ImageOutput(image=ImageField(image_name="baz"), width=512, height=512)
    cache.save(1, output_1)
    cache.save(2, output_2)
    cache.save(3, output_3)
    cache.get(1)
    cache.get(2)
    cache.get(3)
    cache.get("foo")  # miss
    cache.get("bar")  # miss
    cache.clear()
    assert len(cache._cache) == 0
    assert cache._hits == 0
    assert cache._misses == 0
    assert cache._misses == 0
    assert cache.get(1) is None
    assert cache.get(2) is None
    assert cache.get(3) is None


def test_invocation_cache_memory_status():
    cache = MemoryInvocationCache(max_cache_size=5)
    output_1 = ImageOutput(image=ImageField(image_name="foo"), width=512, height=512)
    output_2 = ImageOutput(image=ImageField(image_name="bar"), width=512, height=512)
    output_3 = ImageOutput(image=ImageField(image_name="baz"), width=512, height=512)
    cache.save(1, output_1)
    cache.save(2, output_2)
    cache.save(3, output_3)
    cache.get(1)
    cache.get(2)
    cache.get(3)
    cache.get("foo")  # miss
    cache.get("bar")  # miss
    status = cache.get_status()
    assert status.hits == 3
    assert status.misses == 2
    assert status.enabled
    assert status.size == 3
    assert status.max_size == 5
    cache.disable()
    status = cache.get_status()
    assert not status.enabled
    cache.enable()
    status = cache.get_status()
    assert status.enabled
    cache.clear()
    status = cache.get_status()
    assert status.size == 0
    assert status.hits == 0
    assert status.misses == 0
    assert status.enabled
    assert status.max_size == 5
    cache._max_cache_size = 0  # cache should be disabled when max_cache_size is zero
    status = cache.get_status()
    assert not status.enabled
    assert status.size == 0
    assert status.hits == 0
    assert status.misses == 0
    assert status.max_size == 0


def test_invocation_cache_memory_purges_video_outputs_on_video_deletion():
    """Regression: without the videos.on_deleted hook, a cached VideoOutput outlives the
    video's deletion — re-running an identical graph then "succeeds" with a 404 video."""
    from unittest.mock import MagicMock

    from invokeai.app.invocations.fields import VideoField
    from invokeai.app.invocations.primitives import VideoOutput

    cache = MemoryInvocationCache(max_cache_size=5)
    invoker = MagicMock()
    cache.start(invoker)
    # The video service's on_deleted must be wired to the same purge callback as images.
    invoker.services.videos.on_deleted.assert_called_once_with(cache._delete_by_match)
    invoker.services.images.on_deleted.assert_called_once_with(cache._delete_by_match)

    output = VideoOutput(
        video=VideoField(video_name="clip.mp4"), width=832, height=480, num_frames=81, fps=16.0, duration=5.0625
    )
    cache.save(1, output)
    cache._delete_by_match("clip.mp4")
    assert cache.get(1) is None
    assert len(cache._cache) == 0


@invocation("test_cache_scope_recorder", version="1.0.0", use_cache=True)
class CacheScopeRecorderInvocation(BaseInvocation):
    """Records which queueing user each real invoke() ran for."""

    prompt: str = InputField(default="")
    calls: ClassVar[list] = []

    def invoke(self, context: InvocationContext) -> PromptTestInvocationOutput:
        user_id = context._data.queue_item.user_id
        type(self).calls.append(user_id)
        return PromptTestInvocationOutput(prompt=f"{self.prompt} for {user_id}")


@invocation("test_cache_scope_custom_override", version="1.0.0", use_cache=True)
class CacheScopeCustomOverrideInvocation(CacheScopeRecorderInvocation):
    """A node pack that owns its cache logic, keying it through services.invocation_cache.create_key."""

    def invoke_internal(self, context: InvocationContext, services) -> PromptTestInvocationOutput:
        key = services.invocation_cache.create_key(self)
        cached = services.invocation_cache.get(key)
        if cached is None:
            cached = self.invoke(context)
            services.invocation_cache.save(key, cached)
        return cached


@invocation("test_cache_scope_context_services_override", version="1.0.0", use_cache=True)
class CacheScopeContextServicesOverrideInvocation(CacheScopeRecorderInvocation):
    """A node pack that owns its cache logic through context._services, ignoring the services argument."""

    def invoke_internal(self, context: InvocationContext, services) -> PromptTestInvocationOutput:
        cache = context._services.invocation_cache
        key = cache.create_key(self)
        cached = cache.get(key)
        if cached is None:
            cached = self.invoke(context)
            cache.save(key, cached)
        return cached


CACHE_SCOPE_NODE_CLASSES = [
    CacheScopeRecorderInvocation,
    CacheScopeCustomOverrideInvocation,
    CacheScopeContextServicesOverrideInvocation,
]


@pytest.mark.parametrize("node_class", CACHE_SCOPE_NODE_CLASSES)
def test_node_bypasses_cache_while_model_edit_waits_for_construction_lock(
    monkeypatch: pytest.MonkeyPatch, node_class: type[CacheScopeRecorderInvocation]
) -> None:
    services = _cache_services(multiuser=False)
    CacheScopeRecorderInvocation.calls.clear()
    calls = 0

    def record_call(invocation: CacheScopeRecorderInvocation, context: InvocationContext) -> PromptTestInvocationOutput:
        nonlocal calls
        calls += 1
        return PromptTestInvocationOutput(prompt=f"call {calls}")

    monkeypatch.setattr(CacheScopeRecorderInvocation, "invoke", record_call)
    assert _run(services, None, node_class=node_class) == "call 1"
    writer_ready = Event()
    editor_finished = Event()

    def edit_model() -> None:
        services.invocation_cache.begin_update()
        writer_ready.set()
        try:
            with MODEL_LOAD_LOCK.write_lock():
                pass
        finally:
            services.invocation_cache.end_update(changed=True)
        editor_finished.set()

    with MODEL_LOAD_LOCK.write_lock():
        editor = Thread(target=edit_model)
        editor.start()
        assert writer_ready.wait(timeout=2)
        with services.invocation_cache._settings:
            assert services.invocation_cache._settings.wait_for(
                lambda: services.invocation_cache._revision.writers == 1, timeout=2
            )

        result: list[str] = []
        node_finished = Event()

        def run_node() -> None:
            result.append(_run(services, None, node_class=node_class))
            node_finished.set()

        node = Thread(target=run_node)
        node.start()
        assert node_finished.wait(timeout=2), "node blocked behind the pending model edit"
        node.join(timeout=2)
        assert not node.is_alive()
        assert result == ["call 2"]
        assert services.invocation_cache._hits == 0
        assert services.invocation_cache._misses == 1

    editor.join(timeout=2)
    assert not editor.is_alive()
    assert editor_finished.is_set()
    assert _run(services, None, node_class=node_class) == "call 3"
    assert _run(services, None, node_class=node_class) == "call 3"
    assert calls == 3


def _cache_services(*, multiuser: bool) -> SimpleNamespace:
    return SimpleNamespace(
        configuration=SimpleNamespace(node_cache_size=5, multiuser=multiuser),
        invocation_cache=MemoryInvocationCache(max_cache_size=5),
        intermediates=MagicMock(),
        logger=MagicMock(),
    )


def _run(
    services: SimpleNamespace,
    user_id: str | None,
    session_id: str = "session",
    node_class: type[CacheScopeRecorderInvocation] = CacheScopeRecorderInvocation,
) -> str:
    """Dispatch one node the way the session processor does, for a queue item owned by `user_id`."""
    node = node_class(id=f"node-{len(node_class.calls)}", prompt="p")
    node_services = services_for_queue_user(services, user_id)  # type: ignore[arg-type]
    # Like run_node, the context carries the same per-user services as the dispatch.
    context = SimpleNamespace(
        _data=SimpleNamespace(queue_item=SimpleNamespace(user_id=user_id, session_id=session_id)),
        _services=node_services,
        _skip_invocation_cache=False,
    )
    return node.invoke_internal_with_effects(context, node_services).output.prompt  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _reset_recorder_calls():
    CacheScopeRecorderInvocation.calls.clear()


@pytest.mark.parametrize("node_class", CACHE_SCOPE_NODE_CLASSES)
def test_multiuser_cache_hits_never_cross_users(node_class: type[CacheScopeRecorderInvocation]):
    services = _cache_services(multiuser=True)

    assert _run(services, "alice", node_class=node_class) == "p for alice"
    # Bob's identical node must run invoke() rather than receive alice's output.
    assert _run(services, "bob", node_class=node_class) == "p for bob"
    assert CacheScopeRecorderInvocation.calls == ["alice", "bob"]


@pytest.mark.parametrize("node_class", CACHE_SCOPE_NODE_CLASSES)
def test_multiuser_cache_still_hits_for_the_same_user(node_class: type[CacheScopeRecorderInvocation]):
    services = _cache_services(multiuser=True)

    assert _run(services, "alice", "s1", node_class) == "p for alice"
    assert _run(services, "alice", "s2", node_class) == "p for alice"
    assert CacheScopeRecorderInvocation.calls == ["alice"]


@pytest.mark.parametrize("node_class", CACHE_SCOPE_NODE_CLASSES)
def test_record_update_invalidates_cached_outputs_for_each_user(node_class: type[CacheScopeRecorderInvocation]):
    services = _cache_services(multiuser=True)

    assert _run(services, "alice", node_class=node_class) == "p for alice"
    assert _run(services, "bob", node_class=node_class) == "p for bob"
    services.invocation_cache.begin_update()
    services.invocation_cache.end_update(changed=True)
    assert _run(services, "alice", node_class=node_class) == "p for alice"
    assert _run(services, "bob", node_class=node_class) == "p for bob"
    assert CacheScopeRecorderInvocation.calls == ["alice", "bob", "alice", "bob"]


@pytest.mark.parametrize(
    "node_class", [CacheScopeCustomOverrideInvocation, CacheScopeContextServicesOverrideInvocation]
)
def test_custom_override_does_not_save_output_started_before_record_update(
    node_class: type[CacheScopeRecorderInvocation],
    monkeypatch: pytest.MonkeyPatch,
):
    services = _cache_services(multiuser=True)
    entered_invoke = Event()
    release_invoke = Event()
    original_invoke = CacheScopeRecorderInvocation.invoke

    def pause_invoke(
        invocation: CacheScopeRecorderInvocation, context: InvocationContext
    ) -> PromptTestInvocationOutput:
        if not entered_invoke.is_set():
            entered_invoke.set()
            assert release_invoke.wait(2)
        return original_invoke(invocation, context)

    monkeypatch.setattr(CacheScopeRecorderInvocation, "invoke", pause_invoke)
    result: list[str] = []
    worker = Thread(target=lambda: result.append(_run(services, "alice", node_class=node_class)))
    try:
        worker.start()
        assert entered_invoke.wait(2)
        services.invocation_cache.begin_update()
        services.invocation_cache.end_update(changed=True)
        release_invoke.set()
        worker.join(2)
        assert not worker.is_alive()
        assert result == ["p for alice"]

        _run(services, "alice", node_class=node_class)
        _run(services, "alice", node_class=node_class)
        assert CacheScopeRecorderInvocation.calls == ["alice", "alice"]
    finally:
        release_invoke.set()
        if worker.ident is not None:
            worker.join(2)


@pytest.mark.parametrize("node_class", CACHE_SCOPE_NODE_CLASSES)
@pytest.mark.parametrize("user_id", [None, ""])
def test_multiuser_cache_is_bypassed_without_a_queueing_user(
    user_id: str | None, node_class: type[CacheScopeRecorderInvocation]
):
    services = _cache_services(multiuser=True)

    _run(services, user_id, node_class=node_class)
    _run(services, user_id, node_class=node_class)
    assert CacheScopeRecorderInvocation.calls == [user_id, user_id]
    assert len(services.invocation_cache._cache) == 0


def test_single_user_cache_is_shared_across_sessions():
    services = _cache_services(multiuser=False)

    assert services_for_queue_user(services, "system") is services  # type: ignore[arg-type]
    assert _run(services, "system", "s1") == "p for system"
    assert _run(services, "other", "s2") == "p for system"
    assert CacheScopeRecorderInvocation.calls == ["system"]
