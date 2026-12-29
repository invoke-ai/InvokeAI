"""A load that read a model record before a load-affecting edit must not repopulate the cache after
that edit's invalidation; later loads must build from the updated record."""

import contextlib
import gc
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, ContextManager, Iterator, Optional
from unittest.mock import patch

import pytest
import torch

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.app.services.model_records import ModelRecordChanges, ModelRecordServiceSQL, UnknownModelException
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig, ExternalModelCapabilities
from invokeai.backend.model_manager.configs.factory import AnyModelConfig
from invokeai.backend.model_manager.configs.main import Main_GGUF_QwenImage_Config
from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.roles import view_as
from invokeai.backend.model_manager.configs.siglip import SigLIP_Diffusers_Config
from invokeai.backend.model_manager.load import (
    LoadedModel,
    ModelCache,
    ModelLoader,
    ModelLoaderBase,
    StaleModelConfigError,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.model_manager.taxonomy import AnyModel, ModelType, QwenImageVariantType, SubModelType
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.model_roles import text_llm_file
from tests.fixtures.sqlite_database import create_mock_sqlite_database

KEY = "siglip-key"


class _RecordingLoader(ModelLoader):
    """Builds a tiny module and records the `cpu_only` value each construction was built from."""

    built_from: list[Optional[bool]] = []

    def _load_model(self, config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> AnyModel:
        self.built_from.append(getattr(config, "cpu_only", None))
        return torch.nn.Linear(2, 2)


class _Registry:
    @classmethod
    def get_implementation(cls, config: AnyModelConfig, submodel_type: Optional[SubModelType]):
        return _RecordingLoader, config, submodel_type


class _LoadEvents:
    """Records the model load events in order, as (event, model name)."""

    def __init__(self) -> None:
        self.log: list[tuple[str, str]] = []

    def emit_model_load_started(self, config: AnyModelConfig, submodel_type, user_id: str) -> None:
        self.log.append(("started", config.name))

    def emit_model_load_complete(self, config: AnyModelConfig, submodel_type, user_id: str) -> None:
        self.log.append(("complete", config.name))


@pytest.fixture(autouse=True)
def _collect_only_this_tests_objects():
    """Every drop runs gc.collect(), and a full collection walks the worker's whole heap. Freezing what existed
    before the test leaves each collection to the objects the test created."""
    gc.freeze()
    yield
    gc.unfreeze()


@pytest.fixture
def harness(tmp_path: Path):
    _RecordingLoader.built_from = []
    app_config = InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path)
    logger = InvokeAILogger.get_logger()
    store = ModelRecordServiceSQL(create_mock_sqlite_database(app_config, logger), logger)
    model_dir = tmp_path / "siglip"
    model_dir.mkdir()
    store.add_model(
        SigLIP_Diffusers_Config(
            key=KEY, path="siglip", name="siglip", hash="abc", file_size=1, source="test", source_type="path"
        )
    )
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=1.0,
        max_vram_cache_size_gb=0.0,
        execution_device="cpu",
        logger=logger,
        # Keep the process-global weight store out of it, so no other test's model can be adopted.
        shared_cpu_weights=None,
    )
    service = ModelLoadService(app_config=app_config, ram_cache=cache, registry=_Registry)  # type: ignore[arg-type]
    events = _LoadEvents()
    service.start(
        SimpleNamespace(
            services=SimpleNamespace(
                events=events,
                invocation_cache=MemoryInvocationCache(),
                model_manager=SimpleNamespace(store=store),
            )
        )
    )  # type: ignore[arg-type]
    return service, store, cache, events


def _apply(service: ModelLoadService, store: ModelRecordServiceSQL, changes: ModelRecordChanges) -> None:
    """A record edit as `ModelManagerService.update_model_record` applies it."""
    service.apply_record_change(KEY, lambda: store.update_model(KEY, changes=changes, allow_class_change=True))


def _long_transaction(store: ModelRecordServiceSQL) -> ContextManager[object]:
    """A write transaction held open, as VACUUM holds the database for its whole run; on SQLite it blocks every
    other transaction, reads included."""
    return store._queries._database.begin(write=True)


def _is_cached(cache: ModelCache) -> bool:
    try:
        cache.get(KEY)
    except IndexError:
        return False
    return True


@pytest.fixture
def record_reads_under_lock(harness, monkeypatch) -> list[bool]:
    """For each read of the model record by a worker thread (the test's own edits run on the main thread),
    whether the reading thread held MODEL_LOAD_LOCK's write lock."""
    _, store, _, _ = harness
    holders: set[int] = set()
    write_lock = MODEL_LOAD_LOCK.write_lock

    @contextlib.contextmanager
    def tracked_write_lock() -> Iterator[None]:
        with write_lock():
            holders.add(threading.get_ident())
            try:
                yield
            finally:
                holders.discard(threading.get_ident())

    reads: list[bool] = []
    store_get_model = store.get_model

    def get_model(key: str) -> AnyModelConfig:
        if threading.current_thread() is not threading.main_thread():
            reads.append(threading.get_ident() in holders)
        return store_get_model(key)

    monkeypatch.setattr(MODEL_LOAD_LOCK, "write_lock", tracked_write_lock)
    monkeypatch.setattr(store, "get_model", get_model)
    return reads


def test_load_from_record_read_before_invalidating_edit_loads_the_updated_record(harness):
    service, store, cache, events = harness
    stale = store.get_model(KEY)

    _apply(service, store, ModelRecordChanges(cpu_only=True))

    loaded = service.load_model(stale)
    assert loaded.config.cpu_only is True
    assert _RecordingLoader.built_from == [True]
    assert _is_cached(cache)
    # One load as far as the UI can tell: a retry that re-announced itself would leave a load showing.
    assert events.log == [("started", "siglip"), ("complete", "siglip")]


@pytest.mark.parametrize("change", ["rename", "same_path_made_absolute"])
def test_edit_changing_nothing_that_loads_while_a_load_waits_on_construction_lock_does_not_reject_it(
    harness, monkeypatch, tmp_path: Path, change: str
):
    """A rename changes nothing that loads, and neither does rewriting the path to the absolute form of the same
    file, so a load that read the old record and is queued behind an unrelated construction while the edit lands
    is built as it is, without a retry."""
    service, store, cache, events = harness
    changes = (
        ModelRecordChanges(name="renamed") if change == "rename" else ModelRecordChanges(path=str(tmp_path / "siglip"))
    )
    waits = _waits_for_edits(service, monkeypatch)
    outcome: list[LoadedModel] = []
    loader = threading.Thread(target=lambda: outcome.append(service.load_model(store.get_model(KEY))))

    with MODEL_LOAD_LOCK.write_lock():  # an unrelated construction in progress
        loader.start()
        deadline = time.monotonic() + 10
        while MODEL_LOAD_LOCK._writers_waiting == 0:
            assert time.monotonic() < deadline, "loader never queued for the construction lock"
            time.sleep(0.001)
        # On its own thread: an edit that wrongly counted as load-affecting would wait here for the construction
        # lock to drop the model, and must fail the test rather than deadlock it.
        editor = threading.Thread(target=_apply, args=(service, store, changes))
        editor.start()
        editor.join(timeout=10)
        edit_waited_for_the_lock = editor.is_alive()
    editor.join(timeout=10)
    loader.join(timeout=10)

    assert not edit_waited_for_the_lock, "the edit dropped the model as if it changed how it loads"
    assert len(outcome) == 1
    assert _RecordingLoader.built_from == [None]
    assert _is_cached(cache)
    # Checked once, never retried.
    assert waits.acquire(timeout=0) and not waits.acquire(timeout=0)


def _queue_load_behind_a_construction(
    service: ModelLoadService, config: AnyModelConfig, waits: threading.Semaphore
) -> tuple[threading.Thread, list[object]]:
    """Start a load of `config` and return once it has checked the record and queued for the construction lock,
    which the caller holds. The returned list receives what the load returned or raised."""
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(service.load_model(config))
        except BaseException as e:
            outcome.append(e)

    loader = threading.Thread(target=run, daemon=True)
    loader.start()
    deadline = time.monotonic() + 10
    while MODEL_LOAD_LOCK._writers_waiting == 0:
        assert time.monotonic() < deadline, "loader never queued for the construction lock"
        time.sleep(0.001)
    # Its wait for edits before reading the record.
    assert waits.acquire(timeout=10)
    return loader, outcome


def _run_change(change: Callable[[], object]) -> tuple[threading.Thread, list[BaseException]]:
    """Start `change` on its own thread; a change that waits for a lock the test holds must fail the test, not
    hang it."""
    errors: list[BaseException] = []

    def run() -> None:
        try:
            change()
        except BaseException as e:
            errors.append(e)

    editor = threading.Thread(target=run, daemon=True)
    editor.start()
    return editor, errors


def test_load_queued_while_a_change_commits_is_rebuilt_from_the_changed_record(harness, monkeypatch):
    """A load that checked the record and queued for the construction lock before a load-affecting change committed
    must not cache what it read. The change is announced from before its commit, so the load, checked while the
    change is still in progress, is rejected and rebuilt from the changed record once the change has ended."""
    service, store, cache, events = harness
    waits = _waits_for_edits(service, monkeypatch)
    committed = threading.Event()

    with MODEL_LOAD_LOCK.write_lock():  # an unrelated construction in progress
        loader, outcome = _queue_load_behind_a_construction(service, store.get_model(KEY), waits)

        def write() -> AnyModelConfig:
            updated = store.update_model(KEY, changes=ModelRecordChanges(cpu_only=True))
            committed.set()
            # Stay inside the change, after its commit, until the load has been checked against it: rejected and
            # waiting for the change to end, or - were the commit announced too late - admitted and finished.
            deadline = time.monotonic() + 10
            while loader.is_alive() and not waits.acquire(timeout=0.01):
                assert time.monotonic() < deadline, "the load was neither rejected nor finished"
            return updated

        editor, errors = _run_change(lambda: service.apply_record_change(KEY, write))
        assert committed.wait(timeout=10)
    editor.join(timeout=10)
    loader.join(timeout=10)

    assert not editor.is_alive() and not errors
    assert not loader.is_alive() and len(outcome) == 1
    assert isinstance(outcome[0], LoadedModel) and outcome[0].config.cpu_only is True
    assert _RecordingLoader.built_from == [True]
    assert _is_cached(cache)
    assert events.log == [("started", "siglip"), ("complete", "siglip")]


def test_load_checked_before_a_change_that_failed_after_committing_is_rebuilt_from_the_stored_record(
    harness, monkeypatch
):
    """A write can fail after its commit. The change may then have changed how the model loads, so a load that
    checked the record before it and reaches construction only after it ended is rejected and rebuilt from the
    record as stored, not built from what it read."""
    service, store, _, _ = harness
    checked, admit = threading.Event(), threading.Event()
    config_is_current = service._config_is_current

    def check_then_wait(config: AnyModelConfig) -> bool:
        current = config_is_current(config)
        checked.set()
        assert admit.wait(timeout=10)
        return current

    monkeypatch.setattr(service, "_config_is_current", check_then_wait)
    outcome: list[object] = []

    def load() -> None:
        try:
            outcome.append(service.load_model(store.get_model(KEY)))
        except BaseException as e:
            outcome.append(e)

    loader = threading.Thread(target=load, daemon=True)
    loader.start()
    assert checked.wait(timeout=10)

    def write() -> AnyModelConfig:
        store.update_model(KEY, changes=ModelRecordChanges(cpu_only=True))
        raise RuntimeError("failed after its commit")

    try:
        with pytest.raises(RuntimeError, match="failed after its commit"):
            service.apply_record_change(KEY, write)
    finally:
        admit.set()
        loader.join(timeout=10)

    assert not loader.is_alive() and len(outcome) == 1
    assert isinstance(outcome[0], LoadedModel) and outcome[0].config.cpu_only is True
    assert _RecordingLoader.built_from == [True]


def _warm(service: ModelLoadService, store: ModelRecordServiceSQL) -> None:
    """Load the model and use it once, so its first-use hold is released and a drop evicts it outright."""
    with service.load_model(store.get_model(KEY)):
        pass
    assert _is_cached(service.ram_cache)


def test_delete_and_readd_same_key_loads_replacement(harness, tmp_path: Path) -> None:
    service, store, cache, _ = harness
    old_config = store.get_model(KEY)
    first = service.load_model(old_config)
    with first:
        pass
    old_module = first.model

    service.apply_record_deletion(KEY, lambda: store.del_model(KEY))
    assert not _is_cached(cache)
    with pytest.raises(UnknownModelException):
        service.load_model(old_config)
    assert not _is_cached(cache)

    replacement_dir = tmp_path / "replacement"
    replacement_dir.mkdir()
    store.add_model(
        SigLIP_Diffusers_Config(
            key=KEY,
            path="replacement",
            name="replacement",
            hash="different-content",
            file_size=2,
            source="test",
            source_type="path",
        )
    )
    second = service.load_model(store.get_model(KEY))
    with second:
        pass

    assert second.model is not old_module
    assert _RecordingLoader.built_from == [None, None]


def test_deletion_rollback_preserves_cache_and_raise_after_commit_evicts(harness) -> None:
    service, store, cache, _ = harness
    _warm(service, store)
    invocation_cache = service._invoker.services.invocation_cache
    with invocation_cache.stable_revision() as revision:
        starting_revision = revision

    def rollback() -> None:
        raise RuntimeError("delete rolled back")

    with pytest.raises(RuntimeError, match="delete rolled back"):
        service.apply_record_deletion(KEY, rollback)
    assert _is_cached(cache)
    with invocation_cache.stable_revision() as revision:
        assert revision == starting_revision

    def commit_then_raise() -> None:
        store.del_model(KEY)
        raise RuntimeError("delete response failed after commit")

    with pytest.raises(RuntimeError, match="after commit"):
        service.apply_record_deletion(KEY, commit_then_raise)
    assert not _is_cached(cache)
    with invocation_cache.stable_revision() as revision:
        assert revision == starting_revision + 1


def test_missing_record_does_not_advance_invocation_cache_revision(harness) -> None:
    service, _, _, _ = harness
    invocation_cache = service._invoker.services.invocation_cache
    with invocation_cache.stable_revision() as revision:
        starting_revision = revision

    with pytest.raises(UnknownModelException):
        service.apply_record_change("missing-model", lambda: pytest.fail("write must not run for a missing model"))

    with invocation_cache.stable_revision() as revision:
        assert revision == starting_revision


def test_service_drop_waits_for_cross_cache_adoption(harness, monkeypatch):
    service, records, source, _ = harness
    weights = SharedCpuWeightsStore()
    source._shared_cpu_weights = weights
    _warm(service, records)
    canonical = weights.peek(KEY)
    assert canonical is not None and weights.get_shell(KEY) is not None

    dest = ModelCache(
        execution_device_working_mem_gb=1,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        logger=InvokeAILogger.get_logger(),
        shared_cpu_weights=weights,
    )
    service._ram_caches = {"source": source, "cpu": dest}
    # Unmatched host devices must also load into the destination, not the warmed source.
    service._default_ram_cache = dest
    cloning, resume, waiting = threading.Event(), threading.Event(), threading.Event()
    original_adopt = _RecordingLoader._try_adopt_shared_weights
    original_wait = MODEL_LOAD_LOCK._cond.wait

    def paused_adopt(loader, key, pin):
        assert pin.state_dict is canonical
        cloning.set()
        assert resume.wait(30), "adoption was not released"
        return original_adopt(loader, key, pin)

    def observe_wait(timeout=None):
        if threading.current_thread().name == "drop-model":
            waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(_RecordingLoader, "_try_adopt_shared_weights", paused_adopt)
    monkeypatch.setattr(MODEL_LOAD_LOCK._cond, "wait", observe_wait)
    outcomes: list[object] = []
    drops: list[object] = []

    def run(result, operation):
        try:
            result.append(operation())
        except BaseException as exc:
            result.append(exc)

    loader = threading.Thread(
        target=run, args=(outcomes, lambda: service.load_model(records.get_model(KEY))), daemon=True
    )
    drop = threading.Thread(
        name="drop-model", target=run, args=(drops, lambda: service.drop_cached_models([KEY])), daemon=True
    )
    try:
        loader.start()
        assert cloning.wait(10), f"loader did not reach adoption: {outcomes}"
        drop.start()
        assert waiting.wait(10), "drop did not wait for the model load lock"
        with MODEL_LOAD_LOCK._cond:
            assert MODEL_LOAD_LOCK._writer_active and MODEL_LOAD_LOCK._writers_waiting > 0
        assert not drops
        resume.set()
        loader.join(10)
        drop.join(10)
        assert not loader.is_alive() and not drop.is_alive()
        assert len(outcomes) == 1 and isinstance(outcomes[0], LoadedModel), outcomes
        assert len(drops) == 1 and isinstance(drops[0], int), drops
        assert _RecordingLoader.built_from == [None]
        assert weights.peek(KEY) is None
        assert dest._cached_models[KEY].is_stale
        assert dest._cached_models[KEY].cached_model.get_cpu_state_dict() is canonical
        with outcomes[0]:
            pass
        with service.load_model(records.get_model(KEY)):
            pass
        assert _RecordingLoader.built_from == [None, None]
    finally:
        resume.set()
        loader.join(10)
        if drop.ident is not None:
            drop.join(10)
        if not loader.is_alive() and not drop.is_alive():
            dest.shutdown()
            source.shutdown()


def test_a_change_drops_the_model_before_it_ends(harness):
    """Loads of a model wait for its changes to end, so the cached instance must be gone by then: a load that starts
    once the change has ended must find nothing to reuse."""
    service, store, cache, _ = harness
    _warm(service, store)
    change_in_progress_at_drop: list[bool] = []

    def observe_drop(**_) -> None:
        tracked = service._record_edits._keys.get(KEY)
        change_in_progress_at_drop.append(tracked is not None and tracked.in_progress > 0)

    cache.on_cache_models_cleared(observe_drop)

    _apply(service, store, ModelRecordChanges(cpu_only=True))

    assert change_in_progress_at_drop == [True]
    assert not _is_cached(cache)


def test_change_that_fails_after_committing_a_load_affecting_change_drops_the_cached_model(harness):
    """A write can commit and then fail; the cached instance, built from the record before it, must not be reused."""
    service, store, cache, _ = harness
    _warm(service, store)

    def write() -> AnyModelConfig:
        store.update_model(KEY, changes=ModelRecordChanges(cpu_only=True))
        raise RuntimeError("failed after its commit")

    with pytest.raises(RuntimeError, match="failed after its commit"):
        service.apply_record_change(KEY, write)

    assert not _is_cached(cache)
    assert service.load_model(store.get_model(KEY)).config.cpu_only is True
    assert _RecordingLoader.built_from == [None, True]


def test_change_that_fails_after_committing_only_a_rename_keeps_the_cached_model(harness):
    """A failed edit whose commit changed nothing that loads must not unload a model that may be in use."""
    service, store, cache, _ = harness
    _warm(service, store)

    def write() -> AnyModelConfig:
        store.update_model(KEY, changes=ModelRecordChanges(name="renamed"))
        raise ValueError("rejected")

    with pytest.raises(ValueError, match="rejected"):
        service.apply_record_change(KEY, write)

    assert _is_cached(cache)
    service.load_model(store.get_model(KEY))
    assert _RecordingLoader.built_from == [None]


def test_change_that_fails_when_the_record_cannot_be_read_back_drops_the_cached_model(harness, monkeypatch):
    """With the stored record unknown (the database went away mid-write, say), the change may have committed
    anything, so the cached instance is dropped; the caller still sees the write's own error."""
    service, store, cache, _ = harness
    _warm(service, store)

    def unreadable(key: str) -> AnyModelConfig:
        raise OSError("database unavailable")

    def write() -> AnyModelConfig:
        monkeypatch.setattr(store, "get_model", unreadable)
        raise RuntimeError("write failed")

    with pytest.raises(RuntimeError, match="write failed"):
        service.apply_record_change(KEY, write)

    assert not _is_cached(cache)


def test_unreadable_external_edit_keeps_conservative_eviction_and_propagates_write_error(harness, monkeypatch):
    service, store, _, _ = harness
    local = store.get_model(KEY)
    invocation_cache = service._invoker.services.invocation_cache
    store.replace_model(
        KEY,
        ExternalApiModelConfig(
            key=KEY,
            name="External",
            provider_id="openai",
            provider_model_id="gpt-image-1",
            capabilities=ExternalModelCapabilities(),
        ),
    )

    def unreadable(key: str) -> AnyModelConfig:
        raise OSError("database unavailable")

    def write() -> AnyModelConfig:
        store.replace_model(KEY, local)
        monkeypatch.setattr(store, "get_model", unreadable)
        raise RuntimeError("write failed after commit")

    with invocation_cache.try_stable_revision(model_key=KEY) as previous_revision:
        assert previous_revision is not None
    with patch.object(MODEL_LOAD_LOCK, "write_lock", wraps=MODEL_LOAD_LOCK.write_lock) as write_lock:
        with pytest.raises(RuntimeError, match="write failed after commit"):
            service.apply_record_change(KEY, write)

    write_lock.assert_called_once_with()
    with invocation_cache.try_stable_revision(model_key=KEY) as revision:
        assert revision is not None and revision != previous_revision


def _run_with_edit_while_queued_on_construction_lock(
    service: ModelLoadService, store: ModelRecordServiceSQL, cache: ModelCache, load: Callable[[], object]
) -> object:
    """The #9674 ordering: `load` reads a current record, then waits for the construction lock while
    a `cpu_only` edit commits and invalidates under it. Returns what `load` returned or raised."""
    outcome: list[object] = []

    def run() -> None:
        try:
            outcome.append(load())
        except BaseException as e:
            outcome.append(e)

    loader = threading.Thread(target=run)
    with MODEL_LOAD_LOCK.write_lock():
        loader.start()
        deadline = time.monotonic() + 10
        while MODEL_LOAD_LOCK._writers_waiting == 0:
            assert time.monotonic() < deadline, "loader never queued for the construction lock"
            time.sleep(0.001)
        with service._record_edits.edit(KEY):
            store.update_model(KEY, changes=ModelRecordChanges(cpu_only=True))
            cache.drop_model(KEY)
    loader.join(timeout=10)
    assert len(outcome) == 1
    return outcome[0]


def test_load_waiting_on_construction_lock_during_invalidating_edit_loads_the_updated_record(
    harness, record_reads_under_lock
):
    service, store, cache, events = harness

    outcome = _run_with_edit_while_queued_on_construction_lock(
        service, store, cache, lambda: service.load_model(store.get_model(KEY))
    )

    assert isinstance(outcome, LoadedModel)
    assert outcome.config.cpu_only is True
    # Built once, from the updated record: the stale construction never ran.
    assert _RecordingLoader.built_from == [True]
    # One load as far as the UI can tell: a retry that re-announced itself would leave a load showing.
    assert events.log == [("started", "siglip"), ("complete", "siglip")]
    # Rejected without reading the record under the lock: that read would stall every MODEL_LOAD_LOCK user
    # behind any long DB transaction.
    assert record_reads_under_lock and not any(record_reads_under_lock)


def _waits_for_edits(service: ModelLoadService, monkeypatch) -> threading.Semaphore:
    """Released each time a load starts waiting for edits of its model to finish."""
    entered = threading.Semaphore(0)
    record_edits = service._record_edits
    watch, wait_idle = record_edits.watch, record_edits.wait_idle

    def observed_watch(key: str):
        entered.release()
        return watch(key)

    def observed_wait_idle(key: str) -> None:
        entered.release()
        wait_idle(key)

    monkeypatch.setattr(record_edits, "watch", observed_watch)
    monkeypatch.setattr(record_edits, "wait_idle", observed_wait_idle)
    return entered


@pytest.mark.parametrize("commit_before_rejection", [True, False])
def test_edit_starting_while_load_waits_but_invalidating_after_it_is_not_built_from_the_old_record(
    harness, monkeypatch, record_reads_under_lock, commit_before_rejection: bool
):
    """The load checks a current record and queues behind an unrelated construction; an edit then starts,
    and reaches its invalidation only after the load holds the construction lock. Its commit lands either
    before the load is rejected or while the rejected load waits to retry."""
    service, store, cache, _ = harness
    waits = _waits_for_edits(service, monkeypatch)
    outcome: list[LoadedModel] = []
    loader = threading.Thread(target=lambda: outcome.append(service.load_model(store.get_model(KEY))))

    with MODEL_LOAD_LOCK.write_lock():  # an unrelated construction in progress
        loader.start()
        deadline = time.monotonic() + 10
        while MODEL_LOAD_LOCK._writers_waiting == 0:
            assert time.monotonic() < deadline, "loader never queued for the construction lock"
            time.sleep(0.001)
        edit = service._record_edits.edit(KEY)
        edit.__enter__()
        if commit_before_rejection:
            store.update_model(KEY, changes=ModelRecordChanges(cpu_only=True))
    try:
        # Rejected under the lock, the load waits for the edit before reading the record again.
        assert waits.acquire(timeout=10) and waits.acquire(timeout=10)
        if not commit_before_rejection:
            store.update_model(KEY, changes=ModelRecordChanges(cpu_only=True))
        with MODEL_LOAD_LOCK.write_lock():
            cache.drop_model(KEY)
    finally:
        edit.__exit__(None, None, None)
    loader.join(timeout=10)

    assert len(outcome) == 1
    assert outcome[0].config.cpu_only is True
    assert _RecordingLoader.built_from == [True]
    assert not any(record_reads_under_lock)


def test_load_overlapping_an_edit_stuck_on_the_database_does_not_hold_the_model_load_lock(
    harness, monkeypatch, record_reads_under_lock
):
    """A cold load of a model whose edit is waiting out a long DB transaction (e.g. VACUUM) waits too, but
    without MODEL_LOAD_LOCK, so unrelated model builds and VRAM moves carry on; it then loads the edit."""
    service, store, cache, events = harness
    waits = _waits_for_edits(service, monkeypatch)
    stale = store.get_model(KEY)
    committing = threading.Event()

    def edit() -> None:
        with service._record_edits.edit(KEY):
            committing.set()
            store.update_model(KEY, changes=ModelRecordChanges(cpu_only=True))
            with MODEL_LOAD_LOCK.write_lock():
                cache.drop_model(KEY)

    loads: list[LoadedModel] = []
    acquired = threading.Event()

    def take_model_load_lock() -> None:
        with MODEL_LOAD_LOCK.write_lock():
            acquired.set()

    editor = threading.Thread(target=edit)
    loader = threading.Thread(target=lambda: loads.append(service.load_model(stale)))
    other = threading.Thread(target=take_model_load_lock)
    with _long_transaction(store):  # the transaction the edit's commit waits on
        editor.start()
        assert committing.wait(timeout=10)
        loader.start()
        assert waits.acquire(timeout=10)
        other.start()
        lock_was_free = acquired.wait(timeout=5)
    editor.join(timeout=10)
    loader.join(timeout=10)
    other.join(timeout=10)

    assert lock_was_free
    assert len(loads) == 1 and loads[0].config.cpu_only is True
    assert _RecordingLoader.built_from == [True]
    assert events.log == [("started", "siglip"), ("complete", "siglip")]
    assert not any(record_reads_under_lock)


def test_config_object_reused_after_eviction_still_loads(harness):
    """The loader rewrites `config.path` to an absolute path in place; a service that keeps its config
    object across loads must not see that as a load-affecting edit."""
    service, store, cache, _ = harness
    config = store.get_model(KEY)
    # Use it once so its first-use hold is released and the drop below evicts it outright.
    with service.load_model(config):
        pass
    with MODEL_LOAD_LOCK.write_lock():
        cache.drop_model(KEY)

    # Checked directly: a spurious rejection would otherwise be hidden by the retry.
    assert service._config_is_current(config)
    service.load_model(config)
    assert _RecordingLoader.built_from == [None, None]


def test_record_superseded_again_during_retry_raises(harness, monkeypatch):
    service, store, _, events = harness
    fence_checks: list[str] = []

    def never_current(config: AnyModelConfig) -> bool:
        fence_checks.append(config.key)
        return False

    monkeypatch.setattr(service, "_config_is_current", never_current)

    with pytest.raises(StaleModelConfigError):
        service.load_model(store.get_model(KEY))
    assert fence_checks == [KEY, KEY]
    assert _RecordingLoader.built_from == []
    # The load ended, so it must not be left showing as in progress.
    assert events.log == [("started", "siglip"), ("complete", "siglip")]


def test_database_transaction_starting_while_a_cold_load_is_queued_does_not_hold_the_model_load_lock(
    harness, monkeypatch
):
    """A long DB transaction (e.g. VACUUM) that starts after a cold load read its record, while that load
    waits for the construction lock, must not leave the load holding MODEL_LOAD_LOCK while it waits on the
    database: unrelated MODEL_LOAD_LOCK users, such as other devices' VRAM moves, would stall with it."""
    service, store, cache, _ = harness
    config = store.get_model(KEY)
    record_reads = threading.Semaphore(0)
    store_get_model = store.get_model

    def get_model(key: str) -> AnyModelConfig:
        record_reads.release()
        return store_get_model(key)

    monkeypatch.setattr(store, "get_model", get_model)
    loads: list[LoadedModel] = []
    acquired = threading.Event()

    def take_model_load_lock() -> None:
        with MODEL_LOAD_LOCK.write_lock():
            acquired.set()

    loader = threading.Thread(target=lambda: loads.append(service.load_model(config)))
    other = threading.Thread(target=take_model_load_lock)
    with MODEL_LOAD_LOCK.write_lock():  # an unrelated construction in progress
        loader.start()
        assert record_reads.acquire(timeout=10)
        deadline = time.monotonic() + 10
        while MODEL_LOAD_LOCK._writers_waiting == 0:
            assert time.monotonic() < deadline, "loader never queued for the construction lock"
            time.sleep(0.001)
        transaction = _long_transaction(store)
        transaction.__enter__()
    try:
        # The loader now holds the construction lock: it either finishes without the database, or reads
        # its record again under the lock and blocks there.
        deadline = time.monotonic() + 10
        while loader.is_alive() and not record_reads.acquire(timeout=0.01):
            assert time.monotonic() < deadline, "loader neither finished nor read its record again"
        other.start()
        lock_was_free = acquired.wait(timeout=5)
    finally:
        transaction.__exit__(None, None, None)
    loader.join(timeout=10)
    other.join(timeout=10)

    assert lock_was_free
    assert len(loads) == 1
    assert _is_cached(cache)


def test_load_from_record_read_before_the_model_was_moved_loads_from_its_new_path(harness, tmp_path):
    service, store, cache, events = harness
    stale = store.get_model(KEY)
    (tmp_path / "siglip").rename(tmp_path / "moved")
    _apply(service, store, ModelRecordChanges(path="moved"))

    loaded = service.load_model(stale)

    assert Path(loaded.config.path) == tmp_path / "moved"
    assert events.log == [("started", "siglip"), ("complete", "siglip")]


def test_missing_files_under_an_unchanged_record_still_fail(harness, tmp_path):
    service, store, _, events = harness
    (tmp_path / "siglip").rmdir()

    with pytest.raises(FileNotFoundError):
        service.load_model(store.get_model(KEY))
    assert _RecordingLoader.built_from == []
    assert events.log == [("started", "siglip"), ("complete", "siglip")]


def test_edit_tracking_is_retired_once_no_edit_or_load_needs_it(harness):
    """Edited and deleted keys must not accumulate: a key is tracked only while an edit of it is in progress
    or a load is between its record read and its check under the construction lock."""
    service, store, _, _ = harness
    for i in range(100):
        with service._record_edits.edit(f"deleted-{i}"):
            pass
    service.load_model(store.get_model(KEY))
    with service._record_edits.edit(KEY):
        pass

    assert service._record_edits._keys == {}


def test_rename_then_load_affecting_edit_while_a_load_waits_rejects_it(harness, monkeypatch):
    """A load stays tracked between its record read and its check: the rename ending must not retire what the
    load watches, or the load-affecting edit that follows would go unnoticed."""
    service, store, cache, _ = harness
    waits = _waits_for_edits(service, monkeypatch)
    outcome: list[LoadedModel] = []
    loader = threading.Thread(target=lambda: outcome.append(service.load_model(store.get_model(KEY))))

    with MODEL_LOAD_LOCK.write_lock():  # an unrelated construction in progress
        loader.start()
        deadline = time.monotonic() + 10
        while MODEL_LOAD_LOCK._writers_waiting == 0:
            assert time.monotonic() < deadline, "loader never queued for the construction lock"
            time.sleep(0.001)
        # On its own thread: a rename wrongly counted as load-affecting would wait here for the construction lock
        # to drop the model, and must fail the test rather than deadlock it.
        editor, errors = _run_change(lambda: _apply(service, store, ModelRecordChanges(name="renamed")))
        editor.join(timeout=10)
        assert not editor.is_alive() and not errors, "the rename dropped the model as if it changed how it loads"
        edit = service._record_edits.edit(KEY)
        edit.__enter__()
        store.update_model(KEY, changes=ModelRecordChanges(cpu_only=True))
    try:
        # Rejected under the lock, the load waits for the edit before reading the record again.
        assert waits.acquire(timeout=10) and waits.acquire(timeout=10)
        with MODEL_LOAD_LOCK.write_lock():
            cache.drop_model(KEY)
    finally:
        edit.__exit__(None, None, None)
    loader.join(timeout=10)

    assert len(outcome) == 1 and outcome[0].config.cpu_only is True
    assert _RecordingLoader.built_from == [True]


class _UnfencedLoader(ModelLoaderBase):
    """Built directly on the base, so nothing checks its config against record edits before it caches."""

    def __init__(self, app_config, logger, ram_cache: ModelCache) -> None:
        self._ram_cache = ram_cache

    @property
    def ram_cache(self) -> ModelCache:
        return self._ram_cache

    def get_size_fs(self, config, model_path, submodel_type=None) -> int:
        return 0

    def load_model(self, model_config: AnyModelConfig, submodel_type: Optional[SubModelType] = None) -> LoadedModel:
        self._ram_cache.put(model_config.key, torch.nn.Linear(2, 2))
        return LoadedModel(
            config=model_config, cache_record=self._ram_cache.get(model_config.key), cache=self._ram_cache
        )


def test_loader_built_directly_on_the_base_is_refused_before_it_can_cache(harness, monkeypatch):
    """A registry is free to hand the service any class, so the service refuses one that skips the check."""
    service, store, cache, events = harness

    class _UnfencedRegistry:
        @classmethod
        def get_implementation(cls, config: AnyModelConfig, submodel_type: Optional[SubModelType]):
            return _UnfencedLoader, config, submodel_type

    monkeypatch.setattr(service, "_registry", _UnfencedRegistry)

    with pytest.raises(TypeError, match="not a ModelLoader"):
        service.load_model(store.get_model(KEY))
    assert not _is_cached(cache)
    assert events.log == [("started", "siglip"), ("complete", "siglip")]


# A role view is compared with the stored record in the same role: its type and class never equal the record's.

ROLE_KEY = "llm-key"


def _role_view(store: ModelRecordServiceSQL) -> AnyModelConfig:
    store.add_model(text_llm_file(ROLE_KEY))
    return view_as(store.get_model(ROLE_KEY), ModelType.Qwen35Encoder)


def test_a_role_view_of_an_unchanged_record_is_current_and_a_moved_one_is_not(harness):
    service, store, _, _ = harness
    view = _role_view(store)

    assert service._config_is_current(view)
    assert service._moved_record(view) is None

    store.update_model(ROLE_KEY, ModelRecordChanges(path="llm/other"))

    assert not service._config_is_current(view)
    moved = service._moved_record(view)
    assert isinstance(moved, Qwen35Encoder_Checkpoint_Config) and moved.path == "llm/other"


def test_a_role_view_of_a_record_that_lost_the_role_is_not_current_and_has_no_moved_record(harness):
    service, store, _, _ = harness
    view = _role_view(store)
    store.replace_model(ROLE_KEY, text_llm_file(ROLE_KEY, serves_encoder=None))

    assert not service._config_is_current(view)
    assert service._moved_record(view) is None


QWEN_KEY = "qwen-edit-key"


@pytest.fixture
def qwen_edit_record(harness) -> AnyModelConfig:
    """A single-file Qwen Image Edit record whose file name does not say 2511."""
    service, store, _, _ = harness
    (service._app_config.models_path / "qwen-edit.gguf").write_bytes(b"gguf")
    store.add_model(
        Main_GGUF_QwenImage_Config(
            key=QWEN_KEY,
            path="qwen-edit.gguf",
            name="Qwen Edit",
            hash="abc",
            file_size=4,
            source="test",
            source_type="path",
            variant=QwenImageVariantType.Edit,
        )
    )
    return store.get_model(QWEN_KEY)


def _qwen_is_cached(cache: ModelCache) -> bool:
    try:
        cache.get(QWEN_KEY)
    except IndexError:
        return False
    return True


def test_renaming_a_single_file_qwen_edit_model_to_2511_drops_it_from_the_cache(harness, qwen_edit_record):
    """The loader reads zero_cond_t off the record name, so the cached transformer built before the rename is stale."""
    service, store, cache, _ = harness
    with service.load_model(qwen_edit_record):
        pass
    assert _qwen_is_cached(cache)

    service.apply_record_change(
        QWEN_KEY, lambda: store.update_model(QWEN_KEY, changes=ModelRecordChanges(name="Qwen Edit 2511"))
    )

    assert not _qwen_is_cached(cache)


def test_an_ordinary_rename_of_a_single_file_qwen_edit_model_keeps_it_cached(harness, qwen_edit_record):
    service, store, cache, _ = harness
    with service.load_model(qwen_edit_record):
        pass

    service.apply_record_change(
        QWEN_KEY, lambda: store.update_model(QWEN_KEY, changes=ModelRecordChanges(name="Renamed Edit"))
    )

    assert _qwen_is_cached(cache)
