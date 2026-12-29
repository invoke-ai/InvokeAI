from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Condition, Lock, local
from typing import Iterator, Optional
from weakref import WeakValueDictionary

from invokeai.app.invocations.baseinvocation import BaseInvocation, BaseInvocationOutput
from invokeai.app.services.invocation_cache.invocation_cache_base import InvocationCacheBase
from invokeai.app.services.invocation_cache.invocation_cache_common import (
    InvocationCacheKey,
    InvocationCacheRevision,
    InvocationCacheStatus,
)
from invokeai.app.services.invoker import Invoker


@dataclass(order=True)
class CachedItem:
    invocation_output: BaseInvocationOutput = field(compare=False)
    invocation_output_json: str = field(compare=False)


@dataclass(eq=False)
class _Revision:
    value: int = 0
    readers: int = 0
    writers: int = 0


class MemoryInvocationCache(InvocationCacheBase):
    _cache: OrderedDict[InvocationCacheKey, CachedItem]
    _max_cache_size: int
    _disabled: bool
    _hits: int
    _misses: int
    _invoker: Invoker
    _lock: Lock

    def __init__(self, max_cache_size: int = 0) -> None:
        self._cache = OrderedDict()
        self._max_cache_size = max_cache_size
        self._disabled = False
        self._hits = 0
        self._misses = 0
        self._lock = Lock()
        self._revision = _Revision()
        # Cache keys, active invocations and active edits keep their model revision alive.
        self._model_revisions: WeakValueDictionary[str, _Revision] = WeakValueDictionary()
        self._model_updates: dict[str, _Revision] = {}
        self._settings = Condition(Lock())
        self._reader_state = local()

    @contextmanager
    def stable_revision(self) -> Iterator[int]:
        with self._stable_revision(self._revision, blocking=True) as revision:
            assert revision is not None
            yield revision

    @contextmanager
    def try_stable_revision(self, model_key: str | None = None) -> Iterator[InvocationCacheRevision | None]:
        if model_key is None:
            with self._stable_revision(self._revision, blocking=False) as revision:
                yield revision
            return

        with self._settings:
            state = self._model_revision(model_key)
        with self._stable_revision(state, blocking=False) as revision:
            yield (state, revision) if revision is not None else None

    def _model_revision(self, model_key: str) -> _Revision:
        state = self._model_revisions.get(model_key)
        if state is None:
            state = _Revision()
            self._model_revisions[model_key] = state
        return state

    @contextmanager
    def _stable_revision(self, state: _Revision, *, blocking: bool) -> Iterator[Optional[int]]:
        held = getattr(self._reader_state, "held", None)
        if held is not None and state in held:
            yield state.value
            return

        with self._settings:
            if blocking:
                self._settings.wait_for(lambda: state.writers == 0)
            admitted = state.writers == 0
            if admitted:
                state.readers += 1
        if not admitted:
            yield None
            return
        if held is None:
            held = self._reader_state.held = set()
        held.add(state)
        try:
            yield state.value
        finally:
            held.remove(state)
            with self._settings:
                state.readers -= 1
                self._settings.notify_all()

    def begin_update(self, model_key: str | None = None) -> None:
        with self._settings:
            model = None
            if model_key is not None:
                model = self._model_revision(model_key)
                self._model_updates[model_key] = model
                model.writers += 1
            self._revision.writers += 1
            self._settings.notify_all()
            self._settings.wait_for(lambda: self._revision.readers == 0 and (model is None or model.readers == 0))

    def end_update(self, changed: bool, model_key: str | None = None) -> None:
        with self._settings:
            if changed:
                self._revision.value += 1
            self._revision.writers -= 1
            if model_key is not None:
                model = self._model_updates[model_key]
                if changed:
                    model.value += 1
                model.writers -= 1
                if not model.writers:
                    del self._model_updates[model_key]
            self._settings.notify_all()

    def start(self, invoker: Invoker) -> None:
        self._invoker = invoker
        if self._max_cache_size == 0:
            return
        self._invoker.services.images.on_deleted(self._delete_by_match)
        self._invoker.services.videos.on_deleted(self._delete_by_match)
        self._invoker.services.tensors.on_deleted(self._delete_by_match)
        self._invoker.services.conditioning.on_deleted(self._delete_by_match)

    def get(self, key: InvocationCacheKey) -> Optional[BaseInvocationOutput]:
        with self._lock:
            if self._max_cache_size == 0 or self._disabled:
                return None
            item = self._cache.get(key, None)
            if item is not None:
                self._hits += 1
                self._cache.move_to_end(key)
                return item.invocation_output
            self._misses += 1
            return None

    def save(self, key: InvocationCacheKey, invocation_output: BaseInvocationOutput) -> None:
        with self._lock:
            if self._max_cache_size == 0 or self._disabled or key in self._cache:
                return
            # If the cache is full, we need to remove the least used
            number_to_delete = len(self._cache) + 1 - self._max_cache_size
            self._delete_oldest_access(number_to_delete)
            self._cache[key] = CachedItem(
                invocation_output,
                invocation_output.model_dump_json(warnings=False, exclude_defaults=True, exclude_unset=True),
            )

    def _delete_oldest_access(self, number_to_delete: int) -> None:
        number_to_delete = min(number_to_delete, len(self._cache))
        for _ in range(number_to_delete):
            self._cache.popitem(last=False)

    def _delete(self, key: InvocationCacheKey) -> None:
        if self._max_cache_size == 0:
            return
        if key in self._cache:
            del self._cache[key]

    def delete(self, key: InvocationCacheKey) -> None:
        with self._lock:
            return self._delete(key)

    def clear(self) -> None:
        with self._lock:
            if self._max_cache_size == 0:
                return
            self._cache.clear()
            self._misses = 0
            self._hits = 0

    @staticmethod
    def create_key(invocation: BaseInvocation) -> int:
        return hash(invocation.model_dump_json(exclude={"id"}, warnings=False))

    def disable(self) -> None:
        with self._lock:
            if self._max_cache_size == 0:
                return
            self._disabled = True

    def enable(self) -> None:
        with self._lock:
            if self._max_cache_size == 0:
                return
            self._disabled = False

    def get_status(self) -> InvocationCacheStatus:
        with self._lock:
            return InvocationCacheStatus(
                hits=self._hits,
                misses=self._misses,
                enabled=not self._disabled and self._max_cache_size > 0,
                size=len(self._cache),
                max_size=self._max_cache_size,
            )

    def _delete_by_match(self, to_match: str) -> None:
        with self._lock:
            if self._max_cache_size == 0:
                return
            keys_to_delete = set()
            for key, cached_item in self._cache.items():
                if to_match in cached_item.invocation_output_json:
                    keys_to_delete.add(key)
            if not keys_to_delete:
                return
            for key in keys_to_delete:
                self._delete(key)
            self._invoker.services.logger.debug(
                f"Deleted {len(keys_to_delete)} cached invocation outputs for {to_match}"
            )
