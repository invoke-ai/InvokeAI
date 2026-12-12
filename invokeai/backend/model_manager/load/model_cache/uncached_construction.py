"""Admission for a model constructed directly on a worker's device outside the cache."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch

from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import (
    MB,
    MODEL_LOAD_LOCK,
    ModelCache,
    cuda_device_allocation_lock,
)


class UncachedConstruction:
    """One load's two admission points and its last measurement for reporting allocation failures."""

    def __init__(
        self,
        cache: ModelCache,
        *,
        estimated_bytes: int,
        description: str,
        warn: Callable[[str], None],
    ):
        self._cache = cache
        self.device = cache.execution_device
        self._estimated_bytes = estimated_bytes
        self._description = description
        self._warn = warn
        self._shared_cuda = memory_manager.device_is_integrated_cuda(self.device)
        self.available_bytes: int | None = None

    @property
    def exclusive_model_load_lock(self) -> bool:
        """Whether subsequent sidecar patches must exclude other model moves."""
        return self._shared_cuda

    def check_before_read(self) -> None:
        """Offload first so host allocations cannot evict freshly mapped checkpoint pages."""
        if self._estimated_bytes <= 0 or self.device.type == "cpu":
            return
        with MODEL_LOAD_LOCK.read_lock():
            self.available_bytes = self._cache.make_room_in_vram(self._estimated_bytes)
        self._check_room(self.available_bytes, "to read the checkpoint")

    @contextmanager
    def construct(self) -> Iterator[None]:
        """Exclude parameter moves and other builders while process-global patches are installed.

        The unlocked checkpoint read can race another allocation. On shared CUDA memory, keep
        allocation admission from the second measurement through construction.
        """
        with MODEL_LOAD_LOCK.write_lock(), cuda_device_allocation_lock(self.device):
            if self._shared_cuda and self._estimated_bytes > 0:
                self.available_bytes = self._cache.make_room_in_vram(self._estimated_bytes)
                self._check_room(self.available_bytes, "construction")
            yield

    def _check_room(self, available: int, refusal: str) -> None:
        if available >= self._estimated_bytes:
            return
        pool = "shared memory" if self._shared_cuda else "VRAM"
        detail = (
            f"Only {max(available, 0) / MB:.0f} MB of {pool} could be made available on {self.device} "
            f"for the {self._description} (~{self._estimated_bytes / MB:.0f} MB); "
        )
        if self._shared_cuda:
            raise torch.OutOfMemoryError(
                f"{detail}refusing {refusal} while shared memory is below the estimated allocation."
            )
        self._warn(f"{detail}locked (in-use) models cannot be offloaded. The load may run out of memory.")

    def release(self) -> None:
        """Run after the caller has dropped the model, including references held by patches and tracebacks."""
        self._cache.memory_manager.reclaim_unused_memory()
