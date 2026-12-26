"""Exercise denoiser reservations through the model's own cache and device lock."""

from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

import torch

from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache


@contextmanager
def recording_model(model: torch.nn.Module, requests: list[int | None], *, floor_gb: float) -> Iterator[LoadedModel]:
    """Keep the worker's floor distinct from both the application default and the extra device reserve."""
    cache = ModelCache(
        execution_device="cpu",
        execution_device_working_mem_gb=floor_gb,
        reserve_vram_gb=0.5,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        shared_cpu_weights=None,
        max_ram_cache_size_gb=1,
    )
    lock = cache.lock

    def record_lock(record, working_mem_bytes, **kwargs):
        requests.append(working_mem_bytes)
        return lock(record, working_mem_bytes, **kwargs)

    try:
        cache.put("transformer", model)
        record, claim = cache.get_with_first_use_claim("transformer")
        try:
            with patch.object(cache, "lock", record_lock):
                yield LoadedModel(None, record, cache, first_use_claim=claim)
        finally:
            if claim is not None:
                claim.release()
            assert not record.is_locked
    finally:
        cache.shutdown()
