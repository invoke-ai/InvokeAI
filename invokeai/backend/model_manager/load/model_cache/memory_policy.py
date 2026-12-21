"""Memory policy for configuring the per-device caches and their shared host budget."""

from typing import TYPE_CHECKING, NamedTuple

import torch

from invokeai.backend.model_manager.load.model_cache.memory_manager import GB
from invokeai.backend.util.devices import device_is_integrated_cuda

if TYPE_CHECKING:
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache


def resolve_keep_ram_copy_of_weights(configured: bool | None, device: torch.device) -> bool:
    """Resolve automatic copy retention without changing explicit user choices."""
    if configured is not None:
        return configured
    return not device_is_integrated_cuda(device)


class GlobalRamLimit(NamedTuple):
    max_bytes: int
    cap_message: str | None = None


def calc_global_ram_budget(
    caches: list["ModelCache"], explicit_max_gb: float | None, system_ram_headroom_bytes: int
) -> GlobalRamLimit:
    """Size the process-wide RAM budget from distinct device caches, counting a shared CUDA pool once."""
    if explicit_max_gb is not None:
        return GlobalRamLimit(int(explicit_max_gb * GB))

    shared_cuda_pool = bool(caches) and all(device_is_integrated_cuda(cache.execution_device) for cache in caches)
    capacities = [cache.local_ram_cache_size_bytes for cache in caches]
    total = sum(capacities)
    limit = max(capacities) if shared_cuda_pool else min(total, system_ram_headroom_bytes)
    if limit >= total:
        return GlobalRamLimit(limit)

    if shared_cuda_pool:
        message = (
            f"Capping model cache RAM budget at {limit / GB:.2f} GB to the shared "
            f"integrated CUDA pool (sum of per-device capacities was {total / GB:.2f} GB)."
        )
    else:
        message = (
            f"Capping model cache RAM budget at {limit / GB:.2f} GB to leave system "
            f"headroom (sum of per-device caches was {total / GB:.2f} GB)."
        )
    return GlobalRamLimit(limit, message)
