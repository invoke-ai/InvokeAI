import torch

from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache


def fake_ram_cache(
    admissions: list[tuple[int, int]],
    *,
    execution_device: torch.device = torch.device("cpu"),
    host_admission_applies: bool = False,
    on_admit=None,
):
    """A real CPU cache whose manager reports the pool kind and records admissions.

    The lock policy under test is the manager's own `construction_reserver`, not a stand-in.
    """
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        execution_device="cpu",
        shared_cpu_weights=None,
    )
    cache._execution_device = execution_device

    def admit(cache_bytes: int, *, host_bytes_needed: int) -> None:
        admissions.append((cache_bytes, host_bytes_needed))
        on_admit and on_admit()

    cache.memory_manager.admit_construction = admit
    cache.memory_manager.host_admission_applies = lambda: host_admission_applies
    return cache
