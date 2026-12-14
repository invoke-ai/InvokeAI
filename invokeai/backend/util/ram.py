"""Small shared contracts for host-RAM admission."""

import errno
from collections.abc import Collection, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Protocol

import torch


class HostMemoryReserver(Protocol):
    def __call__(self, cache_bytes: int, /, *, host_bytes_needed: int) -> Any: ...


def reraise_allocation_failure(error: Exception) -> None:
    """An allocation failure is not a recoverable probe miss."""
    if isinstance(error, (MemoryError, torch.OutOfMemoryError)):
        raise error
    if isinstance(error, OSError) and error.errno == errno.ENOMEM:
        raise MemoryError(str(error)) from error


def require_ram_headroom(reservation_result: Any, bytes_needed: int, *, name: str | None = None) -> None:
    """Raise when a host-aware reservation reports that its request cannot fit.

    `name` identifies the model in the message, so the user sees which load was refused instead of
    only a byte count.
    """
    if getattr(reservation_result, "ram_headroom_satisfied", True) is False:
        named = f" for model '{name}'" if name is not None else ""
        size = f"{bytes_needed / 2**20:.2f} MiB" if bytes_needed < 2**30 else f"{bytes_needed / 2**30:.2f} GiB"
        raise MemoryError(
            f"Insufficient host memory for a {size} model-load allocation{named}; "
            "close other applications or load a smaller model."
        )


def reserve_host_room(reserver: HostMemoryReserver, cache_bytes: int, host_bytes_needed: int) -> None:
    """Make room in the cache for a cold load and refuse it when host headroom cannot cover the peak.

    `cache_bytes` sizes cache-cap eviction; `host_bytes_needed` is the host peak the integrated-CUDA
    admission must cover. They differ when a read transient holds more than the built model keeps, or
    when a loader adds nothing to the cache cap but still needs host room for a conversion. The outer
    load boundary translates the resulting MemoryError into a named torch.OutOfMemoryError.
    """
    require_ram_headroom(reserver(cache_bytes, host_bytes_needed=host_bytes_needed), host_bytes_needed)


@contextmanager
def model_load_oom_boundary(name: str) -> Iterator[None]:
    """Report MemoryError as a named OOM, keeping native torch OOMs intact.

    Both loaders enter after the initial cache miss. This covers the locked recheck even on a hit,
    the config check where applicable, host admission, construction and cache insertion.
    """
    try:
        yield
    except (MemoryError, torch.OutOfMemoryError) as e:
        if type(e) is torch.OutOfMemoryError:
            raise
        raise torch.OutOfMemoryError(f"Loading model '{name}' failed: {e}") from e


def _tensor_storage_id(tensor: torch.Tensor) -> int:
    """Return the storage identity used by per-reader mmap ownership."""
    return tensor.untyped_storage().data_ptr()


def _source_is_mapped(tensor: Any, source_tensors_mapped: bool | Collection[int] | None) -> bool:
    if source_tensors_mapped is True:
        return True
    if not isinstance(source_tensors_mapped, Collection) or isinstance(source_tensors_mapped, (str, bytes)):
        return False
    return isinstance(tensor, torch.Tensor) and _tensor_storage_id(tensor) in source_tensors_mapped


def state_dict_cast_bytes(
    sd: Mapping[str, Any],
    dtype: torch.dtype,
    *,
    in_place: bool,
    source_tensors_mapped: bool | Collection[int] | None = False,
    retained_source_tensors: Iterable[torch.Tensor] = (),
) -> tuple[int, int]:
    """Return final state-dict bytes and peak extra bytes for a dtype cast.

    A mapped source is reclaimable file-backed storage, not owned RAM. A collection identifies the mapped
    storages by pointer so a state dict assembled from mixed mmap/pread readers is accounted per storage.
    `retained_source_tensors` are aliases left in the state dict after this cast; they keep shared backing storage
    alive without adding cast destinations.
    """
    target_bytes = sum(
        tensor.nelement() * (dtype.itemsize if tensor.is_floating_point() else tensor.element_size())
        for tensor in sd.values()
    )
    if not in_place:
        extra_bytes = sum(
            tensor.nelement() * dtype.itemsize
            for tensor in sd.values()
            if tensor.is_floating_point() and getattr(tensor, "dtype", None) != dtype
        )
        return target_bytes, extra_bytes

    source_counts: dict[int, int] = {}
    source_bytes: dict[int, int] = {}
    source_mapped: dict[int, bool] = {}
    for tensors in (sd.values(), retained_source_tensors):
        for tensor in tensors:
            if not isinstance(tensor, torch.Tensor) or tensor.is_meta:
                continue
            storage_id = _tensor_storage_id(tensor)
            source_counts[storage_id] = source_counts.get(storage_id, 0) + 1
            source_bytes[storage_id] = tensor.untyped_storage().nbytes()
            source_mapped[storage_id] = _source_is_mapped(tensor, source_tensors_mapped)

    delta = 0
    peak = 0
    for tensor in sd.values():
        if not isinstance(tensor, torch.Tensor) or tensor.is_meta:
            continue
        if not tensor.is_floating_point() or getattr(tensor, "dtype", None) == dtype:
            continue
        new_bytes = tensor.nelement() * dtype.itemsize
        storage_id = _tensor_storage_id(tensor)
        peak = max(peak, delta + new_bytes)
        delta += new_bytes
        source_counts[storage_id] -= 1
        if source_counts[storage_id] == 0 and not source_mapped[storage_id]:
            delta -= source_bytes[storage_id]
    return target_bytes, peak
