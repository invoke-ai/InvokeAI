"""Bound synchronous CPU weight copies on integrated NVIDIA GPUs."""

import mmap
import sys
from bisect import bisect_right
from collections.abc import Iterable
from operator import itemgetter

import torch

from invokeai.backend.util.devices import device_is_integrated_cuda

_SYNC_STAGE_BYTES = 4 * 2**20


def _anonymous_ranges() -> list[tuple[int, int]]:
    """Only positive evidence of anonymous backing permits direct copies of external storage."""
    ranges = []
    try:
        with open("/proc/self/maps", "rb") as maps:
            for line in maps:
                address, _, _, device, inode, *_ = line.split(maxsplit=5)
                if device == b"00:00" and inode == b"0":
                    start, end = address.split(b"-")
                    ranges.append((int(start, 16), int(end, 16)))
    except (OSError, ValueError):
        return []
    return ranges


def _external_storage(t: torch.Tensor) -> torch.UntypedStorage | None:
    # Tensor subclasses manage their own transfers and may have no storage, or hold packed sidecars.
    if (
        type(t) not in (torch.Tensor, torch.nn.Parameter)
        or t.device.type != "cpu"
        or t.layout != torch.strided
        or t.is_quantized
        or t.numel() == 0
    ):
        return None
    storage = t.untyped_storage()
    # Torch's own allocations can grow. Both private and shared torch.from_file storages report shared.
    if storage.resizable() and not storage.is_shared():
        return None
    return storage


def synchronous_transfer_reserve_bytes(tensors: Iterable[torch.Tensor], device: torch.device) -> int:
    """Price one blocking transfer at a time. Classify external storages once when the model enters the cache.

    Both pread and mmap safetensors have fixed-size storages with no filename. Keep the anonymous-storage
    fast path on the live storage itself so aliases see it and recycled addresses cannot inherit it.
    """
    if sys.platform != "linux" or not device_is_integrated_cuda(device):
        return 0
    ranges = None
    scratch = 0
    for t in tensors:
        storage = _external_storage(t)
        if storage is None:
            continue
        if ranges is None:
            ranges = _anonymous_ranges()
        start = storage.data_ptr()
        end = start + storage.nbytes()
        index = bisect_right(ranges, start, key=itemgetter(0)) - 1
        if index >= 0 and end <= ranges[index][1]:
            storage._invokeai_anonymous = (start, end)
        else:
            scratch = max(scratch, min(t.nbytes, _SYNC_STAGE_BYTES))
    return scratch


def _copy_chunks(dst: torch.Tensor, src: torch.Tensor, stage: torch.Tensor) -> None:
    if src.numel() <= stage.numel():
        block = stage[: src.numel()].view(src.shape)
        block.copy_(src)
        dst.copy_(block)
        return

    # A row wider than the buffer must itself be split. Never flatten a strided input via a full-size copy.
    rows = stage.numel() // (src.numel() // len(src))
    if rows == 0:
        for i in range(len(src)):
            _copy_chunks(dst[i], src[i], stage)
    else:
        for i in range(0, len(src), rows):
            _copy_chunks(dst[i : i + rows], src[i : i + rows], stage)


def needs_bounded_transfer(t: torch.Tensor, device: torch.device) -> bool:
    """Whether a module move needs to handle this CPU tensor before the ordinary Module.to pass."""
    if sys.platform not in ("linux", "win32") or device.type != "cuda":
        return False
    if t.device.type != "cpu":
        return False
    if sys.platform == "win32" and not device_is_integrated_cuda(device):
        return False
    storage = _external_storage(t)
    if storage is None or (sys.platform == "linux" and not device_is_integrated_cuda(device)):
        return False
    if sys.platform == "win32":
        from invokeai.backend.util._windows_weight_transfer import is_mapped

        if t.nbytes < mmap.PAGESIZE:
            return False
        # A strided slice or expansion can leave gaps that belong to unrelated weights.
        if not t.is_contiguous() and not t.permute(sorted(range(t.ndim), key=t.stride, reverse=True)).is_contiguous():
            return False
        return is_mapped(t.data_ptr(), t.nbytes) is True and not storage.is_pinned()
    start = storage.data_ptr()
    return getattr(storage, "_invokeai_anonymous", None) != (start, start + storage.nbytes())


def copy_weight_to_device(
    t: torch.Tensor,
    device: torch.device,
    *,
    dtype: torch.dtype | None = None,
    copy: bool = False,
    placement: bool = False,
) -> torch.Tensor:
    """Bound the mapped CPU source of a synchronous transfer to integrated CUDA."""
    # A blocking CPU-to-CUDA dtype conversion already copies from a converted host tensor.
    if dtype is not None and (type(t) not in (torch.Tensor, torch.nn.Parameter) or t.dtype != dtype):
        return t.to(device=device, dtype=dtype, copy=True) if copy else t.to(device=device, dtype=dtype)
    # Windows working-set queries are for model placement, not repeated forward copies.
    if (sys.platform == "win32" and not placement) or not needs_bounded_transfer(t, device):
        return t.to(device, copy=True) if copy else t.to(device)

    if sys.platform == "win32":
        from invokeai.backend.util._windows_weight_transfer import copy_mapped

        result = torch.empty_like(t, device=device)
        copy_mapped(result, t)
        return result

    # On GB10 a direct copy can make every page in a Linux private mapping anonymous.
    stage = torch.empty(min(t.numel(), _SYNC_STAGE_BYTES // t.element_size()), dtype=t.dtype, device="cpu")
    result = torch.empty_like(t, device=device)
    dst = result
    if not dst.is_contiguous():
        # Fill a dense transpose in physical order, preserving the layout .to() would have returned.
        order = sorted(range(dst.ndim), key=dst.stride, reverse=True)
        dst = dst.permute(order)
        t = t.permute(order)
    _copy_chunks(dst, t, stage)
    return result
