"""Release resident shared pages of a live mapped weight after a blocking Windows copy."""

import ctypes
import mmap
from functools import cache
from typing import Literal

import numpy as np
import torch

_PAGE = mmap.PAGESIZE
_BLOCK_BYTES = 32 * 2**20
_PRIVATE = 1
_MAPPED_DATA_FILE = 2
_VALID = 1
_SHARED = 1 << 15
_LOCKED = 1 << 22


class _MemoryRegionInformation(ctypes.Structure):
    _fields_ = [
        ("AllocationBase", ctypes.c_void_p),
        ("AllocationProtect", ctypes.c_uint32),
        ("Flags", ctypes.c_uint32),
        ("RegionSize", ctypes.c_size_t),
        ("CommitSize", ctypes.c_size_t),
    ]


@cache
def _memory_api() -> tuple[ctypes.CDLL, ctypes.CDLL] | None:
    try:
        lib = ctypes.WinDLL("kernel32")
        lib.K32QueryWorkingSetEx.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        lib.VirtualUnlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        base = ctypes.WinDLL("kernelbase")
        base.QueryVirtualMemoryInformation.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(_MemoryRegionInformation),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        return lib, base
    except (AttributeError, OSError):
        return None


def mapped_allocation(start: int, nbytes: int) -> tuple[int, int] | Literal[False] | None:
    """Return a file view's base and size, False for private storage, or None if uncertain."""
    api = _memory_api()
    if api is None or nbytes <= 0:
        return None
    _, base = api
    info = _MemoryRegionInformation()
    # MemoryRegionInfo (0) describes the allocation. VirtualQuery walks pages of matching
    # protection, which is expensive for large checkpoints and stops at each copy-on-write edit.
    if (
        not base.QueryVirtualMemoryInformation(-1, start, 0, ctypes.byref(info), ctypes.sizeof(info), None)
        or not info.AllocationBase
        or info.AllocationBase > start
        or info.AllocationBase + info.RegionSize < start + nbytes
    ):
        return None
    if info.Flags == _PRIVATE:
        return False
    return (info.AllocationBase, info.RegionSize) if info.Flags == _MAPPED_DATA_FILE else None


def is_mapped(start: int, nbytes: int) -> bool | None:
    """Classify a live range contained in one allocation, even across private edits."""
    allocation = mapped_allocation(start, nbytes)
    return None if allocation is None else bool(allocation)


def copy_mapped(dst: torch.Tensor, src: torch.Tensor) -> None:
    # Deferred to avoid model_manager.load's import cycle through cast_to_device.
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.weight_streaming import PINNED_STORAGES

    api = _memory_api()
    assert api is not None  # is_mapped confirmed the API and this entire dense range.
    lib, _ = api
    # Both tensors have the same dense physical layout, including transposes.
    src = src.as_strided((src.numel(),), (1,))
    dst = dst.as_strided(src.shape, (1,))
    elements = _BLOCK_BYTES // src.element_size()
    start = (src.data_ptr() + _PAGE - 1) // _PAGE * _PAGE
    for offset in range(0, src.numel(), elements):
        block = src[offset : offset + elements]
        dst[offset : offset + elements].copy_(block)
        # Carry a partial trailing page to the next block. Neither boundary can cover a neighbour.
        end = (block.data_ptr() + block.nbytes) // _PAGE * _PAGE
        if end <= start:
            continue
        # PSAPI_WORKING_SET_EX_INFORMATION is a pair of pointer-sized words per page.
        pages = np.empty(((end - start) // _PAGE, 2), dtype=np.uintp)
        pages[:, 0] = np.arange(start, end, _PAGE, dtype=np.uintp)
        with PINNED_STORAGES.allow_trim(start, end) as allowed:
            if allowed and lib.K32QueryWorkingSetEx(-1, pages.ctypes.data, pages.nbytes):
                eligible = pages[:, 1] & (_VALID | _SHARED | _LOCKED) == _VALID | _SHARED
                runs = np.flatnonzero(np.diff(eligible, prepend=False, append=False))
                for lo, hi in runs.reshape(-1, 2).tolist():
                    # Unlocked pages leave the working set even though VirtualUnlock returns ERROR_NOT_LOCKED.
                    lib.VirtualUnlock(start + lo * _PAGE, (hi - lo) * _PAGE)
        start = end
