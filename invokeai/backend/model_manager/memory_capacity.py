"""Physical memory budgets for inference decisions made outside a model lock.

Attention and quantization also import this module. Keep model loading out of the import path,
since registering the loaders imports those same kernels.
"""

from typing import Literal

import psutil
import torch

from invokeai.backend.util import wddm
from invokeai.backend.util.devices import (
    TorchDevice,
    device_has_dedicated_vram,
    device_is_integrated_cuda,
    windows_cuda_free_bytes,
)


def execution_capacity_bytes(
    device: torch.device, *, purpose: Literal["prefix_cache", "vae_tile", "vae_pretile", "reference_encode"]
) -> int | None:
    """Capacity against which the caller compares an operation's peak or persistent tensor size.

    None means the operation has no device-size limit. Zero live headroom is a real limit,
    even for a prefix cache that normally tolerates an unknown card size. The XPU device
    total bounds a full pass, but on integrated XPU it is a share of host RAM and does not
    constrain the choice of tile size or whether to keep the prefix.
    """
    if device.type == "cuda":
        if device_is_integrated_cuda(device):
            from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager

            return MemoryManager.integrated_cuda_free(device)
        total = int(torch.cuda.get_device_properties(device).total_memory)
        if purpose == "vae_pretile":
            return _resident_capacity_bytes(device, total)
    elif device.type == "xpu":
        if purpose in ("prefix_cache", "vae_tile") and not device_has_dedicated_vram(device):
            return None
        total = int(torch.xpu.get_device_properties(device).total_memory)
    else:
        return None
    return None if purpose == "prefix_cache" and total == 0 else total


def _resident_capacity_bytes(device: torch.device, total: int) -> int:
    """How much of a full VAE pass Windows can keep resident after trimming model weights.

    WDDM can lower this process's budget below its own residency. On a 16 GiB RX 9060 XT
    the budget fell to 7.62 GiB with 12 GiB still resident. Trimming can make that space
    available for the decode, but CurrentUsage alone also counts pages already evicted.
    If either reading is unavailable, use the budget alone. WDDM may still miss pressure
    from other processes until this process grows into memory they hold.
    """
    local = wddm.local_video_memory(device)
    if local is None:
        return total
    budget, usage = local
    if usage is not None:
        paged = wddm.paged_bytes(device)
        if paged is not None:
            budget = max(budget, usage - paged)
    return min(total, budget)


def untiled_decode_limit_bytes(
    device: torch.device, vram_fraction: float, *, recoverable_bytes: int, reserve_bytes: int
) -> int | None:
    """The largest untiled VAE decode, in bytes, that `device` takes without paging; None where there is no such limit
    (`execution_capacity_bytes` for ``vae_pretile``). The model cache supplies `recoverable_bytes` and `reserve_bytes`
    (`MemoryManager.untiled_pass_limit_bytes`).

    The smaller of two figures. One is `vram_fraction` of the capacity: a decode that fits beside what is not ours is
    tiled as before, on every platform (a tiled decode is not pixel-identical). The other is the room the decode has
    beside what is not ours, less `reserve_bytes`, which the model cache keeps free too. The room is the capacity,
    and on Windows with an NVIDIA card at most NVML's free figure (`windows_cuda_free_bytes`) plus the
    `recoverable_bytes` the cache can give back for this decode: what this process holds is not all of that, since
    locked models, the decode's own weights and live tensors stay. The fraction is not applied to the room: it is
    already net of the desktop and the driver. Nor is `_WINDOWS_UNOBTAINABLE_FREE_BYTES` taken off: most estimates
    carry a margin of their own, and counting both would tile decodes that fit (a 1536px FLUX.2 decode on a 12 GiB
    card). The Qwen-Image VAE's estimates are bare measured peaks, so a decode within about 0.5 GiB of the limit can
    still page.

    While some of our own memory is paged out, the NVML room reads too high by that amount. `wddm.process_paged_bytes`
    cannot correct it: on CUDA it also counts page-locked host memory.
    """
    capacity = execution_capacity_bytes(device, purpose="vae_pretile")
    if capacity is None:
        return None
    room = capacity
    if device.type == "cuda":
        free_beside_others = windows_cuda_free_bytes(device)
        if free_beside_others is not None:
            room = min(room, free_beside_others + recoverable_bytes)
    return min(int(vram_fraction * capacity), max(room - reserve_bytes, 0))


def raw_free_bytes(device: torch.device) -> int:
    """Free bytes for attention slicing, using raw driver space before any cache budgeting."""
    if device.type in ("cpu", "mps"):
        return psutil.virtual_memory().free
    if device.type == "cuda":
        return torch.cuda.mem_get_info(device)[0]
    if device.type == "xpu":
        return TorchDevice.xpu_mem_get_info(device)[0]
    raise ValueError(f"unrecognized device {device}")


def cuda_copies_fit(index: int, needed_bytes: int) -> bool:
    """Whether transient copies fit CUDA's driver headroom and reusable allocator blocks.

    Building the allocator's full statistics dict is only worthwhile on a shortfall.
    Inactive splits inside partly used segments cannot serve a large contiguous copy.
    """
    free, _ = TorchDevice.cuda_mem_get_info(torch.device("cuda", index))
    if needed_bytes <= free:
        return True
    stats = torch.cuda.memory_stats(index)
    cached = (
        stats.get("reserved_bytes.all.current", 0)
        - stats.get("allocated_bytes.all.current", 0)
        - stats.get("inactive_split_bytes.all.current", 0)
    )
    # `free` is negative with less than the margin free. Reusing a cached block takes nothing from the driver, so that
    # shortfall does not come off the blocks.
    return needed_bytes <= max(free, 0) + max(cached, 0)


def device_scratch_bytes(device: torch.device, *, host_bytes: int) -> int:
    """Host temporaries compete with device allocations only in a shared pool."""
    return 0 if device_has_dedicated_vram(device) else host_bytes
