"""Physical memory capacity queries for inference decisions.

Attention and quantization also import this module. Keep model loading out of the import path,
since registering the loaders imports those same kernels.
"""

from typing import Literal

import psutil
import torch

from invokeai.backend.util import wddm
from invokeai.backend.util.devices import (
    TorchDevice,
    _host_memory_available,
    device_has_dedicated_vram,
    device_is_integrated_cuda,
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
    return needed_bytes <= free + max(cached, 0)


def device_scratch_bytes(device: torch.device, *, host_bytes: int) -> int:
    """Host temporaries compete with device allocations only in a shared pool."""
    return 0 if device_has_dedicated_vram(device) else host_bytes


def allocation_headroom_bytes(device: torch.device) -> int:
    """Best-effort room for an individual allocation, not a residency budget.

    Credit idle allocator storage optimistically here: unlike a cache residency
    estimate, this guard only rejects allocations that exceed even that room.
    Fragmentation, other work and streaming can still cause a later OOM.
    """
    if device.type == "cpu":
        return _host_memory_available()
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device)
        idle = max(0, torch.cuda.memory_reserved(device) - allocated)
        return max(0, TorchDevice.memory_available_to_process(device) - allocated + idle)
    if device.type == "xpu":
        allocated = torch.xpu.memory_allocated(device)
        idle = max(0, torch.xpu.memory_reserved(device) - allocated)
        if device_has_dedicated_vram(device):
            return max(0, TorchDevice.memory_available_to_process(device) - allocated + idle)
        return _host_memory_available() + idle
    if device.type == "mps":
        idle = max(0, torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory())
        return _host_memory_available() + idle
    raise ValueError(f"Unsupported allocation device: {device.type}")
