"""Physical memory budgets for inference and weight-conversion decisions made without a model's own lock.

Attention and quantization also import this module. Keep model loading out of the import path,
since registering the loaders imports those same kernels.
"""

import sys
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

_NVFP4_DISCRETE_DECODE_SLAB_ELEMENTS = 1 << 22
_NVFP4_UMA_DECODE_SLAB_ELEMENTS = 1 << 20
_GENERATED_FP8_DISCRETE_DECODE_SLAB_ELEMENTS = 1 << 23
_GENERATED_FP8_UMA_DECODE_SLAB_ELEMENTS = 1 << 19
_GENERATED_FP8_CPU_DECODE_SLAB_ELEMENTS = 1 << 17
_FP8_CPU_ACTIVATION_CHUNK_ELEMENTS = 1 << 20
_FP8_CUDA_ACTIVATION_CHUNK_ELEMENTS = 1 << 22
_FP8_CUDA_UMA_ACTIVATION_CHUNK_ELEMENTS = 1 << 19


def nvfp4_decode_slab_elements(device: torch.device | None) -> int | None:
    """NVFP4 decode budget: one tile band on CPU/ROCm, or the measured CUDA device-class budget.

    `None` selects the conservative discrete NVIDIA budget when a streamed forward target is unknown.
    """
    if torch.version.hip is not None:
        return None
    if device is None:
        return _NVFP4_DISCRETE_DECODE_SLAB_ELEMENTS
    if device.type != "cuda":
        return None
    return (
        _NVFP4_UMA_DECODE_SLAB_ELEMENTS if device_is_integrated_cuda(device) else _NVFP4_DISCRETE_DECODE_SLAB_ELEMENTS
    )


def generated_fp8_decode_slab_elements(device: torch.device | None) -> int:
    """Generated FP8 decode budget, preserving CPU/ROCm bounds and reserving for unknown CUDA targets."""
    if torch.version.hip is not None:
        return _GENERATED_FP8_CPU_DECODE_SLAB_ELEMENTS
    if device is None:
        return _GENERATED_FP8_DISCRETE_DECODE_SLAB_ELEMENTS
    if device.type == "cuda":
        return (
            _GENERATED_FP8_UMA_DECODE_SLAB_ELEMENTS
            if device_is_integrated_cuda(device)
            else _GENERATED_FP8_DISCRETE_DECODE_SLAB_ELEMENTS
        )
    return _GENERATED_FP8_CPU_DECODE_SLAB_ELEMENTS


def fp8_activation_chunk_elements(device: torch.device) -> int:
    """FP8 activation budget: preserve CPU/ROCm, use discrete sizing on Windows and discrete CUDA."""
    if device.type != "cuda" or torch.version.hip is not None:
        return _FP8_CPU_ACTIVATION_CHUNK_ELEMENTS
    if sys.platform == "win32" or not device_is_integrated_cuda(device):
        return _FP8_CUDA_ACTIVATION_CHUNK_ELEMENTS
    return _FP8_CUDA_UMA_ACTIVATION_CHUNK_ELEMENTS


def _live_host_capacity_bytes() -> int:
    from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager

    try:
        return MemoryManager.host_memory_available()
    except OSError:
        return 0


def require_host_scratch(needed_bytes: int, *, operation: str) -> None:
    """Refuse standalone host scratch when live headroom is insufficient or unavailable."""
    if needed_bytes > _live_host_capacity_bytes():
        raise MemoryError(f"Insufficient host memory for {operation} ({needed_bytes / 2**20:.2f} MiB).")


def execution_capacity_bytes(
    device: torch.device, *, purpose: Literal["prefix_cache", "vae_tile", "vae_pretile", "reference_encode"]
) -> int | None:
    """Capacity against which the caller compares an operation's peak or persistent tensor size.

    None means the operation has no device-size limit. Zero live headroom is a real limit,
    even for a prefix cache that normally tolerates an unknown card size. The XPU device
    total bounds a full pass, but on integrated XPU it is a share of host RAM and does not
    constrain the choice of tile size or whether to keep the prefix. A CPU reference encode is bounded by the
    live free host memory, which counts as zero if the OS cannot report it.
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
    elif device.type == "cpu" and purpose == "reference_encode":
        # The cache places nothing for a CPU VAE, so the live free host memory is the only bound on the encode.
        return _live_host_capacity_bytes()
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
    device: torch.device, vram_fraction: float, *, room_bytes: int | None, reserve_bytes: int
) -> int | None:
    """The largest untiled VAE decode, in bytes, that `device` takes without paging; None where there is no such limit
    (`execution_capacity_bytes` for ``vae_pretile``). The model cache supplies `room_bytes` and `reserve_bytes`
    (`MemoryManager.untiled_pass_limit_bytes`).

    The smaller of two figures. One is `vram_fraction` of the capacity: a decode that fits beside what is not ours is
    tiled as before, on every platform (a tiled decode is not pixel-identical). The other is the room the decode has
    beside what is not ours, less `reserve_bytes`, which the model cache keeps free too. The room is the capacity,
    and at most `room_bytes` where other programs' memory is known (Windows with an NVIDIA card), else None: NVML's free
    figure (`windows_cuda_free_bytes`) and what the cache can give back for this decode. What this process holds is not
    all of that, since locked models, the decode's own weights and live tensors stay. The fraction is not applied to the
    room: it is already net of the desktop and the driver. Nor is `_WINDOWS_UNOBTAINABLE_FREE_BYTES` taken off: most
    estimates carry a margin of their own, and counting both would tile decodes that fit (a 1536px FLUX.2 decode on a
    12 GiB card). The Qwen-Image VAE's estimates are bare measured peaks, so a decode within about 0.5 GiB of the limit
    can still page.

    While some of our own memory is paged out, the NVML room reads too high by that amount. `wddm.process_paged_bytes`
    cannot correct it: on CUDA it also counts page-locked host memory.
    """
    capacity = execution_capacity_bytes(device, purpose="vae_pretile")
    if capacity is None:
        return None
    room = capacity if room_bytes is None else min(capacity, room_bytes)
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


def conversion_driver_free(device: torch.device) -> tuple[int | None, bool]:
    """Raw driver headroom a CUDA-assisted weight conversion may stage into.

    The flag says whether host temporaries share that pool.
    """
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        return None, False
    free_bytes, _total_bytes = torch.cuda.mem_get_info(device)
    return int(free_bytes), device_is_integrated_cuda(device)


def qualified_cuda_conversion_free(
    device: torch.device, *, capability: tuple[int, int], name: str | None
) -> int | None:
    """Headroom on a known integrated NVIDIA CUDA device."""
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        return None
    properties = torch.cuda.get_device_properties(device)
    if (properties.major, properties.minor) != capability or (
        name is not None and getattr(properties, "name", None) != name
    ):
        return None
    if getattr(properties, "is_integrated", None) != 1:
        return None
    # Integrated encoder plans were measured against this limit before pending page registrations.
    return int(TorchDevice.integrated_cuda_memory_free(device))


def discrete_cuda_supported(properties: object) -> bool:
    """Whether the selected NVIDIA GPU has dedicated VRAM, native BF16 and PyTorch CUDA kernels."""
    name = getattr(properties, "name", None)
    integrated = getattr(properties, "is_integrated", None)
    total_memory = getattr(properties, "total_memory", None)
    major, minor = getattr(properties, "major", None), getattr(properties, "minor", None)
    if (
        not isinstance(name, str)
        or not name.strip()
        or not name.isprintable()
        or name.strip().casefold() in {"unknown", "n/a", "none"}
        or type(integrated) not in (int, bool)
        or integrated != 0
        or type(total_memory) is not int
        or total_memory < 2**20
        or type(major) is not int
        or major < 8
        or type(minor) is not int
        or not 0 <= minor <= 9
    ):
        return False
    # A base cubin runs on higher minor SMs within its own major version.
    arch_list = torch.cuda.get_arch_list()
    return any(f"sm_{major}{compiled_minor}" in arch_list for compiled_minor in range(minor + 1))


def discrete_cuda_conversion_free(device: torch.device) -> int | None:
    """Sample live headroom on the selected qualified GPU before the conversion planner's safety margin."""
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_available():
        return None
    index = device.index
    if index is None:
        index = torch.cuda.current_device()
        device = torch.device("cuda", index)
    if not 0 <= index < torch.cuda.device_count() or not discrete_cuda_supported(
        torch.cuda.get_device_properties(device)
    ):
        return None
    free, total = torch.cuda.mem_get_info(device)
    if not (type(free) is int and type(total) is int and total > 0 and 0 <= free <= total):
        return None
    nvml_free = windows_cuda_free_bytes(device)
    return min(free, nvml_free) if nvml_free is not None else free
