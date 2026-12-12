"""Memory policy and capacity accounting for a single generation-device cache."""

import sys
import weakref
from typing import TYPE_CHECKING, Iterable, Optional

import psutil
import torch

from invokeai.app.util.torch_cuda_allocator import expandable_segments_enabled
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.util.devices import (
    TorchDevice,
    _host_memory_available,
    device_has_dedicated_vram,
    device_is_integrated_cuda,
)

if TYPE_CHECKING:
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

# Size of a GB in bytes.
GB = 2**30

# Size of a MB in bytes.
MB = 2**20

# Default RAM-cache sizing constants. These are used both by the per-device heuristic
# (_calc_ram_available_to_model_cache) and by the multi-GPU global budget cap
# (ModelManagerService.build_model_manager), so the two stay consistent.
#
# - RAM_CACHE_SYSTEM_FRACTION: fraction of total system RAM the model cache may use by default.
# - RAM_CACHE_BASELINE_BYTES:  assumed non-model RAM used by InvokeAI itself, reserved before sizing.
# - MIN_RAM_CACHE_BYTES:       absolute floor so the cache is never sized uselessly small.
RAM_CACHE_SYSTEM_FRACTION = 0.5
RAM_CACHE_BASELINE_BYTES = 2 * GB
MIN_RAM_CACHE_BYTES = 4 * GB


class MemoryManager:
    """One cache's memory policy, sharing its lock, records and process-wide RAM accounting.

    The cache owns this manager. A reference back must not delay weight release or keep a
    dead peer registered. RamBudget and calibration need the original cache's identity.
    """

    def __init__(
        self,
        cache: "ModelCache",
        *,
        execution_device_working_mem_gb: float,
        max_ram_cache_size_gb: float | None,
        max_vram_cache_size_gb: float | None,
        reserve_vram_gb: float,
    ):
        self._cache_ref = weakref.ref(cache)
        self._execution_device_working_mem_gb = execution_device_working_mem_gb
        self._max_vram_cache_size_gb = max_vram_cache_size_gb
        self._reserve_vram_gb = reserve_vram_gb
        self.local_ram_cache_size_bytes = self._calc_ram_available_to_model_cache(max_ram_cache_size_gb)

    @property
    def _cache(self) -> "ModelCache":
        cache = self._cache_ref()
        if cache is None:
            raise ReferenceError("The model cache has been released")
        return cache

    @property
    def ram_cache_size_bytes(self) -> int:
        budget = self._cache._ram_budget
        return budget.max_bytes if budget is not None else self.local_ram_cache_size_bytes

    @staticmethod
    def host_memory_available() -> int:
        """Live host headroom after accounting for pending page locks."""
        return weight_streaming.PINNED_STORAGES.host_memory_available(_host_memory_available)

    def _working_mem_reserve(self, working_mem_bytes: Optional[int]) -> int:
        """The working memory a lock keeps free: the request, but never less than `device_working_mem_gb`."""
        default = int(self._execution_device_working_mem_gb * GB)
        return max(working_mem_bytes or default, default)

    def device_reserve_bytes(self, working_mem_bytes: int | None) -> int:
        """Headroom kept for the operation and the system, including when pinning host pages."""
        return self._working_mem_reserve(working_mem_bytes) + int(self._reserve_vram_gb * GB)

    def _shared_memory_diagnostic(self, working_mem_bytes: Optional[int], extra_reserve: int = 0) -> tuple[str, str]:
        """The (detail, advice) of a shared-memory refusal message: what the host has free and what
        the cache's reservations hold back from it, then what the user can change.

        Re-samples the host figure and prices what `_get_vram_available` subtracts from it: the
        working-memory reserve with any `extra_reserve` the caller added on top, and `reserve_vram_gb`
        under its own name. So a refusal that reports zero usable memory also says how much of the
        free RAM the reservations hold back. The `max_cache_vram_gb` cap is named only when it is the
        binding limit (`_vram_cap_binds`), with the bytes the cache already holds on the device, which
        count against it; the advice then points at the cap, because telling that user to free RAM
        sends them after memory they already have free.
        Only reached when raising: re-sampling costs nothing next to that.

        Raise-proof: it runs on the way out of a refusal, and a sampler failing at that instant must
        not replace the refusal with the sampler's own error. The cap is judged before the host
        figure is sampled for display, so a failure of that sample does not hide a binding cap.
        """
        working_mem = self._working_mem_reserve(working_mem_bytes) + extra_reserve
        held = f"{working_mem / MB:.2f}MB held back for working memory (`device_working_mem_gb`)"
        reserve_vram_bytes = int(self._reserve_vram_gb * GB)
        if reserve_vram_bytes > 0:
            held += f" and {reserve_vram_bytes / MB:.2f}MB for `reserve_vram_gb`"
        cap_binds, in_use = False, 0
        try:
            cap_binds = self._vram_cap_binds(working_mem_bytes)
            in_use = self._get_vram_in_use() if cap_binds else 0
        except Exception:
            pass
        windows_cuda = sys.platform == "win32" and device_is_integrated_cuda(self._cache.execution_device)
        resource = "CUDA allocation headroom (including the Windows commit limit)" if windows_cuda else "host memory"
        try:
            free = self._integrated_cuda_free() if windows_cuda else self.host_memory_available()
            detail = f"{free / MB:.2f}MB of {resource} is free, with {held}"
        except Exception:
            detail = f"{resource} could not be sampled, with {held}"
        remedies = "use a smaller or more heavily quantized model, or lower `device_working_mem_gb`"
        if not cap_binds:
            release = "Close applications using CUDA memory or system commit" if windows_cuda else "Free up RAM"
            return detail, f"{release}, {remedies}."
        assert self._max_vram_cache_size_gb is not None
        cap_bytes = int(self._max_vram_cache_size_gb * GB)
        detail += f", and `max_cache_vram_gb` limits the cache, working memory included, to {cap_bytes / MB:.2f}MB"
        if in_use > 0:
            detail += f", of which {in_use / MB:.2f}MB is already in use on the device"
        return detail, f"Raise or unset `max_cache_vram_gb`, {remedies}."

    @staticmethod
    def _trim_past_busy_peer() -> bool:
        """Whether a trim runs despite a busy peer device: where a driver allocation that does not fit hangs instead of
        failing (Windows), waiting would leave the node short of memory it cannot do without; see
        `_release_allocator_blocks_for_reserve`."""
        return sys.platform == "win32"

    def _uses_cuda_async_pool(self) -> bool:
        """Whether this cache's device allocates from a cudaMallocAsync pool.

        That backend reports no inactive splits and `empty_cache()` (`cudaMemPoolTrimTo`) returns only chunks without
        a live allocation, so a pool's unused bytes say nothing about what the driver would get back. CPU-only torch
        builds have no allocator backend to ask.
        """
        return (
            self._cache.execution_device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.get_allocator_backend() == "cudaMallocAsync"
        )

    def _weight_move_room(self, working_mem_bytes: Optional[int], host_scratch: int) -> int:
        """A blocking transfer's staging buffer competes with Linux shared RAM, outside the VRAM cache cap."""
        if not host_scratch:
            return self._get_vram_available(working_mem_bytes)
        return min(
            self._integrated_cuda_budget_limits(
                working_mem_bytes, self._max_vram_cache_size_gb is not None, host_scratch=host_scratch
            )
        )

    def _get_vram_available(self, working_mem_bytes: Optional[int], honor_cap: bool = True) -> int:
        """Calculate the amount of additional VRAM available for the cache to use (takes into account the working
        memory).

        `honor_cap=False` measures the device instead of `max_vram_cache_size_gb`: see
        `_get_physical_vram_available`.
        """
        capped = honor_cap and self._max_vram_cache_size_gb is not None
        device = self._cache.execution_device
        if device_is_integrated_cuda(device):
            return min(self._integrated_cuda_budget_limits(working_mem_bytes, capped))
        if capped:
            return self._get_vram_cap_room(working_mem_bytes)

        available = TorchDevice.memory_available_to_process(device) - self._get_vram_in_use()
        if device_has_dedicated_vram(device):
            available += self._get_reclaimable_allocator_bytes()
        return available - self.device_reserve_bytes(working_mem_bytes)

    def _cuda_driver_free(self) -> int:
        device = self._cache.execution_device
        if device_is_integrated_cuda(device):
            return self._integrated_cuda_free()
        free, _ = TorchDevice.cuda_mem_get_info(device)
        return free

    def _integrated_cuda_free(self) -> int:
        return TorchDevice.integrated_cuda_memory_free(
            self._cache.execution_device, after_pending_pins=weight_streaming.PINNED_STORAGES.host_memory_available
        )

    def _integrated_cuda_budget_limits(
        self, working_mem_bytes: Optional[int], capped: bool, trim_credit: int = 0, *, host_scratch: int = 0
    ) -> tuple[int, int]:
        """Room under the host pool and device-only constraints, from one sample of each."""
        host, device = TorchDevice.integrated_cuda_memory_limits(
            self._cache.execution_device, after_pending_pins=weight_streaming.PINNED_STORAGES.host_memory_available
        )
        adjustment = self._get_reclaimable_allocator_bytes() - self.device_reserve_bytes(working_mem_bytes)
        # A pending allocator trim can improve the physical limits. Freeing the weights already
        # improved the cache cap, so apply that cap after crediting the trim.
        adjustment += trim_credit
        device += adjustment
        if capped:
            device = min(device, self._get_vram_cap_room(working_mem_bytes))
        # Torch can reuse its allocator blocks for destinations. CPU scratch needs actual host pages.
        host_room = host + adjustment - host_scratch
        if host_scratch > host:
            host_room = min(host_room, host - host_scratch)
        return host_room, device

    def _get_vram_cap_room(self, working_mem_bytes: Optional[int]) -> int:
        """What `max_cache_vram_gb` still leaves the cache: the cap less the working-memory reserve, the bytes the
        cache holds on the device and `reserve_vram_gb`. Only meaningful with the cap set.

        It samples no host memory. On integrated CUDA the budget is the smaller of this and the pool's room, so
        which of the two binds is decided against a single pool sample: two samples of the pool can differ by a
        page and name the wrong one.
        """
        assert self._max_vram_cache_size_gb is not None
        return (
            int(self._max_vram_cache_size_gb * GB)
            - self.device_reserve_bytes(working_mem_bytes)
            - self._get_vram_in_use()
        )

    def _vram_cap_binds(self, working_mem_bytes: Optional[int]) -> bool:
        """Whether `max_cache_vram_gb`, not free memory, is what limits the cache's budget right now.

        On integrated CUDA the budget is the smaller of the cap's room and the pool's, so the cap binds when its
        room is no larger. On any other device a set cap is the whole budget.
        """
        if self._max_vram_cache_size_gb is None:
            return False
        if not device_is_integrated_cuda(self._cache.execution_device):
            return True
        return self._get_vram_cap_room(working_mem_bytes) <= self._get_vram_available(
            working_mem_bytes, honor_cap=False
        )

    def _inactive_cuda_split_bytes(self) -> int:
        """Bytes held in free blocks of partially occupied native CUDA segments."""
        try:
            return int(torch.cuda.memory_stats(self._cache.execution_device).get("inactive_split_bytes.all.current", 0))
        except RuntimeError:
            return 0

    def _get_reclaimable_allocator_bytes(self) -> int:
        """Bytes the torch caching allocator holds for this device but is not using, excluding
        inactive-split slack (free space inside partially-occupied segments, which cannot serve a
        large contiguous allocation and which empty_cache() cannot return to the driver).

        Best-effort: 0 when the backend does not expose allocator stats, and 0 under
        expandable-segments mode — there, freed blocks inside a segment are NOT counted as
        inactive splits and a large allocation cannot use the holes, so the whole
        (reserved - allocated) figure is untrustworthy (a measured hard OOM on an allocation the
        credited budget claimed would fit). empty_cache() does unmap the freed pages, which is why
        `_offload_unlocked_models` runs one after each offload in that mode; what it cannot do is
        make the credit trustworthy before it runs.

        Likewise 0 under cudaMallocAsync (`_uses_cuda_async_pool`): the pool reports no inactive splits, so a
        fragmented pool's whole reserved-minus-allocated gap would count while a trim can return only the chunks
        without a live allocation.
        """
        if expandable_segments_enabled() or self._uses_cuda_async_pool():
            return 0
        device = self._cache.execution_device
        try:
            if device.type == "cuda":
                reserved = torch.cuda.memory_reserved(device)
                allocated = torch.cuda.memory_allocated(device)
                stats = torch.cuda.memory_stats(device)
            elif device.type == "xpu":
                reserved = torch.xpu.memory_reserved(device)
                allocated = torch.xpu.memory_allocated(device)
                stats = torch.xpu.memory_stats(device)
            else:
                return 0
            inactive_split = int(stats.get("inactive_split_bytes.all.current", 0))
            return max(0, int(reserved) - int(allocated) - inactive_split)
        except Exception:
            return 0

    def _get_physical_vram_available(self, working_mem_bytes: Optional[int] = None) -> int:
        """VRAM a load *outside* the cache can still take on the execution device, less the working-memory reserve
        (`working_mem_bytes`, never less than the configured one).

        Unlike `_get_vram_available`, this ignores `max_vram_cache_size_gb`: the cap limits how much of the card the
        cache may occupy, but an out-of-cache model (e.g. the BitsAndBytes-quantized Qwen encoder) is not subject to
        it - its only limit is what the device physically has free. Measuring the cap here would report a shortfall
        on every run and offload every unlocked model regardless of how much room the card has.

        The device measurement is the same one `lock()` budgets from, including its credit for the allocator's
        reclaimable reserve (`_get_reclaimable_allocator_bytes`), where offloaded weights sit until the offload's
        `empty_cache()`; under expandable segments and cudaMallocAsync there is no credit, and the offload trims after
        each model. Crediting the raw reserved-minus-allocated figure instead over-reports in both and by
        intra-segment slack — the measured-OOM cases that helper exists to exclude.
        """
        return self._get_vram_available(working_mem_bytes, honor_cap=False)

    def calibration_capacity(self) -> int:
        """What the measured lock of a working-memory calibration can get on the execution device, its working memory
        and the model it locks together: `_get_vram_available` without a working-memory reserve, which the calibration
        sizes itself, as it stands once the calibration's pre-lock offload (`offload_unlocked_models_from_vram`) ran.

        On a device with dedicated VRAM that offload attempts every other unlocked model, so what successfully leaves
        the cache's device counts as available. A host-memory refusal may leave one resident. On one whose memory is
        system RAM (MPS, an integrated GPU) it moves nothing, so what is allocated now stays subtracted, as the lock
        subtracts it. Within `max_vram_cache_size_gb` (the lock budgets
        against the cap; the device must still hold it), less `reserve_vram_gb`. Non-expandable integrated CUDA includes
        the allocator's reclaimable credit in both capped and uncapped budgets, matching `_get_vram_available()`.
        """
        device = self._cache.execution_device
        live = 0 if device_has_dedicated_vram(device) else self._get_vram_in_use()
        if device_is_integrated_cuda(device):
            available = self._integrated_cuda_free() + self._get_reclaimable_allocator_bytes()
        else:
            available = TorchDevice.memory_available_to_process(device) - live
        if self._max_vram_cache_size_gb is not None:
            available = min(available, int(self._max_vram_cache_size_gb * GB) - live)
        return available - int(self._reserve_vram_gb * GB)

    def _get_vram_in_use(self) -> int:
        """Get the amount of VRAM currently in use by the cache."""
        device = self._cache.execution_device
        if device.type == "cuda":
            # Must be queried for THIS cache's execution device, not the process-current device. In
            # multi-GPU mode each worker calls torch.cuda.set_device for its own GPU, so the current
            # device flips between workers; querying without the device argument can read a different
            # (e.g. idle) GPU's allocation. That breaks the cancellation in _get_vram_available
            # (which adds vram_allocated(execution_device)), inflating "available" toward total VRAM
            # so the cache never offloads - causing VRAM OOMs that ignore device_working_mem_gb.
            return torch.cuda.memory_allocated(device)
        elif device.type == "xpu":
            # Same per-device requirement as CUDA above.
            return torch.xpu.memory_allocated(device)
        elif device.type == "mps":
            return torch.mps.current_allocated_memory()
        else:
            raise ValueError(f"Unsupported execution device type: {device.type}")

    def _calc_ram_available_to_model_cache(self, max_ram_cache_size_gb: float | None) -> int:
        """Calculate the amount of RAM available for the cache to use."""
        if max_ram_cache_size_gb is not None:
            self._cache._logger.info(f"Using user-defined RAM cache size: {max_ram_cache_size_gb} GB.")
            return int(max_ram_cache_size_gb * GB)

        # Heuristics for dynamically calculating the RAM cache size, **in order of increasing priority**:
        # 1. As an initial default, use 50% of the total RAM for InvokeAI.
        #   - Assume a 2GB baseline for InvokeAI's non-model RAM usage, and use the rest of the RAM for the model cache.
        # 2. On a system with a lot of RAM, users probably don't want InvokeAI to eat up too much RAM.
        #    There are diminishing returns to storing more and more models. So, we apply an upper bound. (Keep in mind
        #    that most OSes have some amount of disk caching, which we still benefit from if there is excess memory,
        #    even if we drop models from the cache.)
        #    - On systems without a CUDA device, the upper bound is 32GB.
        #    - On systems with CUDA, the upper bound is 1x the device-reported pool (less working memory).
        #      For integrated CUDA, that pool is shared with the host and bounds both cache and device use.
        # 3. Absolute minimum of 4GB.

        # NOTE(ryand): We explored dynamically adjusting the RAM cache size based on memory pressure (using psutil), but
        # decided against it for now, for the following reasons:
        # - It was surprisingly difficult to get memory metrics with consistent definitions across OSes. (If you go
        #   down this path again, don't underestimate the amount of complexity here and be sure to test rigorously on all
        #   OSes.)
        # - Making the RAM cache size dynamic opens the door for performance regressions that are hard to diagnose and
        #   hard for users to understand. It is better for users to see that their RAM is maxed out, and then override
        #   the default value if desired.

        # Lookup the total VRAM size for the CUDA or XPU execution device. CUDA's integrated
        # devices need the allocation total from mem_get_info(): on Spark, device properties can
        # expose only the dedicated carveout while CUDA allocations may use the combined pool.
        # This creates a CUDA context at startup, unlike the property query, but is required for
        # the cache cap to match the allocation budget used by runtime admission. XPU keeps the
        # property query because its mem_get_info() path may not be available on all systems.
        total_vram_bytes: int | None = None
        device = self._cache.execution_device
        if device.type == "cuda":
            integrated_cuda = device_is_integrated_cuda(device)
            properties = torch.cuda.get_device_properties(device)
            if integrated_cuda:
                _, total_vram_bytes = TorchDevice.cuda_mem_get_info(device)
                if self._max_vram_cache_size_gb is not None:
                    total_vram_bytes = min(total_vram_bytes, int(self._max_vram_cache_size_gb * GB))
                    return max(total_vram_bytes - int(self._execution_device_working_mem_gb * GB), 0)
                return max(total_vram_bytes - int(self._execution_device_working_mem_gb * GB), MIN_RAM_CACHE_BYTES)
            total_vram_bytes = properties.total_memory
        elif device.type == "xpu" and device_has_dedicated_vram(device):
            # A total of 0 means "unknown" (the device couldn't report total_memory). Treat it like
            # the CPU case (None) so the RAM heuristic below doesn't compute a negative cache cap.
            #
            # Integrated GPUs are excluded above: their total_memory is a share of system RAM, so
            # capping the RAM cache at "1x VRAM" would cap RAM against itself (heuristic 2).
            total_vram_bytes = int(torch.xpu.get_device_properties(device).total_memory) or None

        # Apply heuristic 1.
        # ------------------
        heuristics_applied = [1]
        total_system_ram_bytes = psutil.virtual_memory().total
        # Assumed baseline RAM used by InvokeAI for non-model stuff.
        baseline_ram_used_by_invokeai = RAM_CACHE_BASELINE_BYTES
        ram_available_to_model_cache = int(
            total_system_ram_bytes * RAM_CACHE_SYSTEM_FRACTION - baseline_ram_used_by_invokeai
        )

        # Apply heuristic 2.
        # ------------------
        max_ram_cache_size_bytes = 32 * GB
        if total_vram_bytes is not None:
            if self._max_vram_cache_size_gb is not None:
                max_ram_cache_size_bytes = int(self._max_vram_cache_size_gb * GB)
            else:
                max_ram_cache_size_bytes = total_vram_bytes - int(self._execution_device_working_mem_gb * GB)
        if ram_available_to_model_cache > max_ram_cache_size_bytes:
            heuristics_applied.append(2)
            ram_available_to_model_cache = max_ram_cache_size_bytes

        # Apply heuristic 3.
        # ------------------
        if ram_available_to_model_cache < MIN_RAM_CACHE_BYTES:
            heuristics_applied.append(3)
            ram_available_to_model_cache = MIN_RAM_CACHE_BYTES

        self._cache._logger.info(
            f"Calculated model RAM cache size: {ram_available_to_model_cache / MB:.2f} MB. Heuristics applied: {heuristics_applied}."
        )
        return ram_available_to_model_cache

    @staticmethod
    def calc_system_ram_headroom_bytes() -> int:
        """The default system-wide cap on TOTAL model-cache RAM, leaving headroom for the OS.

        This is the maximum RAM the model caches should collectively use when the user has not set an
        explicit `max_cache_ram_gb`. It mirrors heuristic 1 of `_calc_ram_available_to_model_cache`
        (a fraction of system RAM, less InvokeAI's baseline) with the same minimum floor.

        In multi-GPU mode there is one cache per device, and each device's heuristic independently
        allows up to this fraction of system RAM; summed across N devices that would claim ~Nx as
        much RAM and cause the system to swap. The model manager uses this value to cap that sum so a
        safe amount of RAM is always left for the OS and other processes.
        """
        total_system_ram_bytes = psutil.virtual_memory().total
        return max(
            int(total_system_ram_bytes * RAM_CACHE_SYSTEM_FRACTION) - RAM_CACHE_BASELINE_BYTES,
            MIN_RAM_CACHE_BYTES,
        )

    def _get_ram_in_use(self) -> int:
        """Get the amount of RAM currently in use.

        With a shared RamBudget attached, this returns the deduplicated, system-wide total across all
        per-device caches (shared model weights counted once). Without one, it returns this cache's
        local sum.
        """
        budget = self._cache._ram_budget
        if budget is not None:
            return budget.total_in_use()
        return sum(ce.cached_model.total_bytes() for ce in self._cache._cached_models.values())

    def _get_ram_available(self) -> int:
        """Get the amount of RAM available for the cache to use."""
        budget = self._cache._ram_budget
        if budget is not None:
            return budget.available()
        return self.local_ram_cache_size_bytes - self._get_ram_in_use()

    def _integrated_eviction_bytes(self, entry: CacheRecord) -> tuple[int, int]:
        """Upper bounds on shared-pool and device bytes released by dropping the whole entry."""
        cached = entry.cached_model
        device_bytes = cached.cur_vram_bytes()
        if isinstance(cached, CachedModelOnlyFullLoad) and cached.get_cpu_state_dict() is not None:
            shadow_bytes = cached.cpu_state_dict_bytes()
            pool_bytes = shadow_bytes + max(device_bytes, cached.total_bytes() - shadow_bytes)
        else:
            pool_bytes = cached.total_bytes() + (device_bytes if cached.get_cpu_state_dict() is not None else 0)
        if isinstance(cached, CachedModelWithPartialLoad):
            buffer_pool, buffer_device = cached.non_persistent_eviction_bytes(self._cache.execution_device)
            pool_bytes += buffer_pool
            device_bytes += buffer_device
        return pool_bytes, device_bytes

    def _integrated_eviction_ceiling(self, entries: Iterable[CacheRecord]) -> tuple[int, int]:
        """Maximum pool and device bytes the caller's eligible whole-entry drops could return."""
        pool_bytes = device_bytes = 0
        for entry in entries:
            pool, device = self._integrated_eviction_bytes(entry)
            pool_bytes += pool
            device_bytes += device
        return pool_bytes, device_bytes

    @staticmethod
    def _has_sound_host_eviction_ceiling(cache_entry: CacheRecord) -> bool:
        """Whether the cached model's byte count is a usable upper bound for host reclamation."""
        cached_model = cache_entry.cached_model
        return cached_model.total_bytes() > 0 and isinstance(cached_model.model, torch.nn.Module)
