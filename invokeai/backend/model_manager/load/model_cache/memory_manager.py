"""Memory policy and capacity accounting for a single generation-device cache."""

import gc
import sys
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Collection, Iterable, Optional

import psutil
import torch

from invokeai.app.util.torch_cuda_allocator import expandable_segments_enabled
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
    HostMemoryAdmissionError,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.util.devices import (
    EmptyCacheOutcome,
    TorchDevice,
    _host_memory_available,
    device_has_dedicated_vram,
    device_is_integrated_cuda,
)
from invokeai.backend.working_memory import probe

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


# Below this, torch's releasable cache cannot matter to the driver's share of a working-memory reserve (kernel modules
# and library workspaces run to hundreds of MB), and releasing it would cost a device synchronization per lock. The
# same size is the least shortfall worth a trim, or a rescue offload, to close.
_MIN_RELEASABLE_FOR_RESERVE = 256 * MB

# The least a follow-up step asks a partly offloaded model for (`_offload_unlocked_models`). The driver gets memory back
# in allocator chunks (segments of 2-20 MB and up, pool chunks, pages unmapped late), so a step for a remainder of a few
# MB can return nothing, and doubling up from it takes several steps to reach a chunk. 64 MB covers in one step the
# 35-55 MB left after a VAE's partial offload (as measured), and costs at most that much re-streaming later.
_MIN_FOLLOW_UP_OFFLOAD = 64 * MB


# Stages of an integrated-CUDA offload, in the order `_offload_unlocked_models` walks them.
_UNLOAD_SHORTFALL, _UNLOAD_REST, _DROP_IDLE, _REVISIT_CPU = range(4)


@dataclass(frozen=True)
class CacheClearResult:
    models_cleared: int
    bytes_freed: int
    vram_release_refused: bool  # the device refused to return its cached blocks after the drop
    ram_headroom_satisfied: bool = True  # enough configured and live host RAM remained for the request


@dataclass
class OffloadLedger:
    """Pending allocator releases for one request. A paced lock shares one ledger across `lock` and every
    `continue_lock`. A `make_room_in_vram` call, reserve release or cold-load host sweep can each have their own.

    `peer_trim_left`: whether the request may still run its one trim past a busy peer device (`MemoryManager._force_trim`).
    A lock's passes share one; its reserve release on Windows renews it, since a reserve left short hangs there.
    `raise_on_failure`: that trim raises a backend failure instead of logging it (the reserve release on Windows).
    `deferred_bytes` tracks offloaded or evicted weights and unused pool bytes awaiting a deferred trim.
    With an async pool or expandable segments, each paced pass would otherwise offload the same shortfall again
    because the driver still sees those pages as occupied. A release settles them when `TorchDevice.release_epoch`
    moves past `deferred_epoch`, the count before the first deferral. Another device's later deferral or a refused
    release neither settles nor revives them.

    `_offload_unlocked_models` caps credit at the pool's measured unused bytes because the load can reuse them.
    `make_room` uses pending device bytes only to limit eviction. Host admission needs measured headroom.
    """

    peer_trim_left: bool = True
    raise_on_failure: bool = False
    deferred_bytes: int = 0
    deferred_epoch: int = 0

    def defer(self, nbytes: int, epoch: int) -> None:
        """Credit bytes whose trim a busy device deferred. `epoch` is `TorchDevice.release_epoch()` read before that
        trim was asked for: a release that ran since an earlier deferral has returned those bytes, and one that ran
        in between may have returned these, so neither stays credited."""
        if epoch != self.deferred_epoch:
            self.deferred_bytes = 0
            self.deferred_epoch = epoch
        self.deferred_bytes += nbytes


class MemoryManager:
    """One cache's memory policy, sharing its lock, records and process-wide RAM accounting.

    The cache owns this manager. A reference back must not delay weight release or keep a
    dead peer registered. RamBudget and calibration need the original cache's identity.
    The cache serializes admission and transfers, owns first-use and lock state, and
    performs every entry deletion. A peer's cache lock is only taken non-blocking.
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

    @staticmethod
    def reclaim_after_eviction() -> None:
        """Release unreachable tensors before returning unused allocator blocks."""
        gc.collect()
        TorchDevice.empty_cache()

    def shared_budget_satisfied(self) -> bool:
        budget = self._cache._ram_budget
        return budget is None or budget.available() >= 0

    def reconcile_peers_after_admission(self) -> None:
        """Notify peers only after counting the new entry, in case a busy peer missed the sweep.

        The local sweep exhausted this cache's evictable entries. A self-reconcile now
        might claim the new model before its loader retrieves it. Unlock handles any
        overshoot held by this cache's locked records.
        """
        cache = self._cache
        budget = cache._ram_budget
        if budget is not None and budget.available() < 0:
            for peer in budget.peer_caches(exclude=cache):
                peer.request_budget_reconcile()

    def evict_for_budget(self, is_satisfied: Callable[[], bool], reason: str) -> tuple[int, int]:
        """Drop idle LRU entries for a peer or pending reconcile. Caller holds this cache's lock."""
        cache = self._cache
        models_cleared = bytes_freed = pos = 0
        while pos < len(cache._cache_stack) and not is_satisfied():
            entry = cache._cached_models[cache._cache_stack[pos]]
            if entry.is_locked or entry.live_handles or entry.in_first_use_window:
                pos += 1
                continue
            cache._logger.debug(
                f"Dropping {entry.key} from RAM cache {reason} ({entry.cached_model.total_bytes() / MB:.2f}MB)."
            )
            bytes_freed += cache._delete_cache_entry(entry)
            # The next headroom sample must not count a wrapper retained by this loop.
            del entry
            models_cleared += 1
        return models_cleared, bytes_freed

    @staticmethod
    def _is_evictable_by_make_room(cache_entry: CacheRecord) -> bool:
        """Whether `make_room`'s sweep may drop this entry (guards explained at its use in the
        eviction loop). Shared with the up-front host-admission ceiling so its estimate of what
        eviction could free matches what eviction may free."""
        return (
            not cache_entry.is_locked
            and not cache_entry.live_handles
            and cache_entry.first_use_holds == 0
            and not cache_entry.admission_in_flight
        )

    def host_admission_applies(self) -> bool:
        """Only integrated CUDA constrains construction by live host headroom."""
        return device_is_integrated_cuda(self._cache.execution_device)

    def make_room(
        self, bytes_needed: int, *, check_host_memory: bool = False, host_bytes_needed: int | None = None
    ) -> CacheClearResult:
        """Make room under the cache lock. Construction also needs live host headroom on integrated CUDA."""
        cache = self._cache
        check_host_memory = check_host_memory and self.host_admission_applies()
        cache._logger.debug(f"Making room for {bytes_needed / MB:.2f}MB of RAM.")
        cache._log_cache_state(title="Before dropping models:")

        ram_bytes_available = self._get_ram_available()
        ram_bytes_to_free = max(0, bytes_needed - ram_bytes_available)
        host_bytes_needed = bytes_needed if host_bytes_needed is None else host_bytes_needed

        ledger: OffloadLedger | None = None

        def has_host_headroom(*, include_pending: bool = False) -> bool:
            if not check_host_memory:
                return True
            # Use a fresh sample after eviction. Cache bytes may already be represented by reclaimable
            # file pages, or may still be held by a deferred/refused CUDA allocator release.
            available = self.host_memory_available()
            # Check the epoch after sampling so a concurrent flush cannot count the same pages twice.
            if include_pending and ledger is not None and TorchDevice.release_epoch() == ledger.deferred_epoch:
                available += ledger.deferred_bytes
            return host_bytes_needed <= available

        def has_room() -> bool:
            # A cache cap is an eviction target, not a hard per-model load limit. If one model is
            # larger than the cap, require the cap's worth of cache capacity and let host-memory
            # admission decide whether construction is safe.
            cache_capacity = self.ram_cache_size_bytes
            required_cache_bytes = min(bytes_needed, cache_capacity)
            if required_cache_bytes > self._get_ram_available():
                return False
            # Pending releases can stop local and peer eviction. Admission still requires measured headroom.
            return has_host_headroom(include_pending=True)

        # Up-front host-admission ceiling: on integrated CUDA, eviction only helps admission through
        # the same host sample, so when headroom plus everything this sweep could evict (plus the
        # allocator blocks the no-eviction path below would return to the driver) cannot cover the
        # host request, no eviction sequence can satisfy it. Refusing after evicting anyway would
        # force every later load to reload the idle cache (the retry pattern the Ideogram 4 loader's
        # comments call out to avoid), so return the refusal with the cache intact. Skip this proof
        # when an eligible record has no sound byte estimate: valid cached objects such as tokenizers
        # can retain host memory without a tensor-size estimate, and dropping one may make the next
        # host sample fit. Two other skips keep existing satisfaction paths: with budget peers, their
        # eviction releases host RAM this ceiling cannot sample; the shared-cache cap path is
        # deliberately untouched.
        trim_attempted = False
        if check_host_memory and (cache._ram_budget is None or not cache._ram_budget.peer_caches(exclude=cache)):
            host_available = self.host_memory_available()
            shortfall = host_bytes_needed - host_available
            evictable_bytes = device_bytes = 0
            ceiling_is_sound = True
            if shortfall > 0:
                eligible_keys = [
                    key for key in cache._cache_stack if self._is_evictable_by_make_room(cache._cached_models[key])
                ]
                ceiling_is_sound = all(
                    self._has_sound_host_eviction_ceiling(cache._cached_models[key]) for key in eligible_keys
                )
                if ceiling_is_sound:
                    evictable_bytes, device_bytes = self._integrated_eviction_ceiling(
                        cache._cached_models[key] for key in eligible_keys
                    )
            reclaimable = 0
            if ceiling_is_sound and 0 < evictable_bytes < shortfall:
                must_measure = expandable_segments_enabled() or self._uses_cuda_async_pool()
                try:
                    reserved = torch.cuda.memory_reserved(cache.execution_device)
                    unused = reserved - torch.cuda.memory_allocated(cache.execution_device)
                    if not must_measure and not device_bytes:
                        # CPU-only drops cannot empty a partially occupied native segment.
                        unused -= self._inactive_cuda_split_bytes()
                except RuntimeError:
                    # Without a reliable upper bound a release could cover the remaining shortfall.
                    unused = shortfall
                if must_measure:
                    # Fragmented blocks may stay mapped. Probe once if a trim could change the
                    # decision, without offloading weights for a separate working-memory reserve.
                    if unused + evictable_bytes >= shortfall:
                        trim_attempted = True
                        TorchDevice.empty_cache()
                        host_available = self.host_memory_available()
                else:
                    reclaimable = max(0, unused)
            if (
                ceiling_is_sound
                and evictable_bytes > 0
                and host_available + evictable_bytes + reclaimable < host_bytes_needed
            ):
                cache._logger.debug(
                    f"Refusing {host_bytes_needed / MB:.2f}MB of host admission without evicting: "
                    f"{host_available / MB:.2f}MB of headroom plus {evictable_bytes / MB:.2f}MB evictable "
                    "could not cover it even with an empty cache."
                )
                return CacheClearResult(
                    models_cleared=0,
                    bytes_freed=0,
                    vram_release_refused=False,
                    ram_headroom_satisfied=False,
                )

        ram_bytes_freed = 0
        pos = 0
        models_cleared = 0
        while pos < len(cache._cache_stack):
            # Stop once there is enough room. With a shared RamBudget, re-check the global,
            # deduplicated availability each iteration: evicting a model that other devices still
            # hold frees no RAM (its shared weights stay live until the last reference is released),
            # so a fixed "bytes freed" tally would be wrong. Without a budget, the local tally is
            # exact, so the original cheaper check is kept.
            if check_host_memory:
                if has_room():
                    break
            elif cache._ram_budget is not None:
                if bytes_needed <= self._get_ram_available():
                    break
            elif ram_bytes_freed >= ram_bytes_to_free:
                break

            model_key = cache._cache_stack[pos]
            cache_entry = cache._cached_models[model_key]

            # A first-use hold or live admission claim shields here: a wrapper obtained warm can
            # sit un-entered, or a loader can be between put() and get(), while another model's
            # cold load makes room. Evicting either record would detach it from the holder about
            # to lock it (see CacheRecord.first_use_holds and admission_in_flight). The put()-set
            # grace deliberately does NOT shield from this path (matching its long-standing
            # semantics): its releaser is the loader's own forward progress, not a finalizer, so
            # an orphaned grace must stay reachable by the synchronous eviction paths.
            if self._is_evictable_by_make_room(cache_entry):
                cache._logger.debug(
                    f"Dropping {model_key} from RAM cache to free {(cache_entry.cached_model.total_bytes() / MB):.2f}MB."
                )
                device_bytes_freed = self._integrated_eviction_bytes(cache_entry)[1] if check_host_memory else 0
                epoch = TorchDevice.release_epoch() if device_bytes_freed else 0
                ram_bytes_freed += cache._delete_cache_entry(cache_entry)
                del cache_entry
                models_cleared += 1
                # Device pages stay mapped in torch's allocator until a release runs. If a busy
                # peer defers it, keep evicting only for the shortfall beyond the pending pages.
                if device_bytes_freed > 0 and TorchDevice.empty_cache() is EmptyCacheOutcome.DEFERRED:
                    if ledger is None:
                        ledger = OffloadLedger()
                    ledger.defer(device_bytes_freed, epoch)
            else:
                pos += 1

        needs_peer_eviction = not has_room() if check_host_memory else bytes_needed > self._get_ram_available()
        if cache._ram_budget is not None and needs_peer_eviction:
            # The local sweep stopped, but admission is still short on either shared-cache or
            # live host headroom. The remaining usage may be held by another device cache -
            # e.g. a shared model whose weights stay live because another (possibly idle) cache retains them.
            # Ask each peer to drop its unlocked entries. Whatever still cannot be freed is held by locked
            # (in-use) entries, which release later or cause cold-load admission to refuse safely.
            for peer in cache._ram_budget.peer_caches(exclude=cache):
                if has_room():
                    break
                peer_cleared = peer.evict_unlocked_for_peer(
                    is_satisfied=has_room,
                )
                models_cleared += peer_cleared or 0
            # A peer whose lock was contended (peer_cleared is None) could not be evicted here. In
            # host-headroom mode the caller reports admission failure before construction; in the
            # shared-cap-only path, put() re-checks the budget after counting the new model and records
            # a reconcile request on every peer (see request_budget_reconcile).

        # A cold load can fail host admission even when no cache entry was evicted: on shared-memory
        # CUDA systems, inactive allocator blocks still occupy host pages until returned to the driver.
        # Release eligible blocks once, then resample below; never loop on a permanently insufficient host.
        if check_host_memory and models_cleared == 0 and not trim_attempted and not has_host_headroom():
            self._release_allocator_blocks_for_reserve(None, force=True)

        if models_cleared > 0:
            # There would likely be some 'garbage' to be collected regardless of whether a model was cleared or not, but
            # there is a significant time cost to calling `gc.collect()`, so we want to use it sparingly. (The time cost
            # is high even if no garbage gets collected.)
            #
            # Calling gc.collect(...) when a model is cleared seems like a good middle-ground:
            # - If models had to be cleared, it's a signal that we are close to our memory limit.
            # - If models were cleared, there's a good chance that there's a significant amount of garbage to be
            #   collected.
            #
            # Keep in mind that gc is only responsible for handling reference cycles. Most objects should be cleaned up
            # immediately when their reference count hits 0.
            cache._notify_models_cleared(
                models_cleared=models_cleared,
                bytes_requested=bytes_needed,
                bytes_freed=ram_bytes_freed,
            )
            gc.collect()

        cache._sync_current_stats()

        # Only pay for empty_cache() when this make_room actually dropped something. It is a
        # GLOBAL operation: it takes every device's caching-allocator mutex and hipFree/cudaFrees
        # their cached blocks, and freeing on a device with a long kernel in flight blocks until
        # that kernel completes — with the mutex held, so even a peer worker's ordinary tensor
        # deallocations stall until the step boundary (observed via py-spy on a dual-GPU ROCm
        # box: a no-op make_room during one worker's model load froze the other worker's denoise
        # step for its full duration). make_room runs on every put(), and most of those evict
        # nothing, so the unconditional call turned every submodel load into a cross-GPU stall.
        vram_release_refused = models_cleared > 0 and TorchDevice.empty_cache() is EmptyCacheOutcome.REFUSED
        cache._logger.debug(f"Dropped {models_cleared} models to free {ram_bytes_freed / MB:.2f}MB of RAM.")
        cache._log_cache_state(title="After dropping models:")
        return CacheClearResult(
            models_cleared=models_cleared,
            bytes_freed=ram_bytes_freed,
            vram_release_refused=vram_release_refused,
            ram_headroom_satisfied=has_host_headroom(),
        )

    def _release_allocator_blocks_for_reserve(
        self, working_mem_bytes: Optional[int], ledger: Optional[OffloadLedger] = None, *, force: bool = False
    ) -> bool:
        """Return torch's unused blocks to the driver when the working-memory reserve is not free there.

        `_get_vram_available` counts the blocks torch's caching allocator holds but does not use as available, and
        to torch's own allocations they are. The driver cannot hand them out, though, and part of a node's working
        memory is the driver's: cuDNN loads a convolution engine's kernel module into VRAM the first time it runs
        it. On Windows such an allocation is not refused when it does not fit; the driver keeps retrying while the
        GPU shows 100% load. Measured on an RTX 4090 with torch 2.13: a 1024px FLUX.1 VAE decode (2.4 GiB peak)
        with 2.0 GiB driver-free and 3.0 GiB cached by torch had not finished after 100 s; after `empty_cache()`
        (5.0 GiB driver-free) it took 0.36 s. In a server the same state left decodes running for 25+ minutes.

        Only blocks `empty_cache()` can actually return count, and only a holding that could matter: a partial load
        fills the budget to within a megabyte, so the reserve is short by construction after one, and releasing
        slivers would cost a device synchronization on every lock.

        On Windows the release is forced past a busy peer's deferral, which would otherwise leave the reserve short
        exactly on multi-GPU machines; the peer then stalls for the rest of its step, which beats a hang. A backend
        failure of the forced release raises: the node cannot run as if it had returned anything. Elsewhere an
        allocation that does not fit fails instead of hanging, so the deferral (and the convoy it avoids, see
        `TorchDevice.empty_cache`) stays. A cudaMallocAsync pool has rules of its own:
        `_release_async_pool_for_reserve`, which is the one exception to a lock's one trim past a busy peer: on
        Windows it has a trim of its own (see there).

        `force=True` (the cold-load host-admission retry in `make_room`): run the release even when
        driver-free already covers the reserve, and log the retry reason instead of the reserve shortfall.
        Integrated CUDA measures allocation headroom from host RAM on Linux or the CUDA pool and system commit on
        Windows. Returns True when a release ran.
        """
        cache = self._cache
        if cache.execution_device.type != "cuda":
            return False
        reserve = self._working_mem_reserve(working_mem_bytes)
        driver_free = self._cuda_driver_free()
        if driver_free >= reserve and not force:
            return False
        if self._uses_cuda_async_pool():
            self._release_async_pool_for_reserve(
                reserve, driver_free, working_mem_bytes, ledger if ledger is not None else OffloadLedger()
            )
            return True
        if expandable_segments_enabled():
            # Freed pages inside a segment are not counted as reclaimable there, but empty_cache() unmaps them.
            releasable = torch.cuda.memory_reserved(cache.execution_device) - torch.cuda.memory_allocated(
                cache.execution_device
            )
        else:
            releasable = self._get_reclaimable_allocator_bytes()
        if releasable < _MIN_RELEASABLE_FOR_RESERVE:
            return False
        if TorchDevice.empty_cache(force=self._trim_past_busy_peer()) is EmptyCacheOutcome.RAN:
            if force:
                cache._logger.debug(
                    f"Returned {releasable / MB:.0f}MB of the allocator's unused blocks to the driver: "
                    "during the cold-load host-admission retry."
                )
            else:
                self._log_reserve_release(driver_free, releasable, reserve)
            return True
        return False

    def _release_async_pool_for_reserve(
        self, reserve: int, driver_free: int, working_mem_bytes: Optional[int], ledger: OffloadLedger
    ) -> None:
        """`_release_allocator_blocks_for_reserve` for a cudaMallocAsync pool, whose trim (`cudaMemPoolTrimTo`) returns
        only the chunks without a live allocation: the pool's unused bytes are what it may return, not what it will.

        When the reserve is still short after the trim, the unlocked models' weights are the only memory left to give
        back, so they are offloaded, measured against the driver's free memory rather than the cache's cap.

        On Windows the release runs past a busy device (a short reserve hangs there), and that trim raises a backend
        failure, since the node cannot run as if it had returned anything. It is the one exception to a lock's one trim
        past a busy peer: the release gets a trim of its own even when the lock's passes spent theirs, because a second
        stall of the peer beats a hang. It shares the lock's `ledger` for the credit of trims its passes deferred. A caller that
        does not run a session on this cache's device (`TorchDevice.runs_session_on`: a sessionless thread, an off-queue
        borrow) gets just that trim, on the pool, and no offload. A session's caller first tries an unforced trim. When
        a busy device defers it and unlocked weights are on the device, they are offloaded for the reserve's shortfall
        first, their own trims deferred and credited (`OffloadLedger`), and the one forced trim then returns them
        together with the pool's free chunks; the driver's figure after it decides any follow-up. The pool's unused
        bytes are not counted as pending, since fragmentation can keep most of them back, so the offload may take
        weights the pool alone would have covered: that costs a re-stream, a short reserve a hang. Without weights to
        offload the forced trim goes to the pool. A first trim the backend refuses is retried forced, and raises;
        nothing was deferring it, so the retry stalls no peer and does not spend the ledger's trim. A reserve still
        short after the offload (its trims refused, or returning too little) ends in the one forced trim too. A reserve
        short by less than `_MIN_RELEASABLE_FOR_RESERVE` after the first trim ran or was deferred ends the release. Off
        Windows nothing is forced: a deferred trim ends the release.
        """
        cache = self._cache
        releasable = torch.cuda.memory_reserved(cache.execution_device) - self._get_vram_in_use()
        if releasable < _MIN_RELEASABLE_FOR_RESERVE:
            return
        on_windows = self._trim_past_busy_peer()
        # The one exception to a lock's one trim past a busy peer: on Windows the reserve release gets a trim of its own,
        # whatever the lock's passes spent, because a reserve left short there hangs the node, which a second stall of
        # the peer does not. Off Windows nothing is forced. The rest of the ledger (credit, raising) stays the lock's.
        ledger.raise_on_failure = True
        ledger.peer_trim_left = on_windows
        if on_windows and not TorchDevice.runs_session_on(cache.execution_device):
            TorchDevice.empty_cache(force=True)
            self._log_reserve_release(driver_free, releasable, reserve)
            return
        outcome = TorchDevice.empty_cache()
        if outcome is EmptyCacheOutcome.REFUSED:
            if not on_windows:
                return
            # A short reserve hangs here: retried forced, so a refusal raises. Nothing deferred the first attempt, so
            # this is the same release, not one more stall.
            TorchDevice.empty_cache(force=True)
            outcome = EmptyCacheOutcome.RAN
        released_free = driver_free
        if outcome is EmptyCacheOutcome.DEFERRED:
            if not on_windows:
                return
        else:
            released_free = self._log_reserve_release(driver_free, releasable, reserve)
        if reserve - released_free < _MIN_RELEASABLE_FOR_RESERVE:
            return
        if outcome is EmptyCacheOutcome.DEFERRED and not self._has_offloadable_vram():
            if ledger.peer_trim_left:
                ledger.peer_trim_left = False
                TorchDevice.empty_cache(force=True)
                self._log_reserve_release(driver_free, releasable, reserve)
            return
        believed = self._offload_unlocked_models(
            0,
            working_mem_bytes,
            honor_cap=False,
            pretrim=False,
            ledger=ledger,
        )
        rescued_free = self._cuda_driver_free()
        if ledger.peer_trim_left and reserve - rescued_free >= _MIN_RELEASABLE_FOR_RESERVE:
            # Still short with the one forced trim unspent: the offload's trims were refused, or ran and returned too
            # little. On Windows the release ends in that trim whatever the credit was, and raises if it is refused.
            ledger.peer_trim_left = False
            self._force_trim(ledger)
            rescued_free = self._cuda_driver_free()
        if believed > 0:
            cache._logger.info(
                f"Driver-free memory was short of the working-memory reserve ({released_free / MB:.0f}MB of "
                f"{reserve / MB:.0f}MB): offloaded {believed / MB:.0f}MB of "
                f"unlocked weights, {rescued_free / MB:.0f}MB driver-free now."
            )

    def _log_reserve_release(self, driver_free: int, releasable: int, reserve: int) -> int:
        """Log what a release for the working-memory reserve returned to the driver; returns the driver-free bytes."""
        cache = self._cache
        released_free = self._cuda_driver_free()
        cache._logger.debug(
            f"Returned {max(0, released_free - driver_free) / MB:.0f}MB of the allocator's unused blocks to the driver "
            f"({releasable / MB:.0f}MB were believed releasable): {released_free / MB:.0f}MB driver-free, against "
            f"the {reserve / MB:.0f}MB working-memory reserve."
        )
        return released_free

    def _has_offloadable_vram(self) -> bool:
        """Whether an offload or integrated whole-entry drop can release device memory."""
        cache = self._cache
        if any(
            not entry.is_locked and entry.cached_model.cur_vram_bytes() > 0 for entry in cache._cached_models.values()
        ):
            return True
        return device_is_integrated_cuda(cache.execution_device) and any(
            not entry.is_locked
            and not entry.in_first_use_window
            and not entry.live_handles
            and isinstance(entry.cached_model, CachedModelWithPartialLoad)
            and entry.cached_model.non_persistent_eviction_bytes(cache.execution_device)[1] > 0
            for entry in cache._cached_models.values()
        )

    def _move_model_to_ram(
        self,
        cache_entry: CacheRecord,
        vram_bytes_to_free: int,
        keep_required_weights_in_vram: bool | None = None,
    ) -> int:
        cache = self._cache
        if probe.armed:
            probe.offloading(cache, cache_entry)
        try:
            if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
                host_bytes_available = None
                if device_is_integrated_cuda(cache_entry.cached_model.compute_device):
                    host_bytes_available = self.host_memory_available()
                return cache_entry.cached_model.partial_unload_from_vram(
                    vram_bytes_to_free,
                    keep_required_weights_in_vram=(
                        cache_entry.is_locked
                        if keep_required_weights_in_vram is None
                        else keep_required_weights_in_vram
                    ),
                    host_bytes_available=host_bytes_available,
                )
            elif isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad):  # type: ignore
                if device_is_integrated_cuda(cache_entry.cached_model.compute_device):
                    resident_bytes = (
                        cache_entry.cached_model.cur_vram_bytes()
                        if cache_entry.cached_model.get_cpu_state_dict() is None
                        else 0
                    ) + cache_entry.cached_model.host_bytes_needed_for_full_unload()
                    host_bytes_available = self.host_memory_available()
                    if resident_bytes > max(host_bytes_available, 0):
                        raise HostMemoryAdmissionError(
                            f"Its {resident_bytes / MB:.2f}MB resident tensors/state need more than the "
                            f"{max(host_bytes_available, 0) / MB:.2f}MB available."
                        )
                return cache_entry.cached_model.full_unload_from_vram()
            else:
                raise ValueError(f"Unsupported cached model type: {type(cache_entry.cached_model)}")
        except HostMemoryAdmissionError as e:
            # The queue and legacy UI recognize the exact torch.OutOfMemoryError class name.
            raise torch.OutOfMemoryError(f"Cannot unload model '{cache_entry.key}' to host memory: {e}") from e
        except Exception:
            # If an exception occurs, the model could be left in a bad state, so we delete it from the cache entirely.
            cache._delete_cache_entry(cache_entry)
            raise

    def _offload_unlocked_models(
        self,
        vram_bytes_required: int,
        working_mem_bytes: Optional[int] = None,
        pretrim: bool = True,
        ledger: Optional[OffloadLedger] = None,
        all_or_nothing: bool = False,
        honor_cap: bool = True,
        host_scratch: int = 0,
    ) -> int:
        """Best-effort offload of unlocked models from the execution_device until room is available or all eligible
        entries have been attempted. Host-memory admission refusal may leave an entry resident; unexpected transfer
        failures propagate. Locked models are never offloaded.

        `all_or_nothing`: the caller can use the room only if the whole request is met (a model that loads in full,
        an out-of-cache load). Idle entries are then dropped only if dropping them can meet it:
        emptying the cache for a request that is refused anyway costs every later load a read from disk.

        On integrated CUDA an offload can evict, because RAM and the device are one pool: an idle entry without a
        RAM copy can be dropped to return its pages. Entries with a RAM copy unload redundant device weights first.

        `honor_cap=False` measures physical headroom for a driver reserve or out-of-cache allocation,
        which is independent of the cache's own VRAM cap.

        `pretrim`: under cudaMallocAsync, trim the allocator's pool once before the first offload when it holds enough
        unused bytes to matter. Off for a caller that just trimmed it and for the continuation passes of a paced lock,
        so it only runs in a request's first offload, whose ledger still has its trim past a busy peer.
        `ledger`: what the caller's earlier offloads left pending, and whether it may still run its one trim past a
        busy peer (`OffloadLedger`). By default a fresh one: the call is a request of its own.

        Returns:
            int: The number of bytes freed based on believed model sizes. The actual change in VRAM may be different.
        """
        cache = self._cache
        if ledger is None:
            ledger = OffloadLedger()
        # The cache's own budget is measured against the cap: a trim cannot show up in it, and an offload shows up
        # at once through the allocated bytes.
        capped = honor_cap and self._max_vram_cache_size_gb is not None
        integrated_cuda = device_is_integrated_cuda(cache.execution_device)
        host_room: int | None = None
        device_room: int | None = None
        measure = self._get_vram_available if honor_cap else self._get_physical_vram_available

        def measure_available(trim_credit: int = 0) -> int:
            nonlocal host_room, device_room
            if integrated_cuda:
                # Compare both constraints from the same sample that drives the shortfall.
                # CPU-only weights can improve only the host/commit side of this budget.
                host_room, device_room = self._integrated_cuda_budget_limits(
                    working_mem_bytes, capped, trim_credit, host_scratch=host_scratch
                )
                return min(host_room, device_room)
            return measure(working_mem_bytes) + trim_credit

        cache._logger.debug(
            f"Offloading unlocked models with goal of making room for {vram_bytes_required / MB:.2f}MB of VRAM."
        )
        vram_bytes_freed = 0
        # Under expandable segments and cudaMallocAsync the measurement credits no allocator-held blocks, so an
        # offload only shows up once empty_cache() returns its pages; without it every unlocked model would
        # be unloaded by the full shortfall. When a peer device is mid-session that release is
        # deferred, and the bytes just freed are credited to the measurement instead. That credit is
        # the optimistic figure `_get_reclaimable_allocator_bytes` refuses to grant -- the
        # allocator holds those bytes, but a large contiguous allocation may not be servable from
        # them -- so it only steers offloading: the load that follows re-measures for itself (`lock`,
        # `make_room_in_vram`) and streams from RAM if the room did not materialize. A deferred
        # release stays pending, so its bytes are credited for the rest of the caller's request, every
        # paced pass of a lock included (`OffloadLedger`); otherwise each pass would offload the same
        # shortfall again. A release the backend refused is credited for this call only: torch reuses
        # those blocks all the same, but no release is pending for them.
        #
        # Under cudaMallocAsync a request turns the deferred credit into room once
        # (`_force_trim`): when the credit is what meets the shortfall, or every unlocked model is
        # out, it runs the deferred trim past the peer and goes on from what the driver then reports,
        # so a trim that returned less than believed is followed up like any other short offload.
        # That trim waits out the peer's current kernel (40-100 s for a video step) while this thread
        # holds the cache lock and the model-load read lock, and the peer cannot allocate meanwhile.
        # Trims deferred after it are credited and stay deferred.
        async_pool = self._uses_cuda_async_pool()
        empty_cache_per_offload = expandable_segments_enabled() or async_pool
        # A capped budget credits no trim, so it has none to turn into room.
        may_trim_past_peer = async_pool and not capped
        vram_bytes_refused = 0

        def deferred_credit() -> int:
            if ledger.deferred_bytes and TorchDevice.release_epoch() != ledger.deferred_epoch:
                # A release ran since the deferral (another thread's step-boundary flush, or another device's
                # session): the pool is process-global, so it returned these bytes too.
                ledger.deferred_bytes = 0
            if ledger.deferred_bytes <= 0:
                return 0
            # The load's own allocations reuse the pool's unused bytes first. A backend without a reserved figure
            # leaves the credit uncapped, as it always was.
            if cache.execution_device.type == "cuda":
                reserved = torch.cuda.memory_reserved(cache.execution_device)
            elif cache.execution_device.type == "xpu":
                reserved = torch.xpu.memory_reserved(cache.execution_device)
            else:
                return ledger.deferred_bytes
            return max(0, min(ledger.deferred_bytes, reserved - self._get_vram_in_use()))

        def released() -> None:
            # A release of this request ran: the driver sees everything it freed, the refused bytes included.
            nonlocal vram_bytes_refused
            ledger.deferred_bytes = 0
            vram_bytes_refused = 0

        def trim_deferred_offload() -> bool:
            """Spend the request's trim past a busy peer on the weights its deferred trims hold back."""
            if not (may_trim_past_peer and ledger.peer_trim_left) or deferred_credit() <= 0:
                return False
            ledger.peer_trim_left = False
            if not self._force_trim(ledger):
                # The bytes are still the pool's and torch still reuses them: the credit stands, as for a refusal.
                return False
            released()
            return True

        def shortfall() -> int:
            # We do not fully trust the count of bytes freed, so this measures again each time.
            short = vram_bytes_required - measure_available(deferred_credit() + vram_bytes_refused)
            if short <= 0 and trim_deferred_offload():
                short = vram_bytes_required - measure_available()
            return short

        if async_pool and pretrim and not capped:
            # A trim returns the pool's unused bytes, which may cover part or all of the shortfall: offload only for
            # what is still short afterwards.
            short = vram_bytes_required - measure_available()
            unused_in_pool = torch.cuda.memory_reserved(cache.execution_device) - self._get_vram_in_use()
            if (
                short > 0
                and unused_in_pool >= _MIN_RELEASABLE_FOR_RESERVE
                and TorchDevice.empty_cache() is EmptyCacheOutcome.DEFERRED
                and unused_in_pool >= short
                and ledger.peer_trim_left
                and self._has_offloadable_vram()
            ):
                # A busy peer deferred it. With weights to offload, the request would free them and then spend its
                # trim past the peer on them, and that trim would return these unused bytes too: spend it here
                # instead, and offload only what is still short after it. Without weights to offload no trim would be
                # forced, so none is here either: unused bytes alone (an earlier node's activations) do not buy a stall
                # of the peer, and the load's allocations reuse them anyway. The trade-off: the pool's unused bytes
                # are not what the trim returns (chunks with a live allocation stay), so a trim that returns too
                # little has spent the request's one trim, and the rest is offloaded with trims that stay deferred,
                # credited (`OffloadLedger`), while the load streams what does not fit.
                ledger.peer_trim_left = False
                self._force_trim(ledger)
        # A partial offload that returned less than believed is followed up on the same entry, which only a device
        # with memory of its own can tell: on shared memory (MPS, an integrated GPU) moving weights frees nothing net.
        remeasure_entry = device_has_dedicated_vram(cache.execution_device)
        # TODO(ryand): Give more thought to the offloading policy used here.
        models_cleared = 0
        integrated_bytes_freed = 0
        if integrated_cuda:

            def offload_integrated_entries() -> None:
                # Keep only keys, so an eviction releases its model before the next memory sample.
                # A shadow makes device weights cheap to unload. Try those moves before dropping any
                # model that would have to be read from disk again.
                keys = sorted(
                    cache._cached_models, key=lambda key: cache._cached_models[key].cached_model.total_bytes()
                )
                shadowed = [
                    key for key in keys if cache._cached_models[key].cached_model.get_cpu_state_dict() is not None
                ]
                deferred_cpu: list[str] = []
                remaining_pool_bytes: int | None = None
                remaining_device_bytes = 0
                pool_ceiling_is_sound: bool | None = None

                def account_release(epoch: int, freed: int) -> None:
                    """Account one offload's release of the bytes it freed: a ran trim clears the
                    request's pending credit, a deferred one is credited to the request for the rest
                    of the request, a refused one is counted for this call only."""
                    nonlocal vram_bytes_refused
                    if freed <= 0 or not empty_cache_per_offload:
                        return
                    outcome = TorchDevice.empty_cache()
                    if outcome is EmptyCacheOutcome.RAN:
                        released()
                    elif outcome is EmptyCacheOutcome.DEFERRED:
                        ledger.defer(freed, epoch)
                    else:
                        vram_bytes_refused += freed

                def unload_shadowed(stage: int) -> bool:
                    """Unload the shadowed entries' device weights, smallest first, until the measured
                    shortfall is met: `_UNLOAD_SHORTFALL` asks each entry for the shortfall, and
                    `_UNLOAD_REST` takes everything the entry still holds on the device. Returns whether
                    the shortfall is met and the walk can stop."""
                    nonlocal vram_bytes_freed
                    for key in shadowed:
                        cache_entry = cache._cached_models.get(key)
                        if cache_entry is None:
                            continue
                        # We do not fully trust the count of bytes freed, so this measures again each time.
                        vram_bytes_shortfall = shortfall()
                        if vram_bytes_shortfall <= 0:
                            return True
                        if cache_entry.is_locked or cache_entry.in_first_use_window:
                            # TODO(ryand): In the future, we may want to partially unload locked models, but this requires
                            # careful handling of model patches (e.g. LoRA).
                            continue
                        assert host_room is not None and device_room is not None
                        # The cache already owns a complete CPU shadow, so the device copy is redundant:
                        # unload the device weights in place and keep the entry cached, live handles or
                        # not - a drop would force a rebuild from disk for weights the cache still holds.
                        # For a record with live handles, detaching would additionally leave the handle's
                        # device weights resident while reporting zero bytes freed.
                        bytes_to_unload = vram_bytes_shortfall
                        if stage == _UNLOAD_REST:
                            # An unload can show up as less free memory than the bytes it moved. The next stage
                            # drops entries, so everything still on the device goes first.
                            bytes_to_unload = cache_entry.cached_model.cur_vram_bytes()
                            if bytes_to_unload <= 0:
                                continue
                        epoch = TorchDevice.release_epoch()
                        try:
                            cache_entry_bytes_freed = self._move_model_to_ram(cache_entry, bytes_to_unload)
                        except torch.OutOfMemoryError as exc:
                            if isinstance(exc.__cause__, HostMemoryAdmissionError):
                                continue
                            raise
                        if cache_entry_bytes_freed > 0:
                            cache._logger.debug(
                                f"Unloaded {cache_entry.key} from VRAM to free {(cache_entry_bytes_freed / MB):.0f} MB."
                            )
                            account_release(epoch, cache_entry_bytes_freed)
                        vram_bytes_freed += cache_entry_bytes_freed
                    return False

                def drop_entries(stage_keys: list[str], stage: int) -> bool:
                    """Drop whole entries, smallest first, until the measured shortfall is met.
                    `_DROP_IDLE` walks every key and defers a CPU-only entry to revisit once when
                    only the host side can still cover the request; `_REVISIT_CPU` re-examines those
                    deferrals. Returns whether the walk stops: the shortfall is met, or the
                    all-or-nothing ceiling shows every eligible drop still cannot cover the request."""
                    nonlocal vram_bytes_freed, models_cleared, integrated_bytes_freed
                    nonlocal remaining_pool_bytes, remaining_device_bytes, pool_ceiling_is_sound
                    for key in stage_keys:
                        cache_entry = cache._cached_models.get(key)
                        if cache_entry is None:
                            continue
                        # We do not fully trust the count of bytes freed, so this measures again each time.
                        vram_bytes_shortfall = shortfall()
                        if vram_bytes_shortfall <= 0:
                            return True
                        if cache_entry.is_locked or cache_entry.in_first_use_window:
                            # TODO(ryand): In the future, we may want to partially unload locked models, but this requires
                            # careful handling of model patches (e.g. LoRA).
                            continue
                        assert host_room is not None and device_room is not None
                        # Detaching a live handle frees nothing and makes the next lookup rebuild a
                        # model the handle still owns. Explicit invalidation can still detach it.
                        if cache_entry.live_handles:
                            continue
                        entry_pool_bytes, cache_entry_bytes_freed = self._integrated_eviction_bytes(cache_entry)
                        if all_or_nothing:
                            if pool_ceiling_is_sound is None:
                                eligible_keys = [
                                    entry.key
                                    for entry in cache._cached_models.values()
                                    if not entry.is_locked and not entry.in_first_use_window and not entry.live_handles
                                ]
                                pool_ceiling_is_sound = all(
                                    self._has_sound_host_eviction_ceiling(cache._cached_models[eligible_key])
                                    for eligible_key in eligible_keys
                                )
                                remaining_pool_bytes, remaining_device_bytes = self._integrated_eviction_ceiling(
                                    cache._cached_models[eligible_key] for eligible_key in eligible_keys
                                )
                            required_device_room = vram_bytes_required - remaining_device_bytes
                            # An entry without a sound host-size estimate makes the host ceiling unreliable, but the
                            # device ceiling remains useful: if every eligible device byte still cannot satisfy the
                            # request, keep the cache intact.
                            missing = required_device_room - device_room
                            if pool_ceiling_is_sound:
                                assert remaining_pool_bytes is not None
                                missing = max(vram_bytes_shortfall - remaining_pool_bytes, missing)
                            # A device entry can be the last live block in a native segment. Only its
                            # inactive splits are missing from the measured physical budget. A segment
                            # release cannot grow the cap. The caller measures again after the drop.
                            if missing > 0 and (
                                remaining_device_bytes <= 0
                                or empty_cache_per_offload
                                or (capped and required_device_room > self._get_vram_cap_room(working_mem_bytes))
                                or missing > self._inactive_cuda_split_bytes()
                            ):
                                return True
                            if cache_entry_bytes_freed == 0 and device_room < vram_bytes_required:
                                # Only device-resident drops can cover this side of the request. If
                                # those leave host/commit short, these CPU weights can still cover it.
                                if stage == _DROP_IDLE:
                                    deferred_cpu.append(key)
                                continue
                            # A mapped weight may return fewer pages than its size. Recheck the next
                            # measured shortfall against only the entries we can still drop.
                            if pool_ceiling_is_sound:
                                assert remaining_pool_bytes is not None
                                remaining_pool_bytes -= entry_pool_bytes
                            remaining_device_bytes -= cache_entry_bytes_freed
                        if cache_entry_bytes_freed == 0 and device_room <= host_room:
                            # Only the cap or CUDA pool is short; a CPU-only entry cannot increase either.
                            continue
                        epoch = TorchDevice.release_epoch()
                        cache._delete_cache_entry(cache_entry)
                        del cache_entry
                        models_cleared += 1
                        integrated_bytes_freed += entry_pool_bytes
                        account_release(epoch, cache_entry_bytes_freed)
                        vram_bytes_freed += cache_entry_bytes_freed
                    return False

                # Stage order: unload the shadowed shortfall, then the device bytes the shadows still
                # hold, then drop whole idle entries, then revisit the deferred CPU candidates once.
                room_met = unload_shadowed(_UNLOAD_SHORTFALL)
                if not room_met:
                    room_met = unload_shadowed(_UNLOAD_REST)
                if not room_met:
                    room_met = drop_entries(keys, _DROP_IDLE)
                if not room_met:
                    drop_entries(deferred_cpu, _REVISIT_CPU)

            offload_integrated_entries()
        else:
            for cache_entry in sorted(cache._cached_models.values(), key=lambda x: x.cached_model.total_bytes()):
                # We do not fully trust the count of bytes freed, so this measures again each time.
                vram_bytes_shortfall = shortfall()
                if vram_bytes_shortfall <= 0:
                    break
                if cache_entry.is_locked:
                    # TODO(ryand): In the future, we may want to partially unload locked models, but this requires
                    # careful handling of model patches (e.g. LoRA).
                    continue
                vram_bytes_to_free = vram_bytes_shortfall
                follow_ups = 0
                while True:
                    # Before the move: a release that runs from here on may have returned these bytes.
                    epoch = TorchDevice.release_epoch()
                    cache_entry_bytes_freed = self._move_model_to_ram(cache_entry, vram_bytes_to_free)
                    if cache_entry_bytes_freed > 0:
                        cache._logger.debug(
                            f"Unloaded {cache_entry.key} from VRAM to free {(cache_entry_bytes_freed / MB):.0f} MB."
                        )
                        if empty_cache_per_offload:
                            outcome = TorchDevice.empty_cache()
                            if outcome is EmptyCacheOutcome.RAN:
                                released()
                            elif capped:
                                pass
                            elif outcome is EmptyCacheOutcome.DEFERRED:
                                ledger.defer(cache_entry_bytes_freed, epoch)
                            else:
                                vram_bytes_refused += cache_entry_bytes_freed
                    vram_bytes_freed += cache_entry_bytes_freed
                    # A partial unload frees believed sizes, and the driver gets back less (granularity, pages unmapped
                    # late). Re-measure and keep taking from this entry until the shortfall is met or it has nothing
                    # left on the device; otherwise the last, largest entry would end the loop with the shortfall
                    # unmet. A step that freed nothing ends it, so it cannot spin. Each follow-up asks for double the
                    # multiple of the remaining shortfall the previous one did, and at least `_MIN_FOLLOW_UP_OFFLOAD`,
                    # so a model that returns little costs a logarithmic number of steps (each walks the state dict and
                    # in the modes above, synchronizes and trims) instead of one per small remainder.
                    if cache_entry_bytes_freed <= 0 or not remeasure_entry:
                        break
                    vram_bytes_shortfall = shortfall()
                    if vram_bytes_shortfall <= 0 or cache_entry.cached_model.cur_vram_bytes() <= 0:
                        break
                    follow_ups += 1
                    vram_bytes_to_free = max(vram_bytes_shortfall * 2**follow_ups, _MIN_FOLLOW_UP_OFFLOAD)
                if vram_bytes_shortfall <= 0:
                    break
        # When every unlocked model is out and the credit still falls short, the weights the deferred trims hold back
        # are room the load can use all the same.
        trim_deferred_offload()

        if models_cleared > 0:
            cache._notify_models_cleared(
                models_cleared=models_cleared,
                bytes_requested=vram_bytes_required,
                bytes_freed=integrated_bytes_freed,
                cumulative_stats=True,
            )
            gc.collect()

        # Only pay for empty_cache() when something was actually offloaded. Paced VRAM moves run
        # this method once per pass, and on most passes there is nothing left to offload —
        # an unconditional empty_cache() would return the allocator's blocks to the driver
        # (and synchronize the device on ROCm) dozens of times per stream for no benefit.
        if vram_bytes_freed > 0 and not empty_cache_per_offload:
            TorchDevice.empty_cache()
        return vram_bytes_freed

    def _force_trim(self, ledger: OffloadLedger) -> bool:
        """Trim the allocator's pool past a busy device for a request whose own trim it deferred (`OffloadLedger`);
        returns whether the trim ran.

        Only from a thread that runs a session on this cache's device (`TorchDevice.runs_session_on`): the trim then
        stalls peers only. From any other thread (an API request, background work outside the session queue) the busy
        device can be this one, with a session the caller does not own, or the trim would stall a session for
        background work, so nothing runs and the load streams at what the driver reports. A backend failure is logged,
        not raised, unless the ledger says otherwise (the reserve release): an offload must complete, and the load
        after it measures the device for itself.
        """
        cache = self._cache
        if not TorchDevice.runs_session_on(cache.execution_device):
            return False
        try:
            TorchDevice.empty_cache(force=True)
        except RuntimeError as e:
            if ledger.raise_on_failure:
                raise
            reason = str(e)
            cache._logger.warning(
                "Could not return the offloaded weights to the driver: "
                f"{reason.splitlines()[0] if reason else type(e).__name__}. The model loads into the VRAM the driver "
                "reports free and streams the rest from RAM."
            )
            return False
        cache._logger.debug("Trimmed the allocator pool past a busy peer device for the offloaded weights.")
        return True

    def make_room_in_vram(self, vram_bytes_needed: int, working_mem_bytes: int | None = None) -> int:
        """Free physical capacity for an out-of-cache allocation and report only measured room."""
        if self._cache.execution_device.type == "cpu":
            return 0

        self._offload_unlocked_models(
            vram_bytes_needed,
            working_mem_bytes=working_mem_bytes,
            all_or_nothing=True,
            honor_cap=False,
        )
        return self._get_physical_vram_available(working_mem_bytes)

    def offload_model_from_vram(self, model_key: str) -> int:
        """Release one model's idle device weights, retaining the host copy."""
        cache = self._cache
        device = cache.execution_device
        if (
            device.type == "cpu"
            or (device.type == "xpu" and not device_has_dedicated_vram(device))
            or (device_is_integrated_cuda(device) and not cache._keep_ram_copy_of_weights)
        ):
            return 0
        prefix = f"{model_key}:"
        return self._offload_entries_from_vram(lambda key: key == model_key or key.startswith(prefix))

    def offload_unlocked(self, keep_keys: Collection[str], *, keep_submodels: bool) -> int:
        """Bulk release skips shared pools where moving weights cannot recover memory."""
        cache = self._cache
        device = cache.execution_device
        integrated_cuda = device_is_integrated_cuda(device)
        if (not device_has_dedicated_vram(device) and not integrated_cuda) or (
            integrated_cuda and not cache._keep_ram_copy_of_weights
        ):
            return 0
        keep = set(keep_keys)
        if keep_submodels:
            return self._offload_entries_from_vram(
                lambda key: key.split(":", 1)[0] not in keep, skip_host_refusals=True
            )
        return self._offload_entries_from_vram(lambda key: key not in keep, skip_host_refusals=True)

    def _offload_entries_from_vram(self, select: Callable[[str], bool], *, skip_host_refusals: bool = False) -> int:
        cache = self._cache
        bytes_freed = 0
        for key, entry in list(cache._cached_models.items()):
            if select(key) and not entry.is_locked and entry.cached_model.cur_vram_bytes() > 0:
                try:
                    bytes_freed += self._move_model_to_ram(entry, entry.cached_model.total_bytes())
                except torch.OutOfMemoryError as exc:
                    if skip_host_refusals and isinstance(exc.__cause__, HostMemoryAdmissionError):
                        continue
                    raise
        if bytes_freed > 0:
            self.reclaim_after_eviction()
        return bytes_freed
