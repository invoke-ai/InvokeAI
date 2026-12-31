"""Memory policy and capacity accounting for a single generation-device cache."""

import gc
import math
import sys
import time
import weakref
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain
from typing import TYPE_CHECKING, Callable, Collection, Iterable, Iterator, NamedTuple, Optional

import psutil
import torch

from invokeai.app.util.torch_cuda_allocator import expandable_segments_enabled
from invokeai.backend.model_manager.cache_key import is_text_encoder_cache_key
from invokeai.backend.model_manager.load.model_cache.cache_record import CacheRecord
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
    HostMemoryAdmissionError,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.model_manager.load.model_util import TENSORLESS_MODEL_TYPES
from invokeai.backend.model_manager.memory_capacity import untiled_decode_limit_bytes
from invokeai.backend.util import devices
from invokeai.backend.util.devices import (
    EmptyCacheOutcome,
    TorchDevice,
    _host_memory_available,
    device_has_dedicated_vram,
    device_is_integrated_cuda,
    windows_cuda_free_bytes,
)
from invokeai.backend.util.ram import HostMemoryReserver, require_ram_headroom
from invokeai.backend.working_memory import probe

if TYPE_CHECKING:
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
    from invokeai.backend.model_manager.load.model_cache.uncached_construction import UncachedConstruction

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
class _EvictionCandidate:
    pool_bytes: int
    device_bytes: int
    unmapped_bytes: int | None
    mappings: dict[int, int]


class _EvictionCeiling:
    """Optimistic release from the remaining drops, without retaining any models or tensors."""

    def __init__(self, candidates: dict[str, _EvictionCandidate], *, checked_mappings: bool, retained: set[int]):
        self.candidates = candidates
        self.checked_mappings = checked_mappings
        self.pool_bytes = self.device_bytes = self.unknown_sizes = 0
        # A held owner keeps a mapping out of the releasable total for the whole sweep.
        self.mapping_owners = Counter(retained)
        self.retained_only: set[str] = set()
        for key, candidate in candidates.items():
            if candidate.unmapped_bytes == 0 and retained.issuperset(candidate.mappings):
                self.retained_only.add(key)
            self.device_bytes += candidate.device_bytes
            self.unknown_sizes += candidate.unmapped_bytes is None
            self.pool_bytes += candidate.unmapped_bytes or 0
            for base, size in candidate.mappings.items():
                if not self.mapping_owners[base]:
                    self.pool_bytes += size
                self.mapping_owners[base] += 1

    def remove(self, key: str) -> None:
        candidate = self.candidates.pop(key)
        self.device_bytes -= candidate.device_bytes
        self.unknown_sizes -= candidate.unmapped_bytes is None
        self.pool_bytes -= candidate.unmapped_bytes or 0
        for base, size in candidate.mappings.items():
            self.mapping_owners[base] -= 1
            if not self.mapping_owners[base]:
                self.pool_bytes -= size


@dataclass(frozen=True)
class MappedSafetensors:
    """One file opened via safetensors mmap, plus private storage before the next admission."""

    file_bytes: int
    construction_bytes: int
    # Only names the file in a refusal; two loads of equal size are the same demand.
    file_name: str = field(default="", compare=False)

    @staticmethod
    def applies() -> bool:
        return sys.platform == "win32"

    @classmethod
    def for_load(cls, file_bytes: int, *, layerwise_storage: bool, file_name: str = "") -> "MappedSafetensors":
        # Windows N1X, LTX-2.5: up to 518 MiB private overhead and 101 MiB working-set growth before install.
        # Layerwise storage can materialize dense weights outside the install reservation.
        return cls(file_bytes, file_bytes if layerwise_storage else min(GB, file_bytes), file_name)

    @property
    def windows_commit_bytes(self) -> int:
        """What integrated CUDA admission charges: the read and the construction, summed.

        Larger than `windows_read_peak_bytes` only with layerwise storage, by F - min(GB, F). There the one check
        before the load covers everything the load adds to the shared pool, and the sum is kept as a conservative bound:
        a smaller charge has not been measured on integrated hardware.
        """
        # safe_open temporarily holds two mappings on Windows (safetensors 0.8.0).
        return 2 * self.file_bytes + self.construction_bytes

    @property
    def windows_read_peak_bytes(self) -> int:
        """What the commit check of other devices probes for: the read alone."""
        # The doubled mapping exists only while safe_open runs. Construction follows against one mapping and is
        # admitted separately by the loader's install(reserve=...), where a shortfall is an ordinary MemoryError.
        # That holds for layerwise storage too: once safe_open closes, one mapping (F) plus at most F of dense
        # weights stay below the 2F + min(GB, F) charged while it is open.
        return 2 * self.file_bytes + min(GB, self.file_bytes)

    def windows_headroom(self) -> int:
        """Express physical and commit limits in commit bytes for the same eviction shortfall."""

        def sample() -> int:
            physical = int(psutil.virtual_memory().available)
            commit = devices._windows_commit_available()
            # Without a commit reading retain the full-file physical check on this sample.
            physical_needed = self.file_bytes if commit is None else self.construction_bytes
            available = physical + (self.windows_commit_bytes - physical_needed)
            return available if commit is None else min(available, commit)

        return weight_streaming.PINNED_STORAGES.host_memory_available(sample)


HostMemoryEstimate = int | MappedSafetensors | None

# Allowances of the bound on what a commit sweep can free; both deliberately generous, neither measured.
# Per tensorless entry (tokenizer, processor, scheduler), for the Python objects whose size the cache does not record.
_TENSORLESS_ENTRY_BOUND = GB
# Once per bound, for what eviction returns that no entry's size covers (module objects, buffers kept outside the
# state dict, allocator bookkeeping): a bound that is too low refuses a load that would have worked.
_COMMIT_BOUND_SLACK = GB

# Wait before a load is refused without a sweep: a page file that Windows sizes itself may still be growing after
# the failed probes. Microsoft documents allocation failures from slow page-file growth (KB 4055223). On an NVMe
# drive the growth was not slow: probes 8 and 40 GiB above the free commit returned after 0.9 and 1.8 ms with the
# file already grown. Slower storage is not measured, so the length is a choice. Only a load that the first
# evaluation would refuse waits, but its caller holds MODEL_LOAD_LOCK, so other loads and moves to VRAM wait with it.
# The refusal after a sweep (`_ensure_windows_commit`) does not recheck: it raises as soon as its last probe fails.
_COMMIT_REFUSAL_RECHECK_SECONDS = 1.0


@dataclass(frozen=True)
class CacheClearResult:
    models_cleared: int
    bytes_freed: int
    vram_release_refused: bool  # the device refused to return its cached blocks after the drop
    ram_headroom_satisfied: bool = True  # enough configured and live host RAM remained for the request


@dataclass(frozen=True)
class CompanionResidencyTarget:
    """A weight ceiling and, on dedicated devices, a budget for reclaiming idle allocations."""

    max_resident_bytes: int
    max_allocated_bytes: int | None = None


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

    `pool_unused_after_trim`: the baseline, what the allocator's pool held unused right after the last trim of this
    request, where one ran: the tiling check's (`MemoryManager.untiled_pass_limit_bytes`, handed to the lock by the
    request's handle) or one of the lock's own (`MemoryManager._trim`). A later trim does not return it (chunks pinned
    by live tensors), so the lock does not count it as unused: the offload's pretrim and the reserve release subtract
    it (`unused_beyond_baseline`), and only memory freed since gets the trim past a busy peer. It counts only while
    another GPU is busy: a trim that stalls nobody costs a synchronization, and the gaps may have opened since.
    `pool_reused_since_trim`: what the lock's moves took from the pool's unused memory since that trim (the fall of
    reserved minus allocated around each move, which a load that grows the pool leaves alone): those gaps are filled,
    so they come off the baseline. Where a move reuses blocks the lock's own offload just freed instead of the gaps,
    the baseline shrinks all the same, and a later trim can return less than it counts, by at most that much.

    `_offload_unlocked_models` caps credit at the pool's measured unused bytes because the load can reuse them.
    `make_room` uses pending device bytes only to limit eviction. Host admission needs measured headroom.
    """

    peer_trim_left: bool = True
    raise_on_failure: bool = False
    deferred_bytes: int = 0
    deferred_epoch: int = 0
    pool_unused_after_trim: int | None = None
    pool_reused_since_trim: int = 0

    def unused_beyond_baseline(self, unused: int) -> int:
        """What of the pool's `unused` bytes counts as releasable. Past a busy GPU, those above the baseline, which
        shrinks by what the lock's moves reused of it: the gaps a trim cannot return would stall that GPU for nothing.
        Otherwise all of them, since a trim stalls nobody."""
        if not TorchDevice._another_generation_device_busy():
            return max(0, unused)
        baseline = max(0, (self.pool_unused_after_trim or 0) - self.pool_reused_since_trim)
        return max(0, unused - baseline)

    def defer(self, nbytes: int, epoch: int) -> None:
        """Credit bytes whose trim a busy device deferred. `epoch` is `TorchDevice.release_epoch()` read before that
        trim was asked for: a release that ran since an earlier deferral has returned those bytes, and one that ran
        in between may have returned these, so neither stays credited."""
        if epoch != self.deferred_epoch:
            self.deferred_bytes = 0
            self.deferred_epoch = epoch
        self.deferred_bytes += nbytes


class UntiledPassLimit(NamedTuple):
    """The answer of `MemoryManager.untiled_pass_limit_bytes`: the `limit_bytes` (None: no limit), and what the
    allocator's pool held unused right after the trim the check ran (None: it ran none), which belongs to the request
    that asked: its lock seeds its `OffloadLedger` with it (`OffloadLedger.pool_unused_after_trim`)."""

    limit_bytes: int | None
    pool_unused_after_trim: int | None = None


def _is_integrated_xpu(device: torch.device) -> bool:
    """Whether ``device`` is an Intel integrated GPU, i.e. one whose VRAM *is* system RAM.

    Narrower than ``not device_has_dedicated_vram()``: CPU and MPS also share memory, but their
    keep-RAM-copy behaviour is long-standing and out of scope here.
    """
    return device.type == "xpu" and not device_has_dedicated_vram(device)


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
        enable_partial_loading: bool,
        keep_ram_copy_of_weights: bool,
        max_ram_cache_size_gb: float | None,
        max_vram_cache_size_gb: float | None,
        reserve_vram_gb: float,
    ):
        self._cache_ref = weakref.ref(cache)
        self._execution_device_working_mem_gb = execution_device_working_mem_gb
        self._enable_partial_loading = enable_partial_loading
        self._keep_ram_copy_of_weights = keep_ram_copy_of_weights
        self._warned_ram_copy: set[torch.device] = set()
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

    @property
    def working_memory_floor_bytes(self) -> int:
        """Minimum working memory reserved by a lock on this device."""
        return int(self._execution_device_working_mem_gb * GB)

    def _working_mem_reserve(self, working_mem_bytes: Optional[int]) -> int:
        """The working memory a lock keeps free: the request, but never less than `device_working_mem_gb`."""
        floor = self.working_memory_floor_bytes
        return max(working_mem_bytes or floor, floor)

    def working_memory_with_extra(self, extra_bytes: int, *, working_mem_bytes: int | None = None) -> int:
        """Add simultaneous allocations above both the operation estimate and the working-memory floor."""
        return self._working_mem_reserve(working_mem_bytes) + extra_bytes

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
        working_mem = self.working_memory_with_extra(extra_reserve, working_mem_bytes=working_mem_bytes)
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
        device = self._cache.execution_device
        windows_cuda = sys.platform == "win32" and device_is_integrated_cuda(device)
        resource = "CUDA allocation headroom (including the Windows commit limit)" if windows_cuda else "host memory"
        try:
            free = self.integrated_cuda_free(device) if windows_cuda else self.host_memory_available()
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

        return self._device_room(working_mem_bytes)

    def _device_room(
        self, working_mem_bytes: int | None, max_allocated_bytes: int | None = None, trim_credit: int = 0
    ) -> int:
        """Room outside integrated CUDA and explicit cache caps, from one allocation sample."""
        device = self._cache.execution_device
        capacity = TorchDevice.memory_available_to_process(device)
        allocated = self._get_vram_in_use()
        if device_has_dedicated_vram(device):
            capacity += self._get_reclaimable_allocator_bytes()
        capacity += trim_credit - self.device_reserve_bytes(working_mem_bytes)
        if max_allocated_bytes is not None:
            # A desktop allocation or an existing reserve already consumes part of the
            # requested system share. Compare budgets instead of subtracting it again.
            capacity = min(capacity, max_allocated_bytes)
        return capacity - allocated

    def _cuda_driver_free(self) -> int:
        device = self._cache.execution_device
        if device_is_integrated_cuda(device):
            return self.integrated_cuda_free(device)
        free, _ = TorchDevice.cuda_mem_get_info(device)
        return free

    @staticmethod
    def integrated_cuda_free(device: torch.device) -> int:
        """Live shared-pool headroom after accounting for pending page locks."""
        return TorchDevice.integrated_cuda_memory_free(
            device, after_pending_pins=weight_streaming.PINNED_STORAGES.host_memory_available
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
            available = self.integrated_cuda_free(device) + self._get_reclaimable_allocator_bytes()
        else:
            available = TorchDevice.memory_available_to_process(device) - live
        if self._max_vram_cache_size_gb is not None:
            available = min(available, int(self._max_vram_cache_size_gb * GB) - live)
        return available - int(self._reserve_vram_gb * GB)

    def untiled_pass_limit_bytes(self, entry: CacheRecord, pass_bytes: int, vram_fraction: float) -> UntiledPassLimit:
        """The largest single pass of the model of `entry`, in bytes, that its compute device takes without paging, or
        None where it has no such limit (a CPU model, an unknown device size), with the trim baseline below.
        `pass_bytes` is the largest pass the caller would run: the untiled one, or the largest tile a requested tiling
        can run. `untiled_decode_limit_bytes` holds the rule; this supplies what it needs from the cache: the room the
        pass gets beside other programs once the cache has given back all it can (`_room_for_pass`), and this cache's
        own `reserve_vram_gb`, which an embedder can set apart from the global configuration. The caller holds the
        cache lock.

        Under cudaMallocAsync, and with expandable segments set (which torch 2.13 ignores on Windows, the cache's
        accounting does not), the cache cannot tell which of the allocator's unused memory a trim returns
        (`_get_reclaimable_allocator_bytes`), so none of it counts before a trim (`_room_for_pass`). Where the pass does
        not fit without it and it comes to at least `_MIN_RELEASABLE_FOR_RESERVE`, the allocator is trimmed and the
        driver asked again. A busy peer defers the trim; it then runs past the peer only if the pass would fit with all
        of that memory, because the lock for such a pass trims past the peer as well
        (`_release_allocator_blocks_for_reserve`), and tiles would change the image for nothing. The lock does not trim
        past the peer again for what this trim left unused, in its offload (`_offload_unlocked_models`) or its reserve
        release (`_release_allocator_blocks_for_reserve`): the answer carries what the pool held unused right after the
        trim (`UntiledPassLimit.pool_unused_after_trim`, the lock's baseline), for the request that asked to hand to its
        lock (`LoadedModelWithoutConfig.untiled_pass_limit_bytes`); the manager keeps nothing, since another lock can
        run between the check and the request's own. The driver is asked again only after a trim ran: until then
        nothing of the cache's has changed, and a second reading would decide the pass on what other programs did in
        between.
        """
        device = entry.cached_model.compute_device
        baseline: int | None = None

        def limit(room: int | None) -> int | None:
            return untiled_decode_limit_bytes(
                device, vram_fraction, room_bytes=room, reserve_bytes=int(self._reserve_vram_gb * GB)
            )

        def fits(room: int) -> bool:
            most = limit(room)
            return most is None or pass_bytes <= most

        free = windows_cuda_free_bytes(device)
        if free is None:
            return UntiledPassLimit(limit(None))
        room, unused = self._room_for_pass(entry, free)
        trimmable = expandable_segments_enabled() or self._uses_cuda_async_pool()
        if trimmable and unused >= _MIN_RELEASABLE_FOR_RESERVE and not fits(room):
            outcome = TorchDevice.empty_cache()
            trimmed = outcome is EmptyCacheOutcome.RAN or (
                outcome is EmptyCacheOutcome.DEFERRED and fits(room + unused) and self._force_trim(OffloadLedger())
            )
            if trimmed:
                # Where the reading after the trim fails, the one before it stands.
                after = windows_cuda_free_bytes(device)
                room_after, baseline = self._room_for_pass(entry, free if after is None else after)
                if after is not None:
                    room = room_after
        return UntiledPassLimit(limit(room), baseline)

    def pass_limit_after_lock_bytes(self, entry: CacheRecord, vram_fraction: float) -> int | None:
        """What `untiled_pass_limit_bytes` would say for a pass of the model of `entry` once the lock has placed it, or
        None where there is no reading of the driver's free memory (the tiling check had no room to count weights in
        either). The room is what the driver has free and what the allocator is known to return: the weights that were
        to leave have left, and nothing else does for the pass, so nothing is offloaded or trimmed. Memory the offload
        freed in segments that live tensors share is not back with the driver, which the check before the lock counted
        as room (`_room_for_pass`).
        """
        device = entry.cached_model.compute_device
        free = windows_cuda_free_bytes(device)
        if free is None:
            return None
        return untiled_decode_limit_bytes(
            device,
            vram_fraction,
            room_bytes=free + self._get_reclaimable_allocator_bytes(),
            reserve_bytes=int(self._reserve_vram_gb * GB),
        )

    def _room_for_pass(self, entry: CacheRecord, free: int) -> tuple[int, int]:
        """What one pass of the model of `entry` can take on the execution device, in bytes: the `free` ones and what
        the cache can give back for it. Second, the rest of the allocator's unused memory, which gets no credit here.

        The unused blocks the allocator is known to return (`_get_reclaimable_allocator_bytes`). The weights the
        offload may move: those of every other unlocked record on the device, and the record's own beyond the
        `required_weight_bytes` that must be in place while it runs. Required weights that are not resident yet still
        have to be loaded, so they take room. The rest of the unused memory does not count: the free space between live
        allocations (the native allocator's inactive splits), or under cudaMallocAsync and expandable segments all of
        it, since the cache cannot tell there which part is such space. That space cannot serve a large allocation and
        comes back only once every allocation around it is gone. The cache cannot tell whose allocations those are,
        and the weights that stay may hold all of them, so it does not count even where other weights leave.

        Two cases can make less room than this says. With `max_cache_vram_gb` set, `lock` offloads for the cap and not
        for this room; only under cudaMallocAsync does its reserve release offload for the rest. And the weights that
        leave count at their size, though the segments (or the pool's chunks) they free stay where allocations that stay
        lie in them as well: the weights a pass needs in place, its own required ones among them, or those of a locked
        model (a text LLM that runs beside the session), or live tensors that share a segment with them. The lock
        measures what each offload returned and offloads more where it can; the nodes that size their tiles by this
        room check again once the lock has placed the model (`pass_limit_after_lock_bytes`) and run a smaller pass
        where it left less.
        """
        device = self._cache.execution_device
        others = sum(
            other.cached_model.cur_vram_bytes()
            for other in self._cache._cached_models.values()
            if other is not entry and not other.is_locked
        )
        own = entry.cached_model.cur_vram_bytes() - entry.cached_model.required_weight_bytes()
        returnable = self._get_reclaimable_allocator_bytes()
        between = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device) - returnable)
        return free + returnable + others + own, between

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
            if device_is_integrated_cuda(device):
                _, total_vram_bytes = TorchDevice.cuda_mem_get_info(device)
                if self._max_vram_cache_size_gb is not None:
                    total_vram_bytes = min(total_vram_bytes, int(self._max_vram_cache_size_gb * GB))
                    return max(total_vram_bytes - self.working_memory_floor_bytes, 0)
                return max(total_vram_bytes - self.working_memory_floor_bytes, MIN_RAM_CACHE_BYTES)
            total_vram_bytes = torch.cuda.get_device_properties(device).total_memory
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
        ram_available_to_model_cache = self._system_ram_allowance_bytes()

        # Apply heuristic 2.
        # ------------------
        max_ram_cache_size_bytes = 32 * GB
        if total_vram_bytes is not None:
            if self._max_vram_cache_size_gb is not None:
                max_ram_cache_size_bytes = int(self._max_vram_cache_size_gb * GB)
            else:
                max_ram_cache_size_bytes = total_vram_bytes - self.working_memory_floor_bytes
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
    def _system_ram_allowance_bytes() -> int:
        """System share before applying per-device limits or the minimum cache size."""
        return int(psutil.virtual_memory().total * RAM_CACHE_SYSTEM_FRACTION) - RAM_CACHE_BASELINE_BYTES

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
        return max(MemoryManager._system_ram_allowance_bytes(), MIN_RAM_CACHE_BYTES)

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

    @staticmethod
    def _cpu_tensors(cache_entry: CacheRecord) -> Iterator[torch.Tensor | None]:
        """Yield live CPU backing tensors, or None for uninspectable storage."""
        from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
        from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor

        # One view can keep the entire Windows mapping committed, even in a retained CPU copy.
        cached = cache_entry.cached_model
        shadow = cached.get_cpu_state_dict() or {}
        # A locked model can be patched while the cache lock is held. Only its CPU copy is stable.
        live = () if cache_entry.is_locked else chain(cached.model.parameters(), cached.model.buffers())
        for tensor in chain(shadow.values(), live):
            if not isinstance(tensor, torch.Tensor):
                yield None
                continue
            if isinstance(tensor, SDNQTensor):
                storage_tensors = tensor.storage_tensors()
            elif isinstance(tensor, GGMLTensor):
                storage_tensors = (tensor.quantized_data,)
            elif type(tensor) in (torch.Tensor, torch.nn.Parameter):
                storage_tensors = (tensor,)
            elif tensor.device.type != "cpu":
                # Int8Params can keep its CPU SCB/CB separate from the accelerator weight.
                storage_tensors = tuple(
                    sidecar
                    for name in ("CB", "SCB")
                    if isinstance(sidecar := getattr(tensor, name, None), torch.Tensor)
                )
                if not storage_tensors:
                    continue
            else:
                yield None
                continue

            if not storage_tensors:
                yield None
                continue
            for storage_tensor in storage_tensors:
                if not isinstance(storage_tensor, torch.Tensor):
                    yield None
                    continue
                if storage_tensor.device.type != "cpu":
                    continue
                if storage_tensor.layout != torch.strided:
                    yield None
                    continue
                yield storage_tensor

    def _windows_allocations(self, entry: CacheRecord) -> tuple[int | None, dict[int, int]]:
        from invokeai.backend.util._windows_weight_transfer import mapped_allocation

        mappings: dict[int, int] = {}
        private: dict[int, int] = {}
        # An opaque tensor prevents a size estimate, but a later tensor may retain a known view.
        unknown = False
        for tensor in self._cpu_tensors(entry):
            if tensor is None:
                unknown = True
                continue
            storage = tensor.untyped_storage()
            start = storage.data_ptr()
            allocation = False if storage.resizable() else mapped_allocation(start, storage.nbytes())
            if allocation is None:
                unknown = True
            elif allocation is False:
                private[start] = max(private.get(start, 0), storage.nbytes())
            else:
                base, size = allocation
                mappings[base] = size
        return (None if unknown else sum(private.values())), mappings

    def _eviction_ceiling(self, keys: Iterable[str], *, check_mappings: bool) -> _EvictionCeiling:
        entries = self._cache._cached_models
        candidates: dict[str, _EvictionCandidate] = {}
        for key in keys:
            entry = entries[key]
            pool, device = self._integrated_eviction_bytes(entry)
            mappings: dict[int, int] = {}
            unmapped: int | None = pool
            if entry.cached_model.total_bytes() <= 0 or not isinstance(entry.cached_model.model, torch.nn.Module):
                unmapped = None
            elif check_mappings:
                unmapped, mappings = self._windows_allocations(entry)
                if unmapped is not None:
                    # A narrow view can retain a larger private storage. With no mappings keep
                    # the cache estimate too, since it can include bytes outside the tensor walk.
                    unmapped += device
                    if not mappings:
                        unmapped = max(pool, unmapped)
            candidates[key] = _EvictionCandidate(pool, device, unmapped, mappings)

        retained: set[int] = set()
        if check_mappings and any(candidate.mappings for candidate in candidates.values()):
            held = (entries[key] for key in entries.keys() - candidates.keys())
            for entry in chain(held, self._cache._detached_handle_records):
                if isinstance(entry.cached_model.model, torch.nn.Module):
                    _, mappings = self._windows_allocations(entry)
                    retained.update(mappings)
        return _EvictionCeiling(candidates, checked_mappings=check_mappings, retained=retained)

    @staticmethod
    def reclaim_unused_memory(*, collect_cycles: bool = True, force: bool = False) -> EmptyCacheOutcome:
        """Release unused allocator blocks. Only force recovery when it must wait for busy peers."""
        if collect_cycles:
            gc.collect()
        if force:
            return TorchDevice.empty_cache(force=True)
        return TorchDevice.empty_cache()

    @classmethod
    def release_after_session(cls, *, offload_cache: "ModelCache | None", interrupted: bool) -> None:
        """An interrupted node can leave its working set in the allocator. A normal finish only owes a peer's trim.

        An explicit offload must return the blocks even with a busy peer, so the next session can budget against
        them. Trim once, outside the transfer locks, even when there were no resident weights.
        """
        if offload_cache is not None:
            from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK

            with MODEL_LOAD_LOCK.read_lock():
                freed = offload_cache.offload_models_from_vram_except((), reclaim=False)
            cls.reclaim_unused_memory(collect_cycles=freed > 0, force=True)
        elif interrupted:
            cls.reclaim_unused_memory(collect_cycles=False)
        else:
            TorchDevice.flush_deferred_empty_cache()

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

    def clear_unlocked(self) -> CacheClearResult:
        """Drop all eligible local records without testing admission or asking peers to evict."""
        models_cleared, bytes_freed = self.evict_unlocked(None, "to clear the local cache")
        refused = False
        if models_cleared:
            self._cache._notify_models_cleared(models_cleared, bytes_requested=0, bytes_freed=bytes_freed)
            refused = self.reclaim_unused_memory() is EmptyCacheOutcome.REFUSED
        else:
            self._cache._sync_current_stats()
        return CacheClearResult(models_cleared, bytes_freed, vram_release_refused=refused)

    def evict_unlocked(self, is_satisfied: Callable[[], bool] | None, reason: str) -> tuple[int, int]:
        """Drop idle LRU entries under the cache lock. A sweep with `is_satisfied` (peer, budget and Windows commit
        sweeps) honors unclaimed put() grace."""
        cache = self._cache
        models_cleared = bytes_freed = pos = 0
        while pos < len(cache._cache_stack) and (is_satisfied is None or not is_satisfied()):
            entry = cache._cached_models[cache._cache_stack[pos]]
            if not self._is_evictable_by_make_room(entry) or (is_satisfied is not None and entry.awaiting_first_use):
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

    def admit_load(
        self, estimate: Callable[[bool], tuple[int, HostMemoryEstimate]], *, host_only: bool = False
    ) -> None:
        """Size a cold load once, before taking the cache lock for admission.

        The estimator receives whether a host peak is needed, so it can share metadata
        reads with cache sizing. For a host-only check, skip the entire estimate and
        admission on devices where the extra construction peak is unconstrained.
        """
        include_host = self.host_admission_applies()
        if host_only and not include_host:
            return
        cache_bytes, host_bytes = estimate(include_host)
        self.admit_construction(cache_bytes, host_bytes_needed=host_bytes)

    @contextmanager
    def temporary_host_allocation(self, estimate: Callable[[], int]) -> Iterator[None]:
        """Admit a transient allocation against shared host RAM without charging the cache.

        Serialize the allocation with cold loads only on a shared pool, so a second load sees
        the result in its headroom sample. Release the writer before using the new object.
        """
        if not self.host_admission_applies():
            yield
            return

        from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK

        peak = estimate()
        with MODEL_LOAD_LOCK.write_lock():
            self.admit_construction(0, host_bytes_needed=peak)
            yield

    @contextmanager
    def construction_reserver(self) -> Iterator[HostMemoryReserver]:
        """Yield the admission callback for a long construction, with the lock policy it needs.

        Cache admission takes the cache's lock, so every admission holds the global load lock
        first (global before cache). On a shared pool, a competing load must see this build's
        allocations in its headroom sample, so the writer is held across the whole body and the
        callback runs under it. Elsewhere the build only needs each admission serialized: hold
        nothing between admissions and release the writer right after each one.

        For callers outside a model load only. The load lock is not re-entrant, so a caller that
        already holds the writer (a loader's `_load_model`) would deadlock; loaders pass
        `admit_construction` directly instead. Entering while holding the writer raises at once.
        """
        from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK

        if MODEL_LOAD_LOCK.write_lock_held_by_current_thread():
            raise RuntimeError("construction_reserver cannot be entered while holding the model load writer lock.")
        if self.host_admission_applies():
            with MODEL_LOAD_LOCK.write_lock():
                yield self.admit_construction
            return

        def reserve(cache_bytes: int, /, *, host_bytes_needed: HostMemoryEstimate) -> None:
            with MODEL_LOAD_LOCK.write_lock():
                self.admit_construction(cache_bytes, host_bytes_needed=host_bytes_needed)

        yield reserve

    def admit_construction(self, cache_bytes: int, *, host_bytes_needed: HostMemoryEstimate = None) -> None:
        """Check a construction phase immediately before it allocates.

        Only an unknown host peak defaults to the cache size. A zero peak means the
        phase needs no new host storage, even when its result counts toward the cap.
        """
        peak = cache_bytes if host_bytes_needed is None else host_bytes_needed
        if isinstance(peak, MappedSafetensors) and peak.applies() and not self.host_admission_applies():
            # Before make_room, which evicts for the RAM cache cap: a load that cannot succeed must evict nothing.
            self._refuse_impossible_windows_read(peak)
        result = self._cache.make_room(cache_bytes, host_bytes_needed=peak)
        if isinstance(peak, MappedSafetensors):
            if peak.applies() and not self.host_admission_applies():
                self._ensure_windows_commit(peak)
            elif peak.applies() and not result.ram_headroom_satisfied:
                raise MemoryError(
                    f"Insufficient host memory for a mapped safetensors load requiring "
                    f"{peak.construction_bytes / MB:.2f} MiB physical RAM and "
                    f"{peak.windows_commit_bytes / MB:.2f} MiB Windows commit "
                    f"({peak.file_bytes / MB:.2f} MiB RAM if commit is unavailable)."
                )
            peak = peak.file_bytes
        require_ram_headroom(result, peak)

    def _ensure_windows_commit(self, demand: MappedSafetensors) -> None:
        """Make Windows able to commit a mapped read's peak, or refuse before the read can crash the process.

        Reading through a mapping charges up to twice the file to commit. When commit is short, the read dies with an
        access violation instead of an error. The allocator's cached VRAM (charged to commit one for one under WDDM)
        and idle cached models, this cache's first and then its peers', are given back until a probe of the demand
        succeeds. Commit is per process, so a peer device's cache counts.
        """
        cache = self._cache
        need = demand.windows_read_peak_bytes
        peers = cache._ram_budget.peer_caches(exclude=cache) if cache._ram_budget is not None else []
        released_at: int | None = None

        def can_commit() -> bool:
            return devices.windows_can_commit(need) is not False

        def committable() -> bool:
            # Releasing the allocator is global and can stall a busy peer, so only repeat it after an eviction.
            nonlocal released_at
            if can_commit():
                return True
            entries = len(cache._cached_models) + sum(len(peer._cached_models) for peer in peers)
            if entries == released_at:
                return False
            released_at = entries
            TorchDevice.empty_cache()
            return can_commit()

        if committable():
            return
        reason = "to make Windows commit available for a mapped read"
        if cache.evict_unlocked_until(committable, reason):
            # Its garbage collection can free allocator blocks without changing the entry count.
            released_at = None
        for peer in peers:
            if committable():
                return
            peer._evict_unlocked_for_peer(committable)
        # A peer sweep does not collect garbage, so collect and release once more. The release is never forced: it is
        # process-global, so a forced trim would free a busy peer's cached blocks, the probe would pass on that
        # commit, and the peer would take it back during the read.
        self.reclaim_unused_memory()
        if can_commit():
            return
        raise self._windows_commit_refusal(demand)

    def _refuse_impossible_windows_read(self, demand: MappedSafetensors) -> None:
        """Refuse, before anything is evicted, a mapped read that giving back every cached model could not cover.

        Without a bound on what a sweep could free, it passes and `_ensure_windows_commit` sweeps and probes. A refusal
        takes two evaluations that agree, a short wait apart.
        """
        need = demand.windows_read_peak_bytes
        if not self._windows_read_is_out_of_reach(need):
            return
        time.sleep(_COMMIT_REFUSAL_RECHECK_SECONDS)
        # The whole conclusion again, not only the probe: the bound stays as fresh at the raise as without the wait.
        if self._windows_read_is_out_of_reach(need):
            raise self._windows_commit_refusal(demand, before_eviction=True)

    def _windows_read_is_out_of_reach(self, need: int) -> bool:
        """Whether, as things stand, no sweep of this cache and its peers could make `need` bytes committable."""
        cache = self._cache
        if devices.windows_can_commit(need) is not False:
            return False
        # Garbage and unused allocator blocks hold commit that no cache entry accounts for.
        self.reclaim_unused_memory()
        if cache.shared_cpu_weights is not None:
            # A finalizer run by that collection only queued its shared weights' release; this read applies the queue.
            cache.shared_cpu_weights.total_bytes_in_use()
        if devices.windows_can_commit(need) is not False:
            return False
        releasable = self._windows_releasable_commit_bound()
        # A sweep frees at most `releasable`, so if the rest of the demand cannot be committed now, no sweep makes the
        # whole of it fit. Probing that rest, rather than comparing with the system's free commit, counts page-file
        # growth and job limits as the final probe does.
        if releasable is None or releasable >= need or devices.windows_can_commit(need - releasable) is not False:
            return False
        # Read once more: a peer session that started since the bound was taken may hold what the sweep would get.
        return not TorchDevice._another_generation_device_busy()

    def _windows_releasable_commit_bound(self) -> int | None:
        """An upper bound on the commit a sweep of `_ensure_windows_commit` could free, or None without one.

        Every entry of this cache and its peers, every byte torch's allocators hold unused, and slack. There is none
        while any of these caches holds a model in use or another device works: what is locked or allocated now can
        become releasable before or during the sweep.
        """
        cache = self._cache
        peers = cache._ram_budget.peer_caches(exclude=cache) if cache._ram_budget is not None else []
        if TorchDevice._another_generation_device_busy():
            return None
        releasable = _COMMIT_BOUND_SLACK
        for bound in (cache.releasable_commit_bound, *(peer._releasable_commit_bound_for_peer for peer in peers)):
            entries_bytes = bound()
            if entries_bytes is None:
                return None
            releasable += entries_bytes
        try:
            for backend in (torch.cuda, getattr(torch, "xpu", None)):
                if backend is not None and backend.is_available():
                    for index in range(backend.device_count()):
                        releasable += backend.memory_reserved(index) - backend.memory_allocated(index)
        except RuntimeError:
            return None
        return releasable

    def releasable_entry_bytes(self) -> int | None:
        """An upper bound on the commit that dropping every entry frees, or None if one cannot be bounded.

        None too while an entry cannot be dropped now: its holder may release it before the sweep gets there.

        The caller holds the cache lock. `_eviction_ceiling` prices RAM copies, whole file mappings and VRAM, which
        WDDM charges to commit and returns with the trim. Weights that two caches share count in each.
        """
        if self.has_unevictable_entry():
            return None
        ceiling = self._evictable_ceiling()
        releasable = ceiling.pool_bytes
        for key, candidate in ceiling.candidates.items():
            if candidate.unmapped_bytes is None:
                if not isinstance(self._cache._cached_models[key].cached_model.model, TENSORLESS_MODEL_TYPES):
                    return None
                releasable += _TENSORLESS_ENTRY_BOUND
        return releasable

    def has_unevictable_entry(self) -> bool:
        """The caller holds the cache lock."""
        return not all(self._is_evictable_by_make_room(entry) for entry in self._cache._cached_models.values())

    def _evictable_ceiling(self) -> _EvictionCeiling:
        cache = self._cache
        return self._eviction_ceiling(
            (key for key in cache._cache_stack if self._is_evictable_by_make_room(cache._cached_models[key])),
            check_mappings=sys.platform == "win32",
        )

    @staticmethod
    def _windows_commit_refusal(demand: MappedSafetensors, *, before_eviction: bool = False) -> MemoryError:
        need = demand.windows_read_peak_bytes
        free = devices._windows_commit_available()
        available = growth = ""
        # The probe also sees job and per-process limits, so the system-wide reading can exceed the need.
        if free is not None and free < need:
            available = f", and only about {free / GB:.1f} GiB is available"
            # Rounded up, so that enlarging by the figure is never short of the gap. With the idle models still loaded
            # the gap is measured too large by whatever they would give back.
            about = "up to about" if before_eviction else "about"
            growth = f" by {about} {math.ceil((need - free) / GB * 10) / 10:.1f} GiB"
        return MemoryError(
            f"Windows cannot provide enough virtual memory to read '{demand.file_name or 'the model file'}': "
            f"reading it needs about {need / GB:.1f} GiB of committed memory (RAM plus page file){available}. "
            f"Close other programs or enlarge the Windows page file{growth}: "
            "https://invoke.ai/configuration/optimization/low-vram-mode/#windows-page-file"
        )

    def uncached_construction(
        self, *, estimated_bytes: int, description: str, warn: Callable[[str], None]
    ) -> "UncachedConstruction":
        """Bind a direct device build and its admission checks to this worker's cache."""
        # Construction uses the global locks defined by model_cache, which imports this manager.
        from invokeai.backend.model_manager.load.model_cache.uncached_construction import UncachedConstruction

        return UncachedConstruction(self._cache, estimated_bytes=estimated_bytes, description=description, warn=warn)

    def make_room(
        self, bytes_needed: int, *, check_host_memory: bool = False, host_bytes_needed: HostMemoryEstimate = None
    ) -> CacheClearResult:
        """Make room under the cache lock. Construction also needs live host headroom on integrated CUDA."""
        cache = self._cache
        check_host_memory = check_host_memory and self.host_admission_applies()
        cache._logger.debug(f"Making room for {bytes_needed / MB:.2f}MB of RAM.")
        cache._log_cache_state(title="Before dropping models:")

        ram_bytes_available = self._get_ram_available()
        ram_bytes_to_free = max(0, bytes_needed - ram_bytes_available)
        host_available_now = self.host_memory_available
        if isinstance(host_bytes_needed, MappedSafetensors):
            if host_bytes_needed.applies():
                host_available_now = host_bytes_needed.windows_headroom
                host_bytes_needed = host_bytes_needed.windows_commit_bytes
            else:
                host_bytes_needed = host_bytes_needed.file_bytes
        elif host_bytes_needed is None:
            host_bytes_needed = bytes_needed

        ledger: OffloadLedger | None = None

        def has_host_headroom(*, include_pending: bool = False) -> bool:
            if not check_host_memory:
                return True
            # Use a fresh sample after eviction. Cache bytes may already be represented by reclaimable
            # file pages, or may still be held by a deferred/refused CUDA allocator release.
            available = host_available_now()
            # Check the epoch after sampling so a concurrent flush cannot count the same pages twice.
            if include_pending and ledger is not None and TorchDevice.release_epoch() == ledger.deferred_epoch:
                available += ledger.deferred_bytes
            return host_bytes_needed <= available

        def has_cache_room() -> bool:
            # A cache cap is an eviction target, not a hard per-model load limit. If one model is
            # larger than the cap, require the cap's worth of cache capacity and let host-memory
            # admission decide whether construction is safe.
            cache_capacity = self.ram_cache_size_bytes
            required_cache_bytes = min(bytes_needed, cache_capacity)
            return required_cache_bytes <= self._get_ram_available()

        def has_room() -> bool:
            # Pending releases can stop local and peer eviction. Admission still requires measured headroom.
            return has_cache_room() and has_host_headroom(include_pending=True)

        # Avoid forcing disk reloads for an impossible request. Peer caches and entries without
        # a known size (e.g. tokenizers) can release more than this local ceiling can prove.
        trim_attempted = False

        def can_cover_host_request(ceiling: _EvictionCeiling, host_available: int) -> bool:
            nonlocal trim_attempted
            shortfall = host_bytes_needed - host_available
            if not ceiling.candidates or ceiling.unknown_sizes or ceiling.pool_bytes >= shortfall:
                return True
            reclaimable = 0
            must_measure = expandable_segments_enabled() or self._uses_cuda_async_pool()
            try:
                reserved = torch.cuda.memory_reserved(cache.execution_device)
                unused = reserved - torch.cuda.memory_allocated(cache.execution_device)
                if not must_measure and not ceiling.device_bytes:
                    # CPU-only drops cannot empty a partially occupied native segment.
                    unused -= self._inactive_cuda_split_bytes()
            except RuntimeError:
                # Without a reliable upper bound a release could cover the remaining shortfall.
                unused = shortfall
            if must_measure and not trim_attempted:
                # Fragmented blocks may stay mapped. Probe once if a trim could change the
                # decision, without offloading weights for a separate working-memory reserve.
                if unused + ceiling.pool_bytes >= shortfall:
                    trim_attempted = True
                    TorchDevice.empty_cache()
                    host_available = host_available_now()
            else:
                # After a probe, the final post-eviction trim can still release newly unused pages.
                reclaimable = max(0, unused)
            if host_available + ceiling.pool_bytes + reclaimable >= host_bytes_needed:
                return True
            cache._logger.debug(
                f"Refusing {host_bytes_needed / MB:.2f}MB of host admission without further eviction: "
                f"{host_available / MB:.2f}MB of headroom plus {ceiling.pool_bytes / MB:.2f}MB evictable "
                "could not cover it even with an empty cache."
            )
            return False

        ceiling = None
        if check_host_memory and (cache._ram_budget is None or not cache._ram_budget.peer_caches(exclude=cache)):
            host_available = host_available_now()
            shortfall = host_bytes_needed - host_available
            if shortfall > 0:
                ceiling = self._evictable_ceiling()
                # A last handle can die while Windows inspects the mapping it kept committed.
                if ceiling.checked_mappings and not ceiling.unknown_sizes and ceiling.pool_bytes < shortfall:
                    if any(
                        self._is_evictable_by_make_room(cache._cached_models[key])
                        for key in cache._cached_models.keys() - ceiling.candidates.keys()
                    ):
                        ceiling = self._evictable_ceiling()
                if not can_cover_host_request(ceiling, host_available):
                    return CacheClearResult(
                        models_cleared=0,
                        bytes_freed=0,
                        vram_release_refused=False,
                        ram_headroom_satisfied=False,
                    )

        # Keep held owners and their aliases together until a fresh snapshot can account for both.
        held = cache._cached_models.keys() - ceiling.candidates.keys() if ceiling and ceiling.retained_only else set()
        ram_bytes_freed = 0
        pos = 0
        models_cleared = 0
        while pos < len(cache._cache_stack) or held:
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

            if pos == len(cache._cache_stack):
                # An optimistic drop may have returned nothing. Retry once if a holder became idle.
                if not any(self._is_evictable_by_make_room(cache._cached_models[key]) for key in held):
                    break
                ceiling = self._evictable_ceiling()
                if not can_cover_host_request(ceiling, host_available_now()):
                    break
                held.clear()
                pos = 0
                continue
            model_key = cache._cache_stack[pos]
            cache_entry = cache._cached_models[model_key]

            # A first-use hold or live admission claim shields here: a wrapper obtained warm can
            # sit un-entered, or a loader can be between put() and get(), while another model's
            # cold load makes room. Evicting either record would detach it from the holder about
            # to lock it (see CacheRecord.first_use_holds and admission_in_flight). The put()-set
            # grace deliberately does NOT shield from this path (matching its long-standing
            # semantics): its releaser is the loader's own forward progress, not a finalizer, so
            # an orphaned grace must stay reachable by the synchronous eviction paths.
            if model_key in held or (ceiling and model_key in ceiling.retained_only and has_cache_room()):
                # An alias held elsewhere only helps when the cache itself needs space.
                pos += 1
                continue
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

        local_models_cleared, local_bytes_freed = models_cleared, ram_bytes_freed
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
                peer_result = peer._evict_unlocked_for_peer(has_room)
                if peer_result is not None:
                    peer_models, peer_bytes = peer_result
                    models_cleared += peer_models
                    ram_bytes_freed += peer_bytes
            # A peer whose lock was contended (peer_result is None) could not be evicted here. In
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
            # Each peer already notified its own observers. Only the admission result spans devices.
            cache._notify_models_cleared(
                models_cleared=local_models_cleared,
                bytes_requested=bytes_needed,
                bytes_freed=local_bytes_freed,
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

        Only blocks `empty_cache()` can actually return count, and only a holding that could matter (under expandable
        segments, past a busy GPU, what the request's last trim left unused does not: `OffloadLedger`): a
        partial load fills the budget to within a megabyte, so the reserve is short by construction after one, and
        releasing slivers would cost a device synchronization on every lock.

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
            if ledger is not None:
                releasable = ledger.unused_beyond_baseline(releasable)
        else:
            releasable = self._get_reclaimable_allocator_bytes()
        if releasable < _MIN_RELEASABLE_FOR_RESERVE:
            return False
        if self._trim(ledger, force=self._trim_past_busy_peer()) is EmptyCacheOutcome.RAN:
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

        A pool with less than that unused may have been trimmed just before (by an offload for the cache cap, or for the
        tiling check of the decode about to run). The release then goes on only for weights: with a reserve short by at
        least that much and unlocked weights to offload, and on Windows for a session's caller. What the last trim of
        the request left unused (the tiling check's, or a trim of this lock's: `OffloadLedger.pool_unused_after_trim`)
        does not count as releasable past a busy peer: a second trim would not return it, and a safety trim for it would
        stall that peer for nothing. Memory freed since still does (`OffloadLedger.unused_beyond_baseline`). The trims
        this release runs renew the baseline (`_trim`).
        """
        cache = self._cache
        releasable = ledger.unused_beyond_baseline(
            torch.cuda.memory_reserved(cache.execution_device) - self._get_vram_in_use()
        )
        on_windows = self._trim_past_busy_peer()
        outside_a_session = on_windows and not TorchDevice.runs_session_on(cache.execution_device)
        if releasable < _MIN_RELEASABLE_FOR_RESERVE and (
            outside_a_session or reserve - driver_free < _MIN_RELEASABLE_FOR_RESERVE or not self._has_offloadable_vram()
        ):
            return
        # The one exception to a lock's one trim past a busy peer: on Windows the reserve release gets a trim of its own,
        # whatever the lock's passes spent, because a reserve left short there hangs the node, which a second stall of
        # the peer does not. Off Windows nothing is forced. The rest of the ledger (credit, raising) stays the lock's.
        ledger.raise_on_failure = True
        ledger.peer_trim_left = on_windows
        if outside_a_session:
            self._trim(ledger, force=True)
            self._log_reserve_release(driver_free, releasable, reserve)
            return
        outcome = self._trim(ledger)
        if outcome is EmptyCacheOutcome.REFUSED:
            if not on_windows:
                return
            # A short reserve hangs here: retried forced, so a refusal raises. Nothing deferred the first attempt, so
            # this is the same release, not one more stall.
            self._trim(ledger, force=True)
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
                self._trim(ledger, force=True)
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
                f"Driver-free memory was short of the working-memory reserve ({max(released_free, 0) / MB:.0f}MB of "
                f"{reserve / MB:.0f}MB): offloaded {believed / MB:.0f}MB of "
                f"unlocked weights, {max(rescued_free, 0) / MB:.0f}MB driver-free now."
            )

    def _log_reserve_release(self, driver_free: int, releasable: int, reserve: int) -> int:
        """Log what a release for the working-memory reserve returned to the driver; returns the driver-free bytes."""
        cache = self._cache
        released_free = self._cuda_driver_free()
        cache._logger.debug(
            f"Returned {max(0, released_free - driver_free) / MB:.0f}MB of the allocator's unused blocks to the driver "
            f"({releasable / MB:.0f}MB were believed releasable): {max(released_free, 0) / MB:.0f}MB driver-free, "
            f"against the {reserve / MB:.0f}MB working-memory reserve."
        )
        return released_free

    def _has_offloadable_vram(self, protected: CacheRecord | None = None) -> bool:
        """Whether an offload or integrated whole-entry drop can release device memory."""
        cache = self._cache
        if any(
            entry is not protected and not entry.is_locked and entry.cached_model.cur_vram_bytes() > 0
            for entry in cache._cached_models.values()
        ):
            return True
        return device_is_integrated_cuda(cache.execution_device) and any(
            entry is not protected
            and not entry.is_locked
            and not entry.in_first_use_window
            and not entry.live_handles
            and isinstance(entry.cached_model, CachedModelWithPartialLoad)
            and entry.cached_model.non_persistent_eviction_bytes(cache.execution_device)[1] > 0
            for entry in cache._cached_models.values()
        )

    def _move_model_to_ram(
        self,
        cache_entry: CacheRecord,
        vram_bytes_to_free: int | None,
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
            # The queue reports the exact torch.OutOfMemoryError class name.
            raise torch.OutOfMemoryError(f"Cannot unload model '{cache_entry.key}' to host memory: {e}") from e
        except Exception:
            # If an exception occurs, the model could be left in a bad state, so we delete it from the cache entirely.
            cache._delete_cache_entry(cache_entry)
            raise

    def _offload_order(self) -> list[str]:
        """Every cache key, in the order to offload from VRAM: unused models (see `ModelCache.begin_session`), then
        recently used ones. Within both, text encoders, which only a new prompt needs again, come before other models,
        and smaller models before larger ones."""
        cache = self._cache
        recent: set[str] = set().union(*cache._recent_sessions.values())

        def rank(key: str) -> tuple[bool, bool, int]:
            size = cache._cached_models[key].cached_model.total_bytes()
            return key in recent, not is_text_encoder_cache_key(key), size

        return sorted(cache._cached_models, key=rank)

    def _offload_unlocked_models(
        self,
        vram_bytes_required: int,
        working_mem_bytes: Optional[int] = None,
        pretrim: bool = True,
        ledger: Optional[OffloadLedger] = None,
        all_or_nothing: bool = False,
        honor_cap: bool = True,
        host_scratch: int = 0,
        max_allocated_bytes: int | None = None,
        protected: CacheRecord | None = None,
    ) -> int:
        """Best-effort offload of unlocked models from the execution_device until room is available or all eligible
        entries have been attempted. Host-memory admission refusal may leave an entry resident; unexpected transfer
        failures propagate. Locked models and the record a full-residency check protects are never offloaded.

        With `all_or_nothing`, the caller needs room for a full model or an out-of-cache load. On integrated CUDA,
        the eviction ceiling preserves idle entries when it shows the request cannot fit. An eligible entry without
        a reliable size disables the host ceiling on any platform. On Windows we count each known mapping once.
        Unknown backing disables only the host ceiling. The manager still checks the device ceiling and measures
        actual headroom again after dropping idle entries.

        On integrated CUDA an offload can evict, because RAM and the device are one pool: an idle entry without a
        RAM copy can be dropped to return its pages. Entries with a RAM copy unload redundant device weights first.

        `honor_cap=False` measures physical headroom for a driver reserve or out-of-cache allocation,
        which is independent of the cache's own VRAM cap.

        `pretrim`: under cudaMallocAsync, trim the allocator's pool once before the first offload when it holds enough
        unused bytes to matter. Off for a caller that just trimmed it and for the continuation passes of a paced lock,
        so it only runs in a request's first offload, whose ledger still has its trim past a busy peer. Where the tiling
        check of the pass trimmed the pool (`untiled_pass_limit_bytes`), the `ledger` carries what that trim left unused
        (`OffloadLedger.pool_unused_after_trim`, the baseline), and past a busy GPU only what was freed since counts
        (`OffloadLedger.unused_beyond_baseline`): another trim would not return what that one left. Each trim that runs
        in the offload renews the baseline (`_trim`).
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
            if max_allocated_bytes is not None:
                return self._device_room(working_mem_bytes, max_allocated_bytes, trim_credit)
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
            unused_in_pool = ledger.unused_beyond_baseline(unused_in_pool)
            if (
                short > 0
                and unused_in_pool >= _MIN_RELEASABLE_FOR_RESERVE
                and self._trim(ledger) is EmptyCacheOutcome.DEFERRED
                and unused_in_pool >= short
                and ledger.peer_trim_left
                and self._has_offloadable_vram(protected)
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
        models_cleared = 0
        integrated_bytes_freed = 0
        if integrated_cuda:

            def offload_integrated_entries() -> None:
                # Keep only keys, so an eviction releases its model before the next memory sample.
                # A shadow makes device weights cheap to unload. Try those moves before dropping any
                # model that would have to be read from disk again.
                keys = self._offload_order()
                shadowed = [
                    key for key in keys if cache._cached_models[key].cached_model.get_cpu_state_dict() is not None
                ]
                deferred_cpu: list[str] = []
                ceiling: _EvictionCeiling | None = None
                held: set[str] = set()

                def can_offload(entry: CacheRecord) -> bool:
                    return entry is not protected and not entry.is_locked and not entry.in_first_use_window

                def can_drop(entry: CacheRecord) -> bool:
                    # Detaching a live handle frees no weights and forces the next lookup to reload.
                    return can_offload(entry) and not entry.live_handles

                def account_release(epoch: int, freed: int) -> None:
                    """Account one offload's release of the bytes it freed: a ran trim clears the
                    request's pending credit, a deferred one is credited to the request for the rest
                    of the request, a refused one is counted for this call only."""
                    nonlocal vram_bytes_refused
                    if freed <= 0 or not empty_cache_per_offload:
                        return
                    outcome = self._trim(ledger)
                    if outcome is EmptyCacheOutcome.RAN:
                        released()
                    elif outcome is EmptyCacheOutcome.DEFERRED:
                        ledger.defer(freed, epoch)
                    else:
                        vram_bytes_refused += freed

                def unload_shadowed(stage: int) -> bool:
                    """Unload the shadowed entries' device weights, in `_offload_order`, until the measured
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
                        if not can_offload(cache_entry):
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
                    """Return True on measured success, False on exhaustion or an impossible request."""
                    nonlocal vram_bytes_freed, models_cleared, integrated_bytes_freed, ceiling
                    for key in stage_keys:
                        cache_entry = cache._cached_models.get(key)
                        if cache_entry is None:
                            continue
                        if shortfall() <= 0:
                            return True
                        assert host_room is not None and device_room is not None
                        if all_or_nothing:
                            check_mappings = sys.platform == "win32" and host_room < vram_bytes_required
                            if ceiling is None:
                                ceiling = self._eviction_ceiling(
                                    (
                                        k
                                        for k in keys
                                        if k in cache._cached_models and can_drop(cache._cached_models[k])
                                    ),
                                    check_mappings=check_mappings,
                                )
                                held.update(cache._cached_models.keys() - ceiling.candidates.keys())
                            elif check_mappings and not ceiling.checked_mappings:
                                ceiling = self._eviction_ceiling(ceiling.candidates, check_mappings=True)
                            if key not in ceiling.candidates or key in ceiling.retained_only:
                                continue
                            candidate = ceiling.candidates[key]
                            entry_pool_bytes, cache_entry_bytes_freed = candidate.pool_bytes, candidate.device_bytes
                            required_device_room = vram_bytes_required - ceiling.device_bytes
                            missing = required_device_room - device_room
                            if not ceiling.unknown_sizes:
                                missing = max(vram_bytes_required - host_room - ceiling.pool_bytes, missing)
                            # A device entry can be the last live block in a native segment. Only its
                            # inactive splits are missing from the measured physical budget. A segment
                            # release cannot grow the cap. The caller measures again after the drop.
                            if missing > 0 and (
                                ceiling.device_bytes <= 0
                                or empty_cache_per_offload
                                or (capped and required_device_room > self._get_vram_cap_room(working_mem_bytes))
                                or missing > self._inactive_cuda_split_bytes()
                            ):
                                return False
                            if cache_entry_bytes_freed == 0 and device_room < vram_bytes_required:
                                # Only device-resident drops can cover this side of the request. If
                                # those leave host/commit short, these CPU weights can still cover it.
                                if stage == _DROP_IDLE:
                                    deferred_cpu.append(key)
                                continue
                            ceiling.remove(key)
                        else:
                            if not can_drop(cache_entry):
                                continue
                            entry_pool_bytes, cache_entry_bytes_freed = self._integrated_eviction_bytes(cache_entry)
                            # CPU-only drops cannot grow the CUDA pool or raise the device cap.
                            if cache_entry_bytes_freed == 0 and device_room <= host_room:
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
                if room_met or drop_entries(keys, _DROP_IDLE) or drop_entries(deferred_cpu, _REVISIT_CPU):
                    return
                # A last handle may have died during the walk. Give the remaining models one fresh
                # ceiling only if the original candidates fell short and another became available.
                if any(key in cache._cached_models and can_drop(cache._cached_models[key]) for key in held):
                    ceiling = None
                    deferred_cpu.clear()
                    if not drop_entries(keys, _DROP_IDLE):
                        drop_entries(deferred_cpu, _REVISIT_CPU)

            offload_integrated_entries()
        else:
            for cache_entry in [cache._cached_models[key] for key in self._offload_order()]:
                # We do not fully trust the count of bytes freed, so this measures again each time.
                vram_bytes_shortfall = shortfall()
                if vram_bytes_shortfall <= 0:
                    break
                if cache_entry is protected or cache_entry.is_locked:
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
                            outcome = self._trim(ledger)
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
                    # left on the device; otherwise the last entry would end the loop with the shortfall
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

    def _trim(self, ledger: OffloadLedger | None, *, force: bool = False) -> EmptyCacheOutcome:
        """`TorchDevice.empty_cache` for a trim that a lock (or the tiling check) of `ledger`'s request runs. Under
        cudaMallocAsync and expandable segments, where a trim ran, what the pool holds unused right after it is the
        request's new baseline (`OffloadLedger.pool_unused_after_trim`): what a trim leaves is chunks that live tensors
        pin, which the next trim does not return either, so only memory freed after this one may buy a trim past a
        busy peer. The renewal also starts the count of what the lock's moves reuse of it afresh
        (`OffloadLedger.pool_reused_since_trim`)."""
        outcome = TorchDevice.empty_cache(force=True) if force else TorchDevice.empty_cache()
        device = self._cache.execution_device
        if (
            ledger is not None
            and outcome is EmptyCacheOutcome.RAN
            and device.type == "cuda"
            and (expandable_segments_enabled() or self._uses_cuda_async_pool())
        ):
            ledger.pool_unused_after_trim = self._pool_unused_bytes()
            ledger.pool_reused_since_trim = 0
        return outcome

    def _pool_unused_bytes(self) -> int:
        """What the allocator's pool of the execution device holds unused: reserved minus allocated."""
        device = self._cache.execution_device
        return max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))

    def _force_trim(self, ledger: OffloadLedger) -> bool:
        """Trim the allocator's pool past a busy device for a request whose own trim it deferred (`OffloadLedger`);
        returns whether the trim ran.

        Only from a thread that runs a session on this cache's device (`TorchDevice.runs_session_on`): the trim then
        stalls peers only. From any other thread (an API request, background work outside the session queue) the busy
        device can be this one, with a session the caller does not own, or the trim would stall a session for
        background work, so nothing runs and the caller goes by what the driver reports. A backend failure is logged,
        not raised, unless the ledger says otherwise (the reserve release): an offload must complete, and the load
        after it measures the device for itself.
        """
        cache = self._cache
        if not TorchDevice.runs_session_on(cache.execution_device):
            return False
        try:
            self._trim(ledger, force=True)
        except RuntimeError as e:
            if ledger.raise_on_failure:
                raise
            reason = str(e)
            cache._logger.warning(
                "Could not return the allocator's unused memory to the driver: "
                f"{reason.splitlines()[0] if reason else type(e).__name__}. What runs next makes do with the VRAM "
                "the driver reports free."
            )
            return False
        cache._logger.debug("Trimmed the allocator pool past a busy peer device.")
        return True

    def prepare_full_residency(self, entry: CacheRecord, working_mem_bytes: int) -> bool:
        """Try to make physical room for all the missing weights of an optional model."""
        model = entry.cached_model
        missing = model.total_bytes() - model.cur_vram_bytes()
        # A partially resident model cannot fund the rest of its own load by
        # offloading the very weights we just counted as resident.
        return missing <= 0 or self.make_room_in_vram(missing, working_mem_bytes, protected=entry) >= missing

    def make_room_in_vram(
        self, vram_bytes_needed: int, working_mem_bytes: int | None = None, *, protected: CacheRecord | None = None
    ) -> int:
        """Free physical capacity for a full load and report only measured room."""
        if self._cache.execution_device.type == "cpu":
            return 0

        self._offload_unlocked_models(
            vram_bytes_needed,
            working_mem_bytes=working_mem_bytes,
            all_or_nothing=True,
            honor_cap=False,
            protected=protected,
        )
        return self._get_physical_vram_available(working_mem_bytes)

    def release_for_switch(self, entry: CacheRecord) -> None:
        """Offload this handle's idle weights before a replacement loads.

        A prior eviction may have detached the record and admitted another under the same
        key. Only the record the caller holds belongs to this switch.
        """
        if entry.is_locked or entry.in_first_use_window or entry.cached_model.compute_device.type == "cpu":
            return
        try:
            self._move_model_to_ram(entry, None)
        except Exception as exc:
            # The replacement still gets normal admission. A log record holding the traceback
            # would keep this model and a failed transfer's temporary allocations alive.
            self._cache._logger.warning(f"Could not offload '{entry.key}' before switching models: {exc}")

    def offload_model_from_vram(self, model_key: str) -> int:
        """Release one model's idle device weights, retaining the host copy."""
        device = self._cache.execution_device
        if (
            device.type == "cpu"
            or _is_integrated_xpu(device)
            or (device_is_integrated_cuda(device) and not self._keep_ram_copy_of_weights)
        ):
            return 0
        prefix = f"{model_key}:"
        return self._offload_entries_from_vram(lambda key: key == model_key or key.startswith(prefix))

    def offload_unlocked(self, keep_keys: Collection[str], *, keep_submodels: bool, reclaim: bool = True) -> int:
        """Bulk release skips shared pools where moving weights cannot recover memory."""
        device = self._cache.execution_device
        integrated_cuda = device_is_integrated_cuda(device)
        if (not device_has_dedicated_vram(device) and not integrated_cuda) or (
            integrated_cuda and not self._keep_ram_copy_of_weights
        ):
            return 0
        keep = set(keep_keys)
        return self._offload_entries_from_vram(
            lambda key: (key.split(":", 1)[0] if keep_submodels else key) not in keep,
            skip_host_refusals=True,
            reclaim=reclaim,
        )

    def _offload_entries_from_vram(
        self, select: Callable[[str], bool], *, skip_host_refusals: bool = False, reclaim: bool = True
    ) -> int:
        cache = self._cache
        bytes_freed = 0
        for key, entry in list(cache._cached_models.items()):
            if not select(key) or entry.is_locked:
                continue
            # A partial model can have weights on another GPU even when its local count is zero.
            if isinstance(entry.cached_model, CachedModelOnlyFullLoad) and entry.cached_model.cur_vram_bytes() == 0:
                continue
            try:
                bytes_freed += self._move_model_to_ram(entry, None)
            except torch.OutOfMemoryError as exc:
                if skip_host_refusals and isinstance(exc.__cause__, HostMemoryAdmissionError):
                    continue
                raise
        if reclaim and bytes_freed > 0:
            self.reclaim_unused_memory()
        return bytes_freed

    def placement_policy(self, device: torch.device) -> tuple[bool, bool]:
        """Resolve the configured streaming and host-copy settings for this model's compute device."""
        # Partial loading needs a device whose residency is worth bounding.
        # - When running on CPU, there is no 'loading' to do.
        # - When running on MPS, memory is shared with the CPU, so the default OS memory management already handles this
        #   well.
        # - An Intel integrated GPU shares memory the same way, but is deliberately included: it is the only bounded
        #   loading path there. partial_load_to_vram() respects vram_available, whereas the full-load path ignores it
        #   ("no choice but to try and fit it all"), and on Linux that overshoot is an uncatchable OOM-kill rather than
        #   a degraded load. Combined with keep_ram_copy=False below, streaming moves weights rather than copying them.
        integrated_xpu = _is_integrated_xpu(device)
        partial_loading = self._enable_partial_loading and (
            integrated_xpu or device_has_dedicated_vram(device) or device_is_integrated_cuda(device)
        )

        # The model manager resolves automatic topology policy for CUDA. Integrated XPU always drops
        # the duplicate CPU copy because its device residency is system RAM.
        keep_ram_copy = self._keep_ram_copy_of_weights and not integrated_xpu

        # Overriding a setting the user turned on is worth saying once, rather than leaving someone
        # to wonder why it made no difference.
        if self._keep_ram_copy_of_weights and integrated_xpu and device not in self._warned_ram_copy:
            self._warned_ram_copy.add(device)
            self._cache._logger.warning(
                f"`keep_ram_copy_of_weights` is enabled but is being ignored on {device}: "
                "it is an integrated GPU, whose VRAM is system RAM, so a RAM copy would double each model's "
                "footprint against the same memory. Weights are moved rather than copied.",
            )
        return partial_loading, keep_ram_copy

    def load_locked_model(
        self,
        cache_entry: CacheRecord,
        working_mem_bytes: Optional[int] = None,
        max_move_bytes: Optional[int] = None,
        stream_started_at: Optional[float] = None,
        offload_ledger: Optional[OffloadLedger] = None,
        *,
        max_resident_bytes: int | CompanionResidencyTarget | None = None,
    ) -> bool:
        """Place a pinned record on its compute device under the cache lock.

        Returns True when the move is settled (fully resident, or as resident as the VRAM budget
        allows); False when `max_move_bytes` truncated the pass and another pass is needed.
        """
        cache = self._cache
        start_time = stream_started_at if stream_started_at is not None else time.time()
        if offload_ledger is None:
            offload_ledger = OffloadLedger()

        cached_model = cache_entry.cached_model
        shared_placement = cache_entry.has_multiple_device_locks
        max_allocated_bytes = None
        if isinstance(max_resident_bytes, CompanionResidencyTarget):
            if self._max_vram_cache_size_gb is None and isinstance(cached_model, CachedModelWithPartialLoad):
                max_allocated_bytes = max_resident_bytes.max_allocated_bytes
            max_resident_bytes = max_resident_bytes.max_resident_bytes
        model_cur_vram_bytes = cached_model.cur_vram_bytes()
        model_total_bytes = cached_model.total_bytes()
        model_vram_needed = model_total_bytes - model_cur_vram_bytes
        buffer_bytes_needed = 0
        host_scratch = 0
        target = None
        streaming_reserve = 0
        required_weights = 0
        if isinstance(cached_model, CachedModelWithPartialLoad):
            buffer_bytes_needed = cached_model.non_persistent_bytes_to_load()
            if shared_placement:
                # A second lock or a paced continuation must not replace another device
                # holder's parameters or stream. A RAM pin alone has no such placement.
                streaming_reserve = cached_model.active_streaming_reserve_bytes
                required_weights = cached_model.required_weight_bytes_to_load()
                target = model_cur_vram_bytes + required_weights + streaming_reserve
            elif max_resident_bytes is not None and max_resident_bytes < model_total_bytes:
                target = max(0, max_resident_bytes)
                required_weights = cached_model.required_weight_bytes_to_load()
            if target is not None:
                # A mandatory group can exceed the requested target. Buffers consume
                # capacity without counting as resident weights.
                model_vram_needed = max(required_weights, target - model_cur_vram_bytes)
            model_vram_needed += buffer_bytes_needed
        if model_vram_needed > 0 or (target is not None and target < model_total_bytes):
            host_scratch = cached_model.transfer_scratch_bytes

        # The pair's budget governs idle-weight reclamation, including on a warm lock.
        # Only the measured device room funds the move after that reclamation.
        if max_allocated_bytes is not None:
            vram_available = self._device_room(working_mem_bytes, max_allocated_bytes)
        else:
            vram_available = self._weight_move_room(working_mem_bytes, host_scratch if target is not None else 0)
        cache._logger.debug(
            f"Before unloading: {self._get_vram_state_str(model_cur_vram_bytes, model_total_bytes, vram_available)}"
        )

        if target is not None and vram_available < model_vram_needed and not shared_placement:
            # A warm model may itself account for the shortfall. Return its excess before
            # selecting idle neighbours. Admission below independently measures the result.
            self._trim_to_target(cache_entry, max(0, target - required_weights), 0, offload_ledger)

        # Only the first pass of a paced lock trims the pool first: later passes would repeat a trim that found
        # nothing. The ledger carries what earlier passes left pending (see `_offload_unlocked_models`).
        vram_bytes_freed = self._offload_unlocked_models(
            model_vram_needed,
            working_mem_bytes,
            pretrim=stream_started_at is None,
            ledger=offload_ledger,
            all_or_nothing=isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad),
            host_scratch=host_scratch,
            max_allocated_bytes=max_allocated_bytes,
        )
        cache._logger.debug(f"Unloaded models (if necessary): vram_bytes_freed={(vram_bytes_freed / MB):.2f}MB")

        # Check the updated vram_available after offloading.
        vram_available = self._weight_move_room(working_mem_bytes, host_scratch)
        cache._logger.debug(
            f"After unloading: {self._get_vram_state_str(model_cur_vram_bytes, model_total_bytes, vram_available)}"
        )

        integrated_cuda = device_is_integrated_cuda(cached_model.compute_device)
        # A dedicated device may round up a near-full fit. Never let that slack buy extra
        # optional weights or in-flight copies for a caller that bounded the move.
        move_slack = 0 if integrated_cuda or target is not None else MB
        if isinstance(cached_model, CachedModelWithPartialLoad):
            if target is not None and not shared_placement:
                # Plan copies even when the full model would fit in the physical pool. A warm
                # model may already exceed the limit or need to make space for those copies.
                room = vram_available - required_weights - buffer_bytes_needed
                limit = max(0, target - required_weights)
                streaming_reserve = cached_model.weight_streaming_reserve_bytes(min(limit, room))
                freed, streaming_reserve = self._trim_to_target(cache_entry, limit, streaming_reserve, offload_ledger)
                if freed:
                    # A host copy can consume shared memory. Only observed room can fund a transfer.
                    vram_available = self._weight_move_room(working_mem_bytes, host_scratch)
                    if streaming_reserve > vram_available - required_weights - buffer_bytes_needed:
                        streaming_reserve = cached_model.weight_streaming_reserve_bytes(0)
            elif target is None and not integrated_cuda and model_vram_needed > vram_available + move_slack:
                streaming_reserve = cached_model.weight_streaming_reserve_bytes()
            vram_available -= streaming_reserve

        # On integrated CUDA, moving a no-shadow model to the host consumes the same shared pool and cannot
        # create admission room. Leave it resident; the partial-load minimum check below will refuse only when
        # required weights truly cannot fit.
        # A full-load resident with a shadow is already usable; unloading it before a short reload would strand it.
        can_unload_own_model = not (
            integrated_cuda
            and (
                cache_entry.cached_model.get_cpu_state_dict() is None
                or (isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad) and model_cur_vram_bytes > 0)
            )
        )
        if vram_available < 0 and can_unload_own_model and not shared_placement:
            # There is insufficient VRAM available. As a last resort, try to unload the model being locked from VRAM,
            # as it may still be loaded from a previous use.
            vram_bytes_freed_from_own_model = self._move_model_to_ram(cache_entry, -vram_available)
            if vram_bytes_freed_from_own_model and isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
                host_scratch = cache_entry.cached_model.transfer_scratch_bytes
            vram_available = self._weight_move_room(working_mem_bytes, host_scratch) - streaming_reserve
            cache._logger.debug(
                f"Unloaded {vram_bytes_freed_from_own_model / MB:.2f}MB from the model being locked ({cache_entry.key})."
            )

        working_mem_reserve = self._working_mem_reserve(working_mem_bytes)
        # A below-reserve budget can still leave pool headroom; reject only at zero physical capacity, where the next
        # activation allocation can OOM-kill Linux.
        if (
            integrated_cuda
            and hasattr(cache_entry.cached_model.model, "to")
            and working_mem_reserve > 0
            and vram_available < 0
            and self._get_physical_vram_available(working_mem_bytes) + working_mem_reserve <= 0
        ):
            detail, advice = self._shared_memory_diagnostic(working_mem_bytes, streaming_reserve)
            raise torch.OutOfMemoryError(
                f"Cannot run model '{cache_entry.key}' on {cache_entry.cached_model.compute_device}: no physical "
                f"shared memory remains for the working-memory reservation. {detail}. {advice}"
            )

        if integrated_cuda and isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            # Even a wholly streamed forward needs one blocking copy buffer. A device cache cap can
            # prevent residency without limiting that CPU allocation.
            if (
                host_scratch
                and vram_available < 0
                and (
                    self._max_vram_cache_size_gb is None
                    or self._integrated_cuda_budget_limits(working_mem_bytes, False, host_scratch=host_scratch)[0] < 0
                )
            ):
                detail, advice = self._shared_memory_diagnostic(working_mem_bytes, streaming_reserve)
                raise torch.OutOfMemoryError(
                    f"Cannot run model '{cache_entry.key}' on {cache_entry.cached_model.compute_device}: "
                    f"blocking weight copies need {host_scratch / MB:.2f}MB of host scratch. {detail}. {advice}"
                )
            if target is None:
                required_weights = cached_model.required_weight_bytes_to_load()
            required_bytes = required_weights + buffer_bytes_needed
            if required_bytes > max(vram_available, 0):
                detail, advice = self._shared_memory_diagnostic(working_mem_bytes, host_scratch)
                raise torch.OutOfMemoryError(
                    f"Cannot load the minimum required weights for model '{cache_entry.key}' onto "
                    f"{cache_entry.cached_model.compute_device}: they need {required_bytes / MB:.2f}MB but only "
                    f"{max(vram_available, 0) / MB:.2f}MB is usable: {detail}. The device shares memory with the "
                    f"CPU, so proceeding would exhaust system memory. {advice}"
                )
            # Copies in flight are optional. Plan only from what the shared pool leaves after the
            # mandatory move and blocking scratch, including when the entire model can stay on CPU.
            if (
                target is None
                and model_total_bytes - cached_model.cur_vram_bytes() + buffer_bytes_needed > vram_available
            ):
                streaming_reserve = cache_entry.cached_model.weight_streaming_reserve_bytes(
                    vram_available - required_bytes
                )
                vram_available -= streaming_reserve

        if (
            vram_available < 0
            and stream_started_at is None
            and model_total_bytes - cache_entry.cached_model.cur_vram_bytes() + buffer_bytes_needed > 0
        ):
            # The budget is still short after offloading everything offloadable: the model will run
            # with its minimum weight set streamed from RAM. Name what is occupying the device —
            # in particular anything still LOCKED, which the offload pass cannot touch — so a
            # too-small budget is diagnosable from the default log. First pass only (paced
            # continuations would repeat it).
            resident = [
                f"{entry.key}={entry.cached_model.cur_vram_bytes() / MB:.0f}MB"
                + (" [locked]" if entry.is_locked else "")
                for entry in cache._cached_models.values()
                if entry.cached_model.cur_vram_bytes() > 0 and entry.key != cache_entry.key
            ]
            # The reservation _get_vram_available actually applied: callers passing None (the
            # majority) get the configured default, and smaller values are clamped up to it —
            # printing the raw argument would report 0MB for the very number being diagnosed.
            effective_working_mem = self._working_mem_reserve(working_mem_bytes) + streaming_reserve
            cache._logger.warning(
                f"VRAM budget for '{cache_entry.key}' is short by {-vram_available / MB:.0f}MB even after "
                f"offloading (working memory reservation: {effective_working_mem / MB:.0f}MB); the model will "
                f"run with minimum weights resident. Other models still in VRAM: {', '.join(resident) or 'none'}."
            )

        move_budget = max(vram_available, 0) if integrated_cuda else vram_available + move_slack
        weight_limit = None
        if target is not None:
            weight_limit = max(required_weights, target - streaming_reserve - cached_model.cur_vram_bytes())
            move_budget = min(move_budget, weight_limit + buffer_bytes_needed)
        unused_before = self._pool_unused_bytes() if offload_ledger.pool_unused_after_trim is not None else None
        if integrated_cuda and isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
            # A move can release CPU storage. Only the next sample can fund more weights from that release.
            model_bytes_loaded, truncated = self._move_model_to_vram_funded(
                cache_entry,
                move_budget,
                max_move_bytes,
                streaming_reserve,
                working_mem_bytes=working_mem_bytes,
                host_scratch=host_scratch,
                buffer_bytes_needed=buffer_bytes_needed,
                weight_limit=weight_limit,
            )
        else:
            model_bytes_loaded, truncated = self._move_model_to_vram(
                cache_entry, move_budget, max_move_bytes, working_mem_bytes=working_mem_bytes
            )
        if unused_before is not None:
            # What the move took from the pool's unused memory fills the baseline's gaps; a load that grows the pool
            # leaves the figure alone.
            offload_ledger.pool_reused_since_trim += max(0, unused_before - self._pool_unused_bytes())
        if cache._cached_models.get(cache_entry.key) is not cache_entry:
            # A record dropped earlier (see `lock`): no later drop reports the weights this put on the device.
            probe.dropped(cache, cache_entry)

        if truncated:
            # A paced pass that stopped at max_move_bytes with more weights still to move. Keep the
            # per-pass logging at DEBUG — the settled pass below emits the one INFO summary line.
            cache._logger.debug(
                f"Paced VRAM move for {cache_entry.key}: moved {model_bytes_loaded / MB:.2f}MB this pass, "
                f"{(cache_entry.cached_model.total_bytes() - cache_entry.cached_model.cur_vram_bytes()) / MB:.2f}MB "
                "still to move."
            )
            return False

        model_cur_vram_bytes = cache_entry.cached_model.cur_vram_bytes()
        if model_cur_vram_bytes == model_total_bytes:
            host_scratch = 0
        vram_available = self._weight_move_room(working_mem_bytes, host_scratch) - streaming_reserve
        loaded_percent = model_cur_vram_bytes / model_total_bytes if model_total_bytes > 0 else 0
        # Use the model's actual compute_device for logging, not the cache's default
        model_device = cache_entry.cached_model.compute_device
        if model_device.type in ("cuda", "xpu") and model_device.index is not None:
            device_label = f"{model_device.type} device #{model_device.index}"
        else:
            device_label = f"{model_device.type} device"
        # A lock that found the model already fully resident and moved nothing is a no-op: it
        # reports exactly the state the load that first put it there already reported. Callers
        # that re-lock in a tight loop (e.g. the image index worker, which loads the model once
        # per batch of images) would otherwise emit one of these lines per iteration and bury the
        # log. Genuine loads - anything that moved bytes, or that left the model short of fully
        # resident - stay at INFO.
        is_no_op_relock = (
            model_cur_vram_bytes == model_total_bytes and model_bytes_loaded == 0 and not buffer_bytes_needed
        )
        log_loaded = cache._logger.debug if is_no_op_relock else cache._logger.info
        log_loaded(
            f"Loaded model '{cache_entry.key}' ({cache_entry.cached_model.model.__class__.__name__}) onto "
            f"{device_label} in {(time.time() - start_time):.2f}s. "
            f"Total model size: {model_total_bytes / MB:.2f}MB, "
            f"VRAM: {model_cur_vram_bytes / MB:.2f}MB ({loaded_percent:.1%})"
        )
        cache._logger.debug(
            f"Loaded model onto execution device: model_bytes_loaded={(model_bytes_loaded / MB):.2f}MB, "
        )
        cache._logger.debug(
            f"After loading: {self._get_vram_state_str(model_cur_vram_bytes, model_total_bytes, vram_available)}"
        )
        self._release_allocator_blocks_for_reserve(
            self._working_mem_reserve(working_mem_bytes) + streaming_reserve + host_scratch
            if streaming_reserve or host_scratch
            else working_mem_bytes,
            offload_ledger,
        )
        return True

    def _move_model_to_vram(
        self,
        cache_entry: CacheRecord,
        vram_available: int,
        max_move_bytes: Optional[int] = None,
        *,
        working_mem_bytes: Optional[int] = None,
    ) -> tuple[int, bool]:
        """Move up to `vram_available` bytes of the model into VRAM (at most `max_move_bytes` of it
        in this call, when set). Returns (bytes_moved, truncated); truncated is only ever True for
        partial-load models — full-load models move in one indivisible pass. `working_mem_bytes` is
        the in-flight lock's request, carried only so a shared-memory refusal can price the
        holdback it actually applied (None: the configured default)."""
        if isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad):
            # Partial load is not supported, so the only choice is to try and fit it all into VRAM.
            #
            # On an integrated GPU that gamble is not survivable: "VRAM" is system RAM, so
            # overshooting means the kernel OOM-killer delivers SIGKILL and the process dies with
            # no exception to catch and nothing useful in the log. vram_available there is read
            # from actual free system memory, so it is worth trusting -- refuse up front and
            # leave the caller an error it can act on. Devices with their own VRAM keep the
            # try-anyway behaviour, where the failure is a catchable allocator error.
            #
            # MPS shares memory the same way and would benefit from the same guard, but macOS
            # degrades differently (compressed memory, a large default swap) and changing Mac
            # behaviour is out of scope here.
            #
            # The comparison must be against the bytes still to be moved, not the model's
            # total: a resident model's weights already occupy the same DRAM that vram_available
            # is read from, so its total can exceed "available" precisely because it is loaded.
            # full_load_to_vram() is a no-op for a resident model; comparing the total would
            # refuse every re-lock.
            #
            # The refusal is raised outside the `try` below: nothing has moved, so the model is not
            # in a bad state and its cache entry stays for a later retry. It is a plain
            # torch.OutOfMemoryError because the queue reports the exception's class name as the
            # item's error type.
            model_bytes_needed = cache_entry.cached_model.total_bytes() - cache_entry.cached_model.cur_vram_bytes()
            device = cache_entry.cached_model.compute_device
            if (
                hasattr(cache_entry.cached_model.model, "to")
                and (_is_integrated_xpu(device) or device_is_integrated_cuda(device))
                and model_bytes_needed > max(vram_available, 0)
            ):
                detail, advice = self._shared_memory_diagnostic(working_mem_bytes)
                raise torch.OutOfMemoryError(
                    f"Cannot load model '{cache_entry.key}' onto {device}: it needs "
                    f"{model_bytes_needed / MB:.2f}MB but only {max(vram_available, 0) / MB:.2f}MB is usable: "
                    f"{detail}. {device} shares memory with the CPU, and models are loaded onto it in full, "
                    f"so proceeding would exhaust system memory. {advice}"
                )
        try:
            if isinstance(cache_entry.cached_model, CachedModelWithPartialLoad):
                return cache_entry.cached_model.partial_load_to_vram_chunk(vram_available, max_bytes=max_move_bytes)
            elif isinstance(cache_entry.cached_model, CachedModelOnlyFullLoad):  # type: ignore
                return cache_entry.cached_model.full_load_to_vram(), False
            else:
                raise ValueError(f"Unsupported cached model type: {type(cache_entry.cached_model)}")
        except Exception as e:
            if isinstance(e, torch.OutOfMemoryError):
                self._cache._logger.warning("Insufficient GPU memory to load model. Aborting")
            # If an exception occurs, the model could be left in a bad state, so we delete it from the cache entirely.
            self._cache._delete_cache_entry(cache_entry)
            raise

    def _move_model_to_vram_funded(
        self,
        cache_entry: CacheRecord,
        initial_budget: int,
        max_move_bytes: Optional[int],
        streaming_reserve: int,
        *,
        working_mem_bytes: Optional[int] = None,
        host_scratch: int = 0,
        buffer_bytes_needed: int = 0,
        weight_limit: int | None = None,
    ) -> tuple[int, bool]:
        """Move an integrated-CUDA partial-load model in funded passes, re-sampling the pool after each.

        A move may return CPU pages, but allocator retention, file mappings and CPU shadows can leave
        the pool unchanged or reduce it. A fresh sample funds the next pass whenever room remains, without
        assuming any storage class or final residency. ``max_move_bytes`` bounds this call's total moves;
        a pass that reaches it with weights still to move reports truncated so the caller continues.
        """
        weight_bytes = 0
        pass_cap = max_move_bytes
        budget = initial_budget
        # The first pass always runs, even at a zero budget: a settled lock reports its state (and the
        # autocast wrappers / buffers settle) whether or not a byte moves. Later passes re-sample.
        while True:
            moved, truncated = self._move_model_to_vram(
                cache_entry, budget, pass_cap, working_mem_bytes=working_mem_bytes
            )
            weight_bytes += moved
            if weight_limit is not None and weight_bytes >= weight_limit:
                return weight_bytes, False
            # The first chunk always moves the outstanding buffers. Its return count includes only
            # resident state-dict weights, but buffers also make progress and consume the pacing cap.
            transferred = moved + buffer_bytes_needed
            buffer_bytes_needed = 0
            if truncated or not transferred:
                break
            if cache_entry.cached_model.cur_vram_bytes() >= cache_entry.cached_model.total_bytes():
                break
            if pass_cap is not None:
                pass_cap -= transferred
                if pass_cap <= 0:
                    return weight_bytes, True
            budget = max(self._weight_move_room(working_mem_bytes, host_scratch) - streaming_reserve, 0)
            if weight_limit is not None:
                budget = min(budget, weight_limit - weight_bytes)
            if budget <= 0:
                break
        return weight_bytes, truncated

    @staticmethod
    def residency_target(device: torch.device, preferred_bytes: int) -> int | None:
        """Whether this device benefits from the requested streaming preference.

        Report a preference even when partial loading is disabled so callers can explain
        why the model must still be loaded in full.
        """
        if device.type != "cuda":
            return None
        if (
            not device_is_integrated_cuda(device)
            and torch.cuda.get_device_properties(device).total_memory <= preferred_bytes
        ):
            return None
        return preferred_bytes

    def companion_residency_target(
        self,
        entry: CacheRecord,
        *,
        companion_bytes: int,
        working_mem_bytes: int,
        leave_free_bytes: int,
        minimum_bytes: int,
    ) -> CompanionResidencyTarget | None:
        """Prefer a bounded second model when two concurrent models would crowd the system.

        An explicit cache cap already expresses the user's budget. A shared pool's live
        headroom already reflects both the companion and this model's resident weights.
        A dedicated device uses the two models' independent full sizes, even on a warm lock.
        """
        model = entry.cached_model
        device = model.compute_device
        if (
            not isinstance(model, CachedModelWithPartialLoad)
            or device.type != "cuda"
            or self._max_vram_cache_size_gb is not None
        ):
            return None
        integrated = device_is_integrated_cuda(device)
        if integrated:
            capacity = model.cur_vram_bytes() + self.integrated_cuda_free(device)
        else:
            _, total = TorchDevice.cuda_mem_get_info(device)
            capacity = total - companion_bytes
        room = capacity - leave_free_bytes - self._working_mem_reserve(working_mem_bytes)
        if room >= model.total_bytes():
            return None
        target = max(room, minimum_bytes)
        return CompanionResidencyTarget(
            max_resident_bytes=target,
            max_allocated_bytes=None if integrated else companion_bytes + target,
        )

    def working_mem_for_residency(self, cache_entry: CacheRecord, max_resident_bytes: int) -> int:
        """Working-memory request that leaves room to bring this model up to its resident weight target."""
        if cache_entry.cached_model.compute_device.type == "cpu":
            return 0
        additional_weights = max(0, max_resident_bytes - cache_entry.cached_model.cur_vram_bytes())
        # The lock will subtract the requested working memory in place of its default reserve.
        capacity = self._get_vram_available(None) + self._working_mem_reserve(None)
        return max(0, capacity - additional_weights)

    def hold_model_residency(self, cache_entry: CacheRecord, max_resident_bytes: int) -> int:
        """Trim a locked model that keeps running to at most ``max_resident_bytes`` of resident weights, counting what
        it streams in: returns the bytes moved to RAM.

        A model that streams from RAM (`async_weight_streaming`) holds up to `weight_streaming_reserve_bytes()` of
        copies in flight on top of its resident weights, which the caller's limit has to leave room for, whether the
        lock settled above the limit or already under it by the reserve its own load planned. The reserve is asked for
        here, which also plans the streaming that follows (a lock that planned none registers nothing new). A model
        that stays fully resident streams nothing.
        """
        if cache_entry.has_multiple_device_locks:
            return 0
        cached_model = cache_entry.cached_model
        streaming_reserve = 0
        if isinstance(cached_model, CachedModelWithPartialLoad) and max_resident_bytes < cached_model.total_bytes():
            if device_is_integrated_cuda(cached_model.compute_device):
                # A shared-pool trim may return no pages. Only measured room can fund copies.
                working_mem = cached_model.pin_reserve_bytes - int(self._reserve_vram_gb * GB)
                room = self._weight_move_room(working_mem, cached_model.transfer_scratch_bytes)
                streaming_reserve = cached_model.weight_streaming_reserve_bytes(min(room, max_resident_bytes))
            else:
                streaming_reserve = cached_model.weight_streaming_reserve_bytes()
        freed, _ = self._trim_to_target(cache_entry, max_resident_bytes, streaming_reserve)
        return freed

    def _trim_to_target(
        self, cache_entry: CacheRecord, limit: int, streaming_reserve: int, ledger: OffloadLedger | None = None
    ) -> tuple[int, int]:
        """Trim an exclusively held record. Return bytes offloaded and the funded streaming reserve.
        A lock owns the release of blocks it frees. An explicit hold leaves that to its caller.
        """
        cached_model = cache_entry.cached_model
        excess = cached_model.cur_vram_bytes() + streaming_reserve - limit
        if excess <= 0:
            return 0, streaming_reserve
        # A concurrent release can return these blocks during the move itself.
        epoch = TorchDevice.release_epoch()
        freed = self._move_model_to_ram(cache_entry, excess, keep_required_weights_in_vram=True)
        # This trim can be the final operation before desktop or system allocations need the released pages.
        if freed and ledger is not None and self._trim(ledger) is EmptyCacheOutcome.DEFERRED:
            # Native reusable blocks and a dedicated cap already reflect the move.
            # Integrated CUDA applies credit only to physical limits, before the cap.
            if (expandable_segments_enabled() or self._uses_cuda_async_pool()) and (
                self._max_vram_cache_size_gb is None or device_is_integrated_cuda(self._cache.execution_device)
            ):
                ledger.defer(freed, epoch)
        if freed < excess and streaming_reserve and isinstance(cached_model, CachedModelWithPartialLoad):
            streaming_reserve = cached_model.weight_streaming_reserve_bytes(0)
        return freed, streaming_reserve

    @staticmethod
    def _get_vram_state_str(model_cur_vram_bytes: int, model_total_bytes: int, vram_available: int) -> str:
        """Helper function for preparing a VRAM state log string."""
        model_cur_vram_bytes_percent = model_cur_vram_bytes / model_total_bytes if model_total_bytes > 0 else 0
        return (
            f"model_total={model_total_bytes / MB:.0f} MB, "
            + f"model_vram={model_cur_vram_bytes / MB:.0f} MB ({model_cur_vram_bytes_percent:.1%} %), "
            + f"vram_available={(vram_available / MB):.0f} MB, "
        )
