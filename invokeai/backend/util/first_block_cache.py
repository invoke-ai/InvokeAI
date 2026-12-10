"""Architecture-agnostic First-Block Cache (FBCache) for DiT denoising acceleration.

During iterative diffusion denoising, consecutive steps often produce nearly identical activations after the first
transformer block. When the relative L1 change of the first block's residual falls below a configured threshold,
the remaining transformer blocks are skipped and their previously computed combined residual is reused.

How it is wired:

* State is isolated per execution context via ``ContextVar``, so concurrent generation sessions on separate GPUs
  never interfere with one another.
* Residuals are tracked per branch (selected via :func:`first_block_cache_branch`, e.g. ``"pos"`` / ``"neg"`` for
  CFG or distinct Heun sub-steps) so different conditioning passes never cross-contaminate one another.
* ``first_block_cache_scope`` activates caching for the duration of a denoising loop and guarantees in ``finally``
  that the ``ContextVar`` is reset and all cached tensors are dropped (freeing VRAM on success, cancellation, or
  error).
* When the effective threshold is ``<= 0.0`` (the default), ``first_block_cache_scope`` yields ``None`` with zero
  allocations and models follow their exact uncached code path.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import torch

from invokeai.app.services.config.config_default import get_config

_fbcache_threshold_override: float | None = None


def set_first_block_cache_threshold(threshold: float | None) -> None:
    """Set or clear a runtime override for the First-Block Cache threshold.

    Pass ``None`` to defer to ``get_config().first_block_cache_threshold``.
    """
    global _fbcache_threshold_override
    _fbcache_threshold_override = None if threshold is None else float(threshold)


def get_first_block_cache_threshold() -> float:
    """Return the active First-Block Cache threshold (``<= 0.0`` means disabled)."""
    if _fbcache_threshold_override is not None:
        return _fbcache_threshold_override
    return float(getattr(get_config(), "first_block_cache_threshold", 0.0))


@dataclass
class _BranchCache:
    """Cached residuals and skip counter for a single conditioning/solver branch."""

    prev_first_residual: torch.Tensor | None = None
    cached_remaining_residual: torch.Tensor | None = None
    consecutive_skips: int = 0
    last_step_index: int | None = None

    def clear(self) -> None:
        self.prev_first_residual = None
        self.cached_remaining_residual = None
        self.consecutive_skips = 0
        self.last_step_index = None


_fbcache_branch: ContextVar[str] = ContextVar("invokeai_first_block_cache_branch", default="default")


@contextmanager
def first_block_cache_branch(branch: str) -> Iterator[None]:
    """Select the active First-Block Cache branch (e.g. ``"pos"`` / ``"neg"`` for CFG)."""
    token = _fbcache_branch.set(branch)
    try:
        yield
    finally:
        _fbcache_branch.reset(token)


@dataclass
class FirstBlockCacheState:
    """Per-denoise-loop state for First-Block Cache, isolated per branch."""

    threshold: float
    max_consecutive_skips: int = 2
    steps_computed: int = 0
    steps_skipped: int = 0
    _branches: dict[str, _BranchCache] = field(default_factory=dict, init=False, repr=False)

    def can_use_cache(
        self,
        step_index: int,
        total_steps: int,
        first_block_residual: torch.Tensor,
        branch: str | None = None,
    ) -> torch.Tensor | None:
        """Return the cached remaining-blocks residual if this step can skip, else ``None``.

        Never skips the first or final step, never reuses a residual on a duplicate ``step_index`` within the same
        branch, never exceeds ``max_consecutive_skips``, and falls back to recomputation whenever no compatible
        cached tensor exists.
        """
        if step_index <= 0 or step_index >= total_steps - 1:
            return None

        branch_key = _fbcache_branch.get() if branch is None else branch
        entry = self._branches.get(branch_key)
        if entry is None:
            return None

        # Safety net: never reuse a cached residual across a second evaluation of the same step_index
        # on the same branch (e.g. an unlabelled CFG or multi-order scheduler pass).
        if entry.last_step_index == step_index:
            return None

        if entry.consecutive_skips >= self.max_consecutive_skips:
            return None

        prev_first = entry.prev_first_residual
        cached_remaining = entry.cached_remaining_residual
        if prev_first is None or cached_remaining is None:
            return None

        if (
            prev_first.shape != first_block_residual.shape
            or prev_first.dtype != first_block_residual.dtype
            or prev_first.device != first_block_residual.device
            or cached_remaining.shape != first_block_residual.shape
            or cached_remaining.dtype != first_block_residual.dtype
            or cached_remaining.device != first_block_residual.device
        ):
            return None

        with torch.no_grad():
            denom = prev_first.abs().mean(dtype=torch.float32).clamp_min(1e-6)
            rel_diff = (first_block_residual - prev_first).abs().mean(dtype=torch.float32) / denom
            if float(rel_diff.item()) < self.threshold:
                entry.consecutive_skips += 1
                entry.last_step_index = step_index
                self.steps_skipped += 1
                return cached_remaining

        return None

    def update(
        self,
        first_block_residual: torch.Tensor,
        remaining_residual: torch.Tensor,
        step_index: int | None = None,
        branch: str | None = None,
    ) -> None:
        """Record residuals from a fully computed step for the active branch."""
        branch_key = _fbcache_branch.get() if branch is None else branch
        entry = self._branches.setdefault(branch_key, _BranchCache())
        entry.consecutive_skips = 0
        entry.last_step_index = step_index
        entry.prev_first_residual = first_block_residual.detach().clone()
        entry.cached_remaining_residual = remaining_residual.detach().clone()
        self.steps_computed += 1

    def clear(self) -> None:
        """Drop references to all cached tensors so device memory is released immediately."""
        for entry in self._branches.values():
            entry.clear()
        self._branches.clear()


_fbcache_scope: ContextVar[FirstBlockCacheState | None] = ContextVar("invokeai_first_block_cache_scope", default=None)


def get_active_first_block_cache() -> FirstBlockCacheState | None:
    """Return the active ``FirstBlockCacheState`` for the current execution context, or ``None``."""
    return _fbcache_scope.get()


@contextmanager
def first_block_cache_scope(
    threshold: float | None = None,
    max_consecutive_skips: int = 2,
) -> Iterator[FirstBlockCacheState | None]:
    """Activate First-Block Cache for the current execution context.

    When ``threshold`` is ``None``, resolves via :func:`get_first_block_cache_threshold`.
    If the resolved threshold is ``<= 0.0``, disables caching for the block (including when nested inside an
    active outer scope) and yields ``None`` with zero tensor/state allocation.
    Always resets the context variable and clears cached tensors on exit.
    """
    resolved_threshold = get_first_block_cache_threshold() if threshold is None else float(threshold)
    if resolved_threshold <= 0.0:
        if _fbcache_scope.get() is None:
            yield None
            return
        token = _fbcache_scope.set(None)
        try:
            yield None
        finally:
            _fbcache_scope.reset(token)
        return

    state = FirstBlockCacheState(
        threshold=resolved_threshold,
        max_consecutive_skips=max_consecutive_skips,
    )
    token = _fbcache_scope.set(state)
    try:
        yield state
    finally:
        _fbcache_scope.reset(token)
        state.clear()
