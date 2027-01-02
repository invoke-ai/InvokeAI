from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Iterator

_APPLIED_LORAS: ContextVar[list[Any] | None] = ContextVar("_encoder_applied_loras", default=None)
_CANDIDATE_LORAS: ContextVar[list[Any] | None] = ContextVar("_encoder_candidate_loras", default=None)


@contextmanager
def track_applied_loras() -> Iterator[list[Any]]:
    """Collect LoRA fields actually applied by LayerPatcher within this scope."""
    applied_loras: list[Any] = []
    token = _APPLIED_LORAS.set(applied_loras)
    try:
        yield applied_loras
    finally:
        _APPLIED_LORAS.reset(token)


def record_candidate_lora(lora: Any) -> None:
    """Record a LoRA yielded into the active LayerPatcher call, in patch iteration order."""
    candidates = _CANDIDATE_LORAS.get()
    if candidates is not None:
        candidates.append(lora)


@contextmanager
def track_patch_candidates() -> Iterator[Callable[[int], None] | None]:
    """Provide an ``on_patch_applied`` callback that maps applied patch indices to recorded candidates.

    Call ``record_candidate_lora(lora)`` in the patch iterator in the same order specs are yielded.
    Keep this context open across ``stack.enter_context(LayerPatcher.apply_smart_model_patches(...))``
    so the candidate list is reset only after the patcher materializes the iterator and applies patches.
    """
    applied_loras = _APPLIED_LORAS.get()
    if applied_loras is None:
        yield None
        return

    candidates: list[Any] = []
    token = _CANDIDATE_LORAS.set(candidates)
    try:
        yield lambda idx: applied_loras.append(candidates[idx])
    finally:
        _CANDIDATE_LORAS.reset(token)
