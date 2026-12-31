"""Health of native NVFP4 scaled_mm, independent of the optional activation packer."""

from __future__ import annotations

import threading
from collections import Counter, OrderedDict
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch

from invokeai.backend.quantization.nvfp4_validation import NVFP4ValidationError
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.oom import is_oom_error
from invokeai.backend.util.triton_kernels import FailureOutcome, TritonKernelHealth

if TYPE_CHECKING:
    from invokeai.backend.quantization.nvfp4_capability import _CapabilityKey

logger = InvokeAILogger.get_logger(__name__)
_MAX_VARIANTS = 512


class _Variant(NamedTuple):
    context: _CapabilityKey
    m: int
    n: int
    k: int
    calibrated: bool
    fused: bool
    layouts: tuple


def variant_key(
    context: _CapabilityKey,
    *,
    original_input: torch.Tensor,
    x: torch.Tensor,
    packed: torch.Tensor,
    grid: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    calibrated: bool,
    fused: bool,
) -> _Variant:
    """Key the reduction on the whole input and packing on the exact logical chunk, including padded tails."""
    layouts = tuple(
        (t.shape, t.stride(), t.dtype, t.data_ptr() % 16)
        for t in (original_input, x, packed, grid, g, weight, weight_scale, weight_scale_2, bias)
        if t is not None
    )
    return _Variant(context, x.shape[0], weight.shape[0], x.shape[1], calibrated, fused, layouts)


def classify_scaled_mm_error(error: RuntimeError) -> Literal["unsupported", "retire"] | None:
    """Allow only known shape and architecture rejections at the scaled_mm call site."""
    if is_oom_error(error) or type(error) is not RuntimeError:
        return None
    message = str(error).removeprefix("CUDA error: ")
    # Do not hide a secondary CUDA fault behind a familiar rejection.
    if "\n" in message or "\r" in message or "CUDA error:" in message:
        return None
    if message.startswith(
        (
            "Expected trailing dimension of mat1 to be divisible by 16",
            "Expected trailing dimension of mat_a to be divisible by 16",
            "Expected mat_b shape to be divisible by 16",
            "torch._scaled_mm is only supported on CUDA devices with compute capability",
        )
    ):
        return "unsupported"
    status, _, call = message.partition(" when calling ")
    if (
        call
        and call not in ("cublasLtMatmul", "`CUBLAS_STATUS_NOT_SUPPORTED`")
        and not call.startswith(
            ("cublasLtMatmul with transpose_mat1 ", "`cublasLtMatmul(", "`cublasLtMatmulAlgoGetHeuristic(")
        )
    ):
        return None
    if status == "CUBLAS_STATUS_NOT_SUPPORTED":
        return "unsupported"
    if status == "CUBLAS_STATUS_ARCH_MISMATCH":
        return "retire"
    return None


class NVFP4MatmulHealth:
    """Process-local retirement with bounded positive and negative validation decisions."""

    def __init__(self) -> None:
        self._kernel = TritonKernelHealth()
        self._lock = threading.Lock()
        self._decisions: OrderedDict[_Variant, bool] = OrderedDict()
        self._pending: dict[_Variant, threading.Event] = {}
        self._fallbacks: Counter[str] = Counter()

    def count_fallback(self, reason: str) -> None:
        """Count a fixed dispatch reason, never per-input text."""
        with self._lock:
            self._fallbacks[reason] += 1

    def fallback_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(self._fallbacks)

    def is_retired(self, device: torch.device) -> bool:
        return self._kernel.is_retired(device)

    def _remember(self, key: _Variant, supported: bool) -> None:
        with self._lock:
            self._decisions[key] = supported
            if len(self._decisions) > _MAX_VARIANTS:
                self._decisions.popitem(last=False)

    def run(
        self,
        key: _Variant,
        *,
        launch: Callable[[], torch.Tensor],
        validate: Callable[[torch.Tensor], None],
    ) -> torch.Tensor | None:
        """Wait only for the same first call. Never share a result or cache an interrupted attempt."""
        while True:
            with self._lock:
                if self.is_retired(key.context.device):
                    self._fallbacks["retired"] += 1
                    return None
                if key in self._decisions:
                    self._decisions.move_to_end(key)
                    if not self._decisions[key]:
                        self._fallbacks["unsupported_variant"] += 1
                        return None
                    first = False
                    break
                pending = self._pending.get(key)
                if pending is None:
                    if len(self._pending) >= _MAX_VARIANTS:
                        self._fallbacks["validation_capacity"] += 1
                        return None
                    self._pending[key] = threading.Event()
                    first = True
                    break
            pending.wait()

        try:
            return self._attempt(key, launch, validate if first else None)
        finally:
            if first:
                with self._lock:
                    self._pending.pop(key).set()

    def _attempt(
        self,
        key: _Variant,
        launch: Callable[[], torch.Tensor],
        validate: Callable[[torch.Tensor], None] | None,
    ) -> torch.Tensor | None:
        device = key.context.device
        try:
            result = launch()
        except RuntimeError as error:
            decision = classify_scaled_mm_error(error)
            if decision is None:
                raise
            if decision == "unsupported":
                self._remember(key, False)
                self.count_fallback("unsupported_variant")
            else:
                self._retire(key, error, "backend_failure")
            return None

        if validate is not None:
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            try:
                validate(result)
            except NVFP4ValidationError as error:
                self._retire(key, error, "validation_failed")
                return None
            self._remember(key, True)

        if self.is_retired(device):
            self.count_fallback("retired")
            return None
        if self._kernel.first_use(device):
            logger.info(f"Native NVFP4 scaled_mm is active on {device}.")
        return result

    def _retire(self, key: _Variant, error: RuntimeError, reason: str) -> None:
        device = key.context.device
        outcome = self._kernel.record_failure(device, error)
        self.count_fallback(reason)
        if outcome is FailureOutcome.RETIRED:
            # A logged exception object would keep the failed launch's tensors alive through its traceback.
            logger.warning(f"Native NVFP4 scaled_mm disabled on {device} until restart. {key} failed: {error}")


matmul_health = NVFP4MatmulHealth()
