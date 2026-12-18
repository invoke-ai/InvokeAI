"""nvfp4 compute: native FP4 matmuls for nvfp4-packed linears, opt-in via ``nvfp4_compute``.

By default an :class:`~invokeai.backend.quantization.nvfp4.NVFP4Linear` decodes its packed weight to the
compute dtype on every forward and multiplies in bf16/fp16, dropping the temporary after that call. With
``nvfp4_compute`` on, an eligible forward instead packs its activation to FP4 and multiplies on the FP4
tensor cores (``torch.nn.functional.scaled_mm``): no dense weight is materialized per call.

That changes numerics, which is why it is opt-in. And on this branch it cannot run: the project checklist
ties native enablement to a validated build and hardware combination, and neither is here --

* Stock PyTorch 2.13's CUDA path writes the FP4/FP8 scale product to ONE shared device allocation
  (``aten/src/ATen/cuda/CUDABlas.cpp``, ``detail/BLASConstants.cu``): two native calls in flight would
  corrupt each other's product, and a host lock cannot protect an asynchronous launch's buffer through
  completion (checklist line 219). The hazard is a 2.13-line fact: line 219's own citation puts the
  per-call-pointer fix in v2.14.0, while line 195 frames the upgrade as 2.13 -> 2.14.1 and line 220
  requires validated combinations -- the checklist tensions on the exact release, so the build gate
  (:func:`safe_nvfp4_execution_context`) takes the safe side and rejects everything below the
  VALIDATED build 2.14.1, with distinct wording: the hazard for the 2.13 line, the
  validated-combinations policy for 2.14.0. Every configuration this branch ships is rejected (torch
  2.13, and the Windows ARM64 pin at 2.14.0).
* Native FP4 arithmetic needs Blackwell (compute capability 10.0+); the machines this branch is
  validated on are sm_86.

So every forward on this branch takes the decode fallback, and the ``scaled_mm`` launch body is deferred
to M07, which upgrades to torch 2.14.1 and validates the combination on Blackwell hardware. The seam
below owns the dispatch and failure contracts regardless (checklist lines 144, 174-184, 226): a
recoverable launch failure releases its partial output and activation, logs once per device, and falls
back with the original input; out of memory, cancellation, corrupt input and fatal device faults
propagate -- an OOM is inconclusive evidence of device support, and the fallback would not fit either.

The gates are checked per forward, and every condition falls back rather than raising: a
mid-generation failure is far worse than losing the speedup. The order is config -> build gate ->
capability -> per-forward checks. It is NOT cost-optimal: the cached capability decision (~1 us warm)
is consulted before the cheap per-forward checks, where int8 checks capability last; the cost is
bounded (measured <= 0.08% of a ~1.5 ms forward) and M07 may profile a reorder or a last-key cache.
The capability decision is cached by (build, device, dtype, validated concurrency mode) -- the
components checklist line 220 lists -- and explained once per key. This module must not import
:mod:`invokeai.backend.quantization.nvfp4`: the dependency runs one way (nvfp4 imports nvfp4_matmul).
"""

import functools
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass

import torch

from invokeai.backend.util.logging import InvokeAILogger

logger = InvokeAILogger.get_logger(__name__)

_HALF_PRECISION = (torch.float16, torch.bfloat16)
# FP4 tensor cores: Blackwell and newer. Nothing is measured on this branch yet; on real hardware the
# build gate decides long before this is consulted.
_MIN_CAPABILITY = (10, 0)
# The torch release line whose scaled_mm path uses a per-call scale pointer: checklist line 219's own
# citation is v2.14.0 (CUDABlas.cpp#L1945), so the 2.13 shared-allocation hazard ends at the 2.14
# line. A prerelease reads as the release it precedes: 2.14.0rc2 is below it.
_HAZARD_FREE_TORCH = (2, 14, 0)
# The build gate: the VALIDATED native-NVFP4 combination. Checklist line 195 frames the upgrade as
# 2.13 -> 2.14.1 and line 220 requires validated combinations of build and execution mode; line 219's
# citation puts the per-call-pointer fix one release earlier (2.14.0). The two lines tension, so the
# gate takes the safe side -- reject 2.14.0, admit 2.14.1+ -- and M07 revisits with validated
# hardware. A dev build of 2.14.1 carries its release's fix and is admitted; 2.14.0rc2 is not.
_MIN_SAFE_TORCH = (2, 14, 1)
# The concurrency mode native compute is considered under. Until concurrency is qualified (checklist
# lines 221-222, M07), native compute is only considered for serial execution on a single device; the
# cache key carries the mode so a qualified mode can be decided separately without changing the cache
# shape.
_CONCURRENCY_MODE = "serial"

# Opt-in for the same reason as fp8 and int8 compute: an existing install would start producing
# different images at the same seed. Tests override it process-wide without a configured app.
_nvfp4_compute_override: bool | None = None


def set_nvfp4_compute_enabled(enabled: bool | None) -> None:
    """Override the configured setting process-wide. Pass ``None`` to revert to the config value."""
    global _nvfp4_compute_override
    _nvfp4_compute_override = enabled


def is_nvfp4_compute_enabled() -> bool:
    if _nvfp4_compute_override is not None:
        return _nvfp4_compute_override
    try:
        from invokeai.app.services.config.config_default import get_config

        return bool(get_config().nvfp4_compute)
    except Exception:
        # Backend code may run outside a configured app (scripts, tests). Default to the decode path.
        return False


_TORCH_RELEASE = re.compile(r"^(\d+)\.(\d+)(?:\.(\d+))?")


@functools.cache
def _torch_release(version: str) -> tuple[int, int, int] | None:
    """The ``(major, minor, patch)`` of ``version``, or None where it cannot be parsed.

    Only the leading components: a local build tag after ``+`` ("2.13.0+cu130") and prerelease markers
    ("2.14.0rc2", "2.14.1.dev20260601") do not move the release.
    """
    match = _TORCH_RELEASE.match(version)
    if match is None:
        return None
    major, minor, patch = match.groups()
    return int(major), int(minor), int(patch or 0)


def _build_gate_reason() -> str | None:
    """Why this process's torch build cannot launch native NVFP4 compute; None where it can.

    Two distinct rejections below the gate, because they are distinct facts:

    * release < 2.14.0: the HAZARD -- the build's scaled_mm path writes the FP4/FP8 scale product to
      one shared device allocation, so concurrent native calls would corrupt each other's product.
    * 2.14.0 <= release < 2.14.1: no hazard (the 2.14 line is per-call-pointer, line 219's v2.14.0
      citation), but below the VALIDATED combination (line 195 names 2.14.1; line 220 requires
      validation).

    An unparseable version is rejected too: fail-safe in the dangerous direction.

    The version is constant for the process's lifetime, so the parse behind it is cached.
    """
    release = _torch_release(torch.__version__)
    if release is None:
        return f"it cannot parse this torch build's version ({torch.__version__!r})"
    if release < _HAZARD_FREE_TORCH:
        return (
            f"its torch build ({torch.__version__}) writes the FP4/FP8 scale product to one shared device "
            "allocation; native compute needs the per-call-pointer build (torch 2.14.1+)"
        )
    if release < _MIN_SAFE_TORCH:
        return (
            f"its torch build ({torch.__version__}) is below the validated native NVFP4 combination; "
            "native compute needs torch 2.14.1 or newer"
        )
    return None


def safe_nvfp4_execution_context() -> bool:
    """Whether this process's torch build may launch native NVFP4 compute at all (checklist line 219).

    Stock torch 2.13's CUDA path writes the scale product to one shared device allocation, so unpatched
    2.13 defaults to decoded compute. The 2.14 line carries the per-call pointer (line 219's v2.14.0
    citation); the VALIDATED build is 2.14.1 (line 195; line 220 requires validated combinations), and
    the gate takes the safe side of the two lines' tension: 2.14.0 is rejected as unvalidated, not as
    hazardous. Enable native execution only in a tested process that guarantees one GPU and one stream
    for all uses of the buffer: until concurrency is qualified (M07), the build gate plus the
    serial-mode cache key carry that qualification. The gate is checked before the capability probe and
    again at every native call: the seam re-checks at call time, because a decision does not outlive
    the moment it is made.
    """
    return _build_gate_reason() is None


@dataclass(frozen=True)
class _CapabilityKey:
    """What selects a different native-capability decision: the build, device, dtype and validated
    concurrency mode of checklist line 220. The last two are constants on this branch; the key carries
    them so a qualified mode can be decided separately without changing the cache shape."""

    build: str
    device: torch.device
    dtype: torch.dtype
    concurrency_mode: str


_lock = threading.Lock()
# Per key: whether native compute may run there at all, decided once (and explained once in the log).
_capability: dict[_CapabilityKey, bool] = {}


def _capability_key(x: torch.Tensor) -> _CapabilityKey:
    return _CapabilityKey(build=torch.__version__, device=x.device, dtype=x.dtype, concurrency_mode=_CONCURRENCY_MODE)


def _unavailable_reason(key: _CapabilityKey) -> tuple[str, int] | None:
    """Why native compute cannot run under ``key``, and how loudly to say so; None where it can.

    The build gate comes first: it is checked before the device probe (checklist line 219).
    """
    if (reason := _build_gate_reason()) is not None:
        return reason, logging.INFO
    if key.device.type != "cuda" or torch.version.hip is not None:
        return "it runs on NVIDIA GPUs only", logging.INFO
    major, minor = torch.cuda.get_device_capability(key.device)
    if (major, minor) < _MIN_CAPABILITY:
        required = ".".join(map(str, _MIN_CAPABILITY))
        return f"it needs compute capability {required} or newer, this GPU has {major}.{minor}", logging.INFO
    return None


def _native_compute_available(key: _CapabilityKey) -> bool:
    available = _capability.get(key)
    if available is None:
        with _lock:
            available = _capability.get(key)
            if available is None:
                unavailable = _unavailable_reason(key)
                available = unavailable is None
                _capability[key] = available
                if unavailable is not None:
                    reason, level = unavailable
                    # The dtype is in the message because it is in the cache key (line 220): fp32 and
                    # bf16 on one device are two decisions, and two identical lines would read as a
                    # double fault (reviewer 2/3's M-2).
                    logger.log(
                        level,
                        f"nvfp4_compute is enabled, but not used for {key.dtype} on {key.device}: "
                        f"{reason}. nvfp4 layers there dequantize.",
                    )
    return available


def can_use_nvfp4_matmul(x: torch.Tensor, in_features: int) -> bool:
    """Whether a forward of ``x`` through an nvfp4-packed layer of this width may run on native NVFP4
    compute.

    Every condition falls back to the decode path rather than raising: a mid-generation failure is far
    worse than losing the speedup. Gates first -- the config, then the build gate and the device
    capability (decided once per key, the gate before the probe) -- then the per-forward checks
    mirroring :func:`invokeai.backend.quantization.int8_matmul.can_use_int8_matmul`, EXCEPT that int8
    checks capability LAST: the capability decision here precedes the cheap per-forward checks, which
    costs ~1 us on ineligible inputs (bounded; M07 may profile a reorder). Where the weight lives does
    not matter: a streamed one is copied to ``x``'s device by the fallback.
    """
    if not is_nvfp4_compute_enabled():
        return False
    if not _native_compute_available(_capability_key(x)):
        return False
    if x.dtype not in _HALF_PRECISION or x.numel() == 0:
        return False
    # A width mismatch is F.linear's to report; the native path would read past the weight.
    if x.shape[-1] != in_features or x.stride(-1) != 1:
        return False
    # No backward, and autocast would have changed the dtype the matmul computes in.
    if torch.is_grad_enabled() and x.requires_grad:
        return False
    if torch.is_autocast_enabled(x.device.type):
        return False
    return True


class _RecoverableLaunchFailure(Exception):
    """A native launch failed in a way the layer's decode fallback can finish.

    The seam releases the partial output and activation, logs once per device and runs ``fallback(x)``
    with the original input (checklist lines 174-177). Everything else -- out of memory, cancellation,
    corrupt input, fatal device faults -- propagates (line 226): an OOM is inconclusive evidence of
    device support, and the fallback would not fit either.
    """


def _launch_scaled_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """The native ``scaled_mm`` launch: pack the activation, check the scale product, launch, view the
    result in the input's shape.

    DEFERRED on this branch (the M05 scope decision; the tracker's M05 section is the record). The
    launch body lands with M07 -- the torch 2.14.1 upgrade plus a validated Blackwell combination --
    because a launch that cannot be verified here is unverifiable production code. Until then, every
    call that reaches this body -- only via a faked gate state in tests, since the build gate rejects
    every configuration this branch ships -- fails recoverably with a named reason, so the dispatch and
    failure contracts are exercised without an unverifiable production path.

    The M07 body will, per checklist lines 223-225: flatten compatible input to ``[M, K]``; pack the
    activation in Invoke's nibble order (the earlier value in the high nibble) with a validated
    positive finite input scale; check the FP32 product of both global scales before dispatch (a zero,
    subnormal or overflowing product releases the packed activations and decodes with the original
    input); and launch ``torch.nn.functional.scaled_mm`` with the two-level recipe, the tiled block
    scales and both global scales exactly once, keeping the transpose a temporary view. The bias is
    applied EXACTLY ONCE (line 187): the native path receives ``bias`` and must add it exactly once --
    the fallback already does; dropping it (or adding it twice, e.g. on top of a fallback that adds
    it) corrupts every nvfp4 layer that has one. Recoverable failures raise
    :class:`_RecoverableLaunchFailure`; everything else propagates.
    """
    raise _RecoverableLaunchFailure(
        "the native scaled_mm launch body is deferred until the torch 2.14.1 upgrade and validated "
        "Blackwell hardware (M07); native NVFP4 compute is UNVERIFIED on this build"
    )


_logged_recoverable_failures: set[torch.device] = set()


def _log_recoverable_failure_once(device: torch.device, reason: str) -> None:
    """Explain a recoverable native failure once per device (checklist line 226: log a recoverable
    capability failure once).

    The message describes what is true: the OUTPUTS dequantize, but native compute is still attempted
    on every later eligible forward -- the capability decision stays cached and only this log is
    suppressed. There is no retirement: checklist line 224 forbids caching input-dependent failures
    as device failures, and retirement is an M07 decision (recorded in the M05 handoff).
    """
    with _lock:
        if device in _logged_recoverable_failures:
            return
        _logged_recoverable_failures.add(device)
    logger.warning(
        f"nvfp4_compute failed on {device}: {reason}. nvfp4 outputs on this device dequantize; native "
        "compute is still attempted on later forwards (this warning is logged once per device). "
        "Set `nvfp4_compute: false` to stop the attempts."
    )


def nvfp4_native_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    fallback: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """``F.linear`` of ``x`` with a packed nvfp4 weight on native NVFP4 compute, or ``fallback(x)``
    where the launch failed recoverably.

    Call only where :func:`can_use_nvfp4_matmul` agreed; ``fallback`` computes the same layer on the
    decode path for any rows of ``x``. The safe execution context is re-checked here at call time
    (checklist line 219): a decision taken by :func:`can_use_nvfp4_matmul` does not outlive the moment
    it is made.

    On a recoverable failure the partial output and activation are released before the fallback runs,
    the failure is logged once per device, and ``fallback(x)`` runs with the original input. Out of
    memory, cancellation, corrupt input and fatal device faults propagate: they are not the layer's to
    absorb.
    """
    device = x.device
    reason = _build_gate_reason()
    if reason is not None:
        # The safe execution context (checklist line 219) is re-checked at call time, and its named
        # reason explains the fallback.
        _log_recoverable_failure_once(device, reason)
        return fallback(x)
    try:
        return _launch_scaled_mm(x, weight, weight_scale, weight_scale_2, bias)
    except _RecoverableLaunchFailure as failure:
        # Only the description leaves the except block: the exception's traceback would keep any
        # partial tensors the launch allocated alive through the fallback (int8_linear's lesson).
        reason = str(failure)
    # Out of the except block, and with every partial reference released, before the fallback runs.
    _log_recoverable_failure_once(device, reason)
    return fallback(x)
