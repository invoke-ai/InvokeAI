"""nvfp4 compute: native FP4 matmuls for nvfp4-packed linears, opt-in via ``nvfp4_compute``.

By default an :class:`~invokeai.backend.quantization.nvfp4.NVFP4Linear` decodes its packed weight to the
compute dtype on every forward and multiplies in bf16/fp16, dropping the temporary after that call. With
``nvfp4_compute`` on, an eligible forward instead packs its activation to FP4 and multiplies on the FP4
tensor cores (``torch.nn.functional.scaled_mm``): no dense weight is materialized per call.

That changes numerics, which is why it is opt-in. The project checklist ties native enablement to a
validated build and hardware combination, and the gates reject on both axes:

* Stock PyTorch 2.13's CUDA path writes the FP4/FP8 scale product to ONE shared device allocation
  (``aten/src/ATen/cuda/CUDABlas.cpp``, ``detail/BLASConstants.cu``): two native calls in flight would
  corrupt each other's product, and a host lock cannot protect an asynchronous launch's buffer through
  completion (checklist line 219). The hazard is a 2.13-line fact: line 219's own citation puts the
  per-call-pointer fix in v2.14.0, while line 195 frames the upgrade as 2.13 -> 2.14.1 and line 220
  requires validated combinations -- the checklist tensions on the exact release, so the build gate
  (:func:`safe_nvfp4_execution_context`) rejects builds below the VALIDATED 2.14.1 default, with
  distinct wording for the 2.13 hazard and the 2.14.0 validation gap. The exact measured Windows ARM64
  RTX Spark N1X build has a narrow 2.14.0+cu134 exception below.
* Native FP4 arithmetic needs Blackwell (compute capability 10.0+), one device at a time until
  concurrency is qualified, and bfloat16 in this phase -- and the static checks are only the
  beginning: the first eligible decision per key probes the device with one small real multiply,
  because a build's scaled_mm either agrees with the decode path or it does not, and only the device
  knows.

So the launch body is real -- packer, scale-product precheck, the ``scaled_mm`` two-level recipe --
but native compute runs only where every gate admits. Fused activation packing is separately enabled
for the measured Linux aarch64 GB10 profile (torch 2.14.1+cu130, Triton 3.8.0) and Windows ARM64 RTX
Spark N1X profile (torch 2.14.0+cu134, Triton runtime 3.8.0, triton-windows distribution
3.8.0.post29); other profiles keep the eager packer. The seam below owns the dispatch and failure
contracts regardless
(checklist lines 144, 174-184, 226): a recoverable launch failure
releases its partial output and activation, logs once per device, and falls back with the original
input; out of memory, cancellation, corrupt input and fatal device faults propagate -- an OOM is
inconclusive evidence of device support, and the fallback would not fit either.

The gates are checked per forward, and ineligible conditions fall back rather than raising: a
mid-generation failure is far worse than losing the speedup. The order is config -> build gate ->
capability -> per-forward checks. It is NOT cost-optimal: the cached capability decision (~1 us warm)
is consulted before the cheap per-forward checks, where int8 checks capability last; the cost is
bounded (measured <= 0.08% of a ~1.5 ms forward; M05/review-002, CPU, torch 2.13.0+cu130,
warm [1024, 2048] FP32) and M07 may profile a reorder or a last-key cache.
The capability decision is cached by (build, device, dtype, validated concurrency mode) -- the
components checklist line 220 lists -- and explained once per key. This module must not import
:mod:`invokeai.backend.quantization.nvfp4`: the dependency runs one way (nvfp4 imports nvfp4_matmul).
"""

import errno
import functools
import importlib
import logging
import platform
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from importlib import metadata
from types import ModuleType

import torch

from invokeai.backend.quantization.block_scale_tiles import TILE_ROWS, block_scale_grid
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.oom import is_oom_error
from invokeai.backend.util.triton_kernels import (
    TRITON_REQUIREMENT,
    FailureOutcome,
    TritonKernelHealth,
    is_missing_triton,
)
from invokeai.backend.util.weight_transfer import copy_weight_to_device

logger = InvokeAILogger.get_logger(__name__)

_HALF_PRECISION = (torch.float16, torch.bfloat16)
# FP4 tensor cores: Blackwell and newer. A static gate; the probe behind it measures what the
# static checks cannot.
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


def _is_windows_n1x_build() -> bool:
    return (
        torch.__version__ == "2.14.0+cu134"
        and torch.version.cuda == "13.4"
        and torch.version.hip is None
        and platform.system() == "Windows"
        and platform.machine() in {"ARM64", "aarch64"}
    )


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
    # Separately measured RTX Spark N1X stack. This exception is intentionally exact and does not
    # change the release floor for any other platform or build.
    if _is_windows_n1x_build():
        return None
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


def _is_oom_exception(exc: Exception) -> bool:
    return isinstance(exc, MemoryError) or (isinstance(exc, RuntimeError) and is_oom_error(exc))


def _unavailable_reason(key: _CapabilityKey) -> tuple[str, int] | None:
    """Why native compute cannot run under ``key``, and how loudly to say so; None where it can.

    The order (checklist lines 219-222): the build gate, the device family, the qualified dtype, the
    compute capability, the process shape -- then, for what passes every static check, the probe:
    one small real multiply that qualifies THIS build's arithmetic on THIS device (fp8's
    ``_probe_fp8_matmul`` precedent: asking the device is the only reliable test). The probe
    decision is device-class -- cached per key and explained once. OOMs propagate without caching,
    since they say nothing about device support; other hardware-read failures conservatively disable
    native compute for this key.
    """
    if (reason := _build_gate_reason()) is not None:
        return reason, logging.INFO
    if key.device.type != "cuda" or torch.version.hip is not None:
        return "it runs on NVIDIA GPUs only", logging.INFO
    if key.dtype is not torch.bfloat16:
        return "native NVFP4 compute is qualified for bfloat16 only in this phase", logging.INFO
    try:
        major, minor = torch.cuda.get_device_capability(key.device)
    except Exception as exc:
        if _is_oom_exception(exc):
            raise
        return f"the compute capability of {key.device} could not be read", logging.INFO
    if (major, minor) < _MIN_CAPABILITY:
        required = ".".join(map(str, _MIN_CAPABILITY))
        return f"it needs compute capability {required} or newer, this GPU has {major}.{minor}", logging.INFO
    if _is_windows_n1x_build():
        if (major, minor) != (12, 1):
            return "Windows native NVFP4 compute is qualified only for the RTX Spark N1X stack", logging.INFO
        try:
            name = torch.cuda.get_device_properties(key.device).name
        except Exception as exc:
            if _is_oom_exception(exc):
                raise
            return "the CUDA device name could not be read", logging.INFO
        if name != "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)":
            return f"Windows native NVFP4 compute is not qualified for {name}", logging.INFO
    try:
        devices = torch.cuda.device_count()
    except Exception as exc:
        if _is_oom_exception(exc):
            raise
        return "the number of CUDA devices could not be read", logging.INFO
    if devices > 1:
        return (
            "a multi-device process is not qualified for native NVFP4 compute until concurrency is "
            f"qualified (M07); this process sees {devices} CUDA devices"
        ), logging.INFO
    try:
        _probe_native_compute(key)
    except Exception as exc:
        if _is_oom_exception(exc):
            raise
        return f"the qualification probe failed: {exc}", logging.WARNING
    return None


# The probe's problem: the weight encoder's minimum shape and a 129-row activation -- small enough
# to run once per key mid-generation, large enough to exercise the real
# packing, the kernel's operand views and the decode comparison.
_PROBE_ROWS, _PROBE_COLS = 128, 64
_PROBE_ACT_ROWS = 129
# The relative L2 the probe's result must stay within of the independently decoded product.
_PROBE_TOLERANCE = 0.01


def _probe_native_compute(key: _CapabilityKey) -> None:
    """Qualify THIS build's native NVFP4 arithmetic on key.device with one small real multiply.

    A [128, 64] dense weight -- the encoder's minimum shape -- goes through the REAL weight encoder;
    a [129, 64] activation packs and launches through the REAL packer and launch body, crossing both
    the 16-row data and 128-row scale-grid boundaries; the result is
    checked against the product with the weight independently decoded (the lazy nvfp4 decoder):
    shape, finiteness, and relative L2 below :data:`_PROBE_TOLERANCE`.

    Synthetic E2M1 values and power-of-two block scaling exercise distinct scale bytes and globals
    while keeping the inputs exactly representable. This pins operand views, nibble order, scale
    placement and accumulation without depending on quantizer rounding. No bias and no static scale:
    the probe qualifies the
    arithmetic; the surrounding contracts are pinned by the tests. Deterministic data: no RNG state
    is touched.

    Returns None where the device qualifies; raises with a named reason otherwise. Non-OOM probe
    failures are cached as unavailable; OOM is propagated and leaves the decision un-cached.
    """
    from invokeai.backend.quantization.nvfp4 import (
        _e2m1_positive_values_on,
        dequantize_nvfp4_weight,
        quantize_dense_to_nvfp4,
    )

    device, dtype = key.device, key.dtype
    levels = _e2m1_positive_values_on(device)

    def synthetic(rows: int, factor: float = 1.0) -> torch.Tensor:
        """Exactly representable E2M1 levels with power-of-two scale changes between blocks."""
        index = torch.arange(rows * _PROBE_COLS, device=device).reshape(rows, _PROBE_COLS)
        block_scale = torch.tensor([0.25, 0.5, 1.0], device=device)[(index // 16) % 3]
        return levels[index % 8] * block_scale * factor * torch.where((index // 8) % 2 == 0, 1.0, -1.0)

    weight = synthetic(_PROBE_ROWS, factor=0.5)
    activation = synthetic(_PROBE_ACT_ROWS).to(dtype)
    payload = quantize_dense_to_nvfp4(weight, "nvfp4-probe")
    result = _launch_scaled_mm(
        activation,
        payload.weight,
        payload.weight_scale,
        payload.weight_scale_2,
        None,
        use_fused_activation=False,
    )
    decoded = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, torch.float32)
    expected = activation.float() @ decoded.t()
    actual = result.float()
    if actual.shape != expected.shape:
        raise RuntimeError(f"the probe result has shape {tuple(actual.shape)}, expected {tuple(expected.shape)}")
    if not torch.isfinite(actual).all():
        raise RuntimeError("the probe result is not finite")
    relative = (actual - expected).norm() / expected.norm()
    if not torch.isfinite(relative) or relative >= _PROBE_TOLERANCE:
        raise RuntimeError(f"the probe result deviates from the decoded product (relative L2 {relative})")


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


# torch's scaled_mm requires every GEMM dimension to be a multiple of 16 (fp8_scaled.py's _MM_ALIGNMENT
# states the same fact for fp8); the activation's data rows pad to it, and the launch crops the
# padding off the result.
_GEMM_ROW_ALIGNMENT = 16
_FUSED_KERNELS_MODULE = "invokeai.backend.quantization.nvfp4_matmul_kernels"
_MAX_FUSED_VARIANTS = 128
_FUSED_VALIDATION_ROWS = 256
_LockType = type(threading.Lock())

# Fused packing has independent health from scaled_mm. Production remains on the eager reference until a
# benchmark has qualified the exact build and device. The variant registry is capped because exact M is
# part of its validation key.
_fused_pack_health = TritonKernelHealth()
_fused_variant_locks: dict[tuple, _LockType] = {}
_fused_variant_locks_guard = threading.Lock()
_fused_missing_logged: set[torch.device] = set()


def _check_global_scale_pair(activation_scale: torch.Tensor, weight_scale_2: torch.Tensor) -> None:
    """Propagate invalid factors and recoverably refuse a valid pair its FP4 multiply cannot carry.

    Each individual scale must be positive and finite or a named ValueError propagates. A zero,
    subnormal or overflowing product of valid factors fails recoverably -- the seam releases the
    partials, logs once and decodes with the original input. The verdict is input-dependent (the
    dynamic global is derived from the activation), so nothing here is cached as a device failure:
    every later eligible forward attempts native again.
    """
    activation_scale = activation_scale.float()
    weight_scale_2 = weight_scale_2.float()
    product = activation_scale * weight_scale_2
    invalid_activation = ~torch.isfinite(activation_scale) | (activation_scale <= 0)
    invalid_weight = ~torch.isfinite(weight_scale_2) | (weight_scale_2 <= 0)
    unsafe_product = ~torch.isfinite(product) | (product.abs() < torch.finfo(torch.float32).tiny)
    unsafe = (invalid_activation | invalid_weight | unsafe_product).item()
    if not unsafe:
        return
    if invalid_activation.item():
        raise ValueError("nvfp4 activation global scale must be positive and finite")
    if invalid_weight.item():
        raise ValueError("nvfp4 weight_scale_2 global scale must be positive and finite")
    raise _RecoverableLaunchFailure("the valid global scales have a zero, subnormal or overflowing FP32 product")


def _pack_activation(
    x: torch.Tensor, input_scale: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack activations for the native launch: ``(packed bytes, tiled scale grid, global scale)``.

    ``x`` is ``[M, K]`` on the execution device in any accepted dtype; ``K`` a multiple of 64 is
    guaranteed by layer eligibility (the weight's own scale grid divides only whole tiles). The
    numbers follow the checklist's runnable reference (``encode_nv``) in FP32 on the input's device:
    per-16-block peaks; a global scale derived from the whole input's peak (``max(amax / 2688, fp32
    tiny)``) or -- where the layer carries a validated static ``input_scale`` -- that scale in its
    place, the per-block scales still rounding ``peak / (6 g)`` to E4M3FN bytes 1..126 either way;
    E2M1 codes nearest-even with the sign in bit 3; the earlier of each element pair in the HIGH
    nibble, the order Invoke's stored weights use (line 229). The tables and the rounding rule are
    the weight encoder's, lazy-imported: this module must not import nvfp4 at module level (M05's
    one-way rule), and the seam is only reached from nvfp4's forward path.

    ``M`` is arbitrary: the scale grid pads to whole 128-row tiles (zero bytes -- ``block_scale_grid``
    refuses unaligned grids) and the data rows pad to :data:`_GEMM_ROW_ALIGNMENT` zero rows, so the
    packed rows the kernel sees are ``ceil(M / 16) * 16`` and the grid rows ``ceil(M / 128) * 128``.
    The caller crops the result's data padding and restores the input's leading dimensions. The input
    is read, never written.
    """
    # Lazy: the one-way dependency rule (see the docstring). The seam runs only from nvfp4's path,
    # so nvfp4 is loaded by the time this import resolves.
    from invokeai.backend.quantization.nvfp4 import (
        NVFP4_BLOCK_SIZE,
        _e2m1_positive_values_on,
        _e4m3_values_on,
        _nearest_level_index,
        _nvfp4_global_scale,
    )

    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        values = x.float()
        rows, cols = values.shape
        blocks = values.reshape(rows, cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
        peak = blocks.abs().amax(-1)
        if input_scale is not None and not torch.isfinite(peak).all().item():
            raise ValueError("nvfp4 activation values must be finite when using a static input_scale")
        e4 = _e4m3_values_on(x.device).flatten()[:127]  # The positive finite E4M3FN values by byte; byte 127 is NaN.
        if input_scale is None:
            g = _nvfp4_global_scale(peak.max(), e4)
        else:
            g = input_scale
        e2 = _e2m1_positive_values_on(x.device)
        scale_code = _nearest_level_index(peak / (6.0 * g), e4).clip(1, 126)
        effective = g * e4[scale_code.long()].unsqueeze(-1)
        norm = torch.clamp(blocks / effective, -6.0, 6.0)
        code = _nearest_level_index(norm.abs(), e2) | (torch.signbit(norm).to(torch.uint8) << 3)
        code = code.reshape(rows, cols)
        # The grid's padding rows are zero bytes; the data rows' padding packs to zero codes (a zero
        # block's scale code floors at 1, so only the grid padding -- past the data -- is byte 0).
        grid_rows = -(-rows // TILE_ROWS) * TILE_ROWS
        if grid_rows != rows:
            scale_code = torch.nn.functional.pad(scale_code, (0, 0, 0, grid_rows - rows))
        grid = block_scale_grid(scale_code)
        data_rows = -(-rows // _GEMM_ROW_ALIGNMENT) * _GEMM_ROW_ALIGNMENT
        if data_rows != rows:
            code = torch.nn.functional.pad(code, (0, 0, 0, data_rows - rows))
        packed = (code[:, ::2] << 4) | code[:, 1::2]
    return packed, grid, g


@functools.cache
def _load_fused_activation_kernels() -> ModuleType | str:
    """Load the optional Triton module without making it an import-time dependency."""
    try:
        kernels = importlib.import_module(_FUSED_KERNELS_MODULE)
    except ModuleNotFoundError as exc:
        if is_missing_triton(exc):
            return f"it needs {TRITON_REQUIREMENT}"
        raise
    if not callable(getattr(kernels, "fused_activation", None)):
        return "its Triton module does not provide fused_activation"
    return kernels


def _fused_activation_supported(x: torch.Tensor) -> bool:
    """Static input contract implemented by the fused candidate."""
    return (
        x.device.type == "cuda"
        and torch.version.hip is None
        and x.dtype in _HALF_PRECISION
        and x.dim() == 2
        and x.is_contiguous()
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[1] % 64 == 0
    )


@functools.cache
def _fused_device_qualified(device_index: int) -> bool:
    linux_gb10 = torch.__version__ == "2.14.1+cu130" and torch.version.cuda == "13.0"
    windows_n1x = _is_windows_n1x_build()
    if not linux_gb10 and not windows_n1x:
        return False
    linux_gb10 = linux_gb10 and platform.system() == "Linux" and platform.machine() == "aarch64"
    if not (linux_gb10 or windows_n1x) or torch.version.hip is not None:
        return False
    properties = torch.cuda.get_device_properties(device_index)
    try:
        triton = importlib.import_module("triton")
    except ModuleNotFoundError as exc:
        if is_missing_triton(exc):
            return False
        raise
    triton_version = str(getattr(triton, "__version__", ""))
    if windows_n1x:
        try:
            triton_windows_version = metadata.version("triton-windows")
        except metadata.PackageNotFoundError:
            return False
        if triton_version != "3.8.0" or triton_windows_version != "3.8.0.post29":
            return False
    elif triton_version != "3.8.0":
        return False
    return properties.name == (
        "NVIDIA GB10" if linux_gb10 else "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)"
    ) and (properties.major, properties.minor) == (12, 1)


def _fused_activation_qualified(x: torch.Tensor) -> bool:
    """Whether this exact fused packer/build/device has benchmark evidence to be enabled."""
    if x.dtype is not torch.bfloat16 or x.device.type != "cuda" or torch.version.hip is not None:
        return False
    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    return _fused_device_qualified(index)


def _fused_variant_key(x: torch.Tensor, input_scale: torch.Tensor | None) -> tuple:
    return (
        torch.__version__,
        torch.version.cuda,
        x.device,
        x.dtype,
        x.shape[0],
        x.shape[1],
        x.stride(),
        x.data_ptr() % 16,
        None if input_scale is None else input_scale.data_ptr() % 16 == 0,
    )


def _fused_variant_lock(key: tuple) -> _LockType | None:
    with _fused_variant_locks_guard:
        lock = _fused_variant_locks.get(key)
        if lock is None and len(_fused_variant_locks) < _MAX_FUSED_VARIANTS:
            lock = _fused_variant_locks[key] = threading.Lock()
        return lock


def _fused_scale_rows(grid: torch.Tensor, logical_rows: torch.Tensor) -> torch.Tensor:
    """Read selected logical rows from a swizzled block-scale grid without unblocking the whole grid."""
    blocks = grid.shape[1]
    block = torch.arange(blocks, device=grid.device)
    stored_rows = (
        (logical_rows[:, None] // TILE_ROWS) * (blocks // 4 * TILE_ROWS)
        + (block[None, :] // 4) * TILE_ROWS
        + (logical_rows[:, None] % 32) * 4
        + (logical_rows[:, None] % TILE_ROWS) // 32
    )
    return grid.reshape(-1, 4)[stored_rows, block[None, :] % 4]


class _FusedPackingMismatch(RuntimeError):
    """A fused result failed its byte-exact eager comparison."""


def _validate_fused_activation(
    x: torch.Tensor,
    packed: torch.Tensor,
    grid: torch.Tensor,
    g: torch.Tensor,
    input_scale: torch.Tensor | None,
) -> None:
    """Compare selected real rows to bounded eager references using the complete-input global scale."""
    from invokeai.backend.quantization.block_scale_tiles import unblock_scale_grid
    from invokeai.backend.quantization.nvfp4 import _e4m3_values_on, _nvfp4_global_scale

    rows, cols = x.shape
    scale_rows = -(-rows // TILE_ROWS) * TILE_ROWS
    data_rows = -(-rows // _GEMM_ROW_ALIGNMENT) * _GEMM_ROW_ALIGNMENT
    if packed.device != x.device or packed.dtype is not torch.uint8 or tuple(packed.shape) != (data_rows, cols // 2):
        raise _FusedPackingMismatch("fused activation packer returned an invalid packed-data shape or dtype")
    if grid.device != x.device or grid.dtype is not torch.uint8 or tuple(grid.shape) != (scale_rows, cols // 16):
        raise _FusedPackingMismatch("fused activation packer returned an invalid scale-grid shape or dtype")
    if g.dtype is not torch.float32 or g.numel() != 1 or g.device != x.device:
        raise _FusedPackingMismatch("fused activation packer returned an invalid global scale")

    with torch.no_grad(), torch.autocast(device_type=x.device.type, enabled=False):
        maximum = x.amax().float()
        minimum = x.amin().float()
        if not (torch.isfinite(maximum) & torch.isfinite(minimum)).item():
            message = (
                "nvfp4 activation values must be finite when using a static input_scale"
                if input_scale is not None
                else "nvfp4 activation values must be finite"
            )
            raise ValueError(message)
        if input_scale is None:
            peak = torch.maximum(maximum.abs(), minimum.abs())
            expected_g = _nvfp4_global_scale(peak, _e4m3_values_on(x.device).flatten()[:127])
        else:
            expected_g = input_scale.float().reshape(1)
        if not torch.equal(g.float().reshape(1), expected_g.reshape(1)):
            raise _FusedPackingMismatch("fused activation packer used a global scale different from the complete input")

        selected_rows = sorted(
            {0, *range(max(0, rows - _FUSED_VALIDATION_ROWS), rows), *(r for r in (127, 128, 255, 256) if r < rows)}
        )
        row_index = torch.tensor(selected_rows, dtype=torch.long, device=x.device)
        sampled = x.index_select(0, row_index)
        expected_packed, expected_grid, _ = _pack_activation(sampled, expected_g)
        if not torch.equal(packed.index_select(0, row_index), expected_packed[: len(selected_rows)]):
            raise _FusedPackingMismatch("fused activation packer produced incorrect E2M1 bytes on validated rows")

        actual_scales = _fused_scale_rows(grid, row_index)
        expected_scales = unblock_scale_grid(expected_grid)[: len(selected_rows)]
        if not torch.equal(actual_scales, expected_scales):
            raise _FusedPackingMismatch("fused activation packer produced incorrect E4M3 scales on validated rows")
        if data_rows > rows and packed[rows:].any().item():
            raise _FusedPackingMismatch("fused activation packer did not zero padded data rows")
        if scale_rows > rows:
            padding_rows = torch.arange(rows, scale_rows, dtype=torch.long, device=x.device)
            if _fused_scale_rows(grid, padding_rows).any().item():
                raise _FusedPackingMismatch("fused activation packer did not zero padded scale rows")


def _is_triton_cache_error(error: OSError) -> bool:
    """Recognize cache-write conflicts without treating unrelated filesystem failures as recoverable."""
    if _is_fused_resource_or_cancel_error(error):
        return False
    message = str(error).lower()
    if any(marker in message for marker in ("triton cache", "triton_cache", "/.triton/cache", "\\.triton\\cache")):
        return True
    traceback = error.__traceback__
    while traceback is not None:
        module = traceback.tb_frame.f_globals.get("__name__", "")
        if module.startswith(("triton.runtime.cache", "triton.compiler.cache")):
            return True
        traceback = traceback.tb_next
    return False


def _is_fused_resource_or_cancel_error(error: OSError) -> bool:
    errnos = {errno.ENOMEM, errno.EINTR}
    if (cancelled := getattr(errno, "ECANCELED", None)) is not None:
        errnos.add(cancelled)
    return error.errno in errnos


def _is_recoverable_fused_error(error: Exception) -> bool:
    if isinstance(error, _FusedPackingMismatch):
        return True
    if isinstance(error, RuntimeError):
        message = str(error).lower()
        return "triton error [cuda]: invalid argument" in message
    return False


def _log_fused_unavailable_once(device: torch.device, reason: str) -> None:
    with _lock:
        if device in _fused_missing_logged:
            return
        _fused_missing_logged.add(device)
    logger.info(f"nvfp4 fused activation packing is unavailable on {device}: {reason}. Using eager packing.")


def _pack_activation_optional_fused(
    x: torch.Tensor, input_scale: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the benchmark-qualified Triton candidate, validating each bounded variant on first use."""
    if (
        not _fused_activation_supported(x)
        or x.is_neg()
        or (input_scale is not None and input_scale.is_neg())
        or not _fused_activation_qualified(x)
        or _fused_pack_health.is_retired(x.device)
    ):
        return _pack_activation(x, input_scale)

    kernels = _load_fused_activation_kernels()
    if isinstance(kernels, str):
        _log_fused_unavailable_once(x.device, kernels)
        return _pack_activation(x, input_scale)

    key = _fused_variant_key(x, input_scale)
    if _fused_pack_health.is_validated(key) and not _fused_pack_health.is_retired(x.device):
        return _run_fused_activation(kernels, x, input_scale, key, validate=False)
    lock = _fused_variant_lock(key)
    if lock is None:
        return _pack_activation(x, input_scale)

    with lock:
        if _fused_pack_health.is_retired(x.device):
            return _pack_activation(x, input_scale)
        if _fused_pack_health.is_validated(key):
            return _run_fused_activation(kernels, x, input_scale, key, validate=False)
        return _run_fused_activation(kernels, x, input_scale, key, validate=True)


def _run_fused_activation(
    kernels: ModuleType,
    x: torch.Tensor,
    input_scale: torch.Tensor | None,
    key: tuple,
    *,
    validate: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch one packer call, classify only known failures, and release partials before eager retry."""
    packed = grid = g = None
    failure: str | None = None
    outcome: FailureOutcome | None = None
    try:
        packed, grid, g = kernels.fused_activation(x, input_scale)
        if validate:
            _validate_fused_activation(x, packed, grid, g, input_scale)
    except Exception as exc:
        if _is_oom_exception(exc) or (isinstance(exc, OSError) and _is_fused_resource_or_cancel_error(exc)):
            raise
        if isinstance(exc, OSError) and _is_triton_cache_error(exc):
            outcome = _fused_pack_health.record_failure(x.device, exc)
        elif isinstance(exc, RuntimeError) and _is_recoverable_fused_error(exc):
            outcome = _fused_pack_health.record_failure(x.device, exc)
        else:
            raise
        failure = str(exc)
        del exc
    if failure is not None:
        del packed, grid, g
        if outcome is FailureOutcome.RETIRED:
            logger.warning(
                f"nvfp4 fused activation packing failed on {x.device} ({failure}); fused packing is disabled "
                "for this device until restart. Using the eager packer."
            )
        return _pack_activation(x, input_scale)

    assert packed is not None and grid is not None and g is not None
    if _fused_pack_health.is_retired(x.device):
        del packed, grid, g
        return _pack_activation(x, input_scale)
    _fused_pack_health.record_success(x.device)
    if validate:
        _fused_pack_health.mark_validated(key)
    if _fused_pack_health.first_use(x.device):
        logger.info(f"nvfp4 fused activation packing is active on {x.device}.")
    return packed, grid, g


def _launch_scaled_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    input_scale: torch.Tensor | None = None,
    use_fused_activation: bool = True,
) -> torch.Tensor:
    """The native ``scaled_mm`` launch (checklist lines 223-225): pack, check, launch, crop.

    The input is flattened to ``[M, K]``; the weight's buffers are streamed to the input's device
    when they live elsewhere -- the decode path's precedent, one transient copy per call, never a
    second resident copy. The activation packs per :func:`_pack_activation` (Invoke's nibble order,
    the derived or the layer's static global scale). Then the two global scales and their FP32
    product are checked (:func:`_check_global_scale_pair`): a static pair is checked BEFORE the
    packer runs -- the scalars are known, and the activation's amax reduction is wasted on a doomed
    forward -- while a dynamic pair is checked after packing, where the packer's reduction IS the
    derivation (checklist line 224).

    ``torch.nn.functional.scaled_mm`` is launched with the two-level recipe: each operand's scale
    list is its tiled block grid (E4M3FN, cuBLAS's 32x4x4 swizzle) and one FP32 global scalar, the
    recipes ``[BlockWise1x16, TensorWise]``; the weight goes in as its packed ``[N, K/2]`` buffer
    transposed -- a temporary VIEW, never a second copy. The bias reaches the kernel's own
    ``bias`` argument EXACTLY ONCE (line 187): the body adds nothing on top, and the fallback (the
    decode path) adds it there instead -- dropping it, or adding it twice, corrupts every nvfp4
    layer that has one. The result's row padding is cropped and the input's leading dimensions
    restored. A recoverable failure raises :class:`_RecoverableLaunchFailure`; everything else
    propagates.
    """
    # Streaming: the decode path's precedent (NVFP4Linear._dequantized_weight, DequantizingLinear.forward).
    weight = copy_weight_to_device(weight, x.device)
    weight_scale = copy_weight_to_device(weight_scale, x.device)
    weight_scale_2 = copy_weight_to_device(weight_scale_2, x.device)
    if bias is not None:
        bias = copy_weight_to_device(bias, x.device, dtype=x.dtype)
    if input_scale is not None:
        input_scale = copy_weight_to_device(input_scale, x.device)

    leading = x.shape[:-1]
    rows = x.numel() // x.shape[-1]
    x = x.reshape(rows, x.shape[-1])

    if input_scale is not None:
        _check_global_scale_pair(input_scale, weight_scale_2)
    pack_activation = _pack_activation_optional_fused if use_fused_activation else _pack_activation
    packed, grid, g = pack_activation(x, input_scale)
    if input_scale is None:
        _check_global_scale_pair(g, weight_scale_2)

    # Lazy: only require this surface once the launch has passed every input-specific guard.
    from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

    result = scaled_mm(
        packed.view(torch.float4_e2m1fn_x2),
        weight.view(torch.float4_e2m1fn_x2).t(),
        [grid.view(torch.float8_e4m3fn), g.reshape(1)],
        [ScalingType.BlockWise1x16, ScalingType.TensorWise],
        [weight_scale.view(torch.float8_e4m3fn), weight_scale_2.float().reshape(1)],
        [ScalingType.BlockWise1x16, ScalingType.TensorWise],
        swizzle_a=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
        swizzle_b=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
        bias=bias,
        output_dtype=x.dtype,
    )
    return result[:rows].reshape(*leading, weight.shape[0])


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
    input_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``F.linear`` of ``x`` with a packed nvfp4 weight on native NVFP4 compute, or ``fallback(x)``
    where the launch failed recoverably.

    Call only where :func:`can_use_nvfp4_matmul` agreed; ``fallback`` computes the same layer on the
    decode path for any rows of ``x``. ``input_scale`` is the layer's validated static activation
    scale (None: the packer derives one per forward); it travels to the launch body, which checks
    the static pair before the packer spends its reduction. The safe execution context is re-checked
    here at call time (checklist line 219): a decision taken by :func:`can_use_nvfp4_matmul` does not
    outlive the moment it is made.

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
        return _launch_scaled_mm(x, weight, weight_scale, weight_scale_2, bias, input_scale=input_scale)
    except _RecoverableLaunchFailure as failure:
        # Only the description leaves the except block: the exception's traceback would keep any
        # partial tensors the launch allocated alive through the fallback (int8_linear's lesson).
        reason = str(failure)
    # Out of the except block, and with every partial reference released, before the fallback runs.
    _log_recoverable_failure_once(device, reason)
    return fallback(x)
