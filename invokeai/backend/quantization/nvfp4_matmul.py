"""Opt-in native NVFP4 linears with packed streaming and bounded activation chunks.

Device qualification, kernel health, and independent first-use comparison have separate owners.
A forward borrows resident tensors or streams the same bytes, computes one activation scale, and
uses one packer for every chunk. Only a complete attempt can publish its output.
"""

from __future__ import annotations

import errno
import functools
import importlib
import os
import platform
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from importlib import metadata
from subprocess import CalledProcessError
from types import ModuleType
from typing import NamedTuple, TypeVar

import torch

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_health as health
from invokeai.backend.quantization import nvfp4_tuning as tuning
from invokeai.backend.quantization import nvfp4_validation as validation
from invokeai.backend.quantization.block_scale_tiles import TILE_ROWS, block_scale_grid
from invokeai.backend.quantization.nvfp4_capability import safe_nvfp4_execution_context as safe_nvfp4_execution_context
from invokeai.backend.quantization.nvfp4_workspace import nvfp4_chunk_rows, nvfp4_fused_reference_rows
from invokeai.backend.util.cast_to_device import cast_to_device
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.oom import is_oom_error
from invokeai.backend.util.triton_kernels import (
    TRITON_REQUIREMENT,
    FailureOutcome,
    TritonKernelHealth,
    is_missing_triton,
)

logger = InvokeAILogger.get_logger(__name__)

_NATIVE_DTYPES = (torch.bfloat16,)
_lock = threading.Lock()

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


def _qualified_context(x: torch.Tensor, in_features: int) -> caps._CapabilityKey | None:
    """Check the live switch, input, and qualified device without consulting weight residency."""
    if not is_nvfp4_compute_enabled():
        reason = "disabled"
    elif x.dtype not in _NATIVE_DTYPES:
        reason = "dtype"
    elif (
        x.layout != torch.strided
        or x.ndim == 0
        or not x.numel()
        or x.shape[-1] != in_features
        or in_features % 64
        or x.stride(-1) != 1
        or x.is_neg()
    ):
        reason = "input_layout"
    elif (torch.is_grad_enabled() and x.requires_grad) or torch.is_autocast_enabled(x.device.type):
        reason = "execution_mode"
    elif health.matmul_health.is_retired(x.device):
        reason = "retired"
    else:
        context = caps._capability_key(x)
        if caps._native_compute_available(context):
            return context
        reason = "unqualified"
    health.matmul_health.count_fallback(reason)
    return None


def can_use_nvfp4_matmul(x: torch.Tensor, in_features: int) -> bool:
    """Whether this input qualifies for a native launch in the current execution context."""
    return _qualified_context(x, in_features) is not None


class _RetryWithEager(Exception):
    """Discard all chunks, including previously successful ones, before retrying from row zero."""


class _ContextChanged(Exception):
    """The previously qualified execution mode no longer applies."""


class _UnsafeScaleProduct(Exception):
    """Individually valid factors cannot be multiplied safely in FP32 for this input."""


_Operands = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]


class _Projection(NamedTuple):
    x: torch.Tensor
    operands: tuple[_Operands, ...]
    context: caps._CapabilityKey
    input_scale: torch.Tensor | None = None


# torch's scaled_mm requires every GEMM dimension to be a multiple of 16 (fp8_scaled.py's _MM_ALIGNMENT
# states the same fact for fp8); the activation's data rows pad to it, and the launch crops the
# padding off the result.
_GEMM_ROW_ALIGNMENT = 16
_FUSED_KERNELS_MODULE = "invokeai.backend.quantization.nvfp4_matmul_kernels"
_FusedResult = TypeVar("_FusedResult")
_GroupGuardKey = tuple[torch.device, int] | tuple[torch.device, int, bool]
_GROUP_SCALE_MISMATCH = 1 << 4
_MAX_FUSED_VARIANTS = 128
_FUSED_VALIDATION_ROWS = 256

# Fused packing has independent health from scaled_mm. Production remains on the eager reference until a
# benchmark has qualified the exact build and device. The variant registry is capped because exact M is
# part of its validation key.
_fused_pack_health = TritonKernelHealth()
_fused_variant_locks: dict[tuple, threading.Event] = {}
_fused_variant_locks_guard = threading.Lock()
_fused_missing_logged: set[torch.device] = set()
_group_guard_health = TritonKernelHealth()

_TRITON_C_COMPILER_ERRORS = {
    "failed to find c compiler. please specify via cc environment variable or set triton.knobs.build.impl.",
    "no c compiler found",
    "no c compiler was found",
}
_TRITON_CXX_COMPILER_ERROR = (
    "failed to find c++ compiler. please specify via cxx environment variable or set triton.knobs.build.impl."
)
_TRITON_COMPILER_EXECUTABLES = {"cl", "tcc", "clang-cl", "gcc", "g++", "cc", "c++", "clang", "clang++"}


def _is_triton_compiler_executable(executable: str) -> bool:
    name = executable.lower().replace("\\", "/").rsplit("/", 1)[-1].removesuffix(".exe")
    return name in _TRITON_COMPILER_EXECUTABLES or executable in (os.getenv("CC"), os.getenv("CXX"))


def _triton_build_locals(error: Exception, function: str) -> dict[str, object]:
    traceback = error.__traceback__
    while traceback is not None:
        frame = traceback.tb_frame
        if frame.f_globals.get("__name__") == "triton.runtime.build" and frame.f_code.co_name == function:
            return frame.f_locals
        traceback = traceback.tb_next
    return {}


def _triton_compiler_failure(error: Exception) -> str | None:
    if type(error) is RuntimeError:
        message = str(error)
        lowered_message = message.lower()
        if lowered_message in _TRITON_C_COMPILER_ERRORS or lowered_message.startswith(
            ("no c compiler found.", "no c compiler was found.")
        ):
            return "the C compiler is unavailable"
        if lowered_message == _TRITON_CXX_COMPILER_ERROR:
            return "the C++ compiler is unavailable"
    if isinstance(error, OSError):
        if (
            isinstance(error, FileNotFoundError)
            and isinstance(error.filename, str)
            and _is_triton_compiler_executable(error.filename)
        ):
            return "the C or C++ compiler is unavailable"
        # CreateProcess can omit the filename for missing, inaccessible or invalid executables.
        if error.filename is None and getattr(error, "winerror", None) in (2, 3, 5, 87, 216):
            command = _triton_build_locals(error, "_build").get("cc_cmd")
            if isinstance(command, list) and command and command[0] in (os.getenv("CC"), os.getenv("CXX")):
                return "the C or C++ compiler is unavailable"
    if isinstance(error, CalledProcessError) and 0 < error.returncode < 0x80000000:
        # Both pinned Triton builds create a shared library. Signals and Windows NTSTATUS failures propagate.
        command = error.cmd
        if (
            isinstance(command, (list, tuple))
            and command
            and isinstance(command[0], str)
            and _is_triton_compiler_executable(command[0])
            and ("-shared" in command or "/LD" in command)
        ):
            return f"the C or C++ compiler exited with status {error.returncode}"
    return None


def _is_triton_cuda_utils_load_failure(error: Exception) -> bool:
    # CPython provides the failing extension's name and path even when a dependency is missing.
    if type(error) is not ImportError or error.name != "cuda_utils" or not error.path:
        return False
    build_locals = _triton_build_locals(error, "_load_module_from_path")
    return build_locals.get("name") == error.name and build_locals.get("path") == error.path


def _triton_import_failure(error: Exception) -> str | None:
    if isinstance(error, ModuleNotFoundError) and is_missing_triton(error):
        return f"it needs {TRITON_REQUIREMENT}"
    if compiler_failure := _triton_compiler_failure(error):
        return f"Triton could not load because {compiler_failure}"
    if _is_triton_cuda_utils_load_failure(error):
        return "Triton could not load its cuda_utils binary module"
    if isinstance(error, ImportError) and "triton" in str(error).lower():
        return "Triton could not be imported; install a working Triton build for this platform"
    if isinstance(error, OSError):
        message = f"{error} {error.filename or ''}".lower()
        if "triton" in message and any(
            marker in message for marker in ("dll", "shared object", "undefined symbol", "image not found")
        ):
            return "Triton could not load its binary module; install a working Triton build for this platform"
    return None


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
    raise _UnsafeScaleProduct("the valid global scales have a zero, subnormal or overflowing FP32 product")


def _check_scale_status(status: int) -> None:
    if status & 8:
        raise ValueError("nvfp4 activation values must be finite when using a static input_scale")
    if status & 1:
        raise ValueError("nvfp4 activation global scale must be positive and finite")
    if status & 2:
        raise ValueError("nvfp4 weight_scale_2 global scale must be positive and finite")
    if status & 4:
        raise _UnsafeScaleProduct("the valid global scales have a zero, subnormal or overflowing FP32 product")


def _pack_activation(
    x: torch.Tensor, input_scale: torch.Tensor | None, *, source_checked: bool = False
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack activations for the native launch: ``(packed bytes, tiled scale grid, global scale)``.

    ``x`` is ``[M, K]`` on the execution device in any accepted dtype; ``K`` a multiple of 64 is
    guaranteed by layer eligibility (the weight's own scale grid divides only whole tiles). The
    numbers follow the weight encoder's quantization rules in FP32 on the input's device:
    per-16-block peaks; a global scale derived from the whole input's peak (``max(amax / 2688, fp32
    tiny)``) or -- where the layer carries a validated static ``input_scale`` -- that scale in its
    place, the per-block scales still rounding ``peak / (6 g)`` to E4M3FN bytes 1..126 either way;
    E2M1 codes nearest-even with the sign in bit 3; the earlier of each element pair in the HIGH
    nibble, matching Invoke's stored weights. The tables and rounding rule are lazy-imported from
    the weight encoder so the dependency remains one-way: nvfp4 calls this module's forward path.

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
        if not source_checked and input_scale is not None and not torch.isfinite(peak).all().item():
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
    except (ImportError, OSError, RuntimeError, CalledProcessError) as exc:
        if reason := _triton_import_failure(exc):
            return reason
        raise
    if not callable(getattr(kernels, "fused_activation", None)) or not callable(
        getattr(kernels, "global_scale_and_check", None)
    ):
        return "its Triton module does not provide fused activation and scale checks"
    return kernels


def _fused_activation_supported(x: torch.Tensor) -> bool:
    """Static input contract implemented by the fused candidate."""
    return (
        x.device.type == "cuda"
        and torch.version.hip is None
        and x.dtype in _NATIVE_DTYPES
        and x.dim() == 2
        and x.is_contiguous()
        and x.shape[0] > 0
        and x.shape[1] > 0
        and x.shape[1] % 64 == 0
    )


@functools.cache
def _fused_device_qualified(device_index: int) -> bool | str:
    if not caps.safe_nvfp4_execution_context():
        return False
    identity, capability, driver = caps._device_identity(torch.device("cuda", device_index))
    if capability is None or caps._device_stack_refusal(identity[0], capability, driver) is not None:
        return False
    try:
        triton = importlib.import_module("triton")
    except (ImportError, OSError, RuntimeError, CalledProcessError) as exc:
        if reason := _triton_import_failure(exc):
            return reason
        raise
    triton_version = str(getattr(triton, "__version__", ""))
    if triton_version != "3.8.0":
        return "it needs Triton 3.8.0 for fused NVFP4 activation packing"
    if platform.system() == "Windows":
        try:
            triton_windows_version = metadata.version("triton-windows")
        except metadata.PackageNotFoundError:
            return "it needs triton-windows 3.8.0.post29 for fused NVFP4 activation packing"
        if triton_windows_version != "3.8.0.post29":
            return "it needs triton-windows 3.8.0.post29 for fused NVFP4 activation packing"
    return True


def _fused_activation_qualified(x: torch.Tensor) -> bool | str:
    """Whether this exact fused packer/build/device qualifies, or why it cannot be loaded."""
    if x.dtype is not torch.bfloat16 or x.device.type != "cuda" or torch.version.hip is not None:
        return False
    index = x.device.index if x.device.index is not None else torch.cuda.current_device()
    return _fused_device_qualified(index)


@contextmanager
def _fused_first_use(key: tuple) -> Iterator[bool]:
    with _variant_first_use(key, _fused_variant_locks, _fused_variant_locks_guard) as first:
        yield first


@contextmanager
def _variant_first_use(key: tuple, variants: dict[tuple, threading.Event], lock: threading.Lock) -> Iterator[bool]:
    """One owner per pending validation. Evict only completed variants, least recently used first."""
    while True:
        with lock:
            event = variants.get(key)
            if event is None:
                if len(variants) >= _MAX_FUSED_VARIANTS:
                    oldest = next((k for k, done in variants.items() if done.is_set()), None)
                    if oldest is None:
                        raise _RetryWithEager
                    del variants[oldest]
                event = variants[key] = threading.Event()
                first = True
                break
            if event.is_set():
                variants[key] = variants.pop(key)
                first = False
                break
        event.wait()

    if not first:
        yield False
        return
    success = False
    try:
        yield True
        success = True
    finally:
        with lock:
            if not success:
                del variants[key]
            event.set()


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
    expected_g: torch.Tensor,
) -> None:
    """Compare selected real rows to bounded eager references using the complete-input global scale."""
    from invokeai.backend.quantization.block_scale_tiles import unblock_scale_grid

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
        selected_rows = sorted(
            {0, *range(max(0, rows - _FUSED_VALIDATION_ROWS), rows), *(r for r in (127, 128, 255, 256) if r < rows)}
        )
        indices = torch.tensor(selected_rows, dtype=torch.long, device=x.device)
        # Compare on device so widening the activation does not add a host wait per sample tile.
        matches = g.reshape(()) == expected_g.reshape(())
        for tile in indices.split(nvfp4_fused_reference_rows(cols)):
            sampled = x.index_select(0, tile)
            expected_packed, expected_grid, _ = _pack_activation(sampled, expected_g, source_checked=True)
            matches &= (packed.index_select(0, tile) == expected_packed[: len(tile)]).all()
            matches &= (_fused_scale_rows(grid, tile) == unblock_scale_grid(expected_grid)[: len(tile)]).all()
            del sampled, expected_packed, expected_grid
        if data_rows > rows:
            matches &= packed[rows:].any() == 0
        if scale_rows > rows:
            matches &= unblock_scale_grid(grid[-TILE_ROWS:])[rows % TILE_ROWS :].any() == 0
        if not matches.item():
            raise _FusedPackingMismatch("fused activation bytes, scales or padding differ from eager packing")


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
        return message.strip() == "triton error [cuda]: invalid argument"
    return False


def _select_fused_kernels(x: torch.Tensor, input_scale: torch.Tensor | None) -> ModuleType | None:
    if (input_scale is not None and input_scale.is_neg()) or _fused_pack_health.is_retired(x.device):
        return None
    qualification = _fused_activation_qualified(x)
    if isinstance(qualification, str):
        _retire_fused_unavailable(x.device, qualification)
        return None
    if not qualification:
        return None
    kernels = _load_fused_activation_kernels()
    if isinstance(kernels, str):
        _retire_fused_unavailable(x.device, kernels)
        return None
    return kernels


def _record_group_guard_failure(health_key: _GroupGuardKey, error: Exception) -> None:
    if _group_guard_health.record_failure(health_key, error) is FailureOutcome.RETIRED:
        logger.warning(
            f"nvfp4 grouped scale guard failed for {health_key} ({error}); that grouped path is disabled "
            "until restart. Using individual projections."
        )


def _log_fused_unavailable_once(device: torch.device, reason: str) -> None:
    with _lock:
        if device in _fused_missing_logged:
            return
        _fused_missing_logged.add(device)
    logger.info(
        f"nvfp4 fused activation packing is unavailable on {device}: {reason}. "
        "Using eager packing; this may reduce throughput."
    )


def _retire_fused_unavailable(device: torch.device, reason: str) -> None:
    if _fused_pack_health.record_failure(device, RuntimeError(reason)) is FailureOutcome.RETIRED:
        _log_fused_unavailable_once(device, reason)


def _run_fused_kernel(
    device: torch.device,
    run: Callable[[], _FusedResult],
    *,
    group_guard_key: _GroupGuardKey | None = None,
) -> _FusedResult:
    """Retry only the same narrow Triton failures handled by the fused activation packer."""
    try:
        return run()
    except (ImportError, OSError, RuntimeError, CalledProcessError) as exc:
        if isinstance(exc, (OSError, RuntimeError)) and is_oom_error(exc):
            raise
        if compiler_failure := _triton_compiler_failure(exc):
            _retire_fused_unavailable(device, f"Triton could not compile because {compiler_failure}")
            raise _RetryWithEager from None
        if _is_triton_cuda_utils_load_failure(exc):
            _retire_fused_unavailable(device, "Triton could not load its cuda_utils binary module")
            raise _RetryWithEager from None
        if not ((isinstance(exc, OSError) and _is_triton_cache_error(exc)) or _is_recoverable_fused_error(exc)):
            raise
        if group_guard_key is None:
            _record_fused_failure(device, exc)
        else:
            _record_group_guard_failure(group_guard_key, exc)
        raise _RetryWithEager from None


def _pack_fused(
    kernels: ModuleType, x: torch.Tensor, g: torch.Tensor, context: caps._CapabilityKey, calibrated: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Serialize the byte comparison for a new variant and recheck health after waiting."""
    key = (context, calibrated, x.shape, x.stride(), x.data_ptr() % 16, g.data_ptr() % 16)
    if not _fused_activation_supported(x):
        raise _RetryWithEager
    with _fused_first_use(key) as validate:
        if _fused_pack_health.is_retired(x.device):
            raise _RetryWithEager
        if not caps.check_launch(context):
            raise _ContextChanged

        def pack_and_validate() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            packed, grid, actual_g = kernels.fused_activation(x, g, source_checked=True)
            if validate:
                _validate_fused_activation(x, packed, grid, actual_g, g)
            return packed, grid, actual_g

        packed, grid, _ = _run_fused_kernel(x.device, pack_and_validate)
        if _fused_pack_health.is_retired(x.device):
            raise _RetryWithEager
        return packed, grid


def _record_fused_failure(device: torch.device, error: Exception) -> None:
    if _fused_pack_health.record_failure(device, error) is FailureOutcome.RETIRED:
        logger.warning(
            f"nvfp4 fused activation packing failed on {device} ({error}); fused packing is disabled "
            "for this device until restart. Using the eager packer."
        )


def _scaled_mm(
    packed: torch.Tensor,
    grid: torch.Tensor,
    g: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Raw two-level recipe shared with the isolated qualification probe. Caller owns all guards."""
    recipe = caps._scaled_mm_v2_recipe()
    raw_scaled_mm = getattr(torch, "_scaled_mm_v2", None)
    if recipe is None or not callable(raw_scaled_mm):
        from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

        return scaled_mm(
            packed.view(torch.float4_e2m1fn_x2),
            weight.view(torch.float4_e2m1fn_x2).t(),
            [grid.view(torch.float8_e4m3fn), g.reshape(1)],
            [ScalingType.BlockWise1x16, ScalingType.TensorWise],
            [weight_scale.view(torch.float8_e4m3fn), weight_scale_2.float().reshape(1)],
            [ScalingType.BlockWise1x16, ScalingType.TensorWise],
            swizzle_a=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
            swizzle_b=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
            bias=bias,
            output_dtype=dtype,
        )

    scale_recipe, swizzle_recipe = recipe
    return raw_scaled_mm(
        packed.view(torch.float4_e2m1fn_x2),
        weight.view(torch.float4_e2m1fn_x2).t(),
        [grid.view(torch.float8_e4m3fn), g.reshape(1)],
        scale_recipe,
        swizzle_recipe,
        [weight_scale.view(torch.float8_e4m3fn), weight_scale_2.float().reshape(1)],
        scale_recipe,
        swizzle_recipe,
        bias,
        dtype,
        (),
        False,
    )


def _activation_rows(x: torch.Tensor, start: int, stop: int) -> torch.Tensor:
    """Read logical row-major rows, gathering only this chunk when leading dimensions cannot flatten."""
    if x.is_contiguous():
        return x.view(-1, x.shape[-1])[start:stop]
    if x.ndim == 2:
        return x[start:stop].contiguous()
    indices = torch.arange(start, stop, device=x.device)
    return x[torch.unravel_index(indices, x.shape[:-1])]


def _launch_scaled_mm(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    context: caps._CapabilityKey,
    input_scale: torch.Tensor | None,
    use_fused_activation: bool,
) -> torch.Tensor | None:
    """One attempt owns all streamed operands, validation scratch and provisional output."""
    from invokeai.backend.quantization.nvfp4 import _e4m3_values_on, _nvfp4_global_scale

    n, k = weight.shape[0], x.shape[-1]
    rows = x.numel() // k
    # Triton loads raw pointers and does not apply PyTorch's lazy negative-view bit.
    kernels = _select_fused_kernels(x, input_scale) if use_fused_activation and not weight_scale_2.is_neg() else None
    chunk_rows = nvfp4_chunk_rows(n, k, fused=True) if kernels is not None else 0
    if not chunk_rows:
        kernels = None
        chunk_rows = nvfp4_chunk_rows(n, k)
    if not chunk_rows:
        health.matmul_health.count_fallback("validation_workspace")
        return None
    shared_scale = input_scale is weight_scale_2
    # Transfer the original storage so the streamer's registration and lifetime tracking apply.
    weight_scale_2 = cast_to_device(weight_scale_2, x.device).float().reshape(())
    if input_scale is not None:
        input_scale = weight_scale_2 if shared_scale else cast_to_device(input_scale, x.device).float().reshape(())

    # aminmax can make a contiguous copy on strided inputs. Separate reductions leave x in place.
    minimum, maximum = torch.aminmax(x) if x.is_contiguous() else (x.amin(), x.amax())
    if kernels is not None:
        if _fused_pack_health.is_retired(x.device):
            raise _RetryWithEager
        if not caps.check_launch(context):
            raise _ContextChanged
        g, scale_status = _run_fused_kernel(
            x.device,
            lambda: kernels.global_scale_and_check(minimum, maximum, weight_scale_2, input_scale),
        )
        _check_scale_status(scale_status)
    elif input_scale is None:
        peak = torch.maximum(maximum.float().abs(), minimum.float().abs())
        g = _nvfp4_global_scale(peak, _e4m3_values_on(x.device).flatten()[:127])
        _check_global_scale_pair(g, weight_scale_2)
    else:
        if not (torch.isfinite(minimum) & torch.isfinite(maximum)).item():
            raise ValueError("nvfp4 activation values must be finite when using a static input_scale")
        g = input_scale
        _check_global_scale_pair(g, weight_scale_2)

    weight = cast_to_device(weight, x.device)
    weight_scale = cast_to_device(weight_scale, x.device).view(torch.uint8)
    if bias is not None:
        bias = cast_to_device(bias, x.device).to(dtype=x.dtype)

    def launch(packed: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        if not caps.check_launch(context):
            raise _ContextChanged
        if kernels is not None and _fused_pack_health.is_retired(x.device):
            raise _RetryWithEager
        return _scaled_mm(packed, grid, g, weight, weight_scale, weight_scale_2, bias, x.dtype)

    global_checked = False

    def validate(chunk: torch.Tensor, packed: torch.Tensor, grid: torch.Tensor, result: torch.Tensor) -> None:
        nonlocal global_checked
        try:
            if not global_checked:
                validation.validate_nvfp4_global_scale(x=x, g=g, input_scale=input_scale)
                global_checked = True
            validation.validate_nvfp4_result(
                x=chunk,
                packed=packed,
                grid=grid,
                g=g,
                weight=weight,
                weight_scale=weight_scale,
                weight_scale_2=weight_scale_2,
                bias=bias,
                result=result,
            )
        except validation.NVFP4PackingError as error:
            if kernels is None:
                raise
            _record_fused_failure(x.device, error)
            raise _RetryWithEager from None

    output = x.new_empty((rows, n)) if rows > chunk_rows else None
    for start in range(0, rows, chunk_rows):
        stop = min(start + chunk_rows, rows)
        chunk = _activation_rows(x, start, stop)
        if kernels is None:
            packed, grid, _ = _pack_activation(chunk, g, source_checked=True)
        else:
            packed, grid = _pack_fused(kernels, chunk, g, context, input_scale is not None)
        key = health.variant_key(
            context,
            original_input=x,
            x=chunk,
            packed=packed,
            grid=grid,
            g=g,
            weight=weight,
            weight_scale=weight_scale,
            weight_scale_2=weight_scale_2,
            bias=bias,
            calibrated=input_scale is not None,
            fused=kernels is not None,
        )
        result = health.matmul_health.run(
            key,
            launch=functools.partial(launch, packed, grid),
            validate=functools.partial(validate, chunk, packed, grid),
        )
        if result is None:
            return None
        if output is None:
            output = result[:rows]
        else:
            output[start:stop].copy_(result[: stop - start])
        del result, packed, grid, chunk
    if kernels is not None:
        _fused_pack_health.record_success(x.device)
        if _fused_pack_health.first_use(x.device):
            logger.info(f"nvfp4 fused activation packing is active on {x.device}.")
    assert output is not None
    return output.view(*x.shape[:-1], n)


_logged_recoverable_failures: set[torch.device] = set()


def nvfp4_native_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    fallback: Callable[[torch.Tensor], torch.Tensor],
    input_scale: torch.Tensor | None = None,
    module: torch.nn.Module | None = None,
) -> torch.Tensor:
    """Retry a failed fused attempt once with eager packing, then decode the original input.

    No attempt's buffers or exception traceback can be reachable from the next attempt or fallback.
    OOM, cancellation, bad inputs, unknown errors and fatal device faults propagate.
    """
    for use_fused in (True, False):
        context = _qualified_context(x, weight.shape[-1] * 2)
        if context is None:
            break
        projection = _Projection(x, ((weight, weight_scale, weight_scale_2, bias),), context, input_scale)
        try:
            if (
                use_fused
                and module is not None
                and tuning.has_triton_profiles("single")
                and not _force_reference.get()
                and not getattr(module, "_patches_and_weights", ())
            ):
                if (selected := _select_triton_stage(projection)) is not None:
                    deferred = _triton_strategy.run(selected, projection)
                    if isinstance(deferred, tuple):
                        return deferred[0]
                    context = _qualified_context(x, weight.shape[-1] * 2)
                    if context is None:
                        break
                    projection = _Projection(x, projection.operands, context, input_scale)
                elif not is_nvfp4_compute_enabled():
                    health.matmul_health.count_fallback("disabled")
                    break
            result = _reference_strategy.run(projection, use_fused_activation=use_fused)
        except _RetryWithEager:
            health.matmul_health.count_fallback("fused_packing")
            continue
        except _ContextChanged:
            health.matmul_health.count_fallback("execution_mode")
            break
        except _UnsafeScaleProduct as failure:
            health.matmul_health.count_fallback("input_range")
            with _lock:
                if x.device not in _logged_recoverable_failures:
                    _logged_recoverable_failures.add(x.device)
                    logger.warning(
                        f"nvfp4_compute failed on {x.device}: {failure}. Decoding this input. Native compute is "
                        "still attempted on later forwards. Set nvfp4_compute: false to disable it."
                    )
            break
        if isinstance(result, tuple):
            return result[0]
        break
    return fallback(x)


@functools.cache
def _projection_types() -> tuple[type[torch.nn.Module], type[torch.nn.Module]]:
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_dequantizing_linear import (
        CustomNVFP4Linear,
    )
    from invokeai.backend.quantization.nvfp4 import NVFP4Linear

    return NVFP4Linear, CustomNVFP4Linear


def _projection_group_layout(x: torch.Tensor, modules: tuple[torch.nn.Module, ...]) -> tuple[int, int] | None:
    """Return ``(n, k)`` only for the exact resident NVFP4 projection contract."""
    if not isinstance(modules, tuple) or len(modules) not in (1, 2, 3):
        return None
    if (
        x.device.type != "cuda"
        or torch.version.hip is not None
        or x.layout != torch.strided
        or x.dtype is not torch.bfloat16
        or x.ndim < 2
        or not x.numel()
        or x.is_neg()
        or not x.is_contiguous()
    ):
        return None

    projection_types = _projection_types()
    _, custom_linear = projection_types
    if any(type(module) not in projection_types for module in modules):
        return None
    if len({id(module) for module in modules}) != len(modules):
        return None

    k = x.shape[-1]
    n = modules[0].out_features
    if k % 64 or any(module.in_features != k or module.out_features != n for module in modules):
        return None

    module_api = torch.nn.modules.module
    if any(
        getattr(module_api, name, None)
        for name in (
            "_global_forward_hooks",
            "_global_forward_pre_hooks",
            "_global_backward_hooks",
            "_global_backward_pre_hooks",
        )
    ):
        return None

    for module in modules:
        if (
            "forward" in module.__dict__
            or any(
                getattr(module, name, None)
                for name in (
                    "_forward_hooks",
                    "_forward_pre_hooks",
                    "_backward_hooks",
                    "_backward_pre_hooks",
                )
            )
            or (type(module) is custom_linear and getattr(module, "_patches_and_weights", ()))
            or module.native_ineligibility_reason is not None
            or module.full_precision_matmul
            or any(parameter is not None for parameter in module.parameters(recurse=False))
        ):
            return None

        if not _resident_operands(x, n, k, _module_operands(module)):
            return None
    return n, k


def _module_operands(module: torch.nn.Module) -> _Operands:
    return module.weight, module.weight_scale, module.weight_scale_2, module.bias


def _resident_operands(x: torch.Tensor, n: int, k: int, operands: _Operands) -> bool:
    if any(t is not None and (t.device != x.device or not t.is_contiguous() or t.is_neg()) for t in operands):
        return False
    weight, grid, factor, bias = operands
    return (
        weight.dtype is torch.uint8
        and weight.shape == (n, k // 2)
        and grid.dtype is torch.uint8
        and grid.shape == (n, k // 16)
        and factor.dtype is torch.float32
        and factor.numel() == 1
        and (bias is None or (bias.dtype is torch.bfloat16 and bias.shape == (n,)))
    )


def _group_guard_key(context: caps._CapabilityKey, x: torch.Tensor, factors: tuple[torch.Tensor, ...]) -> tuple:
    factor_layouts = []
    for factor in factors:
        factor_layouts.append((tuple(factor.shape), tuple(factor.stride()), factor.dtype, factor.data_ptr() % 16))
    return (
        "group_global_scale_and_check",
        context,
        len(factors),
        tuple(x.shape),
        tuple(x.stride()),
        x.dtype,
        x.data_ptr() % 16,
        tuple(factor_layouts),
    )


def _same_fp32_bits(left: torch.Tensor, right: torch.Tensor) -> bool:
    return (
        left.device == right.device
        and left.dtype is torch.float32
        and right.dtype is torch.float32
        and left.numel() == right.numel() == 1
        and torch.equal(left.reshape(()).view(torch.int32), right.reshape(()).view(torch.int32))
    )


def _group_guard_matches_oracle(
    kernels: ModuleType,
    context: caps._CapabilityKey,
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    factors: tuple[torch.Tensor, ...],
    global_scale: torch.Tensor,
    status: int,
) -> bool:
    """Check the grouped scalar against every existing production factor guard."""
    expected_scale: torch.Tensor | None = None
    expected_status = 0
    for factor in factors:
        if not _group_guard_launch_ready(context):
            raise _ContextChanged
        scale, factor_status = _run_fused_kernel(
            minimum.device,
            lambda factor=factor: kernels.global_scale_and_check(minimum, maximum, factor),
        )
        if expected_scale is None:
            expected_scale = scale
        elif not _same_fp32_bits(expected_scale, scale):
            return False
        expected_status |= factor_status
    return expected_scale is not None and _same_fp32_bits(global_scale, expected_scale) and status == expected_status


def _group_guard_launch_ready(context: caps._CapabilityKey) -> bool:
    return (
        is_nvfp4_compute_enabled() and not _fused_pack_health.is_retired(context.device) and caps.check_launch(context)
    )


def try_nvfp4_projections(
    x: torch.Tensor, modules: tuple[torch.nn.Module, ...], *, report_replay: bool = False
) -> tuple[torch.Tensor, ...] | _ProjectionOutcome | None:
    """Try 2 or 3 resident NVFP4 projections over the same activation.

    Returns outputs in module order, or ``None`` before exposing any partial result. The caller then
    invokes its original projections. Existing compute qualification, grouped scale status, fused
    pack checks, per-matmul health validation and eager/decode fallback ownership remain in force.
    With ``report_replay``, a failed grouped launch requests protected individual replay.
    """
    if not isinstance(modules, tuple) or len(modules) not in (2, 3):
        return None
    layout = _projection_group_layout(x, modules)
    if layout is None:
        return None
    input_scales = tuple(scale for module in modules if (scale := getattr(module, "input_scale", None)) is not None)
    if input_scales and (
        len(input_scales) != len(modules)
        or any(
            not isinstance(scale, torch.Tensor)
            or scale.device != x.device
            or scale.dtype is not torch.float32
            or scale.layout != torch.strided
            or scale.numel() != 1
            or scale.is_neg()
            or scale.data_ptr() % 16
            or (torch.is_grad_enabled() and scale.requires_grad)
            for scale in input_scales
        )
    ):
        return None
    _, k = layout
    context = _qualified_context(x, k)
    if context is None:
        return None

    projection = _Projection(
        x, tuple(map(_module_operands, modules)), context, input_scales[0] if input_scales else None
    )
    if tuning.has_triton_profiles("group") and not _force_reference.get():
        if (selected := _select_triton_stage(projection)) is not None:
            deferred = (
                _triton_strategy.run(selected, projection, input_scales=input_scales)
                if input_scales
                else _triton_strategy.run(selected, projection)
            )
            if deferred is not None:
                return deferred if isinstance(deferred, tuple) or report_replay else None
    if input_scales:
        return None
    protected = _reference_strategy.run(projection)
    return protected if isinstance(protected, tuple) or report_replay else None


class _ReferenceStrategy:
    """Protected PyTorch scaled_mm, using eager or independently qualified fused packing."""

    def run(
        self, projection: _Projection, *, use_fused_activation: bool = True
    ) -> tuple[torch.Tensor, ...] | _ProjectionOutcome | None:
        x, operands, context, input_scale = projection
        if len(operands) == 1:
            output = _launch_scaled_mm(
                x, *operands[0], context=context, input_scale=input_scale, use_fused_activation=use_fused_activation
            )
            return None if output is None else (output,)
        if input_scale is not None:
            return None
        return _launch_reference_group(projection)


_reference_strategy = _ReferenceStrategy()


class _ProjectionOutcome(Enum):
    REPLAY = "replay"


NVFP4_PROJECTION_REPLAY = _ProjectionOutcome.REPLAY
_force_reference = ContextVar("nvfp4_force_reference", default=False)


@contextmanager
def use_nvfp4_reference_strategy() -> Iterator[None]:
    """Replay original module calls without reentering deferred execution."""
    token = _force_reference.set(True)
    try:
        yield
    finally:
        _force_reference.reset(token)


def has_deferred_nvfp4_cross_profiles() -> bool:
    return tuning.has_triton_profiles("cross") and not _force_reference.get()


def has_nvfp4_image_group_profile(
    x: torch.Tensor, n: int, count: int, *, calibrated: bool = False, bias: bool = False
) -> bool:
    if not tuning.has_triton_profiles("group") or _force_reference.get() or count not in (2, 3):
        return False
    device = x.device
    if device.type != "cuda" or x.dtype is not torch.bfloat16:
        return False
    shapes = _triton_projection_shapes(x, n, (bias,), calibrated)
    return bool(shapes and tuning.has_image_group_stage(device, shapes * count))


def has_deferred_nvfp4_cross_shape(
    query: torch.Tensor,
    context: torch.Tensor,
    modules: tuple[torch.nn.Module, ...],
    *,
    order: tuple[int, int, int],
) -> bool:
    if query.device != context.device or len(modules) != 3:
        return False
    projection_types = _projection_types()
    if any(type(module) not in projection_types for module in modules):
        return False
    q, k, v = modules
    if k.out_features != v.out_features:
        return False
    q_shapes = _triton_projection_shapes(query, q.out_features, (q.bias is not None,))
    kv_shapes = _triton_projection_shapes(context, k.out_features, (k.bias is not None, v.bias is not None))
    return bool(q_shapes and kv_shapes and tuning.has_triton_stage(("cross", q_shapes + kv_shapes, order)))


def try_nvfp4_cross_projections(
    query: torch.Tensor,
    context: torch.Tensor,
    modules: tuple[torch.nn.Module, ...],
    *,
    order: tuple[int, int, int] = (0, 1, 2),
) -> tuple[torch.Tensor, ...] | _ProjectionOutcome | None:
    """Publish all Q, K, V or request replay in the invoking processor's order."""
    if (
        not has_deferred_nvfp4_cross_profiles()
        or query.device != context.device
        or len(modules) != 3
        or len({id(module) for module in modules}) != 3
        or order not in ((0, 1, 2), (2, 0, 1))
    ):
        return None
    query_layout = _projection_group_layout(query, modules[:1])
    context_layout = _projection_group_layout(context, modules[1:])
    if (
        query_layout is None
        or context_layout is None
        or any(getattr(module, "input_scale", None) is not None for module in modules)
    ):
        return None
    query_context = _qualified_context(query, query_layout[1])
    key_context = _qualified_context(context, context_layout[1])
    if query_context is None or key_context != query_context:
        return None
    operands = tuple(map(_module_operands, modules))
    projections = (
        _Projection(query, operands[:1], query_context),
        _Projection(context, operands[1:], key_context),
    )
    if (selected := _select_triton_stage(*projections, order=order)) is None:
        return None
    return _triton_strategy.run(selected, *projections, order=order)


class _GuardRejected(Exception):
    """An input-dependent scale verdict declined the whole stage."""


class _TritonDeclined(Exception):
    """The stage declined without publishing outputs."""


class _TritonRetry(Exception):
    """A recoverable launch error requires replay."""


class _DeviceGuard(NamedTuple):
    minimum: torch.Tensor
    maximum: torch.Tensor
    scale: torch.Tensor
    status: torch.Tensor


@functools.cache
def _load_triton_matmul() -> ModuleType:
    return importlib.import_module("invokeai.backend.quantization.nvfp4_triton_matmul")


def _triton_projection_shapes(
    x: torch.Tensor, n: int, biases: tuple[bool, ...], calibrated: bool = False
) -> tuple[tuning.ProjectionShape, ...]:
    if x.ndim == 0 or not (k := x.shape[-1]) or not n:
        return ()
    rows = x.numel() // k
    chunk_rows = min(rows, nvfp4_chunk_rows(n, k, fused=True))
    if not chunk_rows:
        return ()
    return tuple(tuning.ProjectionShape(rows, n, k, chunk_rows, bias, calibrated) for bias in biases)


class _TritonSelection(NamedTuple):
    stage: tuning.StageKind
    shapes: tuple[tuning.ProjectionShape, ...]
    tiles: tuple[tuning.Tile, ...]


def _select_triton_stage(*projections: _Projection, order: tuple[int, ...] = ()) -> _TritonSelection | None:
    _, operands, context, _ = projections[0]
    stage: tuning.StageKind = "cross" if len(projections) == 2 else "group" if len(operands) > 1 else "single"
    if not tuning.has_triton_profiles(stage, context=context):
        return None
    shape_list: list[tuning.ProjectionShape] = []
    for x, operands, _, input_scale in projections:
        shapes = _triton_projection_shapes(
            x, operands[0][0].shape[0], tuple(bias is not None for _, _, _, bias in operands), input_scale is not None
        )
        if not shapes:
            return None
        shape_list.extend(shapes)
    shapes = tuple(shape_list)
    tiles = tuning.select_triton_tiles(context, stage, shapes, order=order)
    return _TritonSelection(stage, shapes, tiles) if tiles is not None else None


def _triton_projection_supported(projection: _Projection) -> bool:
    x, operands, _, input_scale = projection
    n, k = operands[0][0].shape[0], x.shape[-1]
    if (
        not x.is_contiguous()
        or not _fused_activation_supported(x.view(-1, k))
        or not n
        or n % TILE_ROWS
        or any(not _resident_operands(x, n, k, operand) for operand in operands)
    ):
        return False
    if input_scale is not None and (
        input_scale.device != x.device
        or input_scale.dtype is not torch.float32
        or input_scale.numel() != 1
        or input_scale.is_neg()
    ):
        return False
    for tensor in (x, input_scale, *(t for operand in operands for t in operand)):
        if tensor is not None and (tensor.data_ptr() % 16 or (torch.is_grad_enabled() and tensor.requires_grad)):
            return False
    return True


def _read_device_guards(guards: tuple[_DeviceGuard, ...]) -> list[int]:
    if len(guards) == 1:
        return [int(guards[0].status.item())]
    return torch.stack([guard.status.reshape(()) for guard in guards]).tolist()


class _TritonStrategy:
    """Own deferred guards and provisional results through one publication boundary."""

    def __init__(self) -> None:
        self._health = TritonKernelHealth()
        self._variants: dict[tuple, threading.Event] = {}
        self._unsupported: OrderedDict[tuple, None] = OrderedDict()
        self._lock = threading.Lock()

    def _ready(self, context: caps._CapabilityKey, group_key: _GroupGuardKey | None) -> bool:
        return (
            is_nvfp4_compute_enabled()
            and not self._health.is_retired(context.device)
            and not health.matmul_health.is_retired(context.device)
            and not _fused_pack_health.is_retired(context.device)
            and (group_key is None or not _group_guard_health.is_retired(group_key))
            and caps.check_launch(context)
        )

    def _check_ready(self, context: caps._CapabilityKey, group_key: _GroupGuardKey | None) -> None:
        if not self._ready(context, group_key):
            raise _ContextChanged

    def _failure(self, device: torch.device, error: Exception) -> None:
        if self._health.record_failure(device, error) is FailureOutcome.RETIRED:
            logger.warning(f"Deferred NVFP4 Triton execution disabled on {device} until restart: {error}")

    def run(
        self,
        selected: _TritonSelection,
        *projections: _Projection,
        order: tuple[int, ...] = (),
        input_scales: tuple[torch.Tensor, ...] = (),
    ) -> tuple[torch.Tensor, ...] | _ProjectionOutcome | None:
        x, _, context, input_scale = projections[0]
        stage, shapes, tiles = selected
        arity = len(projections[-1].operands)
        calibrated_group = stage == "group" and input_scale is not None
        if bool(input_scales) != calibrated_group or (
            input_scales and (len(input_scales) != arity or input_scale is not input_scales[0])
        ):
            return None
        group_key: _GroupGuardKey | None = (context.device, arity) if arity > 1 else None
        if calibrated_group:
            group_key = (context.device, arity, True)
        if not self._ready(context, group_key) or not all(map(_triton_projection_supported, projections)):
            return None
        native_conversion = tuning._uses_native_packing(context, (stage, shapes, order), tiles)
        key = context, stage, shapes, tiles, order, native_conversion
        kernels = _select_fused_kernels(x.view(-1, x.shape[-1]), input_scale)
        if kernels is None:
            return None
        try:
            mm = _load_triton_matmul()
        except (ImportError, OSError, RuntimeError, CalledProcessError) as error:
            if isinstance(error, (OSError, RuntimeError)) and is_oom_error(error):
                raise
            reason = _triton_import_failure(error)
            if reason is None:
                raise
            self._failure(x.device, RuntimeError(reason))
            return None

        stream = None
        started = False
        retry_eager = False
        try:
            with _variant_first_use(key, self._variants, self._lock) as first:
                with self._lock:
                    if key in self._unsupported:
                        self._unsupported.move_to_end(key)
                        raise _TritonDeclined
                if not self._ready(context, group_key):
                    raise _TritonDeclined
                if x.device.type == "cuda":
                    stream = torch.cuda.current_stream(x.device)
                started = True
                try:
                    result = self._launch(
                        projections,
                        shapes,
                        tiles,
                        order,
                        context,
                        kernels,
                        mm,
                        group_key,
                        first=first,
                        native_conversion=native_conversion,
                        input_scales=input_scales,
                    )
                except (OSError, RuntimeError, CalledProcessError) as error:
                    self._recover_launch(device=x.device, key=key, error=error, mm=mm)
                    raise _TritonRetry from None
                self._health.record_success(x.device)
                _fused_pack_health.record_success(x.device)
                return result
        except _TritonDeclined:
            return None
        except _GuardRejected:
            health.matmul_health.count_fallback("triton_input_range")
            return NVFP4_PROJECTION_REPLAY
        except _TritonRetry:
            pass
        except _RetryWithEager:
            if not started:
                return None
            retry_eager = stage == "single"
            health.matmul_health.count_fallback("triton_packer")
        except _ContextChanged:
            health.matmul_health.count_fallback("triton_execution_mode")
        if stream is not None:
            # Surface an earlier asynchronous fault before starting a reference attempt.
            stream.synchronize()
        if retry_eager:
            raise _RetryWithEager
        return NVFP4_PROJECTION_REPLAY

    def _recover_launch(self, *, device: torch.device, key: tuple, error: Exception, mm: ModuleType) -> None:
        if isinstance(error, (RuntimeError, OSError)) and is_oom_error(error):
            raise error
        if isinstance(error, mm.UnsupportedTritonNVFP4Error):
            with self._lock:
                self._unsupported[key] = None
                if len(self._unsupported) > _MAX_FUSED_VARIANTS:
                    self._unsupported.popitem(last=False)
            health.matmul_health.count_fallback("triton_unsupported_variant")
        elif (
            isinstance(error, validation.NVFP4ValidationError)
            or _is_recoverable_fused_error(error)
            or _triton_compiler_failure(error)
            or (isinstance(error, OSError) and _is_triton_cache_error(error))
        ):
            self._failure(device, error)
            health.matmul_health.count_fallback("triton_backend_failure")
        else:
            raise error

    def _launch(
        self,
        projections,
        shapes,
        tiles,
        order,
        context,
        kernels,
        mm,
        group_key,
        *,
        first: bool,
        native_conversion=False,
        input_scales: tuple[torch.Tensor, ...] = (),
    ):
        projections = tuple(
            _Projection(
                x,
                tuple(
                    (weight, grid, factor.reshape(()) if factor.ndim else factor, bias)
                    for weight, grid, factor, bias in operands
                ),
                context,
                input_scale.reshape(()) if input_scale is not None and input_scale.ndim else input_scale,
            )
            for x, operands, context, input_scale in projections
        )
        # The perturbed processor first attempts the shared V/K group, then Q.
        group_order = (1, 0) if order == (2, 0, 1) else range(len(projections))
        guards: list[_DeviceGuard | None] = [None] * len(projections)
        for i in group_order:
            x, operands, _, input_scale = projections[i]
            self._check_ready(context, group_key)
            minimum, maximum = torch.aminmax(x)
            factors = tuple(operand[2] for operand in operands)
            self._check_ready(context, group_key)
            if len(factors) == 1:
                g, status = _run_fused_kernel(
                    x.device,
                    functools.partial(kernels.global_scale_and_check_device, minimum, maximum, factors[0], input_scale),
                )
            else:
                check = functools.partial(kernels.group_global_scale_and_check_device, minimum, maximum, factors)
                if input_scales:
                    check = functools.partial(check, input_scales=input_scales)
                g, status = _run_fused_kernel(
                    x.device,
                    check,
                    group_guard_key=group_key,
                )
            guards[i] = _DeviceGuard(minimum, maximum, g, status)

        guards = tuple(guard for guard in guards if guard is not None)
        if first:
            self._check_ready(context, group_key)
            self._resolve_guards(projections, guards, group_key, first=True, input_scales=input_scales)

        pack = kernels.guarded_pack_activation
        if native_conversion:
            pack = functools.partial(pack, native_conversion=True)
        outputs: list[tuple[torch.Tensor, ...]] = [()] * len(projections)
        for i in group_order:
            x, operands, _, input_scale = projections[i]
            _, _, g, status = guards[i]
            offset = i  # The cross stage starts with the one Q projection.
            rows, n, k, chunk_rows, _, _ = shapes[offset]
            activation = x.view(rows, k)
            result = tuple(x.new_empty((rows, n)) for _ in operands)
            operand_order = (1, 0) if i == 1 and order == (2, 0, 1) else range(len(operands))
            for start in range(0, rows, chunk_rows):
                stop = min(start + chunk_rows, rows)
                chunk = activation[start:stop]
                if first:
                    # Qualify the existing fused packer independently before validating the guarded variant.
                    self._check_ready(context, group_key)
                    _pack_fused(kernels, chunk, g, context, input_scale is not None)
                self._check_ready(context, group_key)
                packed, grid = pack(chunk, g, status)
                if first:
                    _validate_fused_activation(chunk, packed, grid, g, g)
                for j in operand_order:
                    weight, weight_grid, factor, bias = operands[j]
                    out = result[j][start:stop]
                    self._check_ready(context, group_key)
                    mm.triton_matmul(
                        packed,
                        grid,
                        g,
                        weight,
                        weight_grid,
                        factor,
                        bias,
                        status,
                        rows=stop - start,
                        tile=tiles[offset + j],
                        out=out,
                    )
                    if first:
                        validation.validate_nvfp4_result(
                            x=chunk,
                            packed=packed,
                            grid=grid,
                            g=g,
                            weight=weight,
                            weight_scale=weight_grid,
                            weight_scale_2=factor,
                            bias=bias,
                            result=out,
                        )
                del packed, grid
            outputs[i] = tuple(output.view(*x.shape[:-1], n) for output in result)
        self._check_ready(context, group_key)
        if not first:
            self._resolve_guards(projections, guards, group_key, input_scales=input_scales)
        self._check_ready(context, group_key)
        return tuple(output for group in outputs for output in group)

    def _resolve_guards(
        self,
        projections: tuple[_Projection, ...],
        guards: tuple[_DeviceGuard, ...],
        group_key: _GroupGuardKey | None,
        *,
        first: bool = False,
        input_scales: tuple[torch.Tensor, ...] = (),
    ) -> None:
        statuses = _read_device_guards(guards)
        for (x, operands, context, input_scale), (minimum, maximum, g, _), status in zip(
            projections, guards, statuses, strict=True
        ):
            try:
                known_bits = 15 | _GROUP_SCALE_MISMATCH if input_scales else 15
                if status & ~known_bits:
                    raise validation.NVFP4ValidationError("unexpected deferred scale status")
                mismatch = bool(status & _GROUP_SCALE_MISMATCH)
                if first and input_scales:
                    self._check_ready(context, group_key)
                    shares_scale = all(_same_fp32_bits(input_scales[0], scale) for scale in input_scales[1:])
                    if mismatch == shares_scale:
                        raise validation.NVFP4ValidationError(
                            "calibrated group scale equality differs from live scales"
                        )
                if mismatch:
                    assert group_key is not None
                    _group_guard_health.record_success(group_key)
                    raise _TritonDeclined
                if first:
                    self._check_ready(context, group_key)
                    validation.validate_nvfp4_device_guard(
                        minimum=minimum,
                        maximum=maximum,
                        g=g,
                        factors=tuple(operand[2] for operand in operands),
                        calibrated=input_scale is not None,
                        status=status,
                    )
                    if status == 0:
                        validation.validate_nvfp4_global_scale(x=x, g=g, input_scale=input_scale)
            except validation.NVFP4ValidationError as error:
                # Both host and deferred wrappers launch the same scale kernels.
                if len(operands) == 1:
                    _record_fused_failure(x.device, error)
                else:
                    assert group_key is not None
                    _record_group_guard_failure(group_key, error)
                raise _RetryWithEager from None
        if group_key is not None:
            _group_guard_health.record_success(group_key)
        if len(projections) == len(projections[0].operands) == 1:
            _check_scale_status(statuses[0])
        if any(statuses):
            raise _GuardRejected


_triton_strategy = _TritonStrategy()


def _launch_reference_group(projection: _Projection) -> tuple[torch.Tensor, ...] | _ProjectionOutcome | None:
    x, operands, context, _ = projection
    n, k = operands[0][0].shape[0], x.shape[-1]
    activation = x.view(-1, k)
    if not _fused_activation_supported(activation):
        return None
    factors = tuple(operand[2] for operand in operands)
    guard_health_key = (x.device, len(factors))
    if _group_guard_health.is_retired(guard_health_key):
        return None
    kernels = _select_fused_kernels(activation, None)
    if kernels is None or not callable(getattr(kernels, "group_global_scale_and_check", None)):
        return None
    if _fused_pack_health.is_retired(x.device):
        return None
    chunk_rows = nvfp4_chunk_rows(n, k, fused=True)
    if not chunk_rows:
        return None
    guard_key = _group_guard_key(context, x, factors)
    guard_started = False

    try:
        with _fused_first_use(guard_key) as validate_group_guard:
            # A waiter rechecks after the owner's result is published, before it can launch again.
            if _group_guard_health.is_retired(guard_health_key):
                raise _RetryWithEager
            minimum, maximum = torch.aminmax(activation)
            if not _group_guard_launch_ready(context):
                raise _ContextChanged
            guard_started = True
            global_scale, status = _run_fused_kernel(
                x.device,
                lambda: kernels.group_global_scale_and_check(minimum, maximum, factors),
                group_guard_key=guard_health_key,
            )
            if validate_group_guard and not _group_guard_matches_oracle(
                kernels, context, minimum, maximum, factors, global_scale, status
            ):
                _record_group_guard_failure(
                    guard_health_key,
                    RuntimeError("group scale or OR status differs from production scalar checks"),
                )
                raise _RetryWithEager
            if _group_guard_health.is_retired(guard_health_key):
                raise _RetryWithEager
            _group_guard_health.record_success(guard_health_key)
    except _RetryWithEager:
        health.matmul_health.count_fallback("fused_packing")
        return NVFP4_PROJECTION_REPLAY if guard_started else None
    except _ContextChanged:
        health.matmul_health.count_fallback("execution_mode")
        return NVFP4_PROJECTION_REPLAY if guard_started else None

    if status != 0:
        return NVFP4_PROJECTION_REPLAY

    operands = tuple(
        (
            cast_to_device(weight, x.device),
            cast_to_device(weight_scale, x.device).view(torch.uint8),
            cast_to_device(weight_scale_2, x.device).float().reshape(()),
            bias,
        )
        for weight, weight_scale, weight_scale_2, bias in operands
    )
    rows = activation.shape[0]
    outputs: list[torch.Tensor | None] = [None] * len(operands)
    global_checked = [False] * len(operands)

    try:
        for start in range(0, rows, chunk_rows):
            if _group_guard_health.is_retired(guard_health_key):
                raise _RetryWithEager
            stop = min(start + chunk_rows, rows)
            chunk = activation[start:stop]
            packed, grid = _pack_fused(kernels, chunk, global_scale, context, False)
            for index, (weight, weight_scale, weight_scale_2, bias) in enumerate(operands):

                def launch(
                    packed=packed,
                    grid=grid,
                    weight=weight,
                    weight_scale=weight_scale,
                    weight_scale_2=weight_scale_2,
                    bias=bias,
                ) -> torch.Tensor:
                    if not caps.check_launch(context):
                        raise _ContextChanged
                    if _fused_pack_health.is_retired(x.device) or _group_guard_health.is_retired(guard_health_key):
                        raise _RetryWithEager
                    return _scaled_mm(
                        packed,
                        grid,
                        global_scale,
                        weight,
                        weight_scale,
                        weight_scale_2,
                        bias,
                        x.dtype,
                    )

                def validate(
                    result: torch.Tensor,
                    packed=packed,
                    grid=grid,
                    chunk=chunk,
                    weight=weight,
                    weight_scale=weight_scale,
                    weight_scale_2=weight_scale_2,
                    bias=bias,
                    module_index=index,
                ) -> None:
                    try:
                        if not global_checked[module_index]:
                            validation.validate_nvfp4_global_scale(x=x, g=global_scale, input_scale=None)
                            global_checked[module_index] = True
                        validation.validate_nvfp4_result(
                            x=chunk,
                            packed=packed,
                            grid=grid,
                            g=global_scale,
                            weight=weight,
                            weight_scale=weight_scale,
                            weight_scale_2=weight_scale_2,
                            bias=bias,
                            result=result,
                        )
                    except validation.NVFP4PackingError as error:
                        _record_fused_failure(x.device, error)
                        raise _RetryWithEager from None

                key = health.variant_key(
                    context,
                    original_input=x,
                    x=chunk,
                    packed=packed,
                    grid=grid,
                    g=global_scale,
                    weight=weight,
                    weight_scale=weight_scale,
                    weight_scale_2=weight_scale_2,
                    bias=bias,
                    calibrated=False,
                    fused=True,
                )
                result = health.matmul_health.run(key, launch=launch, validate=validate)
                if result is None:
                    return NVFP4_PROJECTION_REPLAY
                if rows > chunk_rows:
                    if outputs[index] is None:
                        outputs[index] = x.new_empty((rows, n))
                    outputs[index][start:stop].copy_(result[: stop - start])
                else:
                    outputs[index] = result[: stop - start]
                del result, launch, validate, key

            # Closures retain this chunk's pack. Drop them before the next pack can allocate.
            del packed, grid, chunk
    except _ContextChanged:
        health.matmul_health.count_fallback("execution_mode")
        return NVFP4_PROJECTION_REPLAY
    except _RetryWithEager:
        health.matmul_health.count_fallback("fused_packing")
        return NVFP4_PROJECTION_REPLAY

    if _fused_pack_health.is_retired(x.device) or _group_guard_health.is_retired(guard_health_key):
        return NVFP4_PROJECTION_REPLAY
    _fused_pack_health.record_success(x.device)
    if _fused_pack_health.first_use(x.device):
        logger.info(f"Fused NVFP4 activation packing is active for grouped projections on {x.device}.")
    if any(output is None for output in outputs):
        return NVFP4_PROJECTION_REPLAY
    return tuple(output.view(*x.shape[:-1], n) for output in outputs if output is not None)
