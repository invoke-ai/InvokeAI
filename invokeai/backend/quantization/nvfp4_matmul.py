"""Opt-in native NVFP4 linears with packed streaming and bounded activation chunks.

Device qualification, kernel health, and independent first-use comparison have separate owners.
A forward borrows resident tensors or streams the same bytes, computes one activation scale, and
uses one packer for every chunk. Only a complete attempt can publish its output.
"""

import errno
import functools
import importlib
import os
import platform
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from importlib import metadata
from subprocess import CalledProcessError
from types import ModuleType
from typing import TypeVar

import torch

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_health as health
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


# torch's scaled_mm requires every GEMM dimension to be a multiple of 16 (fp8_scaled.py's _MM_ALIGNMENT
# states the same fact for fp8); the activation's data rows pad to it, and the launch crops the
# padding off the result.
_GEMM_ROW_ALIGNMENT = 16
_FUSED_KERNELS_MODULE = "invokeai.backend.quantization.nvfp4_matmul_kernels"
_FusedResult = TypeVar("_FusedResult")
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
    if caps.nvfp4_driver_for_build() is None:
        return False
    _, capability, driver = caps._device_identity(torch.device("cuda", device_index))
    if capability is None or caps._device_stack_refusal(capability, driver) is not None:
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
    """One owner per pending validation. Evict only completed variants, least recently used first."""
    while True:
        with _fused_variant_locks_guard:
            event = _fused_variant_locks.get(key)
            if event is None:
                if len(_fused_variant_locks) >= _MAX_FUSED_VARIANTS:
                    oldest = next((k for k, done in _fused_variant_locks.items() if done.is_set()), None)
                    if oldest is None:
                        raise _RetryWithEager
                    del _fused_variant_locks[oldest]
                event = _fused_variant_locks[key] = threading.Event()
                first = True
                break
            if event.is_set():
                _fused_variant_locks[key] = _fused_variant_locks.pop(key)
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
        with _fused_variant_locks_guard:
            if not success:
                del _fused_variant_locks[key]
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


def _record_group_guard_failure(health_key: tuple[torch.device, int], error: Exception) -> None:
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
    group_guard_key: tuple[torch.device, int] | None = None,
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
        if scale_status & 8:
            raise ValueError("nvfp4 activation values must be finite when using a static input_scale")
        if scale_status & 1:
            raise ValueError("nvfp4 activation global scale must be positive and finite")
        if scale_status & 2:
            raise ValueError("nvfp4 weight_scale_2 global scale must be positive and finite")
        if scale_status & 4:
            raise _UnsafeScaleProduct("the valid global scales have a zero, subnormal or overflowing FP32 product")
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
) -> torch.Tensor:
    """Retry a failed fused attempt once with eager packing, then decode the original input.

    No attempt's buffers or exception traceback can be reachable from the next attempt or fallback.
    OOM, cancellation, bad inputs, unknown errors and fatal device faults propagate.
    """
    for use_fused in (True, False):
        context = _qualified_context(x, weight.shape[-1] * 2)
        if context is None:
            break
        try:
            result = _launch_scaled_mm(
                x,
                weight,
                weight_scale,
                weight_scale_2,
                bias,
                context=context,
                input_scale=input_scale,
                use_fused_activation=use_fused,
            )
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
        if result is not None:
            return result
        break
    return fallback(x)


def _projection_group_layout(x: torch.Tensor, modules: tuple[torch.nn.Module, ...]) -> tuple[int, int] | None:
    """Return ``(n, k)`` only for the exact resident NVFP4 projection contract."""
    if not isinstance(modules, tuple) or len(modules) not in (2, 3):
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

    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_dequantizing_linear import (
        CustomNVFP4Linear,
    )
    from invokeai.backend.quantization.nvfp4 import NVFP4Linear

    if any(type(module) not in (NVFP4Linear, CustomNVFP4Linear) for module in modules):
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
            or (type(module) is CustomNVFP4Linear and getattr(module, "_patches_and_weights", ()))
            or module.native_ineligibility_reason is not None
            or module.full_precision_matmul
            or getattr(module, "input_scale", None) is not None
            or any(parameter is not None for parameter in module.parameters(recurse=False))
        ):
            return None

        weight, weight_scale, weight_scale_2, bias = (
            module.weight,
            module.weight_scale,
            module.weight_scale_2,
            module.bias,
        )
        tensors = (weight, weight_scale, weight_scale_2, bias)
        if any(tensor is not None and tensor.device != x.device for tensor in tensors):
            return None
        if any(tensor is not None and (not tensor.is_contiguous() or tensor.is_neg()) for tensor in tensors):
            return None
        if (
            weight.dtype is not torch.uint8
            or tuple(weight.shape) != (n, k // 2)
            or weight_scale.dtype is not torch.uint8
            or tuple(weight_scale.shape) != (n, k // 16)
            or weight_scale_2.dtype is not torch.float32
            or weight_scale_2.numel() != 1
            or (bias is not None and (bias.dtype is not torch.bfloat16 or tuple(bias.shape) != (n,)))
        ):
            return None
    return n, k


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
        and torch.equal(left.reshape(1).view(torch.uint8), right.reshape(1).view(torch.uint8))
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


def try_nvfp4_projections(x: torch.Tensor, modules: tuple[torch.nn.Module, ...]) -> tuple[torch.Tensor, ...] | None:
    """Try 2 or 3 resident dynamic NVFP4 projections over the same activation.

    Returns outputs in module order, or ``None`` before exposing any partial result. The caller then
    invokes its original projections. Existing compute qualification, grouped scale status, fused
    pack checks, per-matmul health validation and eager/decode fallback ownership remain in force.
    """
    layout = _projection_group_layout(x, modules)
    if layout is None:
        return None
    n, k = layout
    context = _qualified_context(x, k)
    if context is None:
        return None

    activation = x.view(-1, k)
    if not _fused_activation_supported(activation):
        return None
    factors = tuple(module.weight_scale_2 for module in modules)
    guard_health_key = (x.device, len(factors))
    if _group_guard_health.is_retired(guard_health_key):
        return None
    kernels = _select_fused_kernels(activation, None)
    if kernels is None or not callable(getattr(kernels, "group_global_scale_and_check", None)):
        return None
    if _fused_pack_health.is_retired(x.device):
        return None
    guard_key = _group_guard_key(context, x, factors)

    try:
        with _fused_first_use(guard_key) as validate_group_guard:
            # A waiter rechecks after the owner's result is published, before it can launch again.
            if _group_guard_health.is_retired(guard_health_key):
                raise _RetryWithEager
            minimum, maximum = torch.aminmax(activation)
            if not _group_guard_launch_ready(context):
                raise _ContextChanged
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
        return None
    except _ContextChanged:
        health.matmul_health.count_fallback("execution_mode")
        return None

    if status != 0:
        return None

    chunk_rows = nvfp4_chunk_rows(n, k, fused=True)
    if not chunk_rows:
        return None

    operands = tuple(
        (
            cast_to_device(module.weight, x.device),
            cast_to_device(module.weight_scale, x.device).view(torch.uint8),
            cast_to_device(module.weight_scale_2, x.device).float().reshape(()),
            module.bias,
        )
        for module in modules
    )
    rows = activation.shape[0]
    outputs: list[torch.Tensor | None] = [None] * len(modules)
    global_checked = [False] * len(modules)

    try:
        for start in range(0, rows, chunk_rows):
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
                    if _fused_pack_health.is_retired(x.device):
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
                    return None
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
        return None
    except _RetryWithEager:
        health.matmul_health.count_fallback("fused_packing")
        return None

    _fused_pack_health.record_success(x.device)
    if _fused_pack_health.first_use(x.device):
        logger.info(f"Fused NVFP4 activation packing is active for grouped projections on {x.device}.")
    if any(output is None for output in outputs):
        return None
    return tuple(output.view(*x.shape[:-1], n) for output in outputs if output is not None)
