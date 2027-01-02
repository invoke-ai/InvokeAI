"""Qualification of native NVFP4 on the measured single-device, default-stream CUDA stacks."""

import functools
import inspect
import logging
import platform
import threading
from dataclasses import dataclass

import torch

from invokeai.backend.quantization import nvfp4_health
from invokeai.backend.quantization.nvfp4_health import classify_scaled_mm_error
from invokeai.backend.quantization.nvfp4_validation import NVFP4ValidationError, validate_nvfp4_output
from invokeai.backend.quantization.torch_builds import (
    is_wsl,
    nvfp4_driver_comparison,
    nvfp4_driver_for_build,
    wsl2_nvfp4_profile_for_build,
)
from invokeai.backend.util import nvml
from invokeai.backend.util.logging import InvokeAILogger
from invokeai.backend.util.oom import is_oom_error

logger = InvokeAILogger.get_logger(__name__)
_SERIAL = "single-device default stream"


@functools.cache
def _fast_dispatch_build_family() -> bool:
    """Cache the process-static build gate used only to select the lower-overhead stream check."""
    return safe_nvfp4_execution_context()


def _stock_stream_helper(function: object, expected_name: str, c_api_name: str) -> object | None:
    code = getattr(function, "__code__", None)
    if (
        getattr(function, "__module__", None) == "torch.cuda"
        and getattr(function, "__name__", None) == expected_name
        and code is not None
        and c_api_name in code.co_names
    ):
        return function
    return None


_STOCK_CURRENT_STREAM = _stock_stream_helper(
    getattr(torch.cuda, "current_stream", None), "current_stream", "_cuda_getCurrentStream"
)
_STOCK_DEFAULT_STREAM = _stock_stream_helper(
    getattr(torch.cuda, "default_stream", None), "default_stream", "_cuda_getDefaultStream"
)


def _stock_scaled_mm_adapter(function: object) -> object | None:
    code = getattr(function, "__code__", None)
    if (
        getattr(function, "__module__", None) == "torch.nn.functional"
        and getattr(function, "__name__", None) == "scaled_mm"
        and code is not None
        and "_scaled_mm_v2" in code.co_names
        and "_enum_list_as_int_list" in code.co_names
    ):
        return function
    return None


_STOCK_SCALED_MM = _stock_scaled_mm_adapter(getattr(torch.nn.functional, "scaled_mm", None))


def _current_default_stream_records(device: torch.device) -> tuple[tuple, tuple] | None:
    """Read the same live C stream records as torch's public wrappers, without allocating Stream objects."""
    cuda = torch.cuda
    get_current = getattr(torch._C, "_cuda_getCurrentStream", None)
    get_default = getattr(torch._C, "_cuda_getDefaultStream", None)
    get_device_index = getattr(cuda, "_get_device_index", None)
    lazy_init = getattr(cuda, "_lazy_init", None)
    if not all(callable(item) for item in (get_current, get_default, get_device_index, lazy_init)):
        return None
    if _STOCK_CURRENT_STREAM is None or getattr(cuda, "current_stream", None) is not _STOCK_CURRENT_STREAM:
        return None
    if _STOCK_DEFAULT_STREAM is None or getattr(cuda, "default_stream", None) is not _STOCK_DEFAULT_STREAM:
        return None
    try:
        lazy_init()
        device_index = get_device_index(device, optional=True)
        return get_current(device_index), get_default(device_index)
    except (AttributeError, TypeError):
        # An alternate torch binding may expose a differently shaped private API. The public
        # stream wrappers remain the compatibility path and retain the original fail-closed check.
        return None


@functools.cache
def _scaled_mm_v2_recipe_values() -> tuple[list[int], list[int]] | None:
    """Preconvert the static enum recipe; no operator callable or device state is cached."""
    functional = torch.nn.functional
    scaling = getattr(functional, "ScalingType", None)
    swizzle = getattr(functional, "SwizzleType", None)
    try:
        return (
            [scaling.BlockWise1x16.value, scaling.TensorWise.value],
            [swizzle.SWIZZLE_32_4_4.value, swizzle.NO_SWIZZLE.value],
        )
    except AttributeError:
        return None


def _scaled_mm_v2_recipe() -> tuple[list[int], list[int]] | None:
    """Whether direct v2 dispatch is equivalent to the current unwrapped torch functional adapter."""
    if not _fast_dispatch_build_family():
        return None
    functional = torch.nn.functional
    adapter = getattr(functional, "scaled_mm", None)
    if _STOCK_SCALED_MM is None or adapter is not _STOCK_SCALED_MM:
        return None
    return _scaled_mm_v2_recipe_values()


def safe_nvfp4_execution_context() -> bool:
    """The build gate alone. Each launch must also check the device, dtype and current stream."""
    return nvfp4_driver_for_build() is not None or wsl2_nvfp4_profile_for_build() is not None


def _build_gate_reason() -> str | None:
    if safe_nvfp4_execution_context():
        return None
    if str(torch.__version__).startswith("2.13."):
        return f"torch {torch.__version__} uses a shared device allocation for the FP4/FP8 scale product"
    if is_wsl():
        return (
            f"the WSL2 guest on {platform.machine()} with kernel {platform.release()!r} and "
            f"torch {torch.__version__} (CUDA {torch.version.cuda}) "
            "is unqualified for native NVFP4 (NVML reports the Windows host driver)"
        )
    return (
        f"torch {torch.__version__} (CUDA {torch.version.cuda}) is not a validated native NVFP4 build on this platform"
    )


@dataclass(frozen=True, slots=True)
class _CapabilityKey:
    build: str
    device: torch.device
    dtype: torch.dtype
    concurrency_mode: str
    runtime: str | None = None
    identity: tuple[str, str] | None = None
    capability: tuple[int, int] | None = None
    driver: str | None = None
    implementation: str = "torch.nn.functional.scaled_mm"


@functools.cache
def _device_identity(device: torch.device) -> tuple[tuple[str, str], tuple[int, int] | None, str | None]:
    # A CUDA process cannot swap its driver or remap an initialized ordinal between forwards.
    properties = torch.cuda.get_device_properties(device)
    name = getattr(properties, "name", None)
    identity = name if isinstance(name, str) else "", str(getattr(properties, "uuid", ""))
    major, minor = getattr(properties, "major", None), getattr(properties, "minor", None)
    capability = (major, minor) if type(major) is int and type(minor) is int else None
    return identity, capability, nvml.driver_version() if capability is not None and capability[0] == 12 else None


def _device_stack_refusal(name: str, capability: tuple[int, int], driver: str | None) -> str | None:
    if is_wsl():
        profile = wsl2_nvfp4_profile_for_build()
        if profile is None:
            return "the WSL2 guest build is unqualified for native NVFP4"
        allowed_names, expected_sm, expected_driver = profile
        if name in allowed_names and capability == expected_sm and driver == expected_driver:
            return None
        expected_gpu = allowed_names[0] if len(allowed_names) == 1 else "a listed GeForce RTX 50-series desktop GPU"
        major, minor = expected_sm
        return (
            f"WSL2 on {platform.machine()} requires {expected_gpu} with SM {major}.{minor} and "
            f"Windows host driver {expected_driver} (reported {driver!r})"
        )
    if capability[0] != 12:
        major, minor = capability
        return f"it needs compute capability 12.x (Blackwell), this GPU has {major}.{minor}"
    comparison = nvfp4_driver_comparison(driver)
    if comparison is None:
        return f"driver {driver} is missing or malformed for this stack"
    if comparison < 0:
        return f"driver {driver} is below the minimum {nvfp4_driver_for_build()} for this stack"
    return None


def _execution_mode(device: torch.device) -> str:
    if not torch.cuda.is_available():
        return "CUDA is unavailable"
    if torch.cuda.device_count() != 1:
        return "native NVFP4 requires one visible GPU, multi-device execution is unqualified"
    # All admitted launches, including probes, must enqueue on the same ordered device stream.
    if _fast_dispatch_build_family():
        records = _current_default_stream_records(device)
        if records is not None:
            return _SERIAL if records[0] == records[1] else "non-default stream execution is unqualified"
    if torch.cuda.current_stream(device) != torch.cuda.default_stream(device):
        return "non-default stream execution is unqualified"
    return _SERIAL


def _capability_key(x: torch.Tensor) -> _CapabilityKey:
    return _capability_key_for(x.device, x.dtype)


def _capability_key_for(device: torch.device, dtype: torch.dtype) -> _CapabilityKey:
    mode = "ineligible"
    identity = capability = driver = None
    if device.type == "cuda" and dtype is torch.bfloat16 and safe_nvfp4_execution_context():
        mode = _execution_mode(device)
        if mode == _SERIAL:
            identity, capability, driver = _device_identity(device)
    return _CapabilityKey(str(torch.__version__), device, dtype, mode, torch.version.cuda, identity, capability, driver)


def _unavailable_reason(key: _CapabilityKey) -> tuple[str, int] | None:
    if reason := _build_gate_reason():
        return reason, logging.INFO
    if key.device.type != "cuda" or torch.version.hip is not None:
        return "it runs on NVIDIA GPUs only", logging.INFO
    if key.dtype is not torch.bfloat16:
        return "native NVFP4 is qualified for bfloat16 only", logging.INFO
    if key.concurrency_mode != _SERIAL:
        return key.concurrency_mode, logging.INFO
    if key.capability is None or key.identity is None:
        return "unknown CUDA device", logging.INFO
    if stack_refusal := _device_stack_refusal(key.identity[0], key.capability, key.driver):
        return (
            f"{key.identity[0]} with capability {key.capability}: {stack_refusal}",
            logging.INFO,
        )
    functional = torch.nn.functional
    scaling = getattr(functional, "ScalingType", None)
    swizzle = getattr(functional, "SwizzleType", None)
    if not (
        hasattr(torch, "float4_e2m1fn_x2")
        and callable(getattr(functional, "scaled_mm", None))
        and hasattr(scaling, "BlockWise1x16")
        and hasattr(scaling, "TensorWise")
        and hasattr(swizzle, "SWIZZLE_32_4_4")
        and hasattr(swizzle, "NO_SWIZZLE")
    ):
        return "this torch installation lacks the packed dtype or two-level scaled_mm API", logging.WARNING
    try:
        inspect.signature(functional.scaled_mm).bind(
            None, None, None, None, None, None, swizzle_a=None, swizzle_b=None, bias=None, output_dtype=None
        )
    except (TypeError, ValueError):
        return "the installed scaled_mm does not accept the two-level recipe", logging.WARNING
    return None


def static_refusal_reason(device: torch.device) -> str | None:
    """Why native NVFP4 cannot run on ``device`` (for the bfloat16 activations it requires), or None where the
    static checks pass.

    Read-only for reporting at load time: it never launches the qualification probe, never writes the capability
    cache and never logs. It reads a cached probe refusal and a retired device, so None promises only that the
    first-use validation may still decide. The verdict stores are keyed by indexed devices, so an index-less CUDA
    device is normalized first, but only once the build and device type gates passed: an unqualified build never
    initializes CUDA here.
    """
    from invokeai.backend.util.devices import TorchDevice

    if (reason := _build_gate_reason()) is not None:
        return reason
    if device.type != "cuda" or torch.version.hip is not None:
        return "it runs on NVIDIA GPUs only"
    device = TorchDevice.normalize(device)
    key = _capability_key_for(device, torch.bfloat16)
    if (reason := _unavailable_reason(key)) is not None:
        return reason[0]
    if _capability.get(key) is False:
        return "its qualification probe already failed on this device"
    if nvfp4_health.matmul_health.is_retired(device):
        return "native NVFP4 was disabled on this device after a failure"
    return None


def check_launch(key: _CapabilityKey) -> bool:
    """Recheck mode at the launch, even for a caller holding a previously admitted key."""
    return (
        key.build == str(torch.__version__)
        and key.runtime == torch.version.cuda
        and torch.version.hip is None
        and (_capability.get(key) is True or (key not in _capability and _unavailable_reason(key) is None))
        and _execution_mode(key.device) == _SERIAL
        and _device_identity(key.device) == (key.identity, key.capability, key.driver)
    )


_lock = threading.Lock()
# True/False are definitive per context. Only an inconclusive probe (None) expires on load.
_capability: dict[_CapabilityKey, bool | None] = {}


def begin_nvfp4_load() -> None:
    with _lock:
        for key in [key for key, result in _capability.items() if result is None]:
            del _capability[key]


class _ModeChanged(Exception):
    """The caller left the admitted stream while preparing a probe."""


class _ProbeUnsupported(Exception):
    """The backend rejected the minimum qualification multiply."""


class _ProbeNotReady(Exception):
    """The CUDA context is usable, but qualification must wait for another load."""


def _native_compute_available(key: _CapabilityKey) -> bool:
    if (cached := _capability.get(key)) is not None:
        return cached and check_launch(key)
    with _lock:
        if key in _capability:
            return _capability[key] is True and check_launch(key)
        result: bool | None = False
        refusal = _unavailable_reason(key)
        if refusal is None:
            if not check_launch(key):
                return False
            try:
                _probe_native_compute(key)
            except _ModeChanged:
                return False
            except _ProbeUnsupported as exc:
                refusal = f"the qualification multiply is unsupported ({exc})", logging.INFO
            except _ProbeNotReady as exc:
                result = None
                refusal = f"probe inconclusive until the next model load ({exc})", logging.INFO
            except NVFP4ValidationError as exc:
                refusal = f"qualification probe failed ({exc})", logging.WARNING
            else:
                result = True
                if nvfp4_driver_comparison(key.driver) == 1:
                    logger.info(
                        f"Native NVFP4 probe passed on driver {key.driver}, newer than the platform minimum "
                        f"{nvfp4_driver_for_build()}."
                    )
        _capability[key] = result
        if refusal is not None:
            reason, level = refusal
            logger.log(level, f"nvfp4_compute is enabled, but not used for {key.dtype} on {key.device}: {reason}.")
        return result is True


def _probe_native_compute(key: _CapabilityKey) -> None:
    """Check the native two-level recipe against the decoded product across the 128-row tile boundary."""
    from invokeai.backend.quantization.nvfp4 import (
        _e2m1_positive_values_on,
        dequantize_nvfp4_weight,
        quantize_dense_to_nvfp4,
    )
    from invokeai.backend.quantization.nvfp4_matmul import _pack_activation, _scaled_mm

    device = key.device
    levels = _e2m1_positive_values_on(device)

    def synthetic(rows: int) -> torch.Tensor:
        # Exact E2M1 levels, nonuniform block scales and distinct globals isolate the kernel from rounding.
        index = torch.arange(rows * 64, device=device).reshape(rows, 64)
        block_scale = torch.tensor([0.25, 0.5, 1.0], device=device)[(index // 16) % 3]
        return levels[index % 8] * block_scale * torch.where((index // 8) % 2 == 0, 1.0, -1.0)

    payload = quantize_dense_to_nvfp4(synthetic(128) * 0.5, "nvfp4-probe")
    activation = synthetic(129).to(key.dtype)
    packed, grid, g = _pack_activation(activation, None)
    if not check_launch(key):
        raise _ModeChanged
    try:
        result = _scaled_mm(
            packed,
            grid,
            g,
            payload.weight,
            payload.weight_scale.view(torch.uint8),
            payload.weight_scale_2,
            None,
            key.dtype,
        )
    except RuntimeError as exc:
        if is_oom_error(exc):
            raise
        if type(exc) is RuntimeError and str(exc) in {
            "CUDA error: device not ready",
            "CUDA error: operation not yet complete",
        }:
            raise _ProbeNotReady(str(exc)) from exc
        outcome = classify_scaled_mm_error(exc)
        if outcome is None:
            raise
        if outcome == "unsupported":
            raise _ProbeUnsupported(str(exc)) from exc
        raise NVFP4ValidationError(str(exc)) from exc

    if result.shape != (packed.shape[0], payload.weight.shape[0]) or result.dtype != key.dtype:
        raise NVFP4ValidationError(f"unexpected probe output shape {tuple(result.shape)} or dtype {result.dtype}")
    decoded = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, torch.float32)
    validate_nvfp4_output(result[: activation.shape[0]], activation.float() @ decoded.t())
