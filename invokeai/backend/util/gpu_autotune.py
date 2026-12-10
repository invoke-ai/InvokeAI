"""Non-blocking startup GPU capability probe and micro-benchmark auto-tuner.

Detects NVIDIA CUDA hardware capabilities (SM 7.5+ such as T4, A100, L4, H100), caches the measured
profile on disk keyed by the hardware and runtime fingerprint, and dynamically enables safe
inference optimizations for settings that the user did not explicitly configure.
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import psutil
import torch
from pydantic import BaseModel, ValidationError

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.weight_streaming import (
    set_async_weight_streaming_enabled,
)
from invokeai.backend.quantization.fp8_scaled import device_supports_fp8_matmul, set_fp8_matmul_enabled
from invokeai.backend.quantization.int8_matmul import set_int8_compute_enabled
from invokeai.backend.util.devices import TorchDevice, device_is_integrated_cuda
from invokeai.backend.util.first_block_cache import set_first_block_cache_threshold

if TYPE_CHECKING:
    from invokeai.app.services.config.config_default import InvokeAIAppConfig

_CACHE_SCHEMA_VERSION = 1
_CACHE_FILENAME = "gpu_autotune.json"
_FP16_SPEEDUP_THRESHOLD = 0.85
_ASYNC_STREAMING_MIN_RAM_GB = 12.0
_ASYNC_STREAMING_MAX_VRAM_GB = 32.0
_LEGACY_GPU_FBCACHE_THRESHOLD = 0.08

_state_lock = threading.Lock()
_active_profile: Optional[GpuAutotuneProfile] = None


class GpuAutotuneProfile(BaseModel):
    """Hardware fingerprint and measured inference capability profile for a CUDA GPU."""

    device_name: str
    sm_major: int
    sm_minor: int
    vram_gb: float
    system_ram_gb: float
    torch_version: str
    cuda_version: str
    prefer_fp16: bool
    fp8_compute_supported: bool
    int8_compute_supported: bool
    sage_attention_available: bool
    triton_available: bool = False
    best_sdpa_backend: Optional[str] = None
    async_weight_streaming_recommended: bool = False
    recommended_fbcache_threshold: float = 0.0

    def fingerprint(self) -> dict[str, Any]:
        """Return the cache key dictionary for this hardware and runtime environment."""
        return {
            "device_name": self.device_name,
            "sm_major": self.sm_major,
            "sm_minor": self.sm_minor,
            "torch_version": self.torch_version,
            "cuda_version": self.cuda_version,
            "sage_attention_available": self.sage_attention_available,
            "triton_available": self.triton_available,
        }


def get_gpu_autotune_profile() -> Optional[GpuAutotuneProfile]:
    """Return the active GPU auto-tune profile, or None if not yet probed or unavailable."""
    with _state_lock:
        return _active_profile


def reset_gpu_autotune_state() -> None:
    """Clear the cached in-process GPU auto-tune profile (for tests)."""
    global _active_profile
    with _state_lock:
        _active_profile = None


def _set_active_profile(profile: GpuAutotuneProfile) -> None:
    global _active_profile
    with _state_lock:
        _active_profile = profile


def _is_module_importable(module_name: str) -> bool:
    """Return True if ``module_name`` can be located by Python's import machinery without importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def _is_nvidia_cuda_device(device: torch.device) -> bool:
    """Return True if ``device`` is an NVIDIA CUDA GPU (excludes CPU, MPS, XPU, and ROCm/HIP)."""
    return device.type == "cuda" and torch.cuda.is_available() and torch.version.hip is None


def _resolve_device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _recommend_async_weight_streaming(vram_gb: float, system_ram_gb: float, is_integrated: bool) -> bool:
    """Recommend async weight streaming on discrete mid/small-VRAM GPUs with sufficient host RAM."""
    return (
        not is_integrated and system_ram_gb >= _ASYNC_STREAMING_MIN_RAM_GB and vram_gb <= _ASYNC_STREAMING_MAX_VRAM_GB
    )


def _recommend_fbcache_threshold(
    sm_major: int,
    sm_minor: int,
    fp8_compute_supported: bool,
    sage_attention_available: bool,
) -> float:
    """Recommend First-Block Cache on pre-Ampere GPUs (e.g., T4 SM 7.5) lacking FP8 and SageAttention."""
    if (sm_major, sm_minor) < (8, 0) and not fp8_compute_supported and not sage_attention_available:
        return _LEGACY_GPU_FBCACHE_THRESHOLD
    return 0.0


def _benchmark_gemm_ms(
    device: torch.device,
    dtype: torch.dtype,
    warmup: int = 2,
    iters: int = 5,
) -> Optional[float]:
    """Measure average GEMM latency in milliseconds for ``dtype`` on ``device``."""
    try:
        a: Optional[torch.Tensor] = None
        b: Optional[torch.Tensor] = None
        out: Optional[torch.Tensor] = None
        try:
            with torch.cuda.device(device), torch.no_grad():
                a = torch.randn((512, 1024), device=device, dtype=dtype)
                b = torch.randn((1024, 1024), device=device, dtype=dtype)
                for _ in range(warmup):
                    out = torch.matmul(a, b)
                torch.cuda.synchronize(device)

                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(iters):
                    out = torch.matmul(a, b)
                end.record()
                torch.cuda.synchronize(device)
                return float(start.elapsed_time(end)) / iters
        finally:
            del out, b, a
            torch.cuda.empty_cache()
    except Exception:
        return None


def _benchmark_prefer_fp16(device: torch.device, sm_major: int, sm_minor: int) -> bool:
    """Return True when FP16 should be preferred over BF16 on ``device``."""
    if (sm_major, sm_minor) < (8, 0):
        # Turing (SM 7.5, e.g. T4) and older GPUs lack native BF16 Tensor Cores.
        return True
    try:
        if not torch.cuda.is_bf16_supported():
            return True
        fp16_ms = _benchmark_gemm_ms(device, torch.float16)
        bf16_ms = _benchmark_gemm_ms(device, torch.bfloat16)
        if fp16_ms is None or bf16_ms is None:
            return False
        return fp16_ms < bf16_ms * _FP16_SPEEDUP_THRESHOLD
    except Exception:
        return False


def _probe_best_sdpa_backend(device: torch.device, dtype: torch.dtype) -> Optional[str]:
    """Probe available exact SDPA kernels via read-only SDPAParams without mutating global SDPA flags."""
    try:
        probe: Optional[torch.Tensor] = None
        params: Any = None
        try:
            with torch.cuda.device(device):
                probe = torch.empty((1, 16, 1024, 64), device=device, dtype=dtype)
                params = torch.backends.cuda.SDPAParams(probe, probe, probe, None, 0.0, False, False)
                checks = (
                    ("flash", torch.backends.cuda.can_use_flash_attention),
                    ("cudnn", torch.backends.cuda.can_use_cudnn_attention),
                    ("efficient", torch.backends.cuda.can_use_efficient_attention),
                )
                for name, check_fn in checks:
                    if bool(check_fn(params)):
                        return name
                return None
        finally:
            # Drop both locals before empty_cache() because SDPAParams retains a reference to probe.
            del params, probe
            torch.cuda.empty_cache()
    except Exception:
        return None


def _build_device_fingerprint(device: torch.device) -> tuple[dict[str, Any], float, float, bool]:
    """Collect cheap hardware and package metadata without running GPU kernels."""
    index = _resolve_device_index(device)
    props = torch.cuda.get_device_properties(index)
    device_name = str(props.name)
    sm_major, sm_minor = torch.cuda.get_device_capability(index)
    vram_gb = round(float(props.total_memory) / (1024**3), 2)
    system_ram_gb = round(float(psutil.virtual_memory().total) / (1024**3), 2)
    torch_version = str(torch.__version__)
    cuda_version = str(torch.version.cuda or "")
    triton_available = _is_module_importable("triton")
    sage_attention_available = (sm_major, sm_minor) >= (8, 0) and _is_module_importable("sageattention")
    is_integrated = device_is_integrated_cuda(device)

    fingerprint = {
        "device_name": device_name,
        "sm_major": int(sm_major),
        "sm_minor": int(sm_minor),
        "torch_version": torch_version,
        "cuda_version": cuda_version,
        "sage_attention_available": sage_attention_available,
        "triton_available": triton_available,
    }
    return fingerprint, vram_gb, system_ram_gb, is_integrated


def probe_gpu_profile(device: Optional[torch.device] = None) -> Optional[GpuAutotuneProfile]:
    """Probe CUDA device capabilities and run lightweight micro-benchmarks."""
    target_device = device or TorchDevice.choose_torch_device()
    if not _is_nvidia_cuda_device(target_device):
        return None

    fingerprint, vram_gb, system_ram_gb, is_integrated = _build_device_fingerprint(target_device)
    sm_major = fingerprint["sm_major"]
    sm_minor = fingerprint["sm_minor"]
    triton_available = fingerprint["triton_available"]
    sage_attention_available = fingerprint["sage_attention_available"]

    prefer_fp16 = _benchmark_prefer_fp16(target_device, sm_major, sm_minor)
    try:
        fp8_compute_supported = bool(device_supports_fp8_matmul(target_device))
    except Exception:
        fp8_compute_supported = False
    int8_compute_supported = (sm_major, sm_minor) >= (8, 0) and triton_available

    probe_dtype = torch.float16 if prefer_fp16 else torch.bfloat16
    best_sdpa_backend = _probe_best_sdpa_backend(target_device, probe_dtype)
    async_weight_streaming_recommended = _recommend_async_weight_streaming(
        vram_gb=vram_gb,
        system_ram_gb=system_ram_gb,
        is_integrated=is_integrated,
    )
    recommended_fbcache_threshold = _recommend_fbcache_threshold(
        sm_major=sm_major,
        sm_minor=sm_minor,
        fp8_compute_supported=fp8_compute_supported,
        sage_attention_available=sage_attention_available,
    )

    return GpuAutotuneProfile(
        device_name=fingerprint["device_name"],
        sm_major=sm_major,
        sm_minor=sm_minor,
        vram_gb=vram_gb,
        system_ram_gb=system_ram_gb,
        torch_version=fingerprint["torch_version"],
        cuda_version=fingerprint["cuda_version"],
        prefer_fp16=prefer_fp16,
        fp8_compute_supported=fp8_compute_supported,
        int8_compute_supported=int8_compute_supported,
        sage_attention_available=sage_attention_available,
        triton_available=triton_available,
        best_sdpa_backend=best_sdpa_backend,
        async_weight_streaming_recommended=async_weight_streaming_recommended,
        recommended_fbcache_threshold=recommended_fbcache_threshold,
    )


def default_cache_path(config: InvokeAIAppConfig) -> Path:
    """Return the default disk cache path for GPU auto-tune profiles."""
    return config.root_path / ".cache" / _CACHE_FILENAME


def load_cached_profile(cache_path: Path, expected_fingerprint: dict[str, Any]) -> Optional[GpuAutotuneProfile]:
    """Load a cached profile if its fingerprint matches ``expected_fingerprint``, else return None."""
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("version") != _CACHE_SCHEMA_VERSION:
            return None
        if raw.get("fingerprint") != expected_fingerprint:
            return None
        return GpuAutotuneProfile.model_validate(raw.get("profile"))
    except (OSError, json.JSONDecodeError, ValidationError, TypeError, ValueError):
        return None


def save_cached_profile(cache_path: Path, profile: GpuAutotuneProfile) -> None:
    """Persist ``profile`` to ``cache_path`` atomically, ignoring all filesystem errors."""
    tmp_path: Optional[Path] = None
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": _CACHE_SCHEMA_VERSION,
            "fingerprint": profile.fingerprint(),
            "profile": profile.model_dump(mode="json"),
        }
        fd, tmp_name = tempfile.mkstemp(prefix=".gpu_autotune.", suffix=".tmp", dir=str(cache_path.parent))
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(tmp_path, cache_path)
        tmp_path = None
    except Exception:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


def probe_or_load_gpu_profile(
    device: Optional[torch.device] = None,
    cache_path: Optional[Path] = None,
) -> Optional[GpuAutotuneProfile]:
    """Return a cached GPU profile matching the current hardware, or probe and cache a new one."""
    target_device = device or TorchDevice.choose_torch_device()
    if not _is_nvidia_cuda_device(target_device):
        return None

    fingerprint, _, _, _ = _build_device_fingerprint(target_device)
    if cache_path is not None:
        cached = load_cached_profile(cache_path, fingerprint)
        if cached is not None:
            return cached

    profile = probe_gpu_profile(target_device)
    if profile is not None and cache_path is not None:
        save_cached_profile(cache_path, profile)
    return profile


def apply_gpu_autotune(
    profile: GpuAutotuneProfile,
    config: InvokeAIAppConfig,
    logger: logging.Logger,
) -> list[str]:
    """Apply safe runtime optimizations from ``profile`` without overriding explicit user settings.

    Only uses thread-safe atomic setters; never mutates process-global SDPA flags or monkeypatches
    ``F.scaled_dot_product_attention`` from a background thread, and respects ``attention_backend: auto``.
    """
    explicit_fields = set(config.model_fields_set)
    applied: list[str] = []

    if "async_weight_streaming" not in explicit_fields and profile.async_weight_streaming_recommended:
        set_async_weight_streaming_enabled(True)
        applied.append("async_weight_streaming")

    if "fp8_compute" not in explicit_fields and profile.fp8_compute_supported:
        set_fp8_matmul_enabled(True)
        applied.append("fp8_compute")

    if "int8_compute" not in explicit_fields and profile.int8_compute_supported:
        set_int8_compute_enabled(True)
        applied.append("int8_compute")

    if "first_block_cache_threshold" not in explicit_fields and profile.recommended_fbcache_threshold > 0.0:
        set_first_block_cache_threshold(profile.recommended_fbcache_threshold)
        applied.append(f"fbcache={profile.recommended_fbcache_threshold:g}")

    _set_active_profile(profile)

    summary = ", ".join(applied) if applied else "none"
    extras: list[str] = []
    if profile.best_sdpa_backend:
        extras.append(f"sdpa={profile.best_sdpa_backend}")
    if profile.sage_attention_available and config.attention_backend != "sage":
        extras.append("sage_attention=available (set attention_backend: sage to enable)")
    extra_suffix = f" ({'; '.join(extras)})" if extras else ""

    logger.info(
        f"GPU auto-tune ({profile.device_name}, sm_{profile.sm_major}{profile.sm_minor}, "
        f"{profile.vram_gb:.1f} GB VRAM, {profile.system_ram_gb:.1f} GB RAM): applied [{summary}]{extra_suffix}"
    )
    return applied


def start_gpu_autotune_background(
    config: InvokeAIAppConfig,
    logger: logging.Logger,
) -> Optional[threading.Thread]:
    """Start GPU capability probing and auto-tuning in a daemon thread without blocking startup."""
    if not config.auto_optimize_gpu:
        return None
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    try:
        device = TorchDevice.choose_torch_device()
    except Exception:
        return None
    if device.type != "cuda":
        return None

    cache_path = default_cache_path(config)

    def _worker() -> None:
        try:
            profile = probe_or_load_gpu_profile(device=device, cache_path=cache_path)
            if profile is not None:
                apply_gpu_autotune(profile, config, logger)
        except Exception as exc:
            logger.debug(f"GPU auto-tune skipped due to error: {exc!r}")

    thread = threading.Thread(target=_worker, name="gpu-autotune", daemon=True)
    thread.start()
    return thread
