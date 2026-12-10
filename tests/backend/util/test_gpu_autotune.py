"""Unit tests for GPU capability probing, caching, and runtime auto-tuning."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.weight_streaming import (
    is_async_weight_streaming_enabled,
    set_async_weight_streaming_enabled,
)
from invokeai.backend.quantization.fp8_scaled import is_fp8_matmul_enabled, set_fp8_matmul_enabled
from invokeai.backend.quantization.int8_matmul import is_int8_compute_enabled, set_int8_compute_enabled
from invokeai.backend.util import gpu_autotune
from invokeai.backend.util.first_block_cache import get_first_block_cache_threshold, set_first_block_cache_threshold
from invokeai.backend.util.gpu_autotune import (
    GpuAutotuneProfile,
    apply_gpu_autotune,
    get_gpu_autotune_profile,
    load_cached_profile,
    probe_gpu_profile,
    probe_or_load_gpu_profile,
    reset_gpu_autotune_state,
    save_cached_profile,
    start_gpu_autotune_background,
)


@pytest.fixture(autouse=True)
def _reset_autotune_and_overrides():
    reset_gpu_autotune_state()
    set_async_weight_streaming_enabled(None)
    set_fp8_matmul_enabled(None)
    set_int8_compute_enabled(None)
    set_first_block_cache_threshold(None)
    yield
    reset_gpu_autotune_state()
    set_async_weight_streaming_enabled(None)
    set_fp8_matmul_enabled(None)
    set_int8_compute_enabled(None)
    set_first_block_cache_threshold(None)


def _make_t4_profile() -> GpuAutotuneProfile:
    return GpuAutotuneProfile(
        device_name="Tesla T4",
        sm_major=7,
        sm_minor=5,
        vram_gb=15.0,
        system_ram_gb=16.0,
        torch_version="2.6.0+cu124",
        cuda_version="12.4",
        prefer_fp16=True,
        fp8_compute_supported=False,
        int8_compute_supported=False,
        sage_attention_available=False,
        triton_available=True,
        best_sdpa_backend="efficient",
        async_weight_streaming_recommended=True,
        recommended_fbcache_threshold=0.08,
    )


def _make_l4_profile(*, sage_available: bool = True) -> GpuAutotuneProfile:
    return GpuAutotuneProfile(
        device_name="NVIDIA L4",
        sm_major=8,
        sm_minor=9,
        vram_gb=24.0,
        system_ram_gb=32.0,
        torch_version="2.6.0+cu124",
        cuda_version="12.4",
        prefer_fp16=False,
        fp8_compute_supported=True,
        int8_compute_supported=True,
        sage_attention_available=sage_available,
        triton_available=True,
        best_sdpa_backend="flash",
        async_weight_streaming_recommended=True,
        recommended_fbcache_threshold=0.0,
    )


def _make_a100_profile() -> GpuAutotuneProfile:
    return GpuAutotuneProfile(
        device_name="NVIDIA A100-SXM4-80GB",
        sm_major=8,
        sm_minor=0,
        vram_gb=80.0,
        system_ram_gb=83.5,
        torch_version="2.6.0+cu124",
        cuda_version="12.4",
        prefer_fp16=False,
        fp8_compute_supported=False,
        int8_compute_supported=True,
        sage_attention_available=False,
        triton_available=True,
        best_sdpa_backend="flash",
        async_weight_streaming_recommended=False,
        recommended_fbcache_threshold=0.0,
    )


def test_apply_t4_profile_enables_streaming_and_fbcache(caplog: pytest.LogCaptureFixture) -> None:
    profile = _make_t4_profile()
    config = DefaultInvokeAIAppConfig()
    logger = logging.getLogger("test.gpu_autotune.t4")

    with caplog.at_level(logging.INFO, logger=logger.name):
        applied = apply_gpu_autotune(profile, config, logger)

    assert is_async_weight_streaming_enabled() is True
    assert is_fp8_matmul_enabled() is False
    assert is_int8_compute_enabled() is False
    assert get_first_block_cache_threshold() == pytest.approx(0.08)
    assert get_gpu_autotune_profile() == profile
    assert "async_weight_streaming" in applied
    assert "fbcache=0.08" in applied
    assert any(
        "Tesla T4" in rec.message and "sm_75" in rec.message and "sdpa=efficient" in rec.message
        for rec in caplog.records
    )


def test_apply_l4_profile_enables_fp8_int8_streaming_and_logs_sage_hint(
    caplog: pytest.LogCaptureFixture,
) -> None:
    profile = _make_l4_profile(sage_available=True)
    config = DefaultInvokeAIAppConfig()
    logger = logging.getLogger("test.gpu_autotune.l4_sage")

    with caplog.at_level(logging.INFO, logger=logger.name):
        applied = apply_gpu_autotune(profile, config, logger)

    assert is_fp8_matmul_enabled() is True
    assert is_int8_compute_enabled() is True
    assert is_async_weight_streaming_enabled() is True
    assert get_first_block_cache_threshold() == 0.0
    assert get_gpu_autotune_profile() == profile
    assert set(applied) == {"async_weight_streaming", "fp8_compute", "int8_compute"}
    assert any("attention_backend: sage" in rec.message and "sdpa=flash" in rec.message for rec in caplog.records)


def test_apply_a100_profile_enables_int8_only_not_fp8_or_streaming() -> None:
    profile = _make_a100_profile()
    config = DefaultInvokeAIAppConfig()
    logger = logging.getLogger("test.gpu_autotune.a100")

    applied = apply_gpu_autotune(profile, config, logger)

    assert is_int8_compute_enabled() is True
    assert is_fp8_matmul_enabled() is False
    assert is_async_weight_streaming_enabled() is False
    assert get_first_block_cache_threshold() == 0.0
    assert applied == ["int8_compute"]


def test_explicit_user_config_is_never_overridden() -> None:
    profile = _make_l4_profile(sage_available=True)
    profile.recommended_fbcache_threshold = 0.08
    config = DefaultInvokeAIAppConfig(
        fp8_compute=False,
        int8_compute=False,
        async_weight_streaming=False,
        attention_backend="math",
        first_block_cache_threshold=0.0,
    )
    logger = logging.getLogger("test.gpu_autotune.explicit")

    applied = apply_gpu_autotune(profile, config, logger)

    assert applied == []
    assert is_fp8_matmul_enabled() is False
    assert is_int8_compute_enabled() is False
    assert is_async_weight_streaming_enabled() is False
    assert get_first_block_cache_threshold() == 0.0


def test_disk_cache_round_trip_hit_miss_and_corrupt_json(tmp_path: Path) -> None:
    cache_path = tmp_path / ".cache" / "gpu_autotune.json"
    profile = _make_t4_profile()

    save_cached_profile(cache_path, profile)
    assert cache_path.exists()

    # Exact fingerprint match -> hit
    loaded = load_cached_profile(cache_path, profile.fingerprint())
    assert loaded == profile

    # Changed torch version -> miss
    changed_torch = {**profile.fingerprint(), "torch_version": "2.7.0+cu126"}
    assert load_cached_profile(cache_path, changed_torch) is None

    # Changed CUDA version -> miss
    changed_cuda = {**profile.fingerprint(), "cuda_version": "12.6"}
    assert load_cached_profile(cache_path, changed_cuda) is None

    # Changed SM version -> miss
    changed_sm = {**profile.fingerprint(), "sm_major": 8, "sm_minor": 9}
    assert load_cached_profile(cache_path, changed_sm) is None

    # Changed package availability -> miss
    changed_sage = {**profile.fingerprint(), "sage_attention_available": True}
    assert load_cached_profile(cache_path, changed_sage) is None

    # Corrupt JSON -> graceful miss (no exception)
    cache_path.write_text("{not valid json", encoding="utf-8")
    assert load_cached_profile(cache_path, profile.fingerprint()) is None

    # Valid JSON but wrong schema version -> graceful miss
    cache_path.write_text(json.dumps({"version": 999, "fingerprint": profile.fingerprint()}), encoding="utf-8")
    assert load_cached_profile(cache_path, profile.fingerprint()) is None


def test_probe_or_load_uses_cache_hit_and_skips_benchmark(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_path = tmp_path / ".cache" / "gpu_autotune.json"
    cached_profile = _make_l4_profile(sage_available=True)
    save_cached_profile(cache_path, cached_profile)

    monkeypatch.setattr(gpu_autotune, "_is_nvidia_cuda_device", lambda _dev: True)
    monkeypatch.setattr(
        gpu_autotune,
        "_build_device_fingerprint",
        lambda _dev: (cached_profile.fingerprint(), 24.0, 32.0, False),
    )
    probe_spy = MagicMock(side_effect=AssertionError("probe_gpu_profile should not run on cache hit"))
    monkeypatch.setattr(gpu_autotune, "probe_gpu_profile", probe_spy)

    result = probe_or_load_gpu_profile(device=torch.device("cuda", 0), cache_path=cache_path)
    assert result == cached_profile
    probe_spy.assert_not_called()


def test_probe_gpu_profile_classifies_t4_l4_and_a100_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gpu_autotune, "_is_nvidia_cuda_device", lambda _dev: True)
    monkeypatch.setattr(gpu_autotune, "_benchmark_prefer_fp16", lambda _d, maj, _min: maj < 8)
    monkeypatch.setattr(gpu_autotune, "_probe_best_sdpa_backend", lambda _d, _dt: "efficient")
    monkeypatch.setattr(gpu_autotune, "device_is_integrated_cuda", lambda _d: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    # T4: SM 7.5, 16GB VRAM, 16GB RAM
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(name="Tesla T4", total_memory=16 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (7, 5))
    monkeypatch.setattr(gpu_autotune.psutil, "virtual_memory", lambda: SimpleNamespace(total=16 * 1024**3))
    monkeypatch.setattr(gpu_autotune, "_is_module_importable", lambda name: name == "triton")
    monkeypatch.setattr(gpu_autotune, "device_supports_fp8_matmul", lambda _dev: False)

    t4 = probe_gpu_profile(torch.device("cuda", 0))
    assert t4 is not None
    assert t4.prefer_fp16 is True
    assert t4.fp8_compute_supported is False
    assert t4.int8_compute_supported is False
    assert t4.sage_attention_available is False
    assert t4.async_weight_streaming_recommended is True
    assert t4.recommended_fbcache_threshold == 0.08

    # L4: SM 8.9, 24GB VRAM, 32GB RAM, triton + sageattention available
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(name="NVIDIA L4", total_memory=24 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (8, 9))
    monkeypatch.setattr(gpu_autotune.psutil, "virtual_memory", lambda: SimpleNamespace(total=32 * 1024**3))
    monkeypatch.setattr(gpu_autotune, "_is_module_importable", lambda name: name in ("triton", "sageattention"))
    monkeypatch.setattr(gpu_autotune, "device_supports_fp8_matmul", lambda _dev: True)
    monkeypatch.setattr(gpu_autotune, "_probe_best_sdpa_backend", lambda _d, _dt: "flash")

    l4 = probe_gpu_profile(torch.device("cuda", 0))
    assert l4 is not None
    assert l4.prefer_fp16 is False
    assert l4.fp8_compute_supported is True
    assert l4.int8_compute_supported is True
    assert l4.sage_attention_available is True
    assert l4.best_sdpa_backend == "flash"
    assert l4.async_weight_streaming_recommended is True
    assert l4.recommended_fbcache_threshold == 0.0

    # A100: SM 8.0, 80GB VRAM, 80GB RAM
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: SimpleNamespace(name="NVIDIA A100-SXM4-80GB", total_memory=80 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _idx: (8, 0))
    monkeypatch.setattr(gpu_autotune.psutil, "virtual_memory", lambda: SimpleNamespace(total=80 * 1024**3))
    monkeypatch.setattr(gpu_autotune, "_is_module_importable", lambda name: name == "triton")
    monkeypatch.setattr(gpu_autotune, "device_supports_fp8_matmul", lambda _dev: False)

    a100 = probe_gpu_profile(torch.device("cuda", 0))
    assert a100 is not None
    assert a100.prefer_fp16 is False
    assert a100.fp8_compute_supported is False
    assert a100.int8_compute_supported is True
    assert a100.async_weight_streaming_recommended is False
    assert a100.recommended_fbcache_threshold == 0.0


def test_probe_and_background_skip_rocm_cpu_and_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = logging.getLogger("test.gpu_autotune.non_nvidia")
    enabled_cfg = DefaultInvokeAIAppConfig(auto_optimize_gpu=True)

    # ROCm (torch.version.hip is non-None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "6.2.0")
    assert probe_gpu_profile(torch.device("cuda", 0)) is None
    assert start_gpu_autotune_background(enabled_cfg, logger) is None

    # CPU device selected even when CUDA is available
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(gpu_autotune.TorchDevice, "choose_torch_device", classmethod(lambda cls: torch.device("cpu")))
    assert probe_gpu_profile(torch.device("cpu")) is None
    assert start_gpu_autotune_background(enabled_cfg, logger) is None

    # MPS device selected
    monkeypatch.setattr(gpu_autotune.TorchDevice, "choose_torch_device", classmethod(lambda cls: torch.device("mps")))
    assert probe_gpu_profile(torch.device("mps")) is None
    assert start_gpu_autotune_background(enabled_cfg, logger) is None


def test_background_startup_skips_when_disabled_or_no_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    logger = logging.getLogger("test.gpu_autotune.bg_skip")

    # auto_optimize_gpu=False
    disabled_cfg = DefaultInvokeAIAppConfig(auto_optimize_gpu=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert start_gpu_autotune_background(disabled_cfg, logger) is None

    # No CUDA available
    enabled_cfg = DefaultInvokeAIAppConfig(auto_optimize_gpu=True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert start_gpu_autotune_background(enabled_cfg, logger) is None


def test_background_startup_runs_daemon_thread_and_handles_probe_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = logging.getLogger("test.gpu_autotune.bg_run")
    config = DefaultInvokeAIAppConfig(auto_optimize_gpu=True)
    config._root = tmp_path

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(
        gpu_autotune.TorchDevice, "choose_torch_device", classmethod(lambda cls: torch.device("cuda", 0))
    )

    # 1) Probe raises -> thread exits cleanly without crashing
    monkeypatch.setattr(
        gpu_autotune,
        "probe_or_load_gpu_profile",
        MagicMock(side_effect=RuntimeError("simulated CUDA driver error")),
    )
    thread = start_gpu_autotune_background(config, logger)
    assert thread is not None
    assert thread.daemon is True
    assert thread.name == "gpu-autotune"
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert get_gpu_autotune_profile() is None

    # 2) Probe succeeds -> profile applied in background
    profile = _make_t4_profile()
    monkeypatch.setattr(gpu_autotune, "probe_or_load_gpu_profile", MagicMock(return_value=profile))

    thread2 = start_gpu_autotune_background(config, logger)
    assert thread2 is not None
    thread2.join(timeout=5.0)
    assert not thread2.is_alive()
    assert get_gpu_autotune_profile() == profile
    assert is_async_weight_streaming_enabled() is True
    assert get_first_block_cache_threshold() == pytest.approx(0.08)
