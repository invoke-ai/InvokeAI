from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest
import torch

from invokeai.app.services.config.config_default import DefaultInvokeAIAppConfig
from invokeai.app.services.model_manager import ModelManagerService
from invokeai.backend.model_manager.load.model_cache.cache_stats import CacheStats
from invokeai.backend.util.devices import TorchDevice


@pytest.mark.parametrize(
    ("integrated_count", "host_gb", "explicit_max_gb", "expected_gb", "cap_reason"),
    [
        (2, 16, None, 9, "shared integrated CUDA pool"),
        (1, 16, None, 6, "system headroom"),
        (0, 64, None, 22, None),
        (2, 16, 2.5, 2.5, None),
    ],
)
def test_generation_caches_report_one_global_ram_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    integrated_count: int,
    host_gb: int,
    explicit_max_gb: float | None,
    expected_gb: float,
    cap_reason: str | None,
) -> None:
    # Integrated devices report 8 and 10 GiB before working memory. Each discrete device reports 12 GiB.
    gb = 2**30
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    monkeypatch.setattr(TorchDevice, "get_generation_devices", lambda _: devices)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr("invokeai.backend.util.devices.device_is_integrated", lambda d: d.index < integrated_count)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=12 * gb))
    monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", lambda d: (0, (8 + 2 * d.index) * gb))
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=host_gb * gb))
    config = DefaultInvokeAIAppConfig(models_dir=tmp_path, max_cache_ram_gb=explicit_max_gb, device_working_mem_gb=1)
    manager = ModelManagerService.build_model_manager(
        app_config=config,
        model_record_service=Mock(),
        download_queue=Mock(),
        events=Mock(),
        execution_device=devices[0],
    )
    caches = manager.load.ram_caches
    try:
        first, second = caches["cuda:0"], caches["cuda:1"]
        assert first is not second
        assert first.shared_cpu_weights is not None and first.shared_cpu_weights is second.shared_cpu_weights
        for cache in (first, second):
            cache.stats = CacheStats()
            assert cache.stats.cache_size == expected_gb * gb
        if cap_reason is None:
            assert "Capping model cache RAM budget" not in caplog.text
        else:
            assert cap_reason in caplog.text
    finally:
        for cache in caches.values():
            cache.shutdown()
