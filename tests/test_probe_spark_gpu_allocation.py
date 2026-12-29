import json

import pytest
import torch

from scripts import probe_spark_gpu_allocation as probe


def test_nvidia_cuda_gate_rejects_rocm_and_non_cuda(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        probe._require_nvidia_cuda()

    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", "6.3")
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        probe._require_nvidia_cuda()


def test_nvidia_cuda_gate_accepts_cuda(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", None)
    probe._require_nvidia_cuda()


def test_maximum_allocation_limit_rejects_over_128_gib_before_cuda(monkeypatch):
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: pytest.fail("CUDA should not be checked"))
    monkeypatch.setattr(probe.sys, "argv", ["probe", "--max-gb", "129"])
    with pytest.raises(SystemExit):
        probe.main()


def test_allocation_limit_accepts_over_64_gib_without_allocating(monkeypatch, capsys):
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(probe.torch, "empty", lambda *args, **kwargs: pytest.fail("CUDA allocation should not start"))
    monkeypatch.setattr(probe.sys, "argv", ["probe", "--max-gb", "65"])
    with pytest.raises(SystemExit):
        probe.main()
    assert "CUDA is unavailable" in capsys.readouterr().err


def test_stop_reason_uses_effective_host_floor_and_windows_error():
    sample = {
        "host_available_bytes": 99,
        "effective_available_bytes": 99,
        "windows_memory_error": None,
        "windows_commit_total_bytes": None,
        "windows_commit_limit_bytes": None,
        "cgroup": None,
    }
    assert probe._stop_reason(sample, 100, 0) == "host_available_floor"
    sample["host_available_bytes"] = 1000
    sample["effective_available_bytes"] = 1000
    sample["windows_memory_error"] = "unavailable"
    assert probe._stop_reason(sample, 100, 1) == "windows_commit_unavailable"

    sample["windows_memory_error"] = None
    sample["windows_commit_total_bytes"] = 1000
    sample["windows_commit_limit_bytes"] = 2000
    assert probe._stop_reason(sample, 100, 1001) == "windows_commit_floor"


def test_probe_cleanup_preserves_oom_output(monkeypatch):
    chunks = [object()]
    released = []
    monkeypatch.setattr(probe.gc, "collect", lambda: released.append("gc"))
    monkeypatch.setattr(probe.torch.cuda, "empty_cache", lambda: released.append("empty"))
    probe._release_chunks(chunks, torch.device("cuda:0"))
    assert chunks == []
    assert released == ["gc", "empty"]


def test_probe_cleanup_returns_no_error_when_release_succeeds(monkeypatch):
    monkeypatch.setattr(probe.gc, "collect", lambda: None)
    monkeypatch.setattr(probe.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(probe.torch.cuda, "synchronize", lambda _: None)
    assert probe._release_chunks([], torch.device("cuda:0")) is None


def test_probe_reports_after_oom_and_releases_allocations(monkeypatch, capsys):
    monkeypatch.setattr(probe.torch.version, "cuda", "12.8")
    monkeypatch.setattr(probe.torch.version, "hip", None)
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(probe, "device_is_integrated", lambda _: True)
    monkeypatch.setattr(probe.torch.cuda, "get_device_name", lambda _: "test")
    monkeypatch.setattr(probe.torch.cuda, "mem_get_info", lambda _: (1000, 2000))
    monkeypatch.setattr(probe.torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(probe.torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(probe.torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(probe.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        probe.torch, "empty", lambda *args, **kwargs: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("oom"))
    )
    monkeypatch.setattr(probe, "build_report", lambda label: {"label": label})
    monkeypatch.setattr(probe, "_windows_memory", lambda: None)
    monkeypatch.setattr(probe, "_host_memory_available", lambda: 10**12)
    monkeypatch.setattr(probe, "device_is_integrated", lambda _: True)
    monkeypatch.setattr(probe.sys, "argv", ["probe", "--max-gb", "1", "--min-host-available-gb", "0"])

    assert probe.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["stop_reason"] == "cuda_out_of_memory"
    assert output["cleanup_error"] is None
    assert output["after_cleanup_report"] == {"label": "after-allocation-probe"}


def test_probe_handles_interrupt_during_held_report(monkeypatch, capsys):
    monkeypatch.setattr(probe.torch.version, "cuda", "12.8")
    monkeypatch.setattr(probe.torch.version, "hip", None)
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(probe, "device_is_integrated", lambda _: True)
    monkeypatch.setattr(probe.torch.cuda, "get_device_name", lambda _: "test")
    monkeypatch.setattr(probe.torch.cuda, "mem_get_info", lambda _: (1000, 2000))
    monkeypatch.setattr(probe.torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(probe.torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(probe.torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(probe.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(probe.torch, "empty", lambda *args, **kwargs: torch.tensor([1]))
    monkeypatch.setattr(probe, "_windows_memory", lambda: None)
    monkeypatch.setattr(probe, "_host_memory_available", lambda: 10**12)
    monkeypatch.setattr(probe.sys, "argv", ["probe", "--max-gb", "0.001", "--min-host-available-gb", "0"])

    def report(label):
        if label == "allocation-probe-held":
            raise KeyboardInterrupt
        return {"label": label}

    monkeypatch.setattr(probe, "build_report", report)
    assert probe.main() == 0
    output = json.loads(capsys.readouterr().out)
    assert output["stop_reason"] == "interrupted"
    assert output["after_cleanup_report"] == {"label": "after-allocation-probe"}


def test_probe_handles_interrupt_during_cleanup(monkeypatch, capsys):
    monkeypatch.setattr(probe.torch.version, "cuda", "12.8")
    monkeypatch.setattr(probe.torch.version, "hip", None)
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(probe, "device_is_integrated", lambda _: True)
    monkeypatch.setattr(probe.torch.cuda, "get_device_name", lambda _: "test")
    monkeypatch.setattr(probe.torch.cuda, "mem_get_info", lambda _: (1000, 2000))
    monkeypatch.setattr(probe.torch.cuda, "memory_allocated", lambda _: 0)
    monkeypatch.setattr(probe.torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(probe.torch.cuda, "synchronize", lambda _: None)
    empty_calls = 0

    def empty_cache():
        nonlocal empty_calls
        empty_calls += 1
        if empty_calls == 1:
            raise KeyboardInterrupt

    monkeypatch.setattr(probe.torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(probe.torch, "empty", lambda *args, **kwargs: torch.tensor([1]))
    monkeypatch.setattr(probe, "_windows_memory", lambda: None)
    monkeypatch.setattr(probe, "_host_memory_available", lambda: 10**12)
    monkeypatch.setattr(probe.sys, "argv", ["probe", "--max-gb", "0.001", "--min-host-available-gb", "0"])
    monkeypatch.setattr(probe, "build_report", lambda label: {"label": label})

    assert probe.main() == 1
    output = json.loads(capsys.readouterr().out)
    assert output["stop_reason"] == "interrupted"
    assert output["after_cleanup_report"] == {"label": "after-allocation-probe"}
    assert empty_calls == 2


def test_probe_reports_initial_sample_failure_and_cleans_up(monkeypatch, capsys):
    monkeypatch.setattr(probe.torch.version, "cuda", "12.8")
    monkeypatch.setattr(probe.torch.version, "hip", None)
    monkeypatch.setattr(probe.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(probe, "device_is_integrated", lambda _: True)
    monkeypatch.setattr(probe.torch.cuda, "get_device_name", lambda _: "test")
    monkeypatch.setattr(probe.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(probe.torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(probe, "build_report", lambda label: {"label": label})
    monkeypatch.setattr(probe, "_sample", lambda *_args: (_ for _ in ()).throw(RuntimeError("sample failed")))
    monkeypatch.setattr(probe.sys, "argv", ["probe", "--max-gb", "1", "--min-host-available-gb", "0"])

    assert probe.main() == 1
    output = json.loads(capsys.readouterr().out)
    assert output["stop_reason"] == "probe_error"
    assert output["error"] == "RuntimeError('sample failed')"
    assert output["samples"] == []
    assert output["after_cleanup_report"] == {"label": "after-allocation-probe"}
    assert output["cleanup_error"] is None
