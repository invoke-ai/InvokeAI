import subprocess
from types import SimpleNamespace

from scripts import report_spark_memory as report


def test_report_exposes_effective_host_availability(monkeypatch):
    monkeypatch.setattr(report, "_host_memory_available", lambda: 321)
    monkeypatch.setattr(
        report.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(
            total=1000,
            available=900,
            free=800,
            used=100,
            percent=10,
        ),
    )
    monkeypatch.setattr(report.psutil, "swap_memory", lambda: SimpleNamespace(total=0, used=0, free=0))
    monkeypatch.setattr(report.torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(report, "_nvidia_smi", lambda: {})
    result = report.build_report(None)
    assert result["system_memory"]["effective_available_bytes"] == 321


def test_nvidia_smi_keeps_snapshots_when_process_query_times_out(monkeypatch):
    monkeypatch.setattr(report.shutil, "which", lambda _: "/usr/bin/nvidia-smi")

    def run(command, **_kwargs):
        arguments = command[1:]
        if "--query-compute-apps=pid,process_name,used_memory" in arguments:
            raise subprocess.TimeoutExpired("nvidia-smi", 5)
        return SimpleNamespace(stdout="snapshot", stderr="", returncode=0)

    monkeypatch.setattr(report.subprocess, "run", run)
    result = report._nvidia_smi()
    assert result["gpu_memory_csv"] == "snapshot"
    assert result["full_output"] == "snapshot"
    assert result["processes_csv"] is None
    assert "timed out" in result["processes_error"]


def test_windows_memory_converts_performance_counters(monkeypatch):
    monkeypatch.setattr(report.os, "name", "nt")

    class Api:
        @staticmethod
        def GetPerformanceInfo(pointer, _size):
            info = pointer._obj
            info.commit_total = 2
            info.commit_limit = 3
            info.commit_peak = 4
            info.physical_total = 5
            info.physical_available = 6
            info.page_size = 4096
            return 1

    monkeypatch.setattr(report.ctypes, "WinDLL", lambda *_args, **_kwargs: Api(), raising=False)
    result = report._windows_memory()
    assert result == {
        "commit_total_bytes": 8192,
        "commit_limit_bytes": 12288,
        "commit_peak_bytes": 16384,
        "physical_total_bytes": 20480,
        "physical_available_bytes": 24576,
    }


def test_windows_memory_reuses_performance_types_across_samples_and_errors(monkeypatch):
    monkeypatch.setattr(report.os, "name", "nt")
    seen: list[tuple[type, type]] = []
    calls = 0

    class Api:
        @staticmethod
        def GetPerformanceInfo(pointer, _size):
            nonlocal calls
            calls += 1
            seen.append((type(pointer._obj), Api.GetPerformanceInfo.argtypes[0]))
            if calls == 2:
                return 0
            pointer._obj.page_size = 4096
            pointer._obj.commit_total = 1
            pointer._obj.commit_limit = 2
            pointer._obj.commit_peak = 2
            pointer._obj.physical_total = 3
            pointer._obj.physical_available = 4
            return 1

    monkeypatch.setattr(report.ctypes, "WinDLL", lambda *_args, **_kwargs: Api(), raising=False)
    monkeypatch.setattr(report.ctypes, "get_last_error", lambda: 0, raising=False)
    monkeypatch.setattr(report.ctypes, "WinError", lambda _error: OSError("failed"), raising=False)

    assert report._windows_memory()["commit_total_bytes"] == 4096
    assert report._windows_memory() == {"error": "failed"}
    assert report._windows_memory()["commit_total_bytes"] == 4096
    assert len({structure for structure, _pointer in seen}) == 1
    assert len({_pointer for _structure, _pointer in seen}) == 1
