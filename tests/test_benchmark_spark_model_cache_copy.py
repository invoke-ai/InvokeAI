from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.util import devices
from scripts import benchmark_spark_model_cache_copy as benchmark
from scripts.benchmark_spark_model_cache_copy import _timed_model_switch


def test_switch_time_includes_recreating_an_evicted_record(monkeypatch) -> None:
    elapsed = 0
    monkeypatch.setattr("scripts.benchmark_spark_model_cache_copy.time.perf_counter", lambda: elapsed)

    class Cache:
        def __init__(self) -> None:
            self.records: dict[str, str] = {}

        def get(self, key: str) -> str:
            try:
                return self.records[key]
            except KeyError as exc:
                raise IndexError(key) from exc

        def put(self, key: str, value: str) -> None:
            self.records.clear()
            self.records[key] = value

        def lock(self, record: str, working_mem_bytes: int) -> bool:
            nonlocal elapsed
            elapsed += 2
            return True

        def unlock(self, record: str) -> None:
            pass

    cache = Cache()
    created: list[str] = []

    def create(name: str) -> str:
        nonlocal elapsed
        elapsed += 5
        created.append(name)
        return f"record-{name}-{created.count(name)}"

    def switch(name: str):
        with _timed_model_switch(cache, name, lambda: create(name), lambda: None) as (record, settled, total, lock):
            assert settled
            return record, total, lock

    assert switch("a") == ("record-a-1", 7, 2)
    assert switch("a") == ("record-a-1", 2, 2)
    assert switch("b") == ("record-b-1", 7, 2)
    assert switch("a") == ("record-a-2", 7, 2)
    assert created == ["a", "b", "a"]


@pytest.mark.parametrize(
    ("host_gib", "commit_gib", "cuda_gib", "limited"),
    [(2, 8, 8, "host RAM"), (8, 3, 8, "shared memory"), (8, 8, 1, "CUDA memory")],
)
def test_preflight_checks_cpu_weights_and_cuda_copy_before_construction(
    monkeypatch, host_gib: int, commit_gib: int, cuda_gib: int, limited: str
) -> None:
    # At the largest supported width each CPU model and the device copy occupy 1 GiB.
    gib = 2**30
    monkeypatch.setattr(benchmark, "sys", SimpleNamespace(platform="win32", path=[]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="Spark"))
    monkeypatch.setattr(devices, "device_is_integrated", lambda _: True)
    monkeypatch.setattr(devices, "device_has_dedicated_vram", lambda _: False)
    monkeypatch.setattr(devices, "_host_memory_available", lambda: host_gib * gib)
    monkeypatch.setattr(
        devices.TorchDevice, "integrated_cuda_memory_limits", lambda _: (commit_gib * gib, cuda_gib * gib)
    )
    monkeypatch.setattr(benchmark, "_build_synthetic_model", lambda *args: pytest.fail("allocated before preflight"))

    with pytest.raises(RuntimeError, match=f"{limited} headroom"):
        benchmark._run_child(Path.cwd(), device_index=0, width=16384, switches=4, keep_ram_copy=True)
