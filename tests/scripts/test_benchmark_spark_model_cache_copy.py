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
