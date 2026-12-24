"""`construction_reserver` owns the global-lock policy for a long build that admits memory in steps."""

import threading

import pytest

from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
from tests.backend.model_manager.load.quantized_copy_cache import fake_ram_cache

_CEILING = 5.0


def _held() -> bool:
    return MODEL_LOAD_LOCK.write_lock_held_by_current_thread()


def _competing_writer() -> tuple[threading.Thread, threading.Event]:
    acquired = threading.Event()

    def acquire() -> None:
        with MODEL_LOAD_LOCK.write_lock():
            acquired.set()

    return threading.Thread(target=acquire, daemon=True), acquired


def test_shared_pool_holds_the_writer_across_the_build_and_each_admission() -> None:
    held_during_admission: list[bool] = []
    manager = fake_ram_cache(
        [], host_admission_applies=True, on_admit=lambda: held_during_admission.append(_held())
    ).memory_manager
    competitor, acquired = _competing_writer()

    with manager.construction_reserver() as reserve:
        reserve(0, host_bytes_needed=1)
        competitor.start()
        assert _held()
        reserve(0, host_bytes_needed=2)
        assert not acquired.is_set()

    assert acquired.wait(timeout=_CEILING)
    competitor.join(timeout=_CEILING)
    assert held_during_admission == [True, True]
    assert not _held()


def test_dedicated_memory_takes_the_writer_only_around_each_admission() -> None:
    held_during_admission: list[bool] = []
    manager = fake_ram_cache(
        [], host_admission_applies=False, on_admit=lambda: held_during_admission.append(_held())
    ).memory_manager
    competitor, acquired = _competing_writer()

    with manager.construction_reserver() as reserve:
        assert not _held()
        reserve(0, host_bytes_needed=1)
        assert not _held()
        competitor.start()
        assert acquired.wait(timeout=_CEILING)
        reserve(0, host_bytes_needed=2)

    competitor.join(timeout=_CEILING)
    assert held_during_admission == [True, True]


@pytest.mark.parametrize("shared_pool", [True, False])
def test_reserver_forwards_the_requested_bytes_and_releases_the_writer_when_the_build_fails(
    shared_pool: bool,
) -> None:
    admissions: list[tuple[int, int]] = []
    manager = fake_ram_cache(admissions, host_admission_applies=shared_pool).memory_manager

    with pytest.raises(RuntimeError, match="build failed"):
        with manager.construction_reserver() as reserve:
            reserve(10, host_bytes_needed=20)
            raise RuntimeError("build failed")

    assert admissions == [(10, 20)]
    assert not _held()


@pytest.mark.parametrize("shared_pool", [True, False])
def test_entering_with_the_writer_already_held_fails_instead_of_deadlocking(shared_pool: bool) -> None:
    manager = fake_ram_cache([], host_admission_applies=shared_pool).memory_manager

    with MODEL_LOAD_LOCK.write_lock():
        with pytest.raises(RuntimeError, match="model load writer lock"):
            with manager.construction_reserver():
                pytest.fail("the body must not run")
        assert _held()
