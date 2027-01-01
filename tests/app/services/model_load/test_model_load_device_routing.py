"""Tests that ModelLoadService routes to the per-device cache for the calling thread (multi-GPU)."""

import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.services.config.config_default import InvokeAIAppConfig, get_config
from invokeai.app.services.model_load import checkpoint
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.loader_seams import admission_cache


@pytest.fixture(autouse=True)
def restore_global_device() -> Iterator[None]:
    """`get_config()` is a process-wide singleton; restore `device` so we don't leak a CUDA device
    into later CPU-only tests (e.g. the model-loading suite on the CUDA-less CI runner)."""
    config = get_config()
    original_device = config.device
    try:
        yield
    finally:
        config.device = original_device
        TorchDevice.clear_session_device()


class _FakeCache:
    """Stand-in for ModelCache; ModelLoadService only needs `.execution_device` for keying."""

    def __init__(self, device: str):
        self.execution_device = torch.device(device)


def _build_service() -> tuple[ModelLoadService, _FakeCache, _FakeCache]:
    cache0 = _FakeCache("cuda:0")
    cache1 = _FakeCache("cuda:1")
    service = ModelLoadService(
        app_config=InvokeAIAppConfig(),
        ram_cache=cache0,  # type: ignore[arg-type]
        ram_caches={"cuda:0": cache0, "cuda:1": cache1},  # type: ignore[arg-type]
    )
    return service, cache0, cache1


def test_ram_cache_routes_to_pinned_device():
    """A thread pinned to cuda:1 resolves to that device's cache; the default thread to cuda:0."""
    service, cache0, cache1 = _build_service()

    # The default thread has no session device; point config.device at cuda:0 so it resolves there.
    get_config().device = "cuda:0"
    assert service.ram_cache is cache0

    results: dict[str, object] = {}

    def worker():
        TorchDevice.set_session_device("cuda:1")
        try:
            results["cache"] = service.ram_cache
        finally:
            TorchDevice.clear_session_device()

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert results["cache"] is cache1
    # Main thread is unaffected by the worker's pinning.
    assert service.ram_cache is cache0


def test_ram_caches_exposes_all_devices():
    service, cache0, cache1 = _build_service()
    caches = service.ram_caches
    assert set(caches.keys()) == {"cuda:0", "cuda:1"}
    assert caches["cuda:0"] is cache0
    assert caches["cuda:1"] is cache1


def test_unknown_device_falls_back_to_default():
    """A thread pinned to a device with no cache falls back to the default cache."""
    service, cache0, _ = _build_service()

    results: dict[str, object] = {}

    def worker():
        TorchDevice.set_session_device("cuda:7")
        try:
            results["cache"] = service.ram_cache
        finally:
            TorchDevice.clear_session_device()

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert results["cache"] is cache0


@pytest.mark.parametrize(
    ("device", "integrated_cuda", "refuses"),
    [("cuda:0", True, True), ("cuda:0", False, False), ("cpu", False, False), ("mps", False, False)],
)
def test_path_load_uses_integrated_cuda_host_admission_only(
    tmp_path, monkeypatch: pytest.MonkeyPatch, device: str, integrated_cuda: bool, refuses: bool
) -> None:
    from invokeai.backend.model_manager.load.model_cache import memory_manager
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"weights" * 1024)
    cache = ModelCache(
        execution_device_working_mem_gb=1,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=64,
        execution_device="cpu",
        storage_device="cpu",
        shared_cpu_weights=None,
        logger=MagicMock(),
    )
    cache._logger.logger.getEffectiveLevel.return_value = 20
    cache.put("idle", torch.nn.Linear(1, 1))
    cache._execution_device = torch.device(device)
    cache.memory_manager._release_allocator_blocks_for_reserve = lambda *_args, **_kwargs: False  # type: ignore[method-assign]
    # Hermetic ceiling: on a worker that ran real-CUDA tests first, allocator blocks make the request
    # plausibly satisfiable by eviction (by design) and the up-front refusal would not fire.
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 0)
    host_available = MagicMock(return_value=0)
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: integrated_cuda)
    monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)
    make_room_calls: list[tuple[int, int | None]] = []
    real_make_room = cache.make_room

    def record_make_room(bytes_needed: int, **kwargs):
        make_room_calls.append((bytes_needed, kwargs.get("host_bytes_needed")))
        return real_make_room(bytes_needed, **kwargs)

    cache.make_room = record_make_room  # type: ignore[method-assign]
    service = ModelLoadService(app_config=InvokeAIAppConfig(), ram_cache=cache)
    loader = MagicMock(return_value=torch.nn.Linear(1, 1))

    try:
        if refuses:
            with pytest.raises(torch.OutOfMemoryError, match="host memory") as exc_info:
                service.load_model_from_path(checkpoint, loader=loader)
            assert type(exc_info.value) is torch.OutOfMemoryError
            # The refusal must name what was refused: the path-load has no model record, only the file.
            error_message = str(exc_info.value)
            assert error_message.count(checkpoint.name) == 1
            assert f"Loading model '{checkpoint.name}' failed:" in error_message
            assert make_room_calls == [(0, checkpoint.stat().st_size)]
            loader.assert_not_called()
            # The refusal is decided by the up-front host-admission ceiling: a load that could never
            # fit must not have destroyed the idle cache first.
            assert "idle" in cache._cached_models
        else:
            loaded = service.load_model_from_path(
                checkpoint, loader=loader, estimate_host_bytes=lambda _: pytest.fail("unexpected path size walk")
            )
            loader.assert_called_once_with(checkpoint)
            assert "idle" in cache._cached_models
            # Where the cache applies no host admission, the path load must not ask for it at all
            # (and so never runs the size walk or cap-side eviction on the way in).
            assert make_room_calls == []
            if loaded._first_use_claim is not None:
                loaded._first_use_claim.release()
            host_available.assert_not_called()
    finally:
        cache.shutdown()


@pytest.mark.parametrize(
    ("infected_files", "scan_err", "reason"),
    [(1, False, "potentially infected"), (0, True, "Error scanning")],
)
def test_torch_path_load_aborts_on_scan_failure_unless_explicitly_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, infected_files: int, scan_err: bool, reason: str
) -> None:
    path = tmp_path / "weights.pth"
    torch.save({"weight": torch.ones(1)}, path)
    monkeypatch.setattr(
        checkpoint, "scan_file_path", lambda _: SimpleNamespace(infected_files=infected_files, scan_err=scan_err)
    )
    cache = admission_cache()
    try:
        service = ModelLoadService(InvokeAIAppConfig(unsafe_disable_picklescan=False), cache)
        with pytest.raises(Exception, match=f"{reason}.*Aborting load"):
            service.load_model_from_path(path)

        service = ModelLoadService(InvokeAIAppConfig(unsafe_disable_picklescan=True), cache)
        warnings = []
        monkeypatch.setattr(service._logger, "warning", warnings.append)
        with service.load_model_from_path(path) as weights:
            torch.testing.assert_close(weights["weight"], torch.ones(1))
        assert len(warnings) == 1
        assert reason in warnings[0] and str(path) in warnings[0] and "picklescan is disabled" in warnings[0]
    finally:
        cache.shutdown()


def _integrated_path_load(monkeypatch: pytest.MonkeyPatch, headroom_bytes: int):
    """ModelLoadService on an empty integrated-CUDA cache whose host headroom is pinned to
    `headroom_bytes`, so path-load admission is decided by exact bytes against the file size."""
    from invokeai.backend.model_manager.load.model_cache import memory_manager
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

    cache = ModelCache(
        execution_device_working_mem_gb=1,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=64,
        execution_device="cpu",
        storage_device="cpu",
        shared_cpu_weights=None,
        logger=logging.getLogger(__name__),
    )
    cache._execution_device = torch.device("cuda:0")
    cache.memory_manager._release_allocator_blocks_for_reserve = lambda *_args, **_kwargs: False  # type: ignore[method-assign]
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: headroom_bytes)
    return cache, ModelLoadService(app_config=InvokeAIAppConfig(), ram_cache=cache)


@pytest.mark.parametrize("nested", [False, True])
def test_raw_checkpoint_charges_host_storage_once_without_requesting_device_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, nested: bool
) -> None:
    path = tmp_path / "weights.pt"
    weight = torch.ones(16, 16)
    bias = torch.zeros(16)
    if nested:
        # A slice retains the whole underlying storage. The alias and back-reference add no bytes.
        raw = {"state_dict": {"weight": weight[:2]}, "other": [(weight[1:3], bias)], "epoch": 1}
        raw["metadata"] = raw
    else:
        raw = {"weight": weight, "bias": bias}
    torch.save(raw, path)

    cache, service = _integrated_path_load(monkeypatch, path.stat().st_size)
    try:
        loaded = service.load_model_from_path(path)
        assert loaded.weight_bytes == (16 * 16 + 16) * 4
        assert loaded.compute_device == torch.device("cpu")
        assert loaded.prepare_full_residency(0)
        with caplog.at_level(logging.DEBUG, logger=__name__), loaded:
            assert loaded.resident_weight_bytes == 0
        assert "(cpu_only)" not in caplog.text
        del loaded
        assert cache.clear_unlocked().bytes_freed == (16 * 16 + 16) * 4
    finally:
        cache.shutdown()


def test_path_load_keeps_execution_device_for_movable_dict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class MovableWeights(dict[str, torch.Tensor]):
        def to(self, device: torch.device) -> "MovableWeights":
            self["weight"] = self["weight"].to(device)
            return self

    path = tmp_path / "weights.pt"
    path.write_bytes(b"weights")
    cache, service = _integrated_path_load(monkeypatch, 1024)
    try:
        loaded = service.load_model_from_path(path, loader=lambda _: MovableWeights(weight=torch.ones(1)))
        with loaded.model_in_ram():
            assert loaded.compute_device == torch.device("cuda:0")
    finally:
        cache.shutdown()


def test_path_load_runs_a_torchscript_model_on_the_requested_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "scripted.pt"
    torch.jit.script(torch.nn.Linear(2, 2)).save(path)
    cache, service = _integrated_path_load(monkeypatch, path.stat().st_size)
    try:
        loaded = service.load_model_from_path(
            path, loader=lambda p: torch.jit.load(p, map_location="cpu"), execution_device=torch.device("cpu")
        )
        with loaded as model:
            assert loaded.compute_device == torch.device("cpu")
            assert model(torch.ones(1, 2)).device == torch.device("cpu")
    finally:
        cache.shutdown()


@pytest.mark.parametrize(("headroom_bytes", "admitted"), [(1024, True), (1023, False)])
def test_path_load_admits_exact_fit_and_refuses_one_byte_short(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headroom_bytes: int, admitted: bool
) -> None:
    """The path-load host estimate is byte-exact: a checkpoint whose size equals the live headroom is
    admitted; one byte less is refused before the loader runs, as a torch.OutOfMemoryError naming the
    file and caused by the admission MemoryError."""
    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"\x00" * 1024)
    cache, service = _integrated_path_load(monkeypatch, headroom_bytes)
    loader = MagicMock(return_value=torch.nn.Linear(1, 1))
    try:
        if admitted:
            loaded = service.load_model_from_path(checkpoint, loader=loader)
            loader.assert_called_once_with(checkpoint)
            if loaded._first_use_claim is not None:
                loaded._first_use_claim.release()
        else:
            with pytest.raises(torch.OutOfMemoryError, match="Insufficient host memory") as exc_info:
                service.load_model_from_path(checkpoint, loader=loader)
            refusal = exc_info.value
            assert type(refusal) is torch.OutOfMemoryError
            assert checkpoint.name in str(refusal)
            assert isinstance(refusal.__cause__, MemoryError)
            loader.assert_not_called()
    finally:
        cache.shutdown()


@pytest.mark.parametrize("stage", ["construction", "cache_wrapper"])
@pytest.mark.parametrize("error_type", [MemoryError, torch.OutOfMemoryError])
def test_path_load_translates_post_admission_allocation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, error_type: type[Exception]
) -> None:
    """Both construction and cache wrapping can fail after a successful host admission."""
    from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module

    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"\x00" * 1024)
    cache, service = _integrated_path_load(monkeypatch, 1024)
    error = error_type("allocation failed")
    loader = MagicMock(return_value=torch.nn.Linear(1, 1))
    if stage == "construction":
        loader.side_effect = error
    else:
        monkeypatch.setattr(model_cache_module, "apply_custom_layers_to_model", MagicMock(side_effect=error))

    try:
        with pytest.raises(torch.OutOfMemoryError, match="allocation failed") as exc_info:
            service.load_model_from_path(checkpoint, loader=loader)
        if error_type is MemoryError:
            assert type(exc_info.value) is torch.OutOfMemoryError
            assert str(exc_info.value) == f"Loading model '{checkpoint.name}' failed: {error}"
            assert exc_info.value.__cause__ is error
        else:
            assert exc_info.value is error
        loader.assert_called_once_with(checkpoint)
        with pytest.raises(IndexError):
            cache.get(str(checkpoint))
    finally:
        cache.shutdown()


def test_path_load_host_estimate_skips_subdirectories_without_weights(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The path-load host estimate leaves out subdirectories without torch weight files: a sibling
    `onnx/` dir (like `scheduler/` or `feature_extractor/`) is not what a torch loader opens, and
    counting it inflates — and can falsely refuse — the integrated-CUDA admission figure."""
    from invokeai.backend.model_manager.load.model_cache import memory_manager
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

    gib = 1024**3
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    root_weights = model_dir / "model.safetensors"
    root_weights.write_bytes(b"\x00" * 1024)
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir()
    # Only st_size matters to the walk, so a few KiB is enough to tell a counted folder from a skipped one.
    (onnx_dir / "decoder_model.onnx").write_bytes(b"\x00" * 4096)

    cache = ModelCache(
        execution_device_working_mem_gb=1,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=64,
        execution_device="cpu",
        storage_device="cpu",
        shared_cpu_weights=None,
        logger=MagicMock(),
    )
    cache._logger.logger.getEffectiveLevel.return_value = 20
    cache._execution_device = torch.device("cuda:0")
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: 100 * gib)
    make_room_calls: list[tuple[int, int | None]] = []
    real_make_room = cache.make_room

    def record_make_room(bytes_needed: int, **kwargs):
        make_room_calls.append((bytes_needed, kwargs.get("host_bytes_needed")))
        return real_make_room(bytes_needed, **kwargs)

    cache.make_room = record_make_room  # type: ignore[method-assign]
    service = ModelLoadService(app_config=InvokeAIAppConfig(), ram_cache=cache)
    loader = MagicMock(return_value=torch.nn.Linear(1, 1))

    try:
        loaded = service.load_model_from_path(model_dir, loader=loader)
        if loaded._first_use_claim is not None:
            loaded._first_use_claim.release()
        assert make_room_calls == [(0, root_weights.stat().st_size)]
        loader.assert_called_once_with(model_dir)
    finally:
        cache.shutdown()


def _one_mebibyte_model() -> torch.nn.Module:
    """float32 weights only: exactly 1 MiB, so the cap arithmetic below is exact."""
    return torch.nn.Linear(1024**2 // 4, 1, bias=False)


@pytest.mark.parametrize("construction_fails", [False, True])
def test_path_load_defers_cap_eviction_to_put_even_when_the_file_exceeds_the_remaining_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, construction_fails: bool
) -> None:
    """Admission sizes the file, but only for host headroom: on a device whose cache cap is its own
    budget, eviction stays inside `put()`, sized by the model that was actually built. A 2 MiB file
    that builds a 1 MiB model must not evict an idle 1 MiB model from a 4.5 MiB cap holding three -
    and a construction that then fails must not have evicted anything either."""
    from invokeai.backend.model_manager.load.model_cache import memory_manager
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

    mib = 1024**2
    checkpoint = tmp_path / "weights.safetensors"
    checkpoint.write_bytes(b"\x00" * (2 * mib))
    cache = ModelCache(
        execution_device_working_mem_gb=1,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=64,
        execution_device="cpu",
        storage_device="cpu",
        shared_cpu_weights=None,
        logger=MagicMock(),
    )
    cache._logger.logger.getEffectiveLevel.return_value = 20
    cache.memory_manager.local_ram_cache_size_bytes = 4 * mib + mib // 2
    idle_keys = {"idle_a", "idle_b", "idle_c"}
    for key in sorted(idle_keys):
        cache.put(key, _one_mebibyte_model())
    cache._execution_device = torch.device("cuda:1")
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: False)
    service = ModelLoadService(app_config=InvokeAIAppConfig(), ram_cache=cache)

    def loader(path: Path) -> object:
        # Admission has already run by the time the loader is called, so this is where a
        # pre-construction eviction would show up.
        assert set(cache._cached_models) == idle_keys
        if construction_fails:
            raise RuntimeError("construction failed")
        return _one_mebibyte_model()

    try:
        if construction_fails:
            with pytest.raises(RuntimeError, match="construction failed"):
                service.load_model_from_path(checkpoint, loader=loader)
        else:
            loaded = service.load_model_from_path(checkpoint, loader=loader)
            if loaded._first_use_claim is not None:
                loaded._first_use_claim.release()
        assert idle_keys <= set(cache._cached_models)
    finally:
        cache.shutdown()
