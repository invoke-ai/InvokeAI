"""Tests for asynchronous trash-based model deletion in ModelInstallService."""

import errno
import gc
import shutil
import threading
import time
from pathlib import Path
from typing import Callable

import pytest
from requests.sessions import Session

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.download import DownloadQueueServiceBase
from invokeai.app.services.model_install import ModelInstallService
from invokeai.app.services.model_install.model_install_default import TRASH_DIR_NAME
from invokeai.app.services.model_records import ModelRecordServiceSQL, UnknownModelException
from invokeai.backend.util.logging import InvokeAILogger
from tests.backend.model_manager.model_manager_fixtures import *  # noqa: F403
from tests.fixtures.sqlite_database import create_mock_sqlite_database
from tests.test_nodes import TestEventService


def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for background trash cleanup"
        time.sleep(0.01)


def _make_installer(
    app_config: InvokeAIAppConfig,
    download_queue: DownloadQueueServiceBase,
    session: Session,
) -> ModelInstallService:
    logger = InvokeAILogger.get_logger()
    db = create_mock_sqlite_database(app_config, logger)
    store = ModelRecordServiceSQL(db, logger)
    return ModelInstallService(
        app_config=app_config,
        record_store=store,
        download_queue=download_queue,
        event_bus=TestEventService(),
        session=session,
    )


def test_delete_file_model_moves_to_trash_and_cleans_up_in_background(
    mm2_installer: ModelInstallService,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = mm2_installer.install_path(embedding_file)
    record = mm2_installer.record_store.get_model(key)
    model_path = mm2_app_config.models_path / record.path
    parent_dir = model_path.parent
    trash_dir = mm2_app_config.models_path / TRASH_DIR_NAME
    assert model_path.exists()

    delete_started = threading.Event()
    allow_delete = threading.Event()
    real_delete = mm2_installer._delete_trash_entry

    def blocking_delete(target: Path) -> None:
        delete_started.set()
        allow_delete.wait(timeout=5.0)
        real_delete(target)

    monkeypatch.setattr(mm2_installer, "_delete_trash_entry", blocking_delete)

    gc.collect()
    mm2_installer.delete(key)

    # Immediately after delete(): model path & empty parent are gone, DB record unregistered,
    # and the file is staged in .trash waiting for background cleanup.
    assert not model_path.exists()
    assert not parent_dir.exists()
    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key)
    assert delete_started.wait(timeout=5.0)
    assert len(list(trash_dir.iterdir())) == 1

    allow_delete.set()
    _wait_until(lambda: not list(trash_dir.iterdir()))


def test_delete_directory_model_moves_to_trash_and_cleans_up_in_background(
    mm2_installer: ModelInstallService,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = mm2_installer.install_path(diffusers_dir)
    record = mm2_installer.record_store.get_model(key)
    model_path = mm2_app_config.models_path / record.path
    trash_dir = mm2_app_config.models_path / TRASH_DIR_NAME
    assert model_path.is_dir()

    delete_started = threading.Event()
    allow_delete = threading.Event()
    real_delete = mm2_installer._delete_trash_entry

    def blocking_delete(target: Path) -> None:
        delete_started.set()
        allow_delete.wait(timeout=5.0)
        real_delete(target)

    monkeypatch.setattr(mm2_installer, "_delete_trash_entry", blocking_delete)

    gc.collect()
    mm2_installer.delete(key)

    assert not model_path.exists()
    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key)
    assert delete_started.wait(timeout=5.0)
    trashed = list(trash_dir.iterdir())
    assert len(trashed) == 1
    assert trashed[0].is_dir()

    allow_delete.set()
    _wait_until(lambda: not list(trash_dir.iterdir()))


def test_startup_sweeps_leftover_trash_entries(
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue: DownloadQueueServiceBase,
    mm2_session: Session,
) -> None:
    trash_dir = mm2_app_config.models_path / TRASH_DIR_NAME
    trash_dir.mkdir(parents=True, exist_ok=True)
    leftover_file = trash_dir / "old_file.safetensors"
    leftover_file.write_bytes(b"leftover")
    leftover_dir = trash_dir / "old_dir"
    leftover_dir.mkdir()
    (leftover_dir / "weights.bin").write_bytes(b"weights")

    installer = _make_installer(mm2_app_config, mm2_download_queue, mm2_session)
    installer.start()
    try:
        _wait_until(lambda: not leftover_file.exists() and not leftover_dir.exists())
        assert list(trash_dir.iterdir()) == []
    finally:
        installer.stop()


def test_rename_failure_falls_back_to_synchronous_delete(
    mm2_installer: ModelInstallService,
    embedding_file: Path,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_key = mm2_installer.install_path(embedding_file)
    dir_key = mm2_installer.install_path(diffusers_dir)
    file_path = mm2_app_config.models_path / mm2_installer.record_store.get_model(file_key).path
    dir_path = mm2_app_config.models_path / mm2_installer.record_store.get_model(dir_key).path

    def fail_rename(self: Path, target: Path) -> Path:
        raise OSError(errno.EXDEV, "Invalid cross-device link")

    monkeypatch.setattr(Path, "rename", fail_rename)

    gc.collect()
    mm2_installer.delete(file_key)
    mm2_installer.delete(dir_key)

    assert not file_path.exists()
    assert not file_path.parent.exists()
    assert not dir_path.exists()
    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(file_key)
    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(dir_key)


def test_delete_without_started_worker_cleans_trash_synchronously(
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue: DownloadQueueServiceBase,
    mm2_session: Session,
    embedding_file: Path,
) -> None:
    installer = _make_installer(mm2_app_config, mm2_download_queue, mm2_session)
    # Intentionally do not call installer.start()
    key = installer.install_path(embedding_file)
    model_path = mm2_app_config.models_path / installer.record_store.get_model(key).path
    trash_dir = mm2_app_config.models_path / TRASH_DIR_NAME

    gc.collect()
    installer.delete(key)

    assert not model_path.exists()
    assert not list(trash_dir.iterdir())
    with pytest.raises(UnknownModelException):
        installer.record_store.get_model(key)


def test_trash_worker_survives_oserror_and_continues(
    mm2_installer: ModelInstallService,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trash_dir = mm2_app_config.models_path / TRASH_DIR_NAME
    trash_dir.mkdir(parents=True, exist_ok=True)
    bad_file = trash_dir / "bad.safetensors"
    good_file = trash_dir / "good.safetensors"
    bad_file.write_bytes(b"bad")
    good_file.write_bytes(b"good")

    real_unlink = Path.unlink

    def flaky_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == bad_file:
            raise PermissionError("simulated locked file")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky_unlink)

    assert mm2_installer._enqueue_trash(bad_file)
    assert mm2_installer._enqueue_trash(good_file)

    _wait_until(lambda: not good_file.exists())
    assert bad_file.exists()
    assert mm2_installer._trash_thread is not None
    assert mm2_installer._trash_thread.is_alive()

    # Clean up the simulated bad file after unpatching
    monkeypatch.undo()
    bad_file.unlink(missing_ok=True)


def test_stop_joins_trash_worker_cleanly(
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue: DownloadQueueServiceBase,
    mm2_session: Session,
) -> None:
    installer = _make_installer(mm2_app_config, mm2_download_queue, mm2_session)
    installer.start()
    worker = installer._trash_thread
    assert worker is not None
    assert worker.is_alive()

    installer.stop()

    assert not worker.is_alive()
    assert installer._trash_thread is None


def test_register_orphaned_models_ignores_trash_dir(
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue: DownloadQueueServiceBase,
    mm2_session: Session,
    embedding_file: Path,
    diffusers_dir: Path,
) -> None:
    installer = _make_installer(mm2_app_config, mm2_download_queue, mm2_session)
    trash_dir = mm2_app_config.models_path / TRASH_DIR_NAME
    trash_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(embedding_file, trash_dir / f"trashed_{embedding_file.name}")
    shutil.copytree(diffusers_dir, trash_dir / f"trashed_{diffusers_dir.name}")

    orphan_dir = mm2_app_config.models_path / "orphan_model"
    orphan_dir.mkdir(parents=True, exist_ok=True)
    orphan_file = orphan_dir / embedding_file.name
    shutil.copy2(embedding_file, orphan_file)

    installer._register_orphaned_models()

    registered = installer.record_store.all_models()
    assert len(registered) == 1
    assert (mm2_app_config.models_path / registered[0].path).resolve() == orphan_file.resolve()
