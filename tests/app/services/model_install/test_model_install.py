"""
Test the model installer
"""

import errno
import gc
import io
import json
import os
import platform
import re
import shutil
import sqlite3
import ssl
import stat
import threading
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Optional
from unittest.mock import MagicMock

import pytest
import torch
from filelock import FileLock
from filelock import Timeout as FileLockTimeout
from pydantic_core import Url
from requests import ConnectionError as RequestsConnectionError
from requests import HTTPError, Request, Response, Timeout
from requests.adapters import BaseAdapter
from requests.exceptions import SSLError
from requests_testadapter import TestAdapter
from safetensors.torch import save_file
from urllib3.exceptions import MaxRetryError, ProtocolError
from urllib3.exceptions import SSLError as Urllib3SSLError
from urllib3.util.ssl_match_hostname import CertificateError

from invokeai.app.invocations.flux.flux_redux import FluxReduxInvocation
from invokeai.app.invocations.sd.ip_adapter import IPAdapterInvocation
from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.config.config_default import URLRegexTokenPair, get_config
from invokeai.app.services.download import DownloadJob, DownloadJobStatus, MultiFileDownloadJob
from invokeai.app.services.events.events_base import EventServiceBase
from invokeai.app.services.events.events_common import (
    ModelInstallCompleteEvent,
    ModelInstallDownloadProgressEvent,
    ModelInstallDownloadsCompleteEvent,
    ModelInstallDownloadStartedEvent,
    ModelInstallErrorEvent,
    ModelInstallPausedEvent,
    ModelInstallStartedEvent,
)
from invokeai.app.services.model_install import (
    HFModelSource,
    ModelInstallService,
    ModelInstallServiceBase,
    install_staging_ledger,
    model_install_default,
)
from invokeai.app.services.model_install.install_staging_ledger import (
    INSTALL_ACTIVE_SENTINEL,
    INSTALL_MARKER_FILENAME,
    INSTALL_MARKER_VERSION,
    INSTALL_RECOVERY_SENTINEL,
    TMPDIR_PREFIX,
    HeldClaim,
    InstallStaging,
    InstallStagingLedger,
)
from invokeai.app.services.model_install.model_install_common import (
    InstallCancellationConflictError,
    InstallDownloadConflictError,
    InstallRecoveryRequiredError,
    InstallStatus,
    InvalidModelConfigException,
    LocalModelSource,
    ModelInstallJob,
    ModelSource,
    URLModelSource,
)
from invokeai.app.services.model_records import ModelRecordChanges, ModelRecordServiceSQL, UnknownModelException
from invokeai.app.util import no_replace
from invokeai.backend.model_manager.configs.external_api import ExternalApiModelConfig
from invokeai.backend.model_manager.metadata import (
    HuggingFaceMetadata,
    ModelMetadataUnavailableError,
    ModelRevisionUnavailableError,
    RemoteModelFile,
)
from invokeai.backend.model_manager.metadata.metadata_base import HF_METADATA_REQUEST_TIMEOUT_SECONDS
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelRepoVariant,
    ModelSourceType,
    ModelType,
)
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from tests.backend.model_manager.model_manager_fixtures import *  # noqa F403
from tests.backend.model_manager.model_manager_fixtures import SDXL_TURBO_COMMIT, TEXTUAL_INVERSION_TESTS_COMMIT
from tests.backend.model_manager.model_metadata.metadata_examples import RepoHFMetadata1
from tests.test_nodes import TestEventService

OS = platform.uname().system


def test_bulk_install_storage_preference_is_part_of_the_job_state(tmp_path: Path) -> None:
    job = ModelInstallJob(
        id=1,
        source=LocalModelSource(path=tmp_path),
        local_path=tmp_path,
        weight_storage_if_supported=True,
        skipped_weight_storage="nvfp4",
    )

    assert job.weight_storage_if_supported
    assert job.skipped_weight_storage == "nvfp4"
    restored = ModelInstallJob.model_validate(job.model_dump())
    assert restored.weight_storage_if_supported
    assert restored.skipped_weight_storage == "nvfp4"


def test_probe_skips_an_unsupported_lora_storage_preference_but_keeps_strict_mode(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path
) -> None:
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
    from invokeai.backend.model_manager.configs.factory import unsupported_weight_storage_preference
    from invokeai.backend.model_manager.taxonomy import ModelType
    from tests.backend.model_manager.configs.test_anima_diffusers_lora_config import ANIMA_LAYERS, _lora_layers

    checkpoint = tmp_path / "anima_lora.safetensors"
    save_file(_lora_layers("transformer.", ANIMA_LAYERS), checkpoint)
    requested = ModelRecordChanges(default_settings=MainModelDefaultSettings(weight_storage="nvfp4", fp8_storage=True))

    with pytest.raises(ValueError, match="Weight storage choice 'nvfp4' is unavailable"):
        mm2_installer._probe(checkpoint, requested)

    identified = mm2_installer._probe(checkpoint, requested, weight_storage_if_supported=True)

    assert identified.type is ModelType.LoRA
    assert unsupported_weight_storage_preference(identified, "nvfp4", True) == "nvfp4"
    assert identified.default_settings is not None
    assert not hasattr(identified.default_settings, "weight_storage")


def test_supported_weight_storage_is_not_reported_as_skipped(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path
) -> None:
    import torch
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
    from invokeai.backend.model_manager.configs.factory import unsupported_weight_storage_preference

    # A Z-Image checkpoint header is sufficient for identification; install itself does not convert its file.
    checkpoint = tmp_path / "z_image.safetensors"
    save_file({"cap_embedder.0.weight": torch.ones(1, dtype=torch.float8_e4m3fn)}, checkpoint)
    requested = ModelRecordChanges(default_settings=MainModelDefaultSettings(weight_storage="nvfp4"))
    identified = mm2_installer._probe(checkpoint, requested, weight_storage_if_supported=True)

    assert identified.default_settings is not None
    assert identified.default_settings.weight_storage == "nvfp4"
    assert unsupported_weight_storage_preference(identified, "nvfp4", True) is None


def test_probe_keeps_other_main_settings_when_skipping_an_unsupported_selector(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path
) -> None:
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
    from invokeai.backend.model_manager.configs.factory import unsupported_weight_storage_preference
    from tests.backend.model_manager.load.ltx2_transformer_fixture import tiny_transformer_checkpoint

    checkpoint = tmp_path / "ltx-2.5-22b-bulk-preference.safetensors"
    save_file({key: tensor.bfloat16() for key, tensor in tiny_transformer_checkpoint().items()}, checkpoint)
    requested = ModelRecordChanges(
        default_settings=MainModelDefaultSettings(weight_storage="dense", fp8_storage=True, steps=37)
    )

    identified = mm2_installer._probe(checkpoint, requested, weight_storage_if_supported=True)

    assert identified.default_settings is not None
    assert identified.default_settings.steps == 37
    assert identified.default_settings.weight_storage is None
    assert identified.default_settings.fp8_storage is None
    assert unsupported_weight_storage_preference(identified, "dense", True) == "dense"


def test_a_narrowed_record_can_skip_only_a_known_selector() -> None:
    from invokeai.backend.model_manager.configs.factory import unsupported_weight_storage_preference
    from invokeai.backend.model_manager.configs.main import Main_Checkpoint_LTX2_Config
    from invokeai.backend.model_manager.load.fp8_capability import weight_storage_options_for_config

    config = Main_Checkpoint_LTX2_Config.model_construct(generation="2.0", variant="dev")

    assert "nvfp4" not in weight_storage_options_for_config(config)
    assert unsupported_weight_storage_preference(config, "nvfp4", True) == "nvfp4"
    assert unsupported_weight_storage_preference(config, "not-a-storage", True) is None


def test_bulk_storage_policy_survives_restore_and_is_kept_for_retry(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings

    assert isinstance(mm2_installer, ModelInstallService)
    source = URLModelSource(url=Url("https://example.com/bulk-model.safetensors"))
    settings = MainModelDefaultSettings(weight_storage="nvfp4")
    staging = mm2_installer._ledger.create_staging(str(source))
    assert staging.tmpdir is not None
    tmpdir = staging.tmpdir
    staging.persist(
        source=source,
        config_in=ModelRecordChanges(default_settings=settings),
        status=InstallStatus.PAUSED,
        download_parts=[],
        resume_files=None,
        recovery_required=False,
        weight_storage_if_supported=True,
    )

    restored: ModelInstallJob | None = None
    try:
        mm2_installer._restore_incomplete_installs()
        [restored] = mm2_installer.get_job_by_source(source)
        assert restored.paused
        assert restored.weight_storage_if_supported
        assert restored.config_in.default_settings is not None
        assert restored.config_in.default_settings.weight_storage == "nvfp4"

        part = DownloadJob(source=source.url, dest=tmpdir / "model.safetensors", resume_required=True)
        restored.download_parts = {part}
        retry = MagicMock()
        monkeypatch.setattr(mm2_installer, "_restart_remote_download", retry)
        mm2_installer.restart_failed(restored)

        retry.assert_called_once_with(restored, source)
        assert restored.weight_storage_if_supported
    finally:
        if restored is not None and restored._staging is not None:
            restored._staging.release_claim()
        shutil.rmtree(tmpdir, ignore_errors=True)


def _claim_path(root: Path) -> Path:
    return root.parent / f".{root.name}{INSTALL_ACTIVE_SENTINEL}"


def _recovery_path(root: Path) -> Path:
    return root.parent / f".{root.name}{INSTALL_RECOVERY_SENTINEL}"


def _read_marker(tmpdir: Path) -> Optional[dict[str, Any]]:
    path = tmpdir / INSTALL_MARKER_FILENAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _stage(job: ModelInstallJob, tmpdir: Optional[Path], models_path: Optional[Path] = None) -> InstallStaging:
    """Give a job built by the test the staging handle the installer creates with every job."""
    root = models_path or (tmpdir.parent if tmpdir is not None else None)
    assert root is not None
    job._staging = InstallStaging(InstallStagingLedger(root, InvokeAILogger.get_logger()), tmpdir)
    return job._staging


def _write_v1_marker(job: ModelInstallJob, status: InstallStatus) -> None:
    """Write the job's staging marker in format version 1, as any release since that format writes it."""
    assert job._staging is not None and job._staging.tmpdir is not None
    marker: dict[str, Any] = {
        "version": 1,
        "source": str(job.source),
        "access_token": getattr(job.source, "access_token", None),
        "config_in": job.config_in.model_dump(),
        "status": status.value,
        "updated_at": "2026-01-01T00:00:00",
        "files": list((job._resume_metadata or {}).values()),
    }
    if job._source_revision is not None:
        marker["revision"] = job._source_revision
    if job._recovery_required:
        marker["recovery_required"] = True
    (job._staging.tmpdir / ".invokeai_install.json").write_text(json.dumps(marker), encoding="utf-8")


def _startup_cleanup(models_path: Path) -> None:
    InstallStagingLedger(models_path, InvokeAILogger.get_logger()).remove_dangling_staging([])


def _fake_move(monkeypatch: pytest.MonkeyPatch, move: Callable[[Path, Path], object]) -> None:
    """Install a move that fails on purpose. Its failures are scripted, so the retry backoff, which gives a real
    Windows file handle time to close, would only add sleep."""
    monkeypatch.setattr(model_install_default, "move", move)
    monkeypatch.setattr(model_install_default, "_MOVE_RETRY_DELAY_SECONDS", 0.0)


def test_registration(mm2_installer: ModelInstallServiceBase, embedding_file: Path) -> None:
    store = mm2_installer.record_store
    matches = store.search_by_attr(model_name="test_embedding")
    assert len(matches) == 0
    key = mm2_installer.register_path(embedding_file)
    # Not raising here is sufficient - key should be UUIDv4
    uuid.UUID(key, version=4)


def test_registration_meta(mm2_installer: ModelInstallServiceBase, embedding_file: Path) -> None:
    store = mm2_installer.record_store
    key = mm2_installer.register_path(embedding_file)
    model_record = store.get_model(key)
    assert model_record is not None
    assert model_record.name == "test_embedding"
    assert model_record.type == ModelType.TextualInversion
    assert Path(model_record.path) == embedding_file
    assert Path(model_record.path).exists()
    assert model_record.base == BaseModelType("sd-1")
    assert model_record.description is None
    assert model_record.source is not None
    assert Path(model_record.source) == embedding_file


def test_registration_meta_override_fail(mm2_installer: ModelInstallServiceBase, embedding_file: Path) -> None:
    with pytest.raises(InvalidModelConfigException):
        mm2_installer.register_path(embedding_file, ModelRecordChanges(name="banana_sushi", type=ModelType("lora")))


def test_registration_meta_override_succeed(mm2_installer: ModelInstallServiceBase, embedding_file: Path) -> None:
    store = mm2_installer.record_store
    key = mm2_installer.register_path(
        embedding_file, ModelRecordChanges(name="banana_sushi", source="fake/repo_id", key="xyzzy")
    )
    model_record = store.get_model(key)
    assert model_record.name == "banana_sushi"
    assert model_record.source == "fake/repo_id"
    assert model_record.key == "xyzzy"


@pytest.mark.parametrize(("setting", "value"), [("fp8_storage", True), ("steps", 37)])
def test_registration_keeps_the_default_settings_sent_with_the_install(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, setting: str, value: bool | int
) -> None:
    """Identification computes a model's default settings; the ones a user picked while installing must survive it."""
    import torch
    from safetensors.torch import save_file

    checkpoint = tmp_path / "qwen_image.safetensors"
    save_file(
        {"img_in.weight": torch.zeros(8, 4), "txt_in.weight": torch.zeros(8, 4), "txt_norm.weight": torch.ones(4)},
        str(checkpoint),
    )

    key = mm2_installer.register_path(checkpoint, ModelRecordChanges(default_settings={setting: value}))

    record = mm2_installer.record_store.get_model(key)
    assert record.default_settings is not None
    assert getattr(record.default_settings, setting) == value


def test_registration_explicit_default_overrides_detected_fp8_and_legacy_alias(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path
) -> None:
    import torch
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings

    checkpoint = tmp_path / "qwen_image_fp8.safetensors"
    save_file(
        {
            "img_in.weight": torch.zeros(8, 4, dtype=torch.float8_e4m3fn),
            "txt_in.weight": torch.zeros(8, 4, dtype=torch.float8_e4m3fn),
            "txt_norm.weight": torch.ones(4),
        },
        str(checkpoint),
    )

    key = mm2_installer.register_path(
        checkpoint,
        ModelRecordChanges(default_settings=MainModelDefaultSettings(weight_storage="default", fp8_storage=True)),
    )

    settings = mm2_installer.record_store.get_model(key).default_settings
    assert settings is not None
    assert settings.weight_storage == "default"
    assert settings.fp8_storage is None


@pytest.mark.parametrize(
    ("selector", "expected_storage"),
    [
        pytest.param("omitted", "fp8", id="legacy-omitted"),
        pytest.param(None, "default", id="explicit-null-reset"),
        pytest.param("default", "default", id="explicit-default"),
        pytest.param("dense", "dense", id="dense"),
        pytest.param("fp8_invokeai", "fp8_invokeai", id="fp8-invokeai"),
        pytest.param("int8", "int8", id="int8"),
        pytest.param("nvfp4", "nvfp4", id="nvfp4"),
    ],
)
def test_z_image_probe_recovers_weight_storage_and_legacy_switch(
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    selector: str | None,
    expected_storage: str,
) -> None:
    import torch
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings, resolve_weight_storage

    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)

    checkpoint = tmp_path / "z_image.safetensors"
    save_file({"cap_embedder.0.weight": torch.ones(1, dtype=torch.float8_e4m3fn)}, str(checkpoint))
    settings = MainModelDefaultSettings(
        fp8_storage=True,
        **({} if selector == "omitted" else {"weight_storage": selector}),
    )
    source = URLModelSource(url=Url(f"https://example.com/{expected_storage}.safetensors"))
    staging = mm2_installer._ledger.create_staging(str(source))
    staging.persist(
        source=source,
        config_in=ModelRecordChanges(default_settings=settings),
        status=InstallStatus.PAUSED,
        download_parts=[],
        resume_files=None,
        recovery_required=False,
    )

    [entry] = [entry for entry in mm2_installer._ledger.recoverable_installs() if entry.source == str(source)]
    recovered_changes = ModelRecordChanges(**(entry.config_in or {}))
    config = mm2_installer._probe(checkpoint, recovered_changes)

    assert config.base == BaseModelType.ZImage
    assert resolve_weight_storage(config.default_settings) == expected_storage


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8", "nvfp4"])
def test_ltx_conversion_choice_survives_resume_and_is_checked_after_probe(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    tmp_path: Path,
    storage: str,
) -> None:
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
    from tests.backend.model_manager.load.ltx2_transformer_fixture import tiny_transformer_checkpoint

    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)

    checkpoint = tmp_path / "ltx-2.5-22b-dev.safetensors"
    save_file({key: tensor.bfloat16() for key, tensor in tiny_transformer_checkpoint().items()}, checkpoint)

    requested_config = ModelRecordChanges(default_settings=MainModelDefaultSettings(weight_storage=storage))
    probed = mm2_installer._probe(checkpoint, requested_config)
    assert probed.base is BaseModelType.LTX2
    assert probed.default_settings is not None
    assert probed.default_settings.weight_storage == storage

    source = URLModelSource(url=Url(f"https://example.com/{uuid.uuid4().hex}.safetensors"))
    staging = mm2_installer._ledger.create_staging(str(source))
    assert staging.tmpdir is not None
    tmpdir = staging.tmpdir
    (tmpdir / "weights.safetensors.downloading").write_bytes(b"partial download")
    staging.persist(
        source=source,
        config_in=requested_config,
        status=InstallStatus.PAUSED,
        download_parts=[],
        resume_files=None,
        recovery_required=False,
    )

    restored: ModelInstallJob | None = None
    try:
        mm2_installer._restore_incomplete_installs()
        [restored] = mm2_installer.get_job_by_source(source)
        assert restored.paused
        restored_probe = mm2_installer._probe(checkpoint, restored.config_in)
        assert restored_probe.default_settings is not None
        assert restored_probe.default_settings.weight_storage == storage
    finally:
        if restored is not None and restored._staging is not None:
            restored._staging.release_claim()
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_install(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    store = mm2_installer.record_store
    key = mm2_installer.install_path(embedding_file)
    model_record = store.get_model(key)
    assert model_record.path.endswith(f"{key}/test_embedding.safetensors")
    assert (mm2_app_config.models_path / model_record.path).exists()
    assert model_record.source == embedding_file.as_posix()


def test_file_install_retries_copy_then_unlink_permission_error(
    mm2_installer: ModelInstallServiceBase,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows can finish shutil.move's copy before failing to unlink its source."""
    original_bytes = embedding_file.read_bytes()
    real_move = shutil.move
    calls = 0

    def copy_then_fail_unlink(src: Path, dst: Path):
        nonlocal calls
        calls += 1
        if calls == 1:
            shutil.copy2(src, dst)
            raise PermissionError("simulated Windows source unlink failure")
        return real_move(src, dst)

    _fake_move(monkeypatch, copy_then_fail_unlink)

    key = mm2_installer.install_path(embedding_file)

    installed = mm2_installer.record_store.get_model(key)
    installed_path = mm2_app_config.models_path / installed.path
    assert installed_path.read_bytes() == original_bytes
    assert not embedding_file.exists()
    assert calls == 1


def test_destination_is_hidden_from_orphan_cleanup_during_install(
    mm2_installer: ModelInstallServiceBase,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invokeai.app.services.orphaned_models import OrphanedModelsService

    orphan_service = OrphanedModelsService(config=mm2_app_config, store=mm2_installer.record_store)
    observations: list[tuple[str, bool, set[str]]] = []
    real_move = shutil.move

    def move_then_scan(src: Path, dst: Path):
        result = real_move(src, dst)
        destination_root = dst.parent
        assert _claim_path(destination_root).exists()
        orphan_keys = {orphan.path for orphan in orphan_service.find_orphaned_models()}
        observations.append((destination_root.name, _recovery_path(destination_root).exists(), orphan_keys))
        return result

    monkeypatch.setattr(model_install_default, "move", move_then_scan)

    mm2_installer.install_path(embedding_file)

    assert len(observations) == 1
    destination_key, has_sentinel, orphan_keys = observations[0]
    assert has_sentinel
    assert destination_key not in orphan_keys
    assert not _recovery_path(mm2_app_config.models_path / destination_key).exists()


def test_managed_local_source_is_hidden_from_orphan_cleanup_during_install(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invokeai.app.services.orphaned_models import OrphanedModelsService

    source_root = mm2_app_config.models_path / f"local-source-{uuid.uuid4().hex}"
    shutil.copytree(diffusers_dir, source_root)
    orphan_service = OrphanedModelsService(config=mm2_app_config, store=mm2_installer.record_store)
    observations: list[tuple[bool, set[str], str]] = []
    real_probe = mm2_installer._probe
    real_move_with_retries = mm2_installer._move_with_retries

    def observe_source_during_operation(
        path: Path, config: ModelRecordChanges, *, weight_storage_if_supported: bool = False
    ):
        assert path == source_root
        protected = _claim_path(source_root).exists()
        orphan_keys = {orphan.path for orphan in orphan_service.find_orphaned_models()}
        delete_result = orphan_service.delete_orphaned_models([source_root.name])[source_root.name]
        observations.append((protected, orphan_keys, delete_result))
        return real_probe(path, config, weight_storage_if_supported=weight_storage_if_supported)

    def observe_source_during_transfer(src: Path, dst: Path) -> None:
        assert _claim_path(source_root).exists()
        real_move_with_retries(src, dst)

    monkeypatch.setattr(mm2_installer, "_probe", observe_source_during_operation)
    monkeypatch.setattr(mm2_installer, "_move_with_retries", observe_source_during_transfer)

    job = mm2_installer.import_model(LocalModelSource(path=source_root, inplace=False))
    assert job is not None
    mm2_installer.wait_for_installs()

    assert observations
    assert observations[0][0]
    assert source_root.name not in observations[0][1]
    assert observations[0][2] == "error: path is reserved by an active install or install recovery"
    assert job.complete
    assert job.config_out is not None
    assert mm2_installer.record_store.get_model(job.config_out.key)
    assert not _claim_path(source_root).exists()
    assert not _recovery_path(source_root).exists()


def test_orphan_delete_claim_prevents_a_local_install_from_starting(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invokeai.app.services.orphaned_models import OrphanedModelsService, orphaned_models_service

    source_root = mm2_app_config.models_path / f"local-source-{uuid.uuid4().hex}"
    shutil.copytree(diffusers_dir, source_root)
    orphan_service = OrphanedModelsService(config=mm2_app_config, store=mm2_installer.record_store)
    real_rmtree = orphaned_models_service.shutil.rmtree
    deletion_claimed = threading.Event()
    release_deletion = threading.Event()
    results: dict[str, str] = {}

    def blocked_rmtree(path: Path) -> None:
        deletion_claimed.set()
        assert release_deletion.wait(timeout=5)
        real_rmtree(path)

    monkeypatch.setattr(orphaned_models_service.shutil, "rmtree", blocked_rmtree)
    delete_thread = threading.Thread(
        target=lambda: results.update(orphan_service.delete_orphaned_models([source_root.name]))
    )
    delete_thread.start()
    try:
        assert deletion_claimed.wait(timeout=5)
        assert _claim_path(source_root).exists()
        with pytest.raises(InstallCancellationConflictError, match="another install or orphan cleanup"):
            mm2_installer.install_path(source_root)
        assert source_root.exists()
    finally:
        release_deletion.set()
        delete_thread.join(timeout=10)

    assert not delete_thread.is_alive()
    assert results[source_root.name] == "deleted"
    assert not source_root.exists()


def test_unregistered_destination_remains_protected_after_registration_failure(
    mm2_installer: ModelInstallServiceBase,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invokeai.app.services.orphaned_models import OrphanedModelsService

    orphan_service = OrphanedModelsService(config=mm2_app_config, store=mm2_installer.record_store)

    def fail_recording(_config: Any) -> None:
        raise RuntimeError("simulated model record failure")

    monkeypatch.setattr(mm2_installer.record_store, "add_model", fail_recording)

    with pytest.raises(RuntimeError, match="simulated model record failure"):
        mm2_installer.install_path(embedding_file)

    protected_roots = [
        path for path in mm2_app_config.models_path.iterdir() if path.is_dir() and _recovery_path(path).exists()
    ]
    assert len(protected_roots) == 1
    recovery_root = protected_roots[0]
    assert list(recovery_root.iterdir())
    assert recovery_root.name not in {orphan.path for orphan in orphan_service.find_orphaned_models()}


@pytest.mark.parametrize("is_directory", [False, True])
def test_rollback_restores_source_across_filesystems_without_overwriting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_directory: bool
) -> None:
    source_root = tmp_path / "source"
    destination_root = tmp_path / "models"
    source_root.mkdir()
    destination_root.mkdir()
    original = source_root / "model"
    if is_directory:
        original.mkdir()
        (original / "weights.safetensors").write_bytes(b"model weights")
    else:
        original.write_bytes(b"model weights")
    moved = destination_root / "model"
    shutil.move(original, moved)
    real_rename_noreplace = model_install_default.rename_noreplace

    def raise_exdev_for_original(src: Path, dst: Path) -> None:
        if src == moved:
            raise OSError(errno.EXDEV, "cross-device link")
        real_rename_noreplace(src, dst)

    monkeypatch.setattr(model_install_default, "rename_noreplace", raise_exdev_for_original)

    ModelInstallService._restore_moved_path(moved, original)

    assert original.exists()
    assert not moved.exists()
    if is_directory:
        assert (original / "weights.safetensors").read_bytes() == b"model weights"
    else:
        assert original.read_bytes() == b"model weights"


def test_startup_cleanup_preserves_interrupted_exdev_restore_artifacts(
    tmp_path: Path,
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
) -> None:
    """Restore scratch has no durable owner record, so startup must leave it for manual inspection."""
    external_source_root = tmp_path / "external-source"
    managed_source_root = mm2_app_config.models_path / "local-source"
    managed_copy_root = mm2_app_config.models_path / "managed-copy"
    external_source_root.mkdir()
    managed_source_root.mkdir()
    managed_copy_root.mkdir()

    artifacts: list[tuple[Path, bytes]] = []
    for source_root in (external_source_root, managed_source_root):
        source = source_root / "model"
        source.write_bytes(b"original source")

        # A hard stop during copy can leave partial bytes, or a complete copy before publication.
        for name, content in (("partial", b"partial"), ("complete", b"complete copy"), ("lookalike", b"unknown owner")):
            scratch = source_root / f".model.restore-{name}-{uuid.uuid4().hex}"
            staged_copy = scratch / "restored"
            staged_copy.parent.mkdir()
            staged_copy.write_bytes(content)
            artifacts.append((staged_copy, content))

        # Publication precedes deletion of the managed copy. A crash can therefore leave both copies.
        managed_copy = managed_copy_root / source_root.name
        managed_copy.write_bytes(b"published copy")
        published = source_root / "published-model"
        published.write_bytes(b"published copy")
        artifacts.extend(((managed_copy, b"published copy"), (published, b"published copy")))

    _startup_cleanup(mm2_app_config.models_path)

    assert all(path.read_bytes() == expected for path, expected in artifacts)


def test_startup_cleanup_preserves_live_exdev_restore_lookalike(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_root = mm2_app_config.models_path / "local-source"
    managed_copy_root = mm2_app_config.models_path / "managed-copy"
    source_root.mkdir()
    managed_copy_root.mkdir()
    original = source_root / "model"
    moved = managed_copy_root / "model"
    moved.write_bytes(b"managed copy")

    copy_started = threading.Event()
    finish_copy = threading.Event()
    real_copy2 = shutil.copy2
    real_rename_noreplace = model_install_default.rename_noreplace

    def pause_copy(src: Path, dst: Path) -> Path:
        real_copy2(src, dst)
        copy_started.set()
        assert finish_copy.wait(timeout=10)
        return dst

    def raise_exdev_for_managed_copy(src: Path, dst: Path) -> None:
        if src == moved:
            raise OSError(errno.EXDEV, "cross-device link")
        real_rename_noreplace(src, dst)

    monkeypatch.setattr(model_install_default, "copy2", pause_copy)
    monkeypatch.setattr(model_install_default, "rename_noreplace", raise_exdev_for_managed_copy)
    errors: list[Exception] = []

    def restore() -> None:
        try:
            ModelInstallService._restore_moved_path(moved, original)
        except Exception as error:
            errors.append(error)

    restore_thread = threading.Thread(target=restore)
    restore_thread.start()
    try:
        assert copy_started.wait(timeout=10)
        staging_dirs = list(source_root.glob(".model.restore-*"))
        assert len(staging_dirs) == 1
        staged_copy = staging_dirs[0] / "restored"

        _startup_cleanup(mm2_app_config.models_path)

        assert staged_copy.read_bytes() == b"managed copy"
        assert moved.read_bytes() == b"managed copy"
    finally:
        finish_copy.set()
        restore_thread.join(timeout=10)

    assert not restore_thread.is_alive()
    assert errors == []
    assert original.read_bytes() == b"managed copy"
    assert not moved.exists()


def test_directory_install_retries_windows_move_failures(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A transient handle failure must not strand a partially moved directory install."""
    expected_files = {
        path.relative_to(diffusers_dir): path.read_bytes() for path in diffusers_dir.rglob("*") if path.is_file()
    }
    real_move = shutil.move
    calls = 0

    def flaky_move(src: Path, dst: Path):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise PermissionError("simulated Windows file-handle race")
        return real_move(src, dst)

    _fake_move(monkeypatch, flaky_move)

    key = mm2_installer.install_path(diffusers_dir)

    model_record = mm2_installer.record_store.get_model(key)
    installed_path = mm2_app_config.models_path / model_record.path
    installed_files = {
        path.relative_to(installed_path): path.read_bytes() for path in installed_path.rglob("*") if path.is_file()
    }
    assert installed_files == expected_files
    assert calls >= 3


def test_directory_install_failure_does_not_leave_partial_destination(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_paths = set(mm2_app_config.models_path.iterdir())

    def fail_first_move(_src: Path, _dst: Path):
        raise PermissionError("simulated Windows file-handle race")

    _fake_move(monkeypatch, fail_first_move)

    with pytest.raises(PermissionError, match="simulated Windows file-handle race"):
        mm2_installer.install_path(diffusers_dir)

    assert set(mm2_app_config.models_path.iterdir()) == existing_paths
    assert list(diffusers_dir.iterdir())
    assert mm2_installer.record_store.all_models() == []


@pytest.mark.parametrize("inplace", [False, True])
def test_folder_of_checkpoints_is_refused_before_anything_moves_or_registers(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig, tmp_path: Path, inplace: bool
) -> None:
    folder = tmp_path / "pack"
    folder.mkdir()
    for name in ("a", "b", "c"):
        save_file({"model.diffusion_model.input_blocks.0.0.weight": torch.zeros(4, 4)}, folder / f"{name}.safetensors")
    mm2_app_config.allow_unknown_models = True
    existing_paths = set(mm2_app_config.models_path.iterdir())

    job = mm2_installer.import_model(LocalModelSource(path=folder, inplace=inplace))
    mm2_installer.wait_for_job(job, timeout=60)

    assert job.status == InstallStatus.ERROR
    assert job.error is not None and "Install the files in it one by one" in job.error
    assert sorted(p.name for p in folder.iterdir()) == ["a.safetensors", "b.safetensors", "c.safetensors"]
    assert set(mm2_app_config.models_path.iterdir()) == existing_paths
    assert mm2_installer.record_store.all_models() == []


@pytest.mark.parametrize(
    ("changes", "advice"),
    [
        pytest.param(None, " Install the files in it one by one, for example by scanning the folder.", id="no-source"),
        pytest.param(
            ModelRecordChanges(source_type=ModelSourceType.Url), " Install the files in it one by one.", id="url"
        ),
        pytest.param(
            ModelRecordChanges(source_type=ModelSourceType.HFRepoID), " Install the files in it one by one.", id="hf"
        ),
    ],
)
def test_folder_of_checkpoints_refusal_advice_follows_the_install_source(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    tmp_path: Path,
    changes: Optional[ModelRecordChanges],
    advice: str,
) -> None:
    """A downloaded staging folder is deleted, so only a local folder is told to scan it."""
    folder = tmp_path / "pack"
    folder.mkdir()
    for name in ("a", "b"):
        save_file({"model.diffusion_model.input_blocks.0.0.weight": torch.zeros(4, 4)}, folder / f"{name}.safetensors")
    mm2_app_config.allow_unknown_models = True

    with pytest.raises(InvalidModelConfigException) as error:
        mm2_installer.install_path(folder, changes)

    assert str(error.value).endswith("it is a folder of model files, not one model Invoke recognizes." + advice)
    assert sorted(p.name for p in folder.iterdir()) == ["a.safetensors", "b.safetensors"]
    assert mm2_installer.record_store.all_models() == []


def test_directory_install_late_move_failure_restores_source_files(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A locked later file must not strand files already removed from a user's import folder."""
    expected_files = {
        path.relative_to(diffusers_dir): path.read_bytes() for path in diffusers_dir.rglob("*") if path.is_file()
    }
    existing_paths = set(mm2_app_config.models_path.iterdir())
    first_item, locked_item, *_ = list(diffusers_dir.iterdir())
    real_move = shutil.move
    moved_first_item = False

    def move_with_locked_source(src: Path, dst: Path):
        nonlocal moved_first_item
        if src == locked_item:
            assert moved_first_item
            raise PermissionError("source file remains locked")
        result = real_move(src, dst)
        if src == first_item:
            moved_first_item = True
        return result

    _fake_move(monkeypatch, move_with_locked_source)

    with pytest.raises(PermissionError, match="source file remains locked"):
        mm2_installer.install_path(diffusers_dir)

    assert moved_first_item
    assert {
        path.relative_to(diffusers_dir): path.read_bytes() for path in diffusers_dir.rglob("*") if path.is_file()
    } == expected_files
    assert set(mm2_app_config.models_path.iterdir()) == existing_paths
    assert mm2_installer.record_store.all_models() == []


def test_directory_install_preserves_collision_during_rollback(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_paths = set(mm2_app_config.models_path.iterdir())
    first_item, locked_item, *_ = list(diffusers_dir.iterdir())
    first_item_is_dir = first_item.is_dir()
    real_move = shutil.move
    moved_first_item = False

    def move_with_recreated_source(src: Path, dst: Path):
        nonlocal moved_first_item
        if src == locked_item:
            recreated = diffusers_dir / first_item.name
            if first_item_is_dir:
                recreated.mkdir()
                (recreated / "new-user-file").write_text("new user file")
            else:
                recreated.write_text("new user file")
            raise PermissionError("later source remains locked")
        if src == first_item:
            if dst.exists():
                raise FileExistsError(dst)
            result = real_move(src, dst)
            moved_first_item = True
            return result
        if dst == first_item and dst.exists():
            raise FileExistsError(dst)
        return real_move(src, dst)

    _fake_move(monkeypatch, move_with_recreated_source)

    with pytest.raises(RuntimeError, match="recovery required") as exc_info:
        mm2_installer.install_path(diffusers_dir)

    assert moved_first_item
    assert "test-diffusers-main" in str(exc_info.value)
    recreated = diffusers_dir / first_item.name
    assert recreated.exists()
    if first_item_is_dir:
        assert (recreated / "new-user-file").read_text() == "new user file"
    else:
        assert recreated.read_text() == "new user file"
    assert str(mm2_app_config.models_path.resolve()) in str(exc_info.value)
    recovery_paths = [path for path in set(mm2_app_config.models_path.iterdir()) - existing_paths if path.is_dir()]
    assert len(recovery_paths) == 1
    recovery_dest = recovery_paths[0]
    preserved_item = recovery_dest / first_item.name
    assert preserved_item.exists()
    assert preserved_item.is_dir() == first_item_is_dir
    assert _recovery_path(recovery_dest).exists()


def test_queued_local_import_rejects_cancel_after_partial_transfer_requires_recovery(
    mm2_installer: ModelInstallServiceBase,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    source_path = tmp_path / embedding_file.name
    shutil.copy2(embedding_file, source_path)
    original_source_bytes = source_path.read_bytes()
    partial_destination_bytes = original_source_bytes[: max(1, len(original_source_bytes) // 2)]
    existing_model_paths = set(mm2_app_config.models_path.iterdir())

    def partial_copy_then_fail(src: Path, dst: Path) -> None:
        assert src == source_path
        dst.write_bytes(partial_destination_bytes)
        raise OSError(errno.ENOSPC, "simulated disk full")

    _fake_move(monkeypatch, partial_copy_then_fail)

    job = installer.import_model(LocalModelSource(path=source_path, inplace=False))
    installer.wait_for_job(job, timeout=10)

    assert job.errored
    assert job.error_type == "InstallRecoveryRequiredError"
    recovery_destinations = [
        path
        for path in set(mm2_app_config.models_path.iterdir()) - existing_model_paths
        if path.is_dir() and _recovery_path(path).exists()
    ]
    assert len(recovery_destinations) == 1
    recovery_file = recovery_destinations[0] / source_path.name
    assert recovery_file.read_bytes() == partial_destination_bytes
    assert source_path.read_bytes() == original_source_bytes

    with pytest.raises(InstallRecoveryRequiredError, match="requires recovery"):
        installer.cancel_job(job)

    assert job.status is InstallStatus.ERROR
    assert job.errored
    assert not job.cancelled
    assert _recovery_path(recovery_destinations[0]).exists()
    assert recovery_file.read_bytes() == partial_destination_bytes
    assert source_path.read_bytes() == original_source_bytes


def test_directory_install_rollback_race_preserves_both_source_artifacts(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_iterdir = Path.iterdir

    def files_first(path: Path):
        items = real_iterdir(path)
        if path == diffusers_dir:
            # Move a file before the locked directory, regardless of filesystem enumeration order.
            return iter(sorted(items, key=lambda item: (not item.is_file(), item.name)))
        return items

    monkeypatch.setattr(Path, "iterdir", files_first)
    items = list(diffusers_dir.iterdir())
    first_item = next(path for path in items if path.is_file())
    locked_item = items[-1]
    original_bytes = first_item.read_bytes()
    real_move = shutil.move
    real_rename_noreplace = model_install_default.rename_noreplace

    def fail_later_move(src: Path, dst: Path):
        if src == locked_item:
            raise PermissionError("later source remains locked")
        return real_move(src, dst)

    def recreate_after_absence_check(src: Path, dst: Path) -> None:
        if dst == first_item:
            dst.write_bytes(b"new user bytes")
        real_rename_noreplace(src, dst)

    _fake_move(monkeypatch, fail_later_move)
    monkeypatch.setattr(model_install_default, "rename_noreplace", recreate_after_absence_check)

    with pytest.raises(model_install_default.InstallRecoveryRequiredError, match="recovery required"):
        mm2_installer.install_path(diffusers_dir)

    assert first_item.read_bytes() == b"new user bytes"
    recovery_dirs = [path for path in mm2_app_config.models_path.iterdir() if path.is_dir() and path.name != "tmp"]
    preserved = [path / first_item.name for path in recovery_dirs if (path / first_item.name).exists()]
    assert len(preserved) == 1
    assert preserved[0].read_bytes() == original_bytes


@pytest.mark.parametrize(
    "unsupported_errno",
    [None, errno.ENOSYS, errno.EOPNOTSUPP],
    ids=["primitive-unavailable", "not-implemented", "operation-unsupported"],
)
def test_directory_install_preserves_recreated_source_when_no_replace_rename_fails(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
    unsupported_errno: int | None,
) -> None:
    real_iterdir = Path.iterdir

    def files_first(path: Path):
        items = real_iterdir(path)
        if path == diffusers_dir:
            return iter(sorted(items, key=lambda item: (not item.is_file(), item.name)))
        return items

    monkeypatch.setattr(Path, "iterdir", files_first)
    first_item = next(path for path in diffusers_dir.iterdir() if path.is_file())
    locked_item = list(diffusers_dir.iterdir())[-1]
    original_bytes = first_item.read_bytes()
    existing_paths = set(mm2_app_config.models_path.iterdir())

    def fail_later_move(src: Path, dst: Path):
        if src == locked_item:
            raise PermissionError("later source remains locked")
        return shutil.move(src, dst)

    def fail_no_replace_after_source_recreation(src: Path, dst: Path) -> None:
        assert src.name == first_item.name
        assert src.parent != diffusers_dir
        assert dst == first_item
        dst.write_bytes(b"concurrently recreated source")
        if unsupported_errno is None:
            raise OSError("atomic no-replace rename is unavailable")
        raise OSError(unsupported_errno, "atomic no-replace rename unsupported", str(dst))

    _fake_move(monkeypatch, fail_later_move)
    monkeypatch.setattr(model_install_default, "rename_noreplace", fail_no_replace_after_source_recreation)

    with pytest.raises(InstallRecoveryRequiredError, match="recovery required") as exc_info:
        mm2_installer.install_path(diffusers_dir)

    assert "atomic no-replace rename" in str(exc_info.value)
    assert first_item.read_bytes() == b"concurrently recreated source"
    recovery_dirs = [path for path in set(mm2_app_config.models_path.iterdir()) - existing_paths if path.is_dir()]
    assert len(recovery_dirs) == 1
    recovery_destination = recovery_dirs[0]
    assert _recovery_path(recovery_destination).exists()
    assert (recovery_destination / first_item.name).read_bytes() == original_bytes


def test_directory_install_does_not_retry_partial_copy(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_item = next(diffusers_dir.iterdir())
    calls = 0

    def partial_copy_then_fail(src: Path, dst: Path):
        nonlocal calls
        calls += 1
        if src == first_item:
            dst.mkdir(parents=True)
            (dst / "unknown-partial").write_text("partial")
            raise PermissionError("copy failed after destination creation")
        return shutil.move(src, dst)

    _fake_move(monkeypatch, partial_copy_then_fail)

    with pytest.raises(RuntimeError, match="recovery required") as exc_info:
        mm2_installer.install_path(diffusers_dir)

    assert calls == 1
    assert first_item.exists()
    assert "recovery required" in str(exc_info.value)


def test_directory_install_retains_unowned_destination_artifact_after_rollback(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing_paths = set(mm2_app_config.models_path.iterdir())
    _, locked_item, *_ = list(diffusers_dir.iterdir())

    def fail_after_unowned_destination_artifact(src: Path, dst: Path):
        if src == locked_item:
            (dst.parent / "unowned-artifact").write_text("created concurrently")
            raise PermissionError("later source remains locked")
        return shutil.move(src, dst)

    _fake_move(monkeypatch, fail_after_unowned_destination_artifact)

    with pytest.raises(RuntimeError, match="recovery required") as exc_info:
        mm2_installer.install_path(diffusers_dir)

    recovery_paths = [path for path in set(mm2_app_config.models_path.iterdir()) - existing_paths if path.is_dir()]
    assert len(recovery_paths) == 1
    recovery_dest = recovery_paths[0]
    assert _recovery_path(recovery_dest).exists()
    assert (recovery_dest / "unowned-artifact").read_text() == "created concurrently"
    assert str(diffusers_dir.resolve()) in str(exc_info.value)
    assert str(recovery_dest.resolve()) in str(exc_info.value)
    assert locked_item.exists()


def test_remote_install_recovery_survives_cleanup_and_restart(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    existing_paths = set(mm2_app_config.models_path.iterdir())
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}recovery-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    shutil.copytree(diffusers_dir, tmpdir, dirs_exist_ok=True)
    failure_file = tmpdir / "zz_partial_failure.txt"
    failure_file.write_bytes(b"source bytes")
    source_files = {path.name: path.read_bytes() for path in tmpdir.iterdir() if path.is_file()}
    source = URLModelSource(url=Url("https://example.com/model.bin"))
    job = ModelInstallJob(
        id=991,
        source=source,
        config_in=ModelRecordChanges(key="tmpinstall_recovery"),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADS_DONE,
    )
    _stage(job, tmpdir)
    _write_v1_marker(job, InstallStatus.DOWNLOADS_DONE)

    def fail_after_partial_transfer(src: Path, dst: Path):
        if src == failure_file:
            dst.write_bytes(b"unrecognized partial destination bytes")
            raise PermissionError("simulated transfer failure after partial destination creation")
        return shutil.move(src, dst)

    real_iterdir = Path.iterdir

    def sorted_source_files(path: Path):
        entries = list(real_iterdir(path))
        return iter(sorted(entries, key=lambda entry: entry.name)) if path == tmpdir else iter(entries)

    monkeypatch.setattr(Path, "iterdir", sorted_source_files)
    _fake_move(monkeypatch, fail_after_partial_transfer)
    real_persist = InstallStaging.persist

    def fail_recovery_marker(staging: InstallStaging, **kwargs: Any) -> None:
        if kwargs["recovery_required"]:
            raise OSError("simulated marker write failure")
        real_persist(staging, **kwargs)

    real_delete_marker = InstallStaging.delete_marker

    def assert_recovery_state_before_marker_delete(staging: InstallStaging) -> None:
        if staging.tmpdir == tmpdir:
            assert _recovery_path(tmpdir).exists() is job._recovery_required
        real_delete_marker(staging)

    monkeypatch.setattr(InstallStaging, "persist", fail_recovery_marker)
    monkeypatch.setattr(InstallStaging, "delete_marker", assert_recovery_state_before_marker_delete)
    mm2_installer._install_jobs.append(job)
    mm2_installer._put_in_queue(job)
    mm2_installer.wait_for_job(job, timeout=10)

    assert job.errored
    assert job.error
    assert job in mm2_installer.list_jobs()
    assert _recovery_path(tmpdir).exists()
    assert INSTALL_RECOVERY_SENTINEL not in {path.name for path in real_iterdir(tmpdir)}
    assert {path.name: path.read_bytes() for path in real_iterdir(tmpdir) if path.is_file()} == source_files
    recovery_files = [
        path
        for path in set(mm2_app_config.models_path.iterdir()) - existing_paths
        if path != tmpdir and path.is_dir() and (path / failure_file.name).exists()
    ]
    assert len(recovery_files) == 1
    recovery_dir = recovery_files[0]
    assert recovery_dir.name == "tmpinstall_recovery"
    assert _recovery_path(recovery_dir).exists()
    assert (recovery_dir / failure_file.name).read_bytes() == b"unrecognized partial destination bytes"

    # Pruning removes terminal job diagnostics from the live service, but it must not remove the recovery roots.
    mm2_installer.prune_jobs()
    assert job not in mm2_installer.list_jobs()
    assert tmpdir.exists()
    assert recovery_dir.exists()

    dangling_tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}dangling-{uuid.uuid4().hex}"
    dangling_tmpdir.mkdir()
    (dangling_tmpdir / "ordinary.tmp").write_bytes(b"discard me")

    restarted_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        session=mm2_session,
    )
    restarted_installer.start()
    try:
        assert restarted_installer._wait_for_restore_complete(timeout=10)
        assert tmpdir.exists()
        assert {path.name: path.read_bytes() for path in real_iterdir(tmpdir) if path.is_file()} == source_files
        assert recovery_dir.exists()
        assert (recovery_dir / failure_file.name).read_bytes() == b"unrecognized partial destination bytes"
        assert dangling_tmpdir.exists() is False
        assert restarted_installer.list_jobs() == []
    finally:
        restarted_installer.stop()
    shutil.rmtree(tmpdir)


def test_cancel_recovery_required_install_preserves_recovery_data(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}recovery-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    downloaded_file = tmpdir / "model.safetensors"
    downloaded_file.write_bytes(b"recoverable source")
    job = ModelInstallJob(
        id=992,
        source=URLModelSource(url=Url("https://example.com/model.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=downloaded_file,
        status=InstallStatus.ERROR,
    )
    _stage(job, tmpdir)
    job._recovery_required = True
    _recovery_path(tmpdir).write_text("preserve", encoding="utf-8")

    with pytest.raises(InstallRecoveryRequiredError, match="requires recovery"):
        mm2_installer.cancel_job(job)

    assert not job.cancelled
    assert downloaded_file.read_bytes() == b"recoverable source"
    assert _recovery_path(tmpdir).exists()


def test_cancelling_leaves_staging_another_owner_claimed_untouched(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}claimed-elsewhere-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    partial = tmpdir / "model.safetensors.downloading"
    partial.write_bytes(b"another owner's download")
    job = ModelInstallJob(
        id=9930,
        source=URLModelSource(url=Url("https://example.com/model.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmpdir)
    _write_v1_marker(job, InstallStatus.PAUSED)
    marker = (tmpdir / INSTALL_MARKER_FILENAME).read_text(encoding="utf-8")

    with HeldClaim(tmpdir):
        mm2_installer.cancel_job(job)

        assert job.cancelled
        assert (tmpdir / INSTALL_MARKER_FILENAME).read_text(encoding="utf-8") == marker
        assert partial.read_bytes() == b"another owner's download"
    shutil.rmtree(tmpdir)


def test_cancel_recovery_sentinel_protects_data_before_job_flag_is_set(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}recovery-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    downloaded_file = tmpdir / "model.safetensors"
    downloaded_file.write_bytes(b"recoverable source")
    job = ModelInstallJob(
        id=993,
        source=URLModelSource(url=Url("https://example.com/model.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=downloaded_file,
        status=InstallStatus.RUNNING,
    )
    _stage(job, tmpdir)
    _recovery_path(tmpdir).write_text("preserve", encoding="utf-8")

    with pytest.raises(InstallRecoveryRequiredError, match="requires recovery"):
        mm2_installer.cancel_job(job)

    assert not job.cancelled
    assert downloaded_file.read_bytes() == b"recoverable source"
    assert _recovery_path(tmpdir).exists()


def _queue_downloaded_job(
    installer: ModelInstallService,
    tmpdir: Path,
    job_id: int,
) -> ModelInstallJob:
    job = ModelInstallJob(
        id=job_id,
        source=URLModelSource(url=Url("https://example.com/model.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADS_DONE,
    )
    _stage(job, tmpdir)
    installer._install_jobs.append(job)
    installer._install_queue.put(job)
    return job


def _write_remote_install_marker(
    installer: ModelInstallService,
    tmpdir: Path,
    job_id: int,
    status: InstallStatus,
) -> Path:
    tmpdir.mkdir(parents=True, exist_ok=True)
    download_path = tmpdir / (
        "weights.safetensors" if status == InstallStatus.DOWNLOADS_DONE else "weights.safetensors.downloading"
    )
    download_path.write_bytes(b"downloaded model" if status == InstallStatus.DOWNLOADS_DONE else b"partial download")
    job = ModelInstallJob(
        id=job_id,
        source=URLModelSource(url=Url("https://example.com/weights.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=status,
    )
    _stage(job, tmpdir)
    _write_v1_marker(job, status)
    return download_path


def test_restore_metadata_timeout_preserves_partial_download_for_retry(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restore-timeout-{uuid.uuid4().hex}"
    tmpdir.mkdir(parents=True)
    partial_path = tmpdir / "weights.safetensors.downloading"
    partial_path.write_bytes(b"partial model")
    source = HFModelSource(repo_id="stabilityai/sdxl-turbo", variant=ModelRepoVariant.Default)
    job = ModelInstallJob(
        id=9906,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(job, tmpdir)
    job._source_revision = SDXL_TURBO_COMMIT
    _write_v1_marker(job, InstallStatus.DOWNLOADING)

    def raise_metadata_timeout(*args: Any, **kwargs: Any) -> None:
        raise Timeout("Hugging Face metadata request timed out")

    assert mm2_installer._session is not None
    monkeypatch.setattr(mm2_installer._session, "get", raise_metadata_timeout)

    mm2_installer._restore_incomplete_installs()

    restored_job = mm2_installer.get_job_by_source(source)[-1]
    assert restored_job.status == InstallStatus.PAUSED
    assert partial_path.read_bytes() == b"partial model"
    marker = _read_marker(tmpdir)
    assert marker is not None
    assert marker["status"] == InstallStatus.PAUSED.value
    assert _claim_path(tmpdir).exists()
    bus = mm2_installer.event_bus
    assert isinstance(bus, TestEventService)
    assert any(isinstance(event, ModelInstallPausedEvent) and event.id == restored_job.id for event in bus.events)


@pytest.mark.parametrize("status_code", [429, 503])
def test_restore_model_info_http_error_preserves_partial_download_for_retry(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    installer = mm2_installer
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restore-model-info-{uuid.uuid4().hex}"
    partial_path = tmpdir / "text_encoder" / "model.safetensors.downloading"
    partial_path.parent.mkdir(parents=True)
    partial_path.write_bytes(b"partial model")
    source = HFModelSource(repo_id="stabilityai/sdxl-turbo", variant=ModelRepoVariant.Default)
    weights_url = (
        f"https://huggingface.co/stabilityai/sdxl-turbo/resolve/{SDXL_TURBO_COMMIT}/text_encoder/model.safetensors"
    )
    resume_metadata = {
        weights_url: {
            "url": weights_url,
            "canonical_url": weights_url,
            "etag": "retained-etag",
            "last_modified": "retained-last-modified",
            "expected_total_bytes": 12,
            "final_url": weights_url,
            "download_path": partial_path.as_posix(),
            "resume_required": True,
            "resume_message": "Resuming previous download.",
        }
    }
    job = ModelInstallJob(
        id=9907,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(job, tmpdir)
    job._resume_metadata = resume_metadata
    job._source_revision = SDXL_TURBO_COMMIT
    _write_v1_marker(job, InstallStatus.DOWNLOADING)

    api_url = f"https://huggingface.co/api/models/stabilityai/sdxl-turbo/revision/{SDXL_TURBO_COMMIT}"
    api_body = b'{"id":"stabilityai/sdxl-turbo","siblings":[{"rfilename":"text_encoder/model.safetensors","size":12}]}'
    real_get = installer._session.get
    api_attempts = 0

    def _response(url: str, code: int, body: bytes = b"") -> Response:
        response = Response()
        response.status_code = code
        response.url = url
        response._content = body
        response.request = Request("GET", url).prepare()
        return response

    def _get(url: str, *args: Any, **kwargs: Any) -> Response:
        nonlocal api_attempts
        if str(url) == api_url:
            api_attempts += 1
            if api_attempts == 1:
                return _response(api_url, status_code)
            return _response(api_url, 200, api_body)
        return real_get(url, *args, **kwargs)

    assert installer._session is not None
    monkeypatch.setattr(installer._session, "get", _get)

    installer._restore_incomplete_installs()

    restored_job = installer.get_job_by_source(source)[-1]
    assert restored_job.status == InstallStatus.PAUSED
    assert partial_path.read_bytes() == b"partial model"
    marker = _read_marker(tmpdir)
    assert marker is not None
    assert marker["status"] == InstallStatus.PAUSED.value
    assert marker["files"][0]["etag"] == "retained-etag"
    assert _claim_path(tmpdir).exists()

    queued: dict[str, Any] = {}

    def _capture_download(**kwargs: Any) -> ModelInstallJob:
        queued.update(kwargs)
        return restored_job

    monkeypatch.setattr(installer._session, "get", _get)
    monkeypatch.setattr(installer, "_enqueue_remote_download", _capture_download)
    installer.resume_job(restored_job)

    assert api_attempts == 2
    assert queued["resume_metadata"] == restored_job._resume_metadata
    assert queued["resume_metadata"][weights_url]["download_path"] == partial_path.as_posix()
    assert partial_path.read_bytes() == b"partial model"


def test_queue_rejection_during_shutdown_preserves_completed_download(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}queue-stop-{uuid.uuid4().hex}"
    partial_path = _write_remote_install_marker(mm2_installer, tmpdir, 9905, InstallStatus.DOWNLOADS_DONE)
    job = ModelInstallJob(
        id=9905,
        source=URLModelSource(url=Url("https://example.com/weights.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADS_DONE,
    )
    _stage(job, tmpdir)
    mm2_installer._install_jobs.append(job)
    mm2_installer._stop_event.set()

    mm2_installer._put_in_queue(job)

    assert job.status == InstallStatus.DOWNLOADS_DONE
    assert partial_path.read_bytes() == b"downloaded model"
    assert _read_marker(tmpdir) is not None


def test_restore_leaves_unvisited_markers_untouched_when_stopping(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    first_tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restore-stop-first-{uuid.uuid4().hex}"
    second_tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restore-stop-second-{uuid.uuid4().hex}"
    first_partial = _write_remote_install_marker(mm2_installer, first_tmpdir, 9901, InstallStatus.DOWNLOADING)
    second_partial = _write_remote_install_marker(mm2_installer, second_tmpdir, 9902, InstallStatus.DOWNLOADING)
    mm2_installer._stop_event.set()

    mm2_installer._restore_incomplete_installs()

    assert first_partial.read_bytes() == b"partial download"
    assert second_partial.read_bytes() == b"partial download"
    assert _read_marker(first_tmpdir) is not None
    assert _read_marker(second_tmpdir) is not None


def test_stop_during_startup_restore_preserves_the_current_download(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restore-stop-active-{uuid.uuid4().hex}"
    partial_path = _write_remote_install_marker(mm2_installer, tmpdir, 9903, InstallStatus.DOWNLOADING)
    restore_started = threading.Event()
    resume_remote_download = mm2_installer._resume_remote_download

    def wait_until_stopping(job: ModelInstallJob, *, operation_reserved: bool = False) -> None:
        restore_started.set()
        assert mm2_installer._stop_event.wait(timeout=5)
        resume_remote_download(job, operation_reserved=operation_reserved)

    monkeypatch.setattr(mm2_installer, "_resume_remote_download", wait_until_stopping)
    mm2_installer._restore_incomplete_installs_async()
    assert restore_started.wait(timeout=5)

    mm2_installer.stop()

    marker = _read_marker(tmpdir)
    assert marker is not None
    assert marker["status"] == InstallStatus.PAUSED.value
    assert partial_path.read_bytes() == b"partial download"
    assert not _claim_path(tmpdir).exists()
    assert mm2_installer._restore_completed_event.is_set()


def test_metadata_chain_falls_back_to_default_revision_after_stop_requested(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The metadata call chain has no stop checkpoint before the variant fallback request."""
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    assert installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restore-stop-metadata-{uuid.uuid4().hex}"
    partial_path = tmpdir / "text_encoder" / "model.safetensors.downloading"
    partial_path.parent.mkdir(parents=True)
    partial_path.write_bytes(b"partial model")
    source = HFModelSource(repo_id="org/repo", variant=ModelRepoVariant.FP16)

    metadata_started = threading.Event()
    release_variant_request = threading.Event()
    requests: list[tuple[str, float]] = []
    metadata_results: list[tuple[list[RemoteModelFile], Any]] = []
    metadata_errors: list[BaseException] = []

    def response(status_code: int, content: bytes = b"", headers: dict[str, str] | None = None) -> Response:
        result = Response()
        result.status_code = status_code
        result.url = "https://huggingface.co/api/models/org/repo"
        result._content = content
        result.headers.update(headers or {})
        result.request = Request("GET", result.url).prepare()
        return result

    def scripted_get(url: str, *, params: dict[str, str] | None = None, timeout: float) -> Response:
        requests.append((url, timeout))
        if len(requests) == 1:
            metadata_started.set()
            assert release_variant_request.wait(timeout=5)
            return response(404, headers={"X-Error-Code": "RevisionNotFound"})
        if len(requests) == 2:
            assert installer._stop_event.is_set()
            return response(
                200,
                content=(b'{"id":"org/repo","siblings":[{"rfilename":"model.safetensors","size":10}]}'),
            )
        raise AssertionError(f"Unexpected metadata request: {url}")

    assert installer._session is not None
    monkeypatch.setattr(installer._session, "get", scripted_get)

    def fetch_metadata() -> None:
        try:
            metadata_results.append(installer._remote_files_from_source(source))
        except BaseException as error:
            metadata_errors.append(error)

    metadata_thread = threading.Thread(target=fetch_metadata)
    metadata_thread.start()
    assert metadata_started.wait(timeout=5)

    try:
        installer._stop_event.set()
    finally:
        release_variant_request.set()
        metadata_thread.join(timeout=10)

    assert not metadata_thread.is_alive()
    assert metadata_errors == []
    assert len(metadata_results) == 1
    assert len(requests) == 2
    assert "/revision/" in requests[0][0]
    assert "/revision/" not in requests[1][0]
    assert all(timeout == HF_METADATA_REQUEST_TIMEOUT_SECONDS for _, timeout in requests)
    assert partial_path.read_bytes() == b"partial model"


def test_shutdown_restore_policy_persists_current_and_resumes_unvisited_on_next_start(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_session: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shutdown pauses the current restore, leaves unvisited markers alone, and startup resumes only non-paused."""
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    assert installer._wait_for_restore_complete(timeout=10)

    markers: dict[Path, tuple[InstallStatus, bytes]] = {}
    for name, status in (
        ("restore-policy-a", InstallStatus.DOWNLOADING),
        ("restore-policy-b", InstallStatus.DOWNLOADING),
        ("restore-policy-user-paused", InstallStatus.PAUSED),
    ):
        tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}{name}-{uuid.uuid4().hex}"
        partial_path = tmpdir / "weights.safetensors.downloading"
        tmpdir.mkdir()
        partial_path.write_bytes(name.encode())
        source = URLModelSource(url=Url(f"https://example.com/{name}.safetensors"))
        job = ModelInstallJob(
            id=9910 + len(markers),
            source=source,
            config_in=ModelRecordChanges(),
            local_path=tmpdir,
            status=status,
        )
        _stage(job, tmpdir)
        _write_v1_marker(job, status)
        markers[tmpdir] = (status, partial_path.read_bytes())

    ordered_active_markers = [
        path
        for path in mm2_app_config.models_path.glob(f"{TMPDIR_PREFIX}*")
        if path in markers and markers[path][0] != InstallStatus.PAUSED
    ]
    assert len(ordered_active_markers) == 2
    interrupted_tmpdir = ordered_active_markers[0]
    interrupted_restore_started = threading.Event()
    original_resume = installer._resume_remote_download

    def interrupt_first_restore(job: ModelInstallJob, *, operation_reserved: bool = False) -> None:
        if job._staging is not None and job._staging.tmpdir == interrupted_tmpdir:
            interrupted_restore_started.set()
            assert installer._stop_event.wait(timeout=5)
        original_resume(job, operation_reserved=operation_reserved)

    monkeypatch.setattr(installer, "_resume_remote_download", interrupt_first_restore)
    installer._restore_incomplete_installs_async()
    assert interrupted_restore_started.wait(timeout=5)
    installer.stop()

    for tmpdir, (original_status, expected_bytes) in markers.items():
        marker = _read_marker(tmpdir)
        assert marker is not None
        assert (tmpdir / "weights.safetensors.downloading").read_bytes() == expected_bytes
        assert not _claim_path(tmpdir).exists()
        if tmpdir == interrupted_tmpdir:
            assert marker["status"] == InstallStatus.PAUSED.value
        else:
            assert marker["status"] == original_status.value

    next_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=installer.record_store,
        download_queue=installer._download_queue,
        event_bus=installer.event_bus,
        session=mm2_session,
    )
    resumed_sources: list[str] = []

    def observe_resume(job: ModelInstallJob, *, operation_reserved: bool = False) -> None:
        resumed_sources.append(str(job.source))

    monkeypatch.setattr(next_installer, "_resume_remote_download", observe_resume)
    next_installer.start()
    try:
        assert next_installer._wait_for_restore_complete(timeout=10)
        explicitly_paused_tmpdir = next(path for path, (status, _) in markers.items() if status == InstallStatus.PAUSED)
        unvisited_tmpdir = next(path for path in ordered_active_markers if path != interrupted_tmpdir)
        assert resumed_sources == [json.loads((unvisited_tmpdir / INSTALL_MARKER_FILENAME).read_text())["source"]]
        restored = {str(job.source): job for job in next_installer.list_jobs()}
        paused_source = json.loads((explicitly_paused_tmpdir / INSTALL_MARKER_FILENAME).read_text())["source"]
        interrupted_source = json.loads((interrupted_tmpdir / INSTALL_MARKER_FILENAME).read_text())["source"]
        assert restored[paused_source].status == InstallStatus.PAUSED
        assert restored[interrupted_source].status == InstallStatus.PAUSED
        assert _read_marker(explicitly_paused_tmpdir)["status"] == InstallStatus.PAUSED.value
        assert _read_marker(interrupted_tmpdir)["status"] == InstallStatus.PAUSED.value
        assert _read_marker(unvisited_tmpdir)["status"] == InstallStatus.DOWNLOADING.value
        for tmpdir, (_, expected_bytes) in markers.items():
            assert (tmpdir / "weights.safetensors.downloading").read_bytes() == expected_bytes
    finally:
        next_installer.stop()


@pytest.mark.timeout(timeout=30, method="thread")
def test_stop_waits_for_startup_restore_exception_handler_before_pending_cleanup(
    mm2_installer: ModelInstallServiceBase,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    handler_started = threading.Event()
    release_handler = threading.Event()
    restore_join_started = threading.Event()
    cleanup_started = threading.Event()
    stop_finished = threading.Event()
    real_error = installer._logger.error

    def _fail_restore() -> None:
        raise RuntimeError("restore failed")

    def _blocked_error(message: str, *args: Any, **kwargs: Any) -> None:
        handler_started.set()
        assert release_handler.wait(timeout=5)
        real_error(message, *args, **kwargs)

    def _observe_cleanup() -> None:
        cleanup_started.set()

    monkeypatch.setattr(installer, "_restore_incomplete_installs", _fail_restore)
    monkeypatch.setattr(installer._logger, "error", _blocked_error)
    monkeypatch.setattr(installer, "_clear_pending_jobs", _observe_cleanup)

    installer._restore_incomplete_installs_async()
    restore_thread = installer._restore_thread
    assert restore_thread is not None
    real_join = restore_thread.join

    def _observe_join(timeout: float | None = None) -> None:
        restore_join_started.set()
        real_join(timeout)

    monkeypatch.setattr(restore_thread, "join", _observe_join)
    try:
        assert handler_started.wait(timeout=5)
        stop_thread = threading.Thread(target=lambda: (installer.stop(), stop_finished.set()))
        stop_thread.start()
        assert restore_join_started.wait(timeout=5)
        assert not cleanup_started.is_set()
        assert not stop_finished.is_set()
        release_handler.set()
        assert cleanup_started.wait(timeout=5)
        assert stop_finished.wait(timeout=5)
        stop_thread.join(timeout=5)
        assert not stop_thread.is_alive()
    finally:
        release_handler.set()


@pytest.mark.parametrize("status", [InstallStatus.PAUSED, InstallStatus.DOWNLOADS_DONE])
def test_stop_preserves_restored_downloads_without_a_multifile_job(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
    status: InstallStatus,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restore-stop-{status.value}-{uuid.uuid4().hex}"
    partial_path = _write_remote_install_marker(mm2_installer, tmpdir, 9904, status)
    resume_metadata = [
        {
            "url": "https://example.com/weights.safetensors",
            "canonical_url": "https://cdn.example.com/weights-v1.safetensors",
            "etag": '"model-v1"',
            "last_modified": "Wed, 01 Jan 2025 00:00:00 GMT",
            "expected_total_bytes": 4096,
            "final_url": "https://cdn.example.com/weights-v1.safetensors",
            "download_path": (tmpdir / "weights.safetensors").as_posix(),
            "resume_required": False,
            "resume_refused": False,
            "resume_message": None,
        }
    ]
    if status == InstallStatus.PAUSED:
        marker_path = tmpdir / INSTALL_MARKER_FILENAME
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        marker["files"] = resume_metadata
        marker_path.write_text(json.dumps(marker), encoding="utf-8")
    queued_jobs: list[ModelInstallJob] = []
    monkeypatch.setattr(mm2_installer, "_put_in_queue", queued_jobs.append)

    mm2_installer._restore_incomplete_installs()
    jobs = mm2_installer.list_jobs()
    assert len(jobs) == 1
    assert jobs[0].status == status
    if status == InstallStatus.DOWNLOADS_DONE:
        assert queued_jobs == jobs

    mm2_installer.stop()

    marker = _read_marker(tmpdir)
    assert marker is not None
    assert marker["status"] == status.value
    if status == InstallStatus.PAUSED:
        assert marker["files"] == resume_metadata
    expected_payload = b"downloaded model" if status == InstallStatus.DOWNLOADS_DONE else b"partial download"
    assert partial_path.read_bytes() == expected_payload
    assert not _claim_path(tmpdir).exists()


def test_service_stop_waits_for_active_install_without_cancelling_it(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}shutdown-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    shutil.copy2(embedding_file, tmpdir / embedding_file.name)
    job = _queue_downloaded_job(installer, tmpdir, 996)

    transfer_started = threading.Event()
    release_transfer = threading.Event()
    clear_started = threading.Event()
    stop_finished = threading.Event()
    stop_errors: list[BaseException] = []
    sentinel_during_transfer: list[bool] = []
    real_move_with_retries = installer._move_with_retries
    real_clear_pending_jobs = installer._clear_pending_jobs

    def blocked_move_with_retries(src: Path, dst: Path) -> None:
        sentinel_during_transfer.append(_recovery_path(tmpdir).exists())
        transfer_started.set()
        assert release_transfer.wait(timeout=5)
        real_move_with_retries(src, dst)

    def observed_clear_pending_jobs() -> None:
        clear_started.set()
        real_clear_pending_jobs()

    def stop_installer() -> None:
        try:
            installer.stop()
        except BaseException as e:
            stop_errors.append(e)
        finally:
            stop_finished.set()

    monkeypatch.setattr(installer, "_move_with_retries", blocked_move_with_retries)
    monkeypatch.setattr(installer, "_clear_pending_jobs", observed_clear_pending_jobs)
    stop_thread = threading.Thread(target=stop_installer)

    try:
        assert transfer_started.wait(timeout=5)
        stop_thread.start()
        assert not stop_finished.wait(timeout=0.05)
        assert not clear_started.is_set()
    finally:
        release_transfer.set()
        if stop_thread.ident is not None:
            stop_thread.join(timeout=10)

    assert not stop_thread.is_alive()
    assert not stop_errors
    assert installer._running is False
    assert job.complete
    assert sentinel_during_transfer == [True]
    assert not tmpdir.exists()


def test_service_stop_preserves_a_job_between_dequeue_and_worker_activation(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    embedding_file: Path,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}shutdown-dequeued-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    shutil.copy2(embedding_file, tmpdir / embedding_file.name)
    installer._lock.acquire()
    job = _queue_downloaded_job(installer, tmpdir, 998)
    stop_finished = threading.Event()
    stop_errors: list[BaseException] = []

    def stop_installer() -> None:
        try:
            installer.stop()
        except BaseException as e:
            stop_errors.append(e)
        finally:
            stop_finished.set()

    stop_thread = threading.Thread(target=stop_installer)

    try:
        deadline = time.monotonic() + 5
        while not installer._install_queue.empty() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert installer._install_queue.empty()
        installer._stop_event.set()
        stop_thread.start()
        assert not stop_finished.wait(timeout=0.05)
        assert tmpdir.exists()
        assert (tmpdir / embedding_file.name).exists()
    finally:
        installer._lock.release()
        if stop_thread.ident is not None:
            stop_thread.join(timeout=10)

    assert not stop_thread.is_alive()
    assert not stop_errors
    assert stop_finished.is_set()
    assert job.downloads_done
    assert tmpdir.exists()
    assert (tmpdir / embedding_file.name).exists()
    marker = _read_marker(tmpdir)
    assert marker is not None
    assert marker["status"] == InstallStatus.DOWNLOADS_DONE.value


def test_cancel_during_install_preflight_waits_for_probe_then_cleans_safely(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}cancel-preflight-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    shutil.copy2(embedding_file, tmpdir / embedding_file.name)
    job = _queue_downloaded_job(installer, tmpdir, 997)

    probe_started = threading.Event()
    release_probe = threading.Event()
    real_probe = installer._probe

    def blocked_probe(path: Path, config: ModelRecordChanges, *, weight_storage_if_supported: bool = False):
        probe_started.set()
        assert release_probe.wait(timeout=5)
        return real_probe(path, config, weight_storage_if_supported=weight_storage_if_supported)

    monkeypatch.setattr(installer, "_probe", blocked_probe)

    try:
        assert probe_started.wait(timeout=5)
        installer.cancel_job(job)
        assert tmpdir.exists()
        assert (tmpdir / embedding_file.name).exists()
        assert not _recovery_path(tmpdir).exists()
    finally:
        release_probe.set()

    assert installer.wait_for_job(job, timeout=10).cancelled
    assert not tmpdir.exists()


@pytest.mark.parametrize("operation", ["restart_failed", "restart_file"])
def test_restart_refuses_recovery_sentinel(
    operation: str,
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}recovery-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    downloaded_file = tmpdir / "model.safetensors"
    downloaded_file.write_bytes(b"recoverable source")
    job = ModelInstallJob(
        id=994,
        source=URLModelSource(url=Url("https://example.com/model.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.ERROR,
    )
    _stage(job, tmpdir)
    _recovery_path(tmpdir).write_text("preserve", encoding="utf-8")
    monkeypatch.setattr(
        mm2_installer, "_remote_files_from_source", lambda *_args, **_kwargs: pytest.fail("restart reached source")
    )

    with pytest.raises(InstallRecoveryRequiredError, match="requires recovery"):
        if operation == "restart_failed":
            mm2_installer.restart_failed(job)
        else:
            mm2_installer.restart_file(job, str(job.source))

    assert job.status is InstallStatus.ERROR
    assert downloaded_file.read_bytes() == b"recoverable source"
    assert _recovery_path(tmpdir).exists()


def test_registering_recovery_root_removes_its_sentinel(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    recovery_root = mm2_app_config.models_path / "recovered-model"
    recovery_root.mkdir()
    shutil.copy2(embedding_file, recovery_root / embedding_file.name)
    sentinel = _recovery_path(recovery_root)
    sentinel.write_text("preserve until registered", encoding="utf-8")

    key = mm2_installer.register_path(recovery_root)

    assert mm2_installer.record_store.get_model(key).path == "recovered-model"
    assert not sentinel.exists()


def test_installing_recovery_root_clears_source_sentinel_after_transfer(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    recovery_root = mm2_app_config.models_path / "recovery-source"
    recovery_root.mkdir()
    shutil.copy2(embedding_file, recovery_root / embedding_file.name)
    sentinel = _recovery_path(recovery_root)
    sentinel.write_text("preserve until transferred", encoding="utf-8")

    key = mm2_installer.install_path(recovery_root)

    assert mm2_installer.record_store.get_model(key).path == key
    assert (mm2_app_config.models_path / key / embedding_file.name).exists()
    assert not sentinel.exists()


def test_startup_scan_skips_recovery_protected_root(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    recovery_root = mm2_app_config.models_path / "recovered-model"
    recovery_root.mkdir()
    shutil.copy2(embedding_file, recovery_root / embedding_file.name)
    sentinel = _recovery_path(recovery_root)
    sentinel.write_text("preserve until manually registered", encoding="utf-8")

    mm2_installer._register_orphaned_models()

    assert mm2_installer.record_store.all_models() == []
    assert sentinel.exists()
    assert (recovery_root / embedding_file.name).exists()


def test_startup_scan_skips_a_model_directory_holding_a_claimed_root(
    mm2_installer: ModelInstallServiceBase, diffusers_dir: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    pipeline = mm2_app_config.models_path / "pipeline-being-written"
    shutil.copytree(diffusers_dir, pipeline)
    claimed_child = next(path for path in pipeline.iterdir() if path.is_dir())
    _claim_path(claimed_child).write_text("2147483647 1.0\n", encoding="ascii")

    mm2_installer._register_orphaned_models()

    assert mm2_installer.record_store.all_models() == []
    assert _claim_path(claimed_child).exists()


def test_registered_model_with_temporary_prefix_survives_startup_cleanup(
    mm2_installer: ModelInstallServiceBase,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue: Any,
) -> None:
    model_key = f"{TMPDIR_PREFIX}registered-model"

    installed_key = mm2_installer.install_path(embedding_file, config=ModelRecordChanges(key=model_key))
    installed_path = mm2_app_config.models_path / mm2_installer.record_store.get_model(installed_key).path

    restarted_installer = ModelInstallService(
        app_config=mm2_app_config, record_store=mm2_installer.record_store, download_queue=mm2_download_queue
    )
    restarted_installer.start()
    restarted_installer.stop()

    assert installed_path.exists()
    assert mm2_installer.record_store.exists(model_key)


def test_install_registration_failure_preserves_complete_recoverable_files(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    mm2_app_config: InvokeAIAppConfig,
) -> None:
    """A database made read-only after startup can reject registration after file moves succeed."""
    expected_files = {
        path.relative_to(diffusers_dir): path.read_bytes() for path in diffusers_dir.rglob("*") if path.is_file()
    }
    existing_paths = set(mm2_app_config.models_path.iterdir())

    store = mm2_installer.record_store
    assert isinstance(store, ModelRecordServiceSQL)
    database = store._queries._database
    # Exercise a genuine SQLite write rejection without changing permissions on any real user database. The
    # pragma is set in read transactions: a write transaction could not even begin while it is on.
    with database.begin(write=False) as conn:
        conn.exec_driver_sql("PRAGMA query_only = ON")
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly database"):
            mm2_installer.install_path(diffusers_dir)
    finally:
        with database.begin(write=False) as conn:
            conn.exec_driver_sql("PRAGMA query_only = OFF")

    assert mm2_installer.record_store.all_models() == []
    new_paths = set(mm2_app_config.models_path.iterdir()) - existing_paths
    # A rollback to the source or a complete unregistered managed folder both preserve recovery.
    recoverable_roots = [diffusers_dir, *new_paths]
    complete_copies = [
        root
        for root in recoverable_roots
        if {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()} == expected_files
    ]
    assert len(complete_copies) == 1
    recovered_key = mm2_installer.register_path(complete_copies[0])
    assert mm2_installer.record_store.get_model(recovered_key).key == recovered_key


@pytest.mark.parametrize(
    ("failure_target", "error_number"),
    [
        pytest.param(
            "directory",
            errno.EINVAL,
            marks=pytest.mark.skipif(
                model_install_default.os.name == "nt", reason="installer skips directory fsync on Windows"
            ),
        ),
        ("file", errno.EIO),
    ],
)
def test_install_fsync_failure_preserves_source_before_transfer(
    failure_target: str,
    error_number: int,
    mm2_installer: ModelInstallServiceBase,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    source_bytes = embedding_file.read_bytes()
    destination_key = f"fsync-{failure_target}"
    real_fsync = model_install_default.os.fsync

    def failing_fsync(fd: int) -> None:
        is_directory = stat.S_ISDIR(model_install_default.os.fstat(fd).st_mode)
        if (failure_target == "directory" and is_directory) or (failure_target == "file" and not is_directory):
            raise OSError(error_number, "scripted fsync failure")
        real_fsync(fd)

    monkeypatch.setattr(model_install_default.os, "fsync", failing_fsync)

    with pytest.raises(OSError) as error:
        mm2_installer.install_path(embedding_file, ModelRecordChanges(key=destination_key))

    destination = mm2_app_config.models_path / destination_key
    assert error.value.errno == error_number
    assert embedding_file.read_bytes() == source_bytes
    assert not mm2_installer.record_store.exists(destination_key)
    assert not destination.exists()
    assert not _recovery_path(destination).exists()


def test_rename(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    store = mm2_installer.record_store
    key = mm2_installer.install_path(embedding_file)
    model_record = store.get_model(key)
    assert model_record.path.endswith(f"{key}/test_embedding.safetensors")
    new_model_record = store.update_model(
        key,
        ModelRecordChanges(name="new model name", base=BaseModelType.StableDiffusion2),
        allow_class_change=True,
    )
    # Renaming the model record shouldn't rename the file
    assert new_model_record.name == "new model name"
    assert model_record.path.endswith(f"{key}/test_embedding.safetensors")


@pytest.mark.parametrize(
    "fixture_name,size,key,destination",
    [
        ("embedding_file", 15440, "foo", "foo/test_embedding.safetensors"),
        ("diffusers_dir", 8241 if OS == "Windows" else 7907, "bar", "bar"),  # EOL chars
    ],
)
def test_background_install(
    mm2_installer: ModelInstallServiceBase,
    fixture_name: str,
    key: str,
    size: int,
    destination: str,
    mm2_app_config: InvokeAIAppConfig,
    request: pytest.FixtureRequest,
) -> None:
    """Note: may want to break this down into several smaller unit tests."""
    path: Path = request.getfixturevalue(fixture_name)
    description = "Test of metadata assignment"
    source = LocalModelSource(path=path, inplace=False)
    job = mm2_installer.import_model(source, config=ModelRecordChanges(key=key, description=description))
    assert job is not None
    assert isinstance(job, ModelInstallJob)

    # See if job is registered properly
    assert job in mm2_installer.get_job_by_source(source)

    # test that the job object tracked installation correctly
    jobs = mm2_installer.wait_for_installs()
    assert len(jobs) > 0
    my_job = [x for x in jobs if x.source == source]
    assert len(my_job) == 1
    assert job == my_job[0]
    assert job.status == InstallStatus.COMPLETED
    assert job.total_bytes == size

    # test that the expected events were issued
    bus: TestEventService = mm2_installer.event_bus
    assert bus
    assert hasattr(bus, "events")

    assert len(bus.events) == 2
    assert isinstance(bus.events[0], ModelInstallStartedEvent)
    assert isinstance(bus.events[1], ModelInstallCompleteEvent)
    assert Path(bus.events[0].source.path) == source
    assert Path(bus.events[1].source.path) == source
    key = bus.events[1].key
    assert key is not None

    # see if the thing actually got installed at the expected location
    model_record = mm2_installer.record_store.get_model(key)
    assert model_record is not None
    assert model_record.path.endswith(destination)
    assert (mm2_app_config.models_path / model_record.path).exists()

    # see if metadata was properly passed through
    assert model_record.description == description

    # see if job filtering works
    assert mm2_installer.get_job_by_source(source)[0] == job

    # see if prune works properly
    mm2_installer.prune_jobs()
    assert not mm2_installer.get_job_by_source(source)


def test_not_inplace_install(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    # An non in-place install will/should call `register_path()` internally
    source = LocalModelSource(path=embedding_file, inplace=False)
    job = mm2_installer.import_model(source)
    mm2_installer.wait_for_installs()
    assert job is not None
    assert job.config_out is not None
    # Non in-place install should _move_ the model from the original location to the models path
    # The model config's path should be different from the original file
    assert Path(job.config_out.path) != embedding_file
    # Original file should _not_ exist after install
    assert not embedding_file.exists()
    assert (mm2_app_config.models_path / job.config_out.path).exists()


def test_inplace_install(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    # An in-place install will/should call `install_path()` internally
    source = LocalModelSource(path=embedding_file, inplace=True)
    job = mm2_installer.import_model(source)
    mm2_installer.wait_for_installs()
    assert job is not None
    assert job.config_out is not None
    # In-place install should not touch the model file, just register it
    # The model config's path should be the same as the original file
    assert Path(job.config_out.path) == embedding_file
    # Model file should still exist after install
    assert embedding_file.exists()
    assert Path(job.config_out.path).exists()


def test_external_install(mm2_installer: ModelInstallServiceBase) -> None:
    config = ModelRecordChanges(name="ChatGPT Image", description="External model", key="chatgpt_image")
    job = mm2_installer.heuristic_import("external://openai/gpt-image-1", config=config)

    mm2_installer.wait_for_installs()

    assert job.status == InstallStatus.COMPLETED
    assert job.config_out is not None
    assert isinstance(job.config_out, ExternalApiModelConfig)
    assert job.config_out.provider_id == "openai"
    assert job.config_out.provider_model_id == "gpt-image-1"
    assert job.config_out.base == BaseModelType.External
    assert job.config_out.type == ModelType.ExternalImageGenerator
    assert job.config_out.source_type == ModelSourceType.External


def test_external_install_is_idempotent(mm2_installer: ModelInstallServiceBase) -> None:
    first_job = mm2_installer.heuristic_import(
        "external://openai/gpt-image-1",
        config=ModelRecordChanges(name="Initial name"),
    )
    mm2_installer.wait_for_installs()

    second_job = mm2_installer.heuristic_import(
        "external://openai/gpt-image-1",
        config=ModelRecordChanges(name="Updated name"),
    )
    mm2_installer.wait_for_installs()

    assert first_job.status == InstallStatus.COMPLETED
    assert second_job.status == InstallStatus.COMPLETED
    assert first_job.config_out is not None
    assert second_job.config_out is not None
    assert first_job.config_out.key == second_job.config_out.key

    external_models = mm2_installer.record_store.search_by_attr(
        base_model=BaseModelType.External,
        model_type=ModelType.ExternalImageGenerator,
    )
    assert len(external_models) == 1
    assert isinstance(external_models[0], ExternalApiModelConfig)
    assert external_models[0].name == "Updated name"


def test_delete_install(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    store = mm2_installer.record_store
    key = mm2_installer.install_path(embedding_file)  # non in-place install
    model_record = store.get_model(key)
    assert (mm2_app_config.models_path / model_record.path).exists()
    assert not embedding_file.exists()
    # ensure file handles are released on Windows
    gc.collect()
    mm2_installer.delete(key)
    # after deletion, installed copy should not exist
    assert not (mm2_app_config.models_path / model_record.path).exists()
    with pytest.raises(UnknownModelException):
        store.get_model(key)


def test_delete_register(
    mm2_installer: ModelInstallServiceBase, embedding_file: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    store = mm2_installer.record_store
    key = mm2_installer.register_path(embedding_file)  # in-place install
    model_record = store.get_model(key)
    assert Path(model_record.path).exists()
    assert embedding_file.exists()
    mm2_installer.delete(key)
    assert Path(model_record.path).exists()
    with pytest.raises(UnknownModelException):
        store.get_model(key)


def _install_diffusers_folder(installer: ModelInstallServiceBase, diffusers_dir: Path, config: InvokeAIAppConfig):
    """Install the diffusers fixture into the models directory; return its key and its folder there."""
    key = installer.install_path(diffusers_dir)  # non in-place install: the folder is moved
    folder = config.models_path / installer.record_store.get_model(key).path
    assert folder.is_dir()
    assert installer.record_store.get_model(key).type == ModelType.Main
    return key, folder


def test_delete_removes_a_recognized_folder_nothing_else_uses(
    mm2_installer: ModelInstallServiceBase, diffusers_dir: Path, mm2_app_config: InvokeAIAppConfig
) -> None:
    key, folder = _install_diffusers_folder(mm2_installer, diffusers_dir, mm2_app_config)
    gc.collect()

    mm2_installer.delete(key)

    assert not folder.exists()
    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key)


def test_delete_keeps_a_folder_holding_another_models_file(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
) -> None:
    key, folder = _install_diffusers_folder(mm2_installer, diffusers_dir, mm2_app_config)
    inner_file = folder / "inner_embedding.safetensors"
    shutil.copy(embedding_file, inner_file)
    inner_key = mm2_installer.register_path(inner_file)  # in place

    mm2_installer.delete(key)

    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key)
    assert mm2_installer.record_store.get_model(inner_key).type == ModelType.TextualInversion
    assert inner_file.exists()
    assert (folder / "model_index.json").exists()
    assert (folder / "unet" / "diffusion_pytorch_model.safetensors").exists()


def test_delete_keeps_a_folder_a_record_that_no_longer_validates_uses(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
) -> None:
    key, folder = _install_diffusers_folder(mm2_installer, diffusers_dir, mm2_app_config)
    inner_file = folder / "inner_embedding.safetensors"
    shutil.copy(embedding_file, inner_file)
    store = mm2_installer.record_store
    inner = store.get_model(mm2_installer.register_path(inner_file))
    store.del_model(inner.key)
    # A record of a model type this version does not know, as after going back to an older version.
    future = inner.model_dump(mode="json") | {"key": "from_the_future", "type": "from_the_future"}
    store._queries.models.insert("from_the_future", json.dumps(future))

    mm2_installer.delete(key)

    assert inner_file.exists()
    assert (folder / "model_index.json").exists()
    assert store.get_model_paths() == [inner.path]
    with pytest.raises(UnknownModelException):
        store.get_model(key)


def _unidentified_folder(tmp_path: Path) -> Path:
    # A recognized root config without weights: accepted for installing, but no model config matches it.
    source = tmp_path / "loose_stuff"
    source.mkdir()
    (source / "config.json").write_text('{"model_type": "bert"}')
    (source / "notes.txt").write_text("not a model")
    return source


def test_delete_keeps_an_unidentified_folder_and_its_files(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig, tmp_path: Path
) -> None:
    mm2_app_config.allow_unknown_models = True
    source = _unidentified_folder(tmp_path)

    key = mm2_installer.install_path(source)  # non in-place install: the folder is moved
    record = mm2_installer.record_store.get_model(key)
    assert record.type == ModelType.Unknown
    folder = mm2_app_config.models_path / record.path
    assert folder.is_dir()
    assert not any(source.iterdir())  # the contents moved into the models directory

    mm2_installer.delete(key)

    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key)
    assert (folder / "config.json").read_text() == '{"model_type": "bert"}'
    assert (folder / "notes.txt").read_text() == "not a model"


@pytest.mark.parametrize("source_type", [ModelSourceType.Url, ModelSourceType.HFRepoID])
def test_delete_removes_an_unidentified_folder_that_was_downloaded(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    tmp_path: Path,
    source_type: ModelSourceType,
) -> None:
    mm2_app_config.allow_unknown_models = True
    key = mm2_installer.install_path(_unidentified_folder(tmp_path), ModelRecordChanges(source_type=source_type))
    record = mm2_installer.record_store.get_model(key)
    assert (record.type, record.source_type) == (ModelType.Unknown, source_type)
    folder = mm2_app_config.models_path / record.path
    assert folder.is_dir()

    mm2_installer.delete(key)

    assert not folder.exists()
    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key)


@pytest.mark.parametrize("inner", ["vae", "inner_embedding.safetensors"])
def test_delete_keeps_the_files_of_a_model_registered_inside_another(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    inner: str,
) -> None:
    key, folder = _install_diffusers_folder(mm2_installer, diffusers_dir, mm2_app_config)
    inner_path = folder / inner
    if inner.endswith(".safetensors"):
        shutil.copy(embedding_file, inner_path)
    inner_key = mm2_installer.register_path(inner_path)  # in place
    files_before = sorted(p.relative_to(folder) for p in folder.rglob("*"))

    mm2_installer.delete(inner_key)

    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(inner_key)
    assert mm2_installer.record_store.get_model(key).path == folder.name
    assert sorted(p.relative_to(folder) for p in folder.rglob("*")) == files_before


def test_delete_keeps_a_directory_a_record_path_leads_out_to(
    mm2_installer: ModelInstallServiceBase,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
) -> None:
    outside = mm2_app_config.models_path.parent / "outside_dir"
    outside.mkdir()
    (outside / "precious.txt").write_text("keep me")
    key = mm2_installer.install_path(embedding_file)
    # What an edit of the model's path through the API stores
    mm2_installer.record_store.update_model(key, ModelRecordChanges(path="../outside_dir"))

    mm2_installer.delete(key)

    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key)
    assert (outside / "precious.txt").read_text() == "keep me"


@pytest.mark.parametrize("spelling", ["{key}/..", "nonexistent/.."])
def test_delete_keeps_the_models_directory_a_record_path_leads_back_to(
    mm2_installer: ModelInstallServiceBase,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    spelling: str,
) -> None:
    sentinel = mm2_app_config.models_path / "sentinel.txt"
    sentinel.write_text("keep me")
    key = mm2_installer.install_path(embedding_file)
    mm2_installer.record_store.update_model(key, ModelRecordChanges(path=spelling.format(key=key)))

    mm2_installer.delete(key)

    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key)
    assert mm2_app_config.models_path.is_dir()
    assert sentinel.read_text() == "keep me"


def test_delete_keeps_a_folder_another_record_names_with_a_trailing_dot(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
) -> None:
    # Windows drops the trailing dot of a path segment, so `<key>.` names the model's folder there.
    key_a, folder = _install_diffusers_folder(mm2_installer, diffusers_dir, mm2_app_config)
    files_before = sorted(p.relative_to(folder) for p in folder.rglob("*"))
    key_b = mm2_installer.register_path(embedding_file)
    mm2_installer.record_store.update_model(key_b, ModelRecordChanges(path=f"{key_a}."))

    mm2_installer.delete(key_b)

    with pytest.raises(UnknownModelException):
        mm2_installer.record_store.get_model(key_b)
    assert sorted(p.relative_to(folder) for p in folder.rglob("*")) == files_before


@pytest.mark.parametrize("container", [".", "parent"])
def test_delete_ignores_a_record_at_or_above_the_models_directory(
    mm2_installer: ModelInstallServiceBase,
    diffusers_dir: Path,
    embedding_file: Path,
    mm2_app_config: InvokeAIAppConfig,
    container: str,
) -> None:
    key, folder = _install_diffusers_folder(mm2_installer, diffusers_dir, mm2_app_config)
    other_key = mm2_installer.register_path(embedding_file)  # in place
    path = "." if container == "." else str(mm2_app_config.models_path.parent)
    mm2_installer.record_store.update_model(other_key, ModelRecordChanges(path=path))
    gc.collect()

    mm2_installer.delete(key)

    assert not folder.exists()
    assert mm2_installer.record_store.get_model(other_key).path == path


@pytest.mark.timeout(timeout=10, method="thread")
def test_simple_download(mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig) -> None:
    source = URLModelSource(url=Url("https://www.test.foo/download/test_embedding.safetensors"))

    bus: TestEventService = mm2_installer.event_bus
    store = mm2_installer.record_store
    assert store is not None
    assert bus is not None
    assert hasattr(bus, "events")  # the dummy event service has this

    job = mm2_installer.import_model(
        source, config=ModelRecordChanges(source_urls=["https://example.com/model", "https://example.com/quantized"])
    )
    assert job.source == source
    job_list = mm2_installer.wait_for_installs(timeout=10)
    assert len(job_list) == 1
    assert job.complete
    assert job.config_out

    key = job.config_out.key
    model_record = store.get_model(key)
    assert (mm2_app_config.models_path / model_record.path).exists()
    assert model_record.source_urls == ["https://example.com/model", "https://example.com/quantized"]
    assert model_record.source == "https://www.test.foo/download/test_embedding.safetensors"

    assert len(bus.events) == 5
    assert isinstance(bus.events[0], ModelInstallDownloadStartedEvent)  # download starts
    assert isinstance(bus.events[1], ModelInstallDownloadProgressEvent)  # download progresses
    assert isinstance(bus.events[2], ModelInstallDownloadsCompleteEvent)  # download completed
    assert isinstance(bus.events[3], ModelInstallStartedEvent)  # install started
    assert isinstance(bus.events[4], ModelInstallCompleteEvent)  # install completed


@pytest.mark.timeout(timeout=10, method="thread")
def test_remote_install_completes_on_a_filesystem_without_hard_links(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse_link(src: Path, dst: Path) -> None:
        # exFAT on Linux; Windows reports WinError 1 for the same refusal.
        raise PermissionError(errno.EPERM, "Operation not permitted", str(dst))

    monkeypatch.setattr(no_replace.os, "link", refuse_link)
    source = URLModelSource(url=Url("https://www.test.foo/download/test_embedding.safetensors"))

    job = mm2_installer.import_model(source)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error_traceback
    assert job.config_out
    assert (mm2_app_config.models_path / job.config_out.path).exists()
    assert not list(mm2_app_config.models_path.glob(f".*{INSTALL_ACTIVE_SENTINEL}"))
    assert not list(mm2_app_config.models_path.glob(f"{TMPDIR_PREFIX}*"))


@pytest.mark.timeout(timeout=10, method="thread")
def test_wait_for_installs_waits_for_download_completion_to_enqueue_install(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not report all installs done between download-cache removal and install enqueue."""
    assert isinstance(mm2_installer, ModelInstallService)
    job = ModelInstallJob(
        id=123,
        source=URLModelSource(url=Url("https://www.test.foo/download/test_embedding.safetensors")),
        local_path=tmp_path,
    )
    _stage(job, None, tmp_path)
    with mm2_installer._lock:
        mm2_installer._download_cache[job.id] = job
    monkeypatch.setattr(mm2_installer, "_signal_job_downloads_done", lambda install_job: None)
    assert mm2_installer._wait_for_restore_complete(timeout=2)

    wait_finished = threading.Event()

    def wait_for_installs() -> None:
        mm2_installer.wait_for_installs(timeout=2)
        wait_finished.set()

    wait_thread = threading.Thread(target=wait_for_installs)
    wait_thread.start()

    enqueue_started = threading.Event()
    release_enqueue = threading.Event()

    def blocked_enqueue(install_job: ModelInstallJob) -> bool:
        assert install_job is job
        enqueue_started.set()
        assert release_enqueue.wait(timeout=2)
        return True

    monkeypatch.setattr(mm2_installer, "_queue_install_job_locked", blocked_enqueue, raising=False)
    callback_thread = threading.Thread(
        target=mm2_installer._download_complete_callback,
        args=(SimpleNamespace(id=job.id),),
    )
    callback_thread.start()
    assert enqueue_started.wait(timeout=2)
    assert not wait_finished.wait(timeout=0.5)

    release_enqueue.set()
    callback_thread.join(timeout=2)
    wait_thread.join(timeout=2)
    assert not callback_thread.is_alive()
    assert not wait_thread.is_alive()
    assert wait_finished.is_set()


@pytest.mark.timeout(timeout=10, method="thread")
def test_import_waits_for_startup_restore(
    mm2_app_config: InvokeAIAppConfig,
    mm2_record_store,
    mm2_download_queue,
    mm2_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    restore_started = threading.Event()
    release_restore = threading.Event()
    import_waiting = threading.Event()
    imported = threading.Event()
    imported_jobs: list[ModelInstallJob] = []
    source = URLModelSource(url=Url("https://www.test.foo/download/interrupted.safetensors"))
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}interrupted"
    tmpdir.mkdir()
    interrupted_job = ModelInstallJob(
        id=99999,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
    )
    _stage(interrupted_job, tmpdir)
    _write_v1_marker(interrupted_job, InstallStatus.DOWNLOADING)
    restore = installer._restore_incomplete_installs
    wait_for_restore = installer._wait_for_restore_complete

    def _blocked_restore() -> None:
        restore_started.set()
        assert release_restore.wait(timeout=5)
        restore()

    def _import() -> None:
        imported_jobs.append(installer.import_model(source))
        imported.set()

    def _observed_wait_for_restore() -> bool:
        import_waiting.set()
        return wait_for_restore()

    monkeypatch.setattr(installer, "_restore_incomplete_installs", _blocked_restore)
    monkeypatch.setattr(installer, "_resume_remote_download", lambda job, *, operation_reserved=False: None)

    try:
        assert not installer._restore_completed_event.is_set()
        installer.start()
        assert restore_started.wait(timeout=5)
        with pytest.raises(TimeoutError):
            installer.wait_for_installs(timeout=0.1)

        monkeypatch.setattr(installer, "_wait_for_restore_complete", _observed_wait_for_restore)
        import_thread = threading.Thread(target=_import)
        import_thread.start()
        assert import_waiting.wait(timeout=5)
        assert not imported.is_set()

        release_restore.set()
        import_thread.join(timeout=5)
        assert imported.is_set()
        jobs = installer.get_job_by_source(source)
        assert len(jobs) == 1
        assert imported_jobs == jobs
    finally:
        release_restore.set()
        installer.stop()


@pytest.mark.timeout(timeout=30, method="thread")
def test_concurrent_imports_of_same_source_return_one_job(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = URLModelSource(url=Url("https://www.test.foo/download/test_embedding.safetensors"))
    assert mm2_installer._restore_completed_event.wait(timeout=5)

    # Both imports can reuse this interrupted install directory. Hold the first helper after its duplicate check so the
    # second import can reach the same post-restore race window.
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}reusable"
    tmpdir.mkdir()
    interrupted_job = ModelInstallJob(
        id=99998,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
    )
    _stage(interrupted_job, tmpdir)
    _write_v1_marker(interrupted_job, InstallStatus.DOWNLOADING)

    first_import_ready = threading.Event()
    second_import_waiting = threading.Event()
    second_helper_entered = threading.Event()
    release_first_import = threading.Event()
    helper_calls = 0
    helper_calls_lock = threading.Lock()
    import_from_url = mm2_installer._import_from_url
    imported_jobs: list[ModelInstallJob] = []
    import_errors: list[BaseException] = []
    condition_wait = mm2_installer._install_condition.wait

    def _observed_condition_wait(timeout: float | None = None) -> bool:
        second_import_waiting.set()
        return condition_wait(timeout)

    def _synchronized_import_from_url(
        import_source: URLModelSource,
        config: ModelRecordChanges | None = None,
        weight_storage_if_supported: bool = False,
    ) -> ModelInstallJob:
        nonlocal helper_calls
        with helper_calls_lock:
            helper_calls += 1
            is_first_import = helper_calls == 1
        if is_first_import:
            first_import_ready.set()
            assert release_first_import.wait(timeout=5)
        else:
            second_helper_entered.set()
        return import_from_url(import_source, config, weight_storage_if_supported)

    def _import() -> None:
        try:
            imported_jobs.append(mm2_installer.import_model(source))
        except BaseException as error:
            import_errors.append(error)

    monkeypatch.setattr(mm2_installer._install_condition, "wait", _observed_condition_wait)
    monkeypatch.setattr(mm2_installer, "_import_from_url", _synchronized_import_from_url)

    first_import_thread = threading.Thread(target=_import)
    second_import_thread = threading.Thread(target=_import)
    first_import_thread.start()
    assert first_import_ready.wait(timeout=5)
    second_import_thread.start()
    assert second_import_waiting.wait(timeout=5)
    assert not second_helper_entered.is_set()
    release_first_import.set()

    import_threads = [first_import_thread, second_import_thread]
    for import_thread in import_threads:
        import_thread.join(timeout=20)

    assert all(not import_thread.is_alive() for import_thread in import_threads)
    assert not import_errors
    jobs = mm2_installer.get_job_by_source(source)
    assert len(jobs) == 1
    assert len(imported_jobs) == 2
    assert imported_jobs[0] is imported_jobs[1] is jobs[0]


@pytest.mark.timeout(timeout=10, method="thread")
def test_failed_import_releases_source_reservation(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = URLModelSource(url=Url("https://www.test.foo/download/test_embedding.safetensors"))
    import_attempts = 0

    def _import_from_url(
        import_source: URLModelSource,
        config: ModelRecordChanges | None = None,
        weight_storage_if_supported: bool = False,
    ) -> ModelInstallJob:
        nonlocal import_attempts
        import_attempts += 1
        if import_attempts == 1:
            raise RuntimeError("metadata request failed")
        job = ModelInstallJob(
            id=99997,
            source=import_source,
            config_in=config or ModelRecordChanges(),
            local_path=mm2_app_config.models_path,
            weight_storage_if_supported=weight_storage_if_supported,
        )
        _stage(job, None, mm2_app_config.models_path)
        return job

    monkeypatch.setattr(mm2_installer, "_import_from_url", _import_from_url)

    with pytest.raises(RuntimeError, match="metadata request failed"):
        mm2_installer.import_model(source)

    job = mm2_installer.import_model(source)
    assert job.source == source
    assert mm2_installer.get_job_by_source(source) == [job]


@pytest.mark.timeout(timeout=30, method="thread")
def test_waiting_import_prefers_a_live_job_over_a_terminal_one(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    """A waiter can be released into a state where the source has BOTH a terminal job registered while it
    waited and a live one. It must return the live job, not the dead one."""
    source = URLModelSource(url=Url("https://www.test.foo/download/test_embedding.safetensors"))
    source_key = str(source)
    condition = mm2_installer._install_condition
    assert mm2_installer._restore_completed_event.wait(timeout=10)

    terminal_job = ModelInstallJob(
        id=88001, source=source, config_in=ModelRecordChanges(), local_path=mm2_app_config.models_path
    )
    terminal_job.status = InstallStatus.ERROR
    live_job = ModelInstallJob(
        id=88002, source=source, config_in=ModelRecordChanges(), local_path=mm2_app_config.models_path
    )
    live_job.status = InstallStatus.DOWNLOADING
    _stage(live_job, None, mm2_app_config.models_path)

    # Stand in for an owner that has reserved the source but not yet registered its job.
    with condition:
        mm2_installer._pending_sources.add(source_key)

    waiter_result: list[ModelInstallJob] = []
    waiter = threading.Thread(target=lambda: waiter_result.append(mm2_installer.import_model(source)))
    waiter.start()

    # Wait until the importer is actually parked on the condition rather than sleeping a fixed interval.
    deadline = time.time() + 10
    while not condition._waiters and time.time() < deadline:
        time.sleep(0.01)
    assert condition._waiters, "importer never parked on the install condition"

    # Everything the waiter can observe happens in one critical section: an earlier attempt that ended in ERROR
    # and a later one that is still downloading. The waiter must not see an intermediate state.
    with condition:
        mm2_installer._install_jobs.append(terminal_job)
        mm2_installer._install_jobs.append(live_job)
        mm2_installer._pending_sources.discard(source_key)
        condition.notify_all()

    waiter.join(timeout=10)
    assert not waiter.is_alive()
    assert waiter_result and waiter_result[0] is live_job


@pytest.mark.timeout(timeout=30, method="thread")
def test_prune_jobs_cannot_drop_a_concurrent_registration(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    """prune_jobs() filters and reassigns _install_jobs. Unlocked, an import_model() registration landing between
    the two is dropped, leaving a live install invisible to the duplicate check."""
    source = URLModelSource(url=Url("https://www.test.foo/download/test_embedding.safetensors"))
    assert mm2_installer._restore_completed_event.wait(timeout=10)

    entered = threading.Event()
    release = threading.Event()

    class _BlockingJob:
        """prune_jobs() only reads .in_terminal_state; block there to suspend it mid-prune."""

        id = -1
        source = "blocking"

        @property
        def in_terminal_state(self) -> bool:
            entered.set()
            assert release.wait(timeout=20)
            return True

    blocking_job = _BlockingJob()
    mm2_installer._install_jobs.append(blocking_job)  # type: ignore[arg-type]
    importer_done = threading.Event()
    imported: list[ModelInstallJob] = []

    def _import() -> None:
        imported.append(mm2_installer.import_model(source))
        importer_done.set()

    pruner = threading.Thread(target=mm2_installer.prune_jobs)
    importer = threading.Thread(target=_import)

    try:
        pruner.start()
        assert entered.wait(timeout=10)

        # prune_jobs() must hold the installer lock across the whole filter-and-reassign, so no registration can
        # land in between. Assert that directly rather than inferring it from the importer's timing.
        lock_was_free = mm2_installer._lock.acquire(timeout=0.5)
        if lock_was_free:
            mm2_installer._lock.release()
        assert not lock_was_free, "prune_jobs() ran its filter without holding the lock"

        importer.start()
        assert not importer_done.wait(timeout=1), "import_model registered a job while prune_jobs was mid-prune"
    finally:
        # Always release, or _BlockingJob survives in _install_jobs and blocks fixture teardown too.
        release.set()
        for thread in (pruner, importer):
            if thread.ident is not None:  # an early assertion may have fired before importer.start()
                thread.join(timeout=10)
        if blocking_job in mm2_installer._install_jobs:
            mm2_installer._install_jobs.remove(blocking_job)  # type: ignore[arg-type]

    assert not pruner.is_alive() and not importer.is_alive()
    assert imported and mm2_installer.get_job_by_source(source) == imported


@pytest.mark.timeout(timeout=10, method="thread")
def test_waiting_import_returns_its_new_terminal_job_when_no_live_job_exists(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = URLModelSource(url=Url("https://www.test.foo/download/test_embedding.safetensors"))
    source_key = str(source)
    condition = mm2_installer._install_condition
    assert mm2_installer._restore_completed_event.wait(timeout=5)

    with condition:
        mm2_installer._pending_sources.add(source_key)

    importer_waiting = threading.Event()
    condition_wait = condition.wait

    def _observed_condition_wait(timeout: float | None = None) -> bool:
        importer_waiting.set()
        return condition_wait(timeout)

    monkeypatch.setattr(condition, "wait", _observed_condition_wait)
    imported_jobs: list[ModelInstallJob] = []
    importer = threading.Thread(target=lambda: imported_jobs.append(mm2_installer.import_model(source)))
    importer.start()
    assert importer_waiting.wait(timeout=5)

    terminal_job = ModelInstallJob(
        id=99001,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=mm2_app_config.models_path,
    )
    terminal_job.status = InstallStatus.ERROR
    with condition:
        mm2_installer._install_jobs.append(terminal_job)
        mm2_installer._pending_sources.remove(source_key)
        condition.notify_all()

    importer.join(timeout=5)
    assert not importer.is_alive()
    assert imported_jobs == [terminal_job]


def test_prune_jobs_rebind_preserves_existing_iterators(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    jobs = [
        ModelInstallJob(
            id=99002 + index,
            source=URLModelSource(url=Url(f"https://www.test.foo/download/model-{index}.safetensors")),
            config_in=ModelRecordChanges(),
            local_path=mm2_app_config.models_path,
            status=InstallStatus.COMPLETED,
        )
        for index in range(3)
    ]
    active_job = ModelInstallJob(
        id=99010,
        source=URLModelSource(url=Url("https://www.test.foo/download/active.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=mm2_app_config.models_path,
        status=InstallStatus.RUNNING,
    )
    _stage(active_job, None, mm2_app_config.models_path)
    mm2_installer._install_jobs.extend([*jobs, active_job])
    existing_iterator = iter(mm2_installer.list_jobs())
    assert next(existing_iterator) is jobs[0]

    pruned_job_ids = mm2_installer.prune_jobs()

    assert list(existing_iterator) == [*jobs[1:], active_job]
    assert pruned_job_ids == [job.id for job in jobs]
    assert all(job not in mm2_installer.list_jobs() for job in jobs)
    assert mm2_installer.list_jobs() == [active_job]


@pytest.mark.timeout(timeout=30, method="thread")
def test_prune_jobs_waits_for_the_installer_lock(mm2_installer: ModelInstallServiceBase) -> None:
    lock_held = threading.Event()
    release_lock = threading.Event()
    prune_completed = threading.Event()

    def _hold_lock() -> None:
        with mm2_installer._lock:
            lock_held.set()
            assert release_lock.wait(timeout=3)

    lock_holder = threading.Thread(target=_hold_lock)
    pruner = threading.Thread(target=lambda: (mm2_installer.prune_jobs(), prune_completed.set()))
    try:
        lock_holder.start()
        assert lock_held.wait(timeout=3)
        pruner.start()
        assert not prune_completed.wait(timeout=0.25)
    finally:
        release_lock.set()
        for thread in (lock_holder, pruner):
            if thread.ident is not None:
                thread.join(timeout=3)

    assert not lock_holder.is_alive() and not pruner.is_alive()
    assert prune_completed.is_set()


@pytest.mark.timeout(timeout=30, method="thread")
def test_import_and_wait_for_installs_fail_before_start(
    mm2_app_config: InvokeAIAppConfig,
    mm2_record_store,
    mm2_download_queue,
    mm2_session,
    embedding_file: Path,
) -> None:
    installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )

    with pytest.raises(RuntimeError, match="not running"):
        installer.import_model(LocalModelSource(path=embedding_file))
    with pytest.raises(RuntimeError, match="not running"):
        installer.wait_for_installs(timeout=0.1)


@pytest.mark.timeout(timeout=30, method="thread")
def test_import_fails_after_startup_failure(
    mm2_app_config: InvokeAIAppConfig,
    mm2_record_store,
    mm2_download_queue,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )

    def _fail_startup() -> None:
        raise RuntimeError("startup failed")

    monkeypatch.setattr(installer, "_migrate_yaml", _fail_startup)

    try:
        with pytest.raises(RuntimeError, match="startup failed"):
            installer.start()

        with pytest.raises(RuntimeError, match="Model install service failed to start"):
            installer.import_model(LocalModelSource(path=embedding_file))
    finally:
        installer.stop()


@pytest.mark.timeout(timeout=30, method="thread")
def test_base_exception_during_startup_releases_import_waiters(
    mm2_app_config: InvokeAIAppConfig,
    mm2_record_store,
    mm2_download_queue,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )

    def _interrupt_startup() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(installer, "_migrate_yaml", _interrupt_startup)

    try:
        with pytest.raises(KeyboardInterrupt):
            installer.start()

        assert installer._restore_completed_event.is_set()
        with pytest.raises(RuntimeError, match="Model install service failed to start"):
            installer.import_model(LocalModelSource(path=embedding_file))
    finally:
        installer.stop()


def test_huggingface_blob_url_uses_resolve_download_url(mm2_installer: ModelInstallServiceBase) -> None:
    source = URLModelSource(
        url=Url("https://huggingface.co/h94/IP-Adapter/blob/main/sdxl_models/ip-adapter.safetensors")
    )

    assert isinstance(mm2_installer, ModelInstallService)
    files, metadata = mm2_installer._remote_files_from_source(source)

    assert metadata is None
    assert len(files) == 1
    assert str(files[0].url) == "https://huggingface.co/h94/IP-Adapter/resolve/main/sdxl_models/ip-adapter.safetensors"


@pytest.mark.timeout(timeout=10, method="thread")
@pytest.mark.parametrize(
    "url",
    [
        "https://huggingface.co/stabilityai/sdxl-turbo",
        "https://huggingface.co/stabilityai/sdxl-turbo/",
        "https://huggingface.co/stabilityai/sdxl-turbo/tree/main",
    ],
)
def test_huggingface_install(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig, url: str
) -> None:
    source = URLModelSource(url=Url(url))

    bus: TestEventService = mm2_installer.event_bus
    store = mm2_installer.record_store
    assert isinstance(bus, EventServiceBase)
    assert store is not None

    job = mm2_installer.import_model(source)
    job_list = mm2_installer.wait_for_installs(timeout=10)
    assert len(job_list) == 1
    assert job.complete
    assert job.config_out

    key = job.config_out.key
    model_record = store.get_model(key)
    assert (mm2_app_config.models_path / model_record.path).exists()
    assert model_record.type == ModelType.Main
    assert model_record.format == ModelFormat.Diffusers

    assert any(isinstance(x, ModelInstallStartedEvent) for x in bus.events)
    assert any(isinstance(x, ModelInstallDownloadProgressEvent) for x in bus.events)
    assert any(isinstance(x, ModelInstallCompleteEvent) for x in bus.events)
    assert len(bus.events) >= 3


@pytest.mark.timeout(timeout=10, method="thread")
def test_huggingface_repo_id(mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig) -> None:
    source = HFModelSource(repo_id="stabilityai/sdxl-turbo", variant=ModelRepoVariant.Default)

    bus = mm2_installer.event_bus
    store = mm2_installer.record_store
    assert isinstance(bus, EventServiceBase)
    assert store is not None

    job = mm2_installer.import_model(source)
    job_list = mm2_installer.wait_for_installs(timeout=10)
    assert len(job_list) == 1
    assert job.complete
    assert job.config_out

    key = job.config_out.key
    model_record = store.get_model(key)
    assert (mm2_app_config.models_path / model_record.path).exists()
    assert model_record.type == ModelType.Main
    assert model_record.format == ModelFormat.Diffusers

    assert hasattr(bus, "events")  # the dummyeventservice has this
    assert len(bus.events) >= 3
    event_types = [type(x) for x in bus.events]
    assert all(
        x in event_types
        for x in [
            ModelInstallDownloadProgressEvent,
            ModelInstallDownloadsCompleteEvent,
            ModelInstallStartedEvent,
            ModelInstallCompleteEvent,
        ]
    )

    completed_events = [x for x in bus.events if isinstance(x, ModelInstallCompleteEvent)]
    downloading_events = [x for x in bus.events if isinstance(x, ModelInstallDownloadProgressEvent)]
    assert completed_events[0].total_bytes == downloading_events[-1].bytes
    assert job.total_bytes == completed_events[0].total_bytes
    print(downloading_events[-1])
    print(job.download_parts)
    assert job.total_bytes == sum(x["total_bytes"] for x in downloading_events[-1].parts)


def test_restore_paused_hf_install_preserves_access_token(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)

    access_token = "hf_test_access_token"
    tmpdir = mm2_app_config.models_path / f"tmpinstall_resume_token_{uuid.uuid4().hex}"
    tmpdir.mkdir(parents=True, exist_ok=True)

    try:
        paused_job = ModelInstallJob(
            id=99999,
            source=HFModelSource(
                repo_id="stabilityai/sdxl-turbo",
                variant=ModelRepoVariant.Default,
                access_token=access_token,
            ),
            config_in=ModelRecordChanges(),
            local_path=tmpdir,
        )
        _stage(paused_job, tmpdir)
        paused_job.status = InstallStatus.PAUSED

        _write_v1_marker(paused_job, InstallStatus.PAUSED)

        marker = _read_marker(tmpdir)
        assert marker is not None
        assert marker["access_token"] == access_token

        restored_installer = ModelInstallService(
            app_config=mm2_app_config,
            record_store=mm2_installer.record_store,
            download_queue=mm2_download_queue,
            session=mm2_session,
        )
        restored_installer._restore_incomplete_installs()
        restored_jobs = restored_installer.list_jobs()
        assert len(restored_jobs) == 1

        restored_job = restored_jobs[0]
        assert restored_job.paused
        assert isinstance(restored_job.source, HFModelSource)
        assert restored_job.source.access_token == access_token
        assert _claim_path(tmpdir).exists()

        captured: dict[str, str | None] = {}

        def _capture_resume(job: ModelInstallJob, *, operation_reserved: bool = False) -> None:
            assert isinstance(job.source, HFModelSource)
            captured["access_token"] = job.source.access_token

        monkeypatch.setattr(restored_installer, "_resume_remote_download", _capture_resume)
        restored_installer.resume_job(restored_job)
        assert captured["access_token"] == access_token
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


_HF_EMBEDDING_SOURCE = "InvokeAI-test/textual_inversion_tests::learned_embeds-steps-1000.safetensors"
_HF_EMBEDDING_URL = (
    "https://huggingface.co/InvokeAI-test/textual_inversion_tests/resolve/"
    f"{TEXTUAL_INVERSION_TESTS_COMMIT}/learned_embeds-steps-1000.safetensors"
)
_URL_EMBEDDING_URL = "https://www.test.foo/download/test_embedding.safetensors"


class _AuthorizationAdapter(TestAdapter):
    """Records each request's Authorization header; with `required_token`, refuses others like a gated HF repo."""

    def __init__(self, data: bytes, required_token: str | None = None) -> None:
        super().__init__(data, headers={"Content-Length": len(data)})
        self.required_token = required_token
        self.authorizations: list[str | None] = []

    def send(self, request, **kwargs):
        authorization = request.headers.get("Authorization")
        self.authorizations.append(authorization)
        if self.required_token is not None and authorization != f"Bearer {self.required_token}":
            return TestAdapter(b"", status=401).send(request, **kwargs)
        return super().send(request, **kwargs)


@pytest.mark.parametrize("login_at_failure", [None, "hf_revoked"], ids=["no_login", "outdated_login"])
@pytest.mark.timeout(timeout=10, method="thread")
def test_restart_failed_uses_hf_login_made_after_the_failure(
    mm2_installer: ModelInstallServiceBase,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    login_at_failure: str | None,
) -> None:
    hf_login = {"token": login_at_failure}
    monkeypatch.setattr(model_install_default, "hf_get_token", lambda: hf_login["token"])
    mm2_session.mount(
        _HF_EMBEDDING_URL, _AuthorizationAdapter(embedding_file.read_bytes(), required_token="hf_granted")
    )

    job = mm2_installer.heuristic_import(
        source=_HF_EMBEDDING_SOURCE, config=ModelRecordChanges(type=ModelType.TextualInversion)
    )
    mm2_installer.wait_for_installs(timeout=10)
    assert job.errored
    assert job.error_type == "HTTPError"
    assert job.error is not None and "UNAUTHORIZED" in job.error

    hf_login["token"] = "hf_granted"
    mm2_installer.restart_failed(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error


@pytest.mark.parametrize(
    ("source", "download_url", "explicit_token", "expected_authorization"),
    [
        (_HF_EMBEDDING_SOURCE, _HF_EMBEDDING_URL, "hf_explicit", "Bearer hf_explicit"),
        (_URL_EMBEDDING_URL, _URL_EMBEDDING_URL, None, None),
    ],
    ids=["explicit_token_wins_over_login", "url_source_never_gets_login"],
)
@pytest.mark.timeout(timeout=10, method="thread")
def test_download_authorization_while_logged_in_to_hf(
    mm2_installer: ModelInstallServiceBase,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    download_url: str,
    explicit_token: str | None,
    expected_authorization: str | None,
) -> None:
    monkeypatch.setattr(model_install_default, "hf_get_token", lambda: "hf_login")
    adapter = _AuthorizationAdapter(embedding_file.read_bytes())
    mm2_session.mount(download_url, adapter)

    job = mm2_installer.heuristic_import(
        source=source, config=ModelRecordChanges(type=ModelType.TextualInversion), access_token=explicit_token
    )
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert adapter.authorizations == [expected_authorization]


_GATED_MODULAR_REPO = "InvokeAI-test/gated-modular-pipeline"
_GATED_MODULAR_COMMIT = "89abcdef0123456789abcdef0123456789abcdef"
_GATED_MODULAR_FILES_URL = f"https://huggingface.co/{_GATED_MODULAR_REPO}/resolve/{_GATED_MODULAR_COMMIT}/"
# A valid safetensors file that holds no tensors: an 8-byte header length, then the space-padded header `{}`.
_EMPTY_SAFETENSORS = (8).to_bytes(8, "little") + b"{}      "
# A FLUX.3 Modular Diffusers pipeline, as identification reads it.
_GATED_MODULAR_COMPONENTS = {
    "modular_model_index.json": json.dumps(
        {
            "_class_name": "Flux3DistilledModularPipeline",
            "text_encoder": ["transformers", "Qwen3VLForConditionalGeneration", {"subfolder": "text_encoder"}],
            "tokenizer": ["transformers", "Qwen3VLProcessor", {"subfolder": "text_encoder"}],
            "transformer": ["diffusers", "Flux3Transformer2DModel", {"subfolder": "transformer"}],
            "vae": ["diffusers", "AutoencoderKLFlux2", {"subfolder": "vae"}],
        }
    ).encode(),
    "transformer/config.json": json.dumps({"_class_name": "Flux3Transformer2DModel", "flow_map": True}).encode(),
    "transformer/diffusion_pytorch_model.safetensors": _EMPTY_SAFETENSORS,
    "vae/config.json": json.dumps({"_class_name": "AutoencoderKLFlux2"}).encode(),
    "vae/diffusion_pytorch_model.safetensors": _EMPTY_SAFETENSORS,
    "text_encoder/config.json": json.dumps({"architectures": ["Qwen3VLForConditionalGeneration"]}).encode(),
    "text_encoder/model.safetensors": _EMPTY_SAFETENSORS,
    "text_encoder/tokenizer.json": b"{}",
}


def _serve_gated_modular_repo(session) -> _AuthorizationAdapter:
    """Serve a gated Modular Diffusers repo that also holds BFL's single-file package at its root; return the adapter
    of its modular_model_index.json. Like the hub, it lists its files to anyone and serves them only with the token
    of a user who accepted its license."""
    files = {
        **_GATED_MODULAR_COMPONENTS,
        "config.json": b'{"format_version": 1}',
        "model.safetensors": _EMPTY_SAFETENSORS,
    }
    listing = json.dumps(
        {
            "id": _GATED_MODULAR_REPO,
            "sha": _GATED_MODULAR_COMMIT,
            "siblings": [{"rfilename": name, "size": len(data)} for name, data in files.items()],
        }
    ).encode()
    session.mount(f"https://huggingface.co/api/models/{_GATED_MODULAR_REPO}", TestAdapter(listing))
    adapters = {name: _AuthorizationAdapter(data, required_token="hf_granted") for name, data in files.items()}
    for name, adapter in adapters.items():
        session.mount(_GATED_MODULAR_FILES_URL + name, adapter)
    return adapters["modular_model_index.json"]


@pytest.mark.parametrize(
    ("source", "explicit_token", "hf_login", "remote_api_token"),
    [
        (_GATED_MODULAR_REPO, "hf_granted", None, None),
        (_GATED_MODULAR_REPO, None, "hf_granted", None),
        (f"https://huggingface.co/{_GATED_MODULAR_REPO}", None, None, "hf_granted"),
    ],
    ids=["explicit_token", "hf_login", "url_source_with_remote_api_token"],
)
@pytest.mark.timeout(timeout=10, method="thread")
def test_a_gated_modular_repo_installs_its_components_with_the_token_its_downloads_send(
    mm2_installer: ModelInstallServiceBase,
    mm2_session,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
    explicit_token: str | None,
    hf_login: str | None,
    remote_api_token: str | None,
) -> None:
    monkeypatch.setattr(model_install_default, "hf_get_token", lambda: hf_login)
    if remote_api_token is not None:
        # In production the installer and the download queue read one config; the fixtures give each its own.
        for config in (mm2_installer.app_config, get_config()):
            monkeypatch.setattr(
                config, "remote_api_tokens", [URLRegexTokenPair(url_regex="huggingface.co", token=remote_api_token)]
            )
    _serve_gated_modular_repo(mm2_session)

    job = mm2_installer.heuristic_import(source=source, access_token=explicit_token)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert job.config_out is not None
    model_path = mm2_installer.app_config.models_path / job.config_out.path
    assert {path.relative_to(model_path).as_posix() for path in model_path.rglob("*") if path.is_file()} == set(
        _GATED_MODULAR_COMPONENTS
    )


@pytest.mark.timeout(timeout=10, method="thread")
def test_a_gated_modular_repo_without_a_token_is_refused_as_final_before_an_install_starts(
    mm2_installer: ModelInstallServiceBase, mm2_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_install_default, "hf_get_token", lambda: None)
    index = _serve_gated_modular_repo(mm2_session)

    with pytest.raises(HTTPError) as refusal:
        mm2_installer.heuristic_import(source=_GATED_MODULAR_REPO)

    assert index.authorizations == [None]
    assert refusal.value.response.status_code == 401


_SDXL_TURBO_SOURCE = HFModelSource(repo_id="stabilityai/sdxl-turbo", variant=ModelRepoVariant.Default)
# Installs download from the commit the repository is at when they start.
_SDXL_TURBO_FILES_URL = f"https://huggingface.co/stabilityai/sdxl-turbo/resolve/{SDXL_TURBO_COMMIT}/"
# Downloads run in URL order, so every other file of the repo is complete before this one starts. The file list
# assumes full-precision weights, which `sdxl_turbo_server` pins.
_SDXL_TURBO_LAST_FILE = "vae/diffusion_pytorch_model.safetensors"


class _RepoFileServer:
    """Serves the sdxl-turbo repo files, records every download, and scripts failures per file.

    A "fail" attempt answers HTTP 404, which errors the install (a transient 5xx would pause it instead). A "short" attempt announces one byte more than it
    sends, which pauses the install with a resume-required part. (The repo's weight files are empty.)

    Each file carries an ETag naming its revision, unless `validators` is off. A Range request is recorded in
    `resumed` with its If-Range; it gets the rest of the file (HTTP 206) unless If-Range names another revision, which
    gets the whole current file (HTTP 200), as RFC 9110 specifies.
    """

    def __init__(self, session, repo_dir: Path) -> None:
        self.downloads: list[str] = []
        self.resumed: list[tuple[str, str, str | None]] = []
        self.scripted: dict[str, list[str]] = {}
        self.validators = True
        # Called with each downloaded file's name before the server answers.
        self.on_download: Callable[[str], None] | None = None
        self.files: dict[str, bytes] = {}
        self._revisions: dict[str, int] = {}
        for path in sorted(repo_dir.rglob("*")):
            if path.is_file():
                name = path.relative_to(repo_dir).as_posix()
                self.files[name] = path.read_bytes()
                session.mount(_SDXL_TURBO_FILES_URL + name, _RepoFileAdapter(self, name))

    def etag(self, name: str) -> str:
        return f'"{name}@{self._revisions.get(name, 1)}"'

    def publish(self, name: str, data: bytes) -> None:
        """Replace a file upstream with a new revision."""
        self.files[name] = data
        self._revisions[name] = self._revisions.get(name, 1) + 1

    def take_downloads(self) -> list[str]:
        downloads, self.downloads = self.downloads, []
        return downloads


class _RepoFileAdapter(TestAdapter):
    def __init__(self, server: _RepoFileServer, name: str) -> None:
        super().__init__(b"")
        self.server = server
        self.name = name

    def send(self, request, stream=False, **kwargs):
        data = self.server.files[self.name]
        headers: dict[str, Any] = {"Content-Length": len(data)}
        if self.server.validators:
            headers["ETag"] = self.server.etag(self.name)
        if stream:  # a download, not a metadata read of model_index.json
            self.server.downloads.append(self.name)
            if self.server.on_download is not None:
                self.server.on_download(self.name)
            attempts = self.server.scripted.get(self.name)
            attempt = attempts.pop(0) if attempts else None
            if attempt == "fail":
                return TestAdapter(b"", status=404).send(request, stream=stream, **kwargs)
            if attempt == "short":
                headers["Content-Length"] = len(data) + 1
            elif byte_range := request.headers.get("Range"):
                if_range = request.headers.get("If-Range")
                self.server.resumed.append((self.name, byte_range, if_range))
                if if_range is None or if_range == headers.get("ETag"):
                    start = int(byte_range.removeprefix("bytes=").removesuffix("-"))
                    headers["Content-Length"] = len(data) - start
                    headers["Content-Range"] = f"bytes {start}-{len(data) - 1}/{len(data)}"
                    return TestAdapter(data[start:], status=206, headers=headers).send(request, stream=stream, **kwargs)
        return TestAdapter(data, headers=headers).send(request, stream=stream, **kwargs)


@pytest.fixture
def sdxl_turbo_server(mm2_session, diffusers_dir: Path, monkeypatch: pytest.MonkeyPatch) -> _RepoFileServer:
    """Serve the sdxl-turbo repo to an installer that picks its full-precision weights on any device.

    The installer reads `ModelRepoVariant.Default` (an empty string) as no variant and guesses one from the torch dtype:
    fp16 weights on CUDA or MPS, full-precision ones on CPU. Pinning the dtype fixes the files these tests script.
    """
    import torch

    monkeypatch.setattr(TorchDevice, "choose_torch_dtype", staticmethod(lambda device=None: torch.float32))
    return _RepoFileServer(mm2_session, diffusers_dir)


def _stop_halfway(job: ModelInstallJob, server: _RepoFileServer, names: list[str]) -> None:
    """Turn finished staged files back into half-written partials, as a pause leaves them."""
    for name in names:
        staged = job.local_path / name
        staged.unlink()
        staged.with_name(staged.name + ".downloading").write_bytes(server.files[name][: len(server.files[name]) // 2])


def _installed_files(app_config: InvokeAIAppConfig, job: ModelInstallJob) -> set[str]:
    assert job.config_out is not None
    model_dir = app_config.models_path / job.config_out.path
    return {path.relative_to(model_dir).as_posix() for path in model_dir.rglob("*") if path.is_file()}


@pytest.mark.parametrize("failures", [1, 2], ids=["one_failure", "repeated_failure"])
@pytest.mark.timeout(timeout=20, method="thread")
def test_restart_failed_refetches_files_deleted_by_the_failed_attempt(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
    failures: int,
) -> None:
    server = sdxl_turbo_server
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["fail"] * failures

    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.errored
    repo_files = server.take_downloads()
    assert repo_files[-1] == _SDXL_TURBO_LAST_FILE and len(repo_files) > 1
    assert job._staging is not None
    staging = job._staging.tmpdir
    assert staging is not None and not staging.exists()

    for _ in range(failures - 1):
        mm2_installer.restart_failed(job)
        mm2_installer.wait_for_installs(timeout=10)
        assert job.errored
        assert sorted(server.take_downloads()) == sorted(repo_files)
        assert not staging.exists()

    mm2_installer.restart_failed(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert sorted(server.take_downloads()) == sorted(repo_files)
    assert _installed_files(mm2_app_config, job) == set(repo_files)
    assert not staging.exists()
    assert not _claim_path(staging).exists()


@pytest.mark.parametrize("operation", ["restart_failed", "restart_file"])
@pytest.mark.timeout(timeout=20, method="thread")
def test_restart_of_a_paused_install_fetches_only_files_missing_from_staging(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
    operation: str,
) -> None:
    server = sdxl_turbo_server
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short"]

    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    assert any(part.resume_required for part in job.download_parts)
    repo_files = server.take_downloads()
    assert repo_files[-1] == _SDXL_TURBO_LAST_FILE and len(repo_files) > 1

    if operation == "restart_failed":
        mm2_installer.restart_failed(job)
    else:
        mm2_installer.restart_file(job, _SDXL_TURBO_FILES_URL + _SDXL_TURBO_LAST_FILE)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert server.take_downloads() == [_SDXL_TURBO_LAST_FILE]
    assert _installed_files(mm2_app_config, job) == set(repo_files)


@pytest.mark.timeout(timeout=20, method="thread")
def test_restart_of_a_paused_install_reports_a_staged_file_that_vanished(
    mm2_installer: ModelInstallServiceBase,
    sdxl_turbo_server: _RepoFileServer,
) -> None:
    """A paused install keeps its staging, so a file missing from it on restart vanished and is fetched anew."""
    server = sdxl_turbo_server
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short"]
    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    vanished = "scheduler/scheduler_config.json"
    (job.local_path / vanished).unlink()

    mm2_installer.restart_file(job, _SDXL_TURBO_FILES_URL + _SDXL_TURBO_LAST_FILE)

    [part] = [part for part in job.download_parts if str(part.source) == _SDXL_TURBO_FILES_URL + vanished]
    assert part.resume_from_scratch
    assert part.resume_message == "Partial file missing. Restarted download from the beginning."
    mm2_installer.wait_for_installs(timeout=10)
    assert job.complete, job.error


@pytest.mark.timeout(timeout=20, method="thread")
def test_retry_after_a_partial_restart_failed_fetches_every_file(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
) -> None:
    # The pause keeps staging, so the first restart fetches one file; its failure then deletes staging while
    # job.download_parts lists only that file.
    server = sdxl_turbo_server
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short", "fail"]

    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    repo_files = server.take_downloads()

    mm2_installer.restart_failed(job)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.errored
    assert server.take_downloads() == [_SDXL_TURBO_LAST_FILE]
    assert [str(part.source) for part in job.download_parts] == [_SDXL_TURBO_FILES_URL + _SDXL_TURBO_LAST_FILE]

    mm2_installer.restart_failed(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert sorted(server.take_downloads()) == sorted(repo_files)
    assert _installed_files(mm2_app_config, job) == set(repo_files)


@pytest.mark.parametrize(
    ("operation", "validators", "expected_resumed"),
    [
        ("restart_file", True, ["scheduler/scheduler_config.json"]),
        ("restart_failed", True, ["scheduler/scheduler_config.json", "unet/config.json"]),
        ("restart_failed", False, []),
    ],
    ids=["restart_file", "restart_failed", "restart_failed_without_validators"],
)
@pytest.mark.timeout(timeout=20, method="thread")
def test_restart_of_a_paused_install_resumes_partials_it_does_not_restart(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
    diffusers_dir: Path,
    operation: str,
    validators: bool,
    expected_resumed: list[str],
) -> None:
    server = sdxl_turbo_server
    server.validators = validators
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short"]
    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    repo_files = server.take_downloads()
    partials = ["scheduler/scheduler_config.json", "unet/config.json"]
    _stop_halfway(job, server, partials)

    if operation == "restart_file":
        mm2_installer.restart_file(job, _SDXL_TURBO_FILES_URL + "unet/config.json")
    else:
        mm2_installer.restart_failed(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert sorted(server.take_downloads()) == sorted([*partials, _SDXL_TURBO_LAST_FILE])
    assert server.resumed == [
        (name, f"bytes={len(server.files[name]) // 2}-", server.etag(name)) for name in expected_resumed
    ]
    assert _installed_files(mm2_app_config, job) == set(repo_files)
    assert job.config_out is not None
    installed = mm2_app_config.models_path / job.config_out.path
    for name in partials:
        assert (installed / name).read_bytes() == (diffusers_dir / name).read_bytes()


@pytest.mark.timeout(timeout=20, method="thread")
def test_restart_never_splices_a_partial_onto_a_newer_upstream_revision(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
) -> None:
    server = sdxl_turbo_server
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short"]
    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    changed = "scheduler/scheduler_config.json"
    _stop_halfway(job, server, [changed])
    old_etag = server.etag(changed)
    # Same size, so only the validator can tell the revisions apart.
    new_revision = server.files[changed].replace(b"scaled_linear", b"SCALED_LINEAR")
    assert new_revision != server.files[changed] and len(new_revision) == len(server.files[changed])
    server.publish(changed, new_revision)

    mm2_installer.restart_file(job, _SDXL_TURBO_FILES_URL + _SDXL_TURBO_LAST_FILE)
    mm2_installer.wait_for_installs(timeout=10)

    # The server refused the stale range, so the part needs a restart instead of being completed from two revisions.
    assert server.resumed == [(changed, f"bytes={len(new_revision) // 2}-", old_etag)]
    assert job.status is InstallStatus.PAUSED
    assert [str(part.source) for part in job.download_parts if part.resume_required] == [
        _SDXL_TURBO_FILES_URL + changed
    ]

    server.take_downloads()
    mm2_installer.restart_failed(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    # The refused part paused the job before the requested file, which follows it in URL order, was fetched.
    assert server.take_downloads() == [changed, _SDXL_TURBO_LAST_FILE]
    assert job.config_out is not None
    assert (mm2_app_config.models_path / job.config_out.path / changed).read_bytes() == new_revision


@pytest.mark.timeout(timeout=20, method="thread")
def test_resume_never_splices_a_partial_onto_a_newer_upstream_revision(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
) -> None:
    server = sdxl_turbo_server
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short"]
    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    changed = "scheduler/scheduler_config.json"
    _stop_halfway(job, server, [changed])
    old_etag = server.etag(changed)
    new_revision = server.files[changed].replace(b"scaled_linear", b"SCALED_LINEAR")
    assert new_revision != server.files[changed] and len(new_revision) == len(server.files[changed])
    server.publish(changed, new_revision)

    mm2_installer.resume_job(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert server.resumed == [(changed, f"bytes={len(new_revision) // 2}-", old_etag)]
    assert job.status is InstallStatus.PAUSED
    assert [str(part.source) for part in job.download_parts if part.resume_required] == [
        _SDXL_TURBO_FILES_URL + changed
    ]

    mm2_installer.restart_failed(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert job.config_out is not None
    assert (mm2_app_config.models_path / job.config_out.path / changed).read_bytes() == new_revision


@pytest.mark.timeout(timeout=20, method="thread")
def test_resume_restarts_a_partial_without_validators_from_zero(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
) -> None:
    server = sdxl_turbo_server
    server.validators = False
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short"]
    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    changed = "scheduler/scheduler_config.json"
    _stop_halfway(job, server, [changed])

    mm2_installer.resume_job(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert server.resumed == []
    assert job.config_out is not None
    assert (mm2_app_config.models_path / job.config_out.path / changed).read_bytes() == server.files[changed]


class _ShortOnceAdapter(TestAdapter):
    """Serves a file without validators, and records each download's Range header. With `short_first`, the first
    download announces one byte more than it sends, which pauses the install with the whole body left as a partial."""

    def __init__(self, data: bytes, short_first: bool = True) -> None:
        super().__init__(data, headers={"Content-Length": len(data)})
        self.short_first = short_first
        self.ranges: list[str | None] = []

    def send(self, request, stream=False, **kwargs):
        self.ranges.append(request.headers.get("Range"))
        if self.short_first and len(self.ranges) == 1:
            short = TestAdapter(self.stream, headers={"Content-Length": len(self.stream) + 1})
            return short.send(request, stream=stream, **kwargs)
        return super().send(request, stream=stream, **kwargs)


@pytest.mark.parametrize("operation", ["resume_job", "restart_failed"])
@pytest.mark.timeout(timeout=20, method="thread")
def test_url_source_partial_restarted_from_zero_is_deleted_and_fetched_whole(
    mm2_installer: ModelInstallServiceBase,
    mm2_session,
    embedding_file: Path,
    operation: str,
) -> None:
    # A single-file URL source downloads into its staging directory and names the file from the response, so the
    # partial is not at the part's destination.
    url = "https://www.test.foo/download/unvalidated_embedding.safetensors"
    adapter = _ShortOnceAdapter(embedding_file.read_bytes())
    mm2_session.mount(url, adapter)
    job = mm2_installer.heuristic_import(source=url, config=ModelRecordChanges(type=ModelType.TextualInversion))
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    assert job._staging is not None and job._staging.tmpdir is not None
    assert [path.name for path in job._staging.tmpdir.glob("*.downloading")] == [
        "unvalidated_embedding.safetensors.downloading"
    ]

    getattr(mm2_installer, operation)(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert adapter.ranges == [None, None]


@pytest.mark.timeout(timeout=20, method="thread")
def test_restored_download_path_outside_staging_is_never_used(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_session,
    embedding_file: Path,
    tmp_path: Path,
) -> None:
    # A marker from a moved or copied root can name a download path in some other folder.
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    url = "https://www.test.foo/download/outside_embedding.safetensors"
    adapter = _ShortOnceAdapter(embedding_file.read_bytes(), short_first=False)
    mm2_session.mount(url, adapter)
    elsewhere = tmp_path / "elsewhere" / "outside_embedding.safetensors"
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"someone else's file")
    elsewhere_partial = elsewhere.with_name(elsewhere.name + ".downloading")
    elsewhere_partial.write_bytes(b"someone else's partial")
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}outside-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    job = ModelInstallJob(
        id=9910,
        source=URLModelSource(url=Url(url)),
        config_in=ModelRecordChanges(type=ModelType.TextualInversion),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmpdir)
    job._resume_metadata = {
        url: {"url": url, "canonical_url": url, "etag": '"v1"', "download_path": elsewhere.as_posix()}
    }
    mm2_installer._write_install_marker(job, status=InstallStatus.PAUSED)
    mm2_installer._restore_incomplete_installs()
    restored_job = mm2_installer.get_job_by_source(URLModelSource(url=Url(url)))[-1]
    assert restored_job.status is InstallStatus.PAUSED

    mm2_installer.resume_job(restored_job)
    mm2_installer.wait_for_installs(timeout=10)

    assert restored_job.complete, restored_job.error
    assert adapter.ranges == [None]
    assert elsewhere.read_bytes() == b"someone else's file"
    assert elsewhere_partial.read_bytes() == b"someone else's partial"


@pytest.mark.parametrize("recorded_path", ["outside_staging", "missing"])
@pytest.mark.timeout(timeout=20, method="thread")
def test_restored_url_source_partial_without_validators_restarts_from_zero(
    mm2_installer: ModelInstallServiceBase,
    mm2_session,
    mm2_app_config: InvokeAIAppConfig,
    embedding_file: Path,
    tmp_path: Path,
    recorded_path: str,
) -> None:
    # A single-file URL source names its file from the response, so its partial is found inside the staging folder,
    # not at a recorded path that a moved root or an interrupted marker write left unusable.
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    url = "https://www.test.foo/download/unvalidated_embedding.safetensors"
    data = embedding_file.read_bytes()
    adapter = _ShortOnceAdapter(data, short_first=False)
    mm2_session.mount(url, adapter)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restored-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    (tmpdir / "unvalidated_embedding.safetensors.downloading").write_bytes(data[: len(data) // 2])
    elsewhere = tmp_path / "elsewhere" / "unvalidated_embedding.safetensors"
    job = ModelInstallJob(
        id=9911,
        source=URLModelSource(url=Url(url)),
        config_in=ModelRecordChanges(type=ModelType.TextualInversion),
        local_path=tmpdir,
    )
    _stage(job, tmpdir)
    job._resume_metadata = {
        url: {
            "url": url,
            "canonical_url": url,
            "download_path": elsewhere.as_posix() if recorded_path == "outside_staging" else None,
        }
    }
    mm2_installer._write_install_marker(job, status=InstallStatus.PAUSED)
    mm2_installer._restore_incomplete_installs()
    restored_job = mm2_installer.get_job_by_source(URLModelSource(url=Url(url)))[-1]

    mm2_installer.resume_job(restored_job)
    [part] = restored_job.download_parts
    assert part.resume_from_scratch and part.resume_message
    mm2_installer.wait_for_installs(timeout=10)

    assert restored_job.complete, restored_job.error
    assert adapter.ranges == [None]
    assert restored_job.config_out is not None
    assert (mm2_app_config.models_path / restored_job.config_out.path).read_bytes() == data


@pytest.mark.parametrize("case", ["refused", "unvalidated"])
@pytest.mark.timeout(timeout=20, method="thread")
def test_resume_never_sends_an_unguarded_range_for_a_partial_it_cannot_delete(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    # A partial that must restart but is held open (a Windows lock) cannot be deleted. Resuming it without If-Range
    # would splice: in the refused case upstream is known to have changed, in the unvalidated one nothing would tell.
    server = sdxl_turbo_server
    server.validators = case == "refused"
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short"]
    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    changed = "scheduler/scheduler_config.json"
    _stop_halfway(job, server, [changed])
    old_revision = server.files[changed]
    new_revision = old_revision.replace(b"scaled_linear", b"SCALED_LINEAR")
    server.publish(changed, new_revision)
    if case == "refused":
        mm2_installer.resume_job(job)
        mm2_installer.wait_for_installs(timeout=10)
        assert job.status is InstallStatus.PAUSED
    resumed_before = list(server.resumed)
    partial = job.local_path / f"{changed}.downloading"
    real_unlink = Path.unlink

    def locked_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == partial:
            raise PermissionError(13, "The process cannot access the file", str(path))
        real_unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked_unlink)
        with pytest.raises(InstallDownloadConflictError, match="scheduler_config.json"):
            mm2_installer.resume_job(job)
        mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    assert server.resumed == resumed_before
    assert partial.read_bytes() == old_revision[: len(old_revision) // 2]

    mm2_installer.resume_job(job)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert server.resumed == resumed_before
    assert job.config_out is not None
    assert (mm2_app_config.models_path / job.config_out.path / changed).read_bytes() == new_revision


@pytest.mark.timeout(timeout=20, method="thread")
def test_resume_after_a_refused_range_restarts_the_partial_from_zero(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
) -> None:
    server = sdxl_turbo_server
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["short"]
    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED
    changed = "scheduler/scheduler_config.json"
    _stop_halfway(job, server, [changed])
    old_revision, old_etag = server.files[changed], server.etag(changed)
    new_revision = old_revision.replace(b"scaled_linear", b"SCALED_LINEAR")
    server.publish(changed, new_revision)

    mm2_installer.resume_job(job)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status is InstallStatus.PAUSED

    # The refusal recorded no validator of the new revision, so a second resume cannot pass If-Range with it.
    mm2_installer.resume_job(job)
    changed_part = next(part for part in job.download_parts if str(part.source) == _SDXL_TURBO_FILES_URL + changed)
    assert changed_part.resume_from_scratch and "refused" in (changed_part.resume_message or "")
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert server.resumed == [(changed, f"bytes={len(old_revision) // 2}-", old_etag)]
    assert job.config_out is not None
    assert (mm2_app_config.models_path / job.config_out.path / changed).read_bytes() == new_revision


_CRASHED_PART = "unet/config.json"


def _stage_a_crash_during(
    installer: ModelInstallService,
    app_config: InvokeAIAppConfig,
    server: _RepoFileServer,
    interrupted: str,
    case: str,
) -> tuple[Path, Path, bytes]:
    """Leave a staging folder as a crash while `interrupted` downloads leaves it.

    Returns the staging folder, the staged path of `interrupted` and that file's data.

    A crash leaves the marker as the last part start wrote it, with that part half written. Parts run in URL order.
    Copying the staging folder when the part after `interrupted` is requested captures the marker and finished files
    as such a crash leaves them; `interrupted` is then cut back to a half partial, or removed for "vanished". The
    original install then fails, which removes its own staging.
    """
    assert installer._wait_for_restore_complete(timeout=10)
    server.validators = case != "unvalidated"
    following = "unet/diffusion_pytorch_model.safetensors"
    crashed = app_config.models_path / f"{TMPDIR_PREFIX}crashed-{uuid.uuid4().hex}"
    jobs: list[ModelInstallJob] = []

    def crash_before(name: str) -> None:
        if name == following:
            assert jobs[0]._staging is not None and jobs[0]._staging.tmpdir is not None
            shutil.copytree(jobs[0]._staging.tmpdir, crashed)

    server.on_download = crash_before
    server.scripted[following] = ["fail"]
    jobs.append(installer.import_model(_SDXL_TURBO_SOURCE))
    installer.wait_for_installs(timeout=10)
    assert jobs[0].errored
    server.on_download = None
    server.take_downloads()
    assert jobs[0]._staging is not None and jobs[0]._staging.tmpdir is not None
    staged = crashed / jobs[0].local_path.relative_to(jobs[0]._staging.tmpdir) / interrupted
    data = server.files[interrupted]
    staged.unlink()
    if case != "vanished":
        staged.with_name(staged.name + ".downloading").write_bytes(data[: len(data) // 2])
    if case.startswith("refused"):
        marker_path = crashed / INSTALL_MARKER_FILENAME
        marker = json.loads(marker_path.read_text())
        for entry in marker["files"]:
            if entry["url"] == _SDXL_TURBO_FILES_URL + interrupted:
                entry["resume_required"] = True
                entry["resume_message"] = "Resume refused by server. Restart required."
                if case == "refused":
                    entry["resume_refused"] = True
                else:
                    del entry["resume_refused"]
        marker_path.write_text(json.dumps(marker))
    return crashed, staged, data


@pytest.mark.parametrize(
    ("case", "expected_message"),
    [
        ("validated", None),
        ("refused", "refused"),
        ("refused_by_an_older_build", "refused"),
        ("unvalidated", "could not be checked"),
        ("vanished", "missing"),
    ],
)
@pytest.mark.timeout(timeout=30, method="thread")
def test_install_restored_after_a_crash_resumes_only_partials_its_marker_validates(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
    case: str,
    expected_message: str | None,
) -> None:
    """The "refused" cases are a part the server already refused to resume, as its marker entry records (an older
    build recorded only the message); its validator still matches, so only that record keeps it from resuming."""
    assert isinstance(mm2_installer, ModelInstallService)
    crashed, _, data = _stage_a_crash_during(mm2_installer, mm2_app_config, sdxl_turbo_server, _CRASHED_PART, case)
    server = sdxl_turbo_server
    interrupted = _CRASHED_PART

    mm2_installer._restore_incomplete_installs()
    restored = mm2_installer.get_job_by_source(_SDXL_TURBO_SOURCE)[-1]
    assert restored._staging is not None and restored._staging.tmpdir == crashed
    mm2_installer.wait_for_installs(timeout=10)

    assert restored.complete, restored.error
    if case == "validated":
        assert server.resumed == [(interrupted, f"bytes={len(data) // 2}-", server.etag(interrupted))]
    else:
        assert server.resumed == []
    # Only the interrupted part is reported; the finished files it skipped, and those never started, are not.
    reported = {str(part.source): part.resume_message for part in restored.download_parts if part.resume_from_scratch}
    if expected_message is None:
        assert reported == {}
    else:
        assert list(reported) == [_SDXL_TURBO_FILES_URL + interrupted]
        assert expected_message in (reported[_SDXL_TURBO_FILES_URL + interrupted] or "")
    assert restored.config_out is not None
    assert (mm2_app_config.models_path / restored.config_out.path / interrupted).read_bytes() == data


@pytest.mark.parametrize("case", ["refused", "unvalidated"])
@pytest.mark.timeout(timeout=30, method="thread")
def test_restore_keeps_a_partial_it_cannot_delete_and_leaves_the_install_paused(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    # The partial must restart, but another process holds it open. Startup must neither resume it without a validator
    # nor treat the failure as an install error, which would delete the staging folder.
    assert isinstance(mm2_installer, ModelInstallService)
    staging_dir, staged, data = _stage_a_crash_during(
        mm2_installer, mm2_app_config, sdxl_turbo_server, _CRASHED_PART, case
    )
    partial = staged.with_name(staged.name + ".downloading")
    real_unlink = Path.unlink

    def locked_unlink(path: Path, missing_ok: bool = False) -> None:
        if path == partial:
            raise PermissionError(13, "The process cannot access the file", str(path))
        real_unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked_unlink)
        mm2_installer._restore_incomplete_installs()
        mm2_installer.wait_for_installs(timeout=10)

    restored = mm2_installer.get_job_by_source(_SDXL_TURBO_SOURCE)[-1]
    assert restored._staging is not None and restored._staging.tmpdir == staging_dir
    assert restored.status is InstallStatus.PAUSED
    assert json.loads((staging_dir / INSTALL_MARKER_FILENAME).read_text())["status"] == "paused"
    assert partial.read_bytes() == data[: len(data) // 2]
    assert sdxl_turbo_server.take_downloads() == []
    assert sdxl_turbo_server.resumed == []


@pytest.mark.timeout(timeout=20, method="thread")
def test_restart_file_after_an_error_also_fetches_every_file_deleted_with_the_staging(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    sdxl_turbo_server: _RepoFileServer,
) -> None:
    server = sdxl_turbo_server
    server.scripted[_SDXL_TURBO_LAST_FILE] = ["fail"]

    job = mm2_installer.import_model(_SDXL_TURBO_SOURCE)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.errored
    repo_files = server.take_downloads()

    mm2_installer.restart_file(job, _SDXL_TURBO_FILES_URL + _SDXL_TURBO_LAST_FILE)
    mm2_installer.wait_for_installs(timeout=10)

    assert job.complete, job.error
    assert sorted(server.take_downloads()) == sorted(repo_files)
    assert _installed_files(mm2_app_config, job) == set(repo_files)


def test_restore_claims_downloads_done_staging_before_queueing(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}restore-complete-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    staging_job = ModelInstallJob(
        id=99998,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADS_DONE,
    )
    _stage(staging_job, tmpdir)
    (tmpdir / "model.safetensors").write_bytes(b"downloaded model")
    _write_v1_marker(staging_job, InstallStatus.DOWNLOADS_DONE)

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        session=mm2_session,
    )
    queued_jobs: list[ModelInstallJob] = []

    def capture_queued_job(job: ModelInstallJob) -> None:
        assert _claim_path(tmpdir).exists()
        queued_jobs.append(job)

    monkeypatch.setattr(restored_installer, "_put_in_queue", capture_queued_job)

    try:
        restored_installer._restore_incomplete_installs()
        assert len(queued_jobs) == 1
        assert queued_jobs[0].downloads_done
        assert queued_jobs[0]._staging.claimed
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("operation", ["restart_failed", "restart_file"])
def test_restart_clears_partials_before_retry(
    operation: str,
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(
        source=source.url,
        dest=tmp_path / "model.safetensors",
        canonical_url="https://cdn.example.com/model.safetensors",
        etag='"model-etag"',
        expected_total_bytes=8,
    )
    download_job = MultiFileDownloadJob(id=123, dest=tmp_path, download_parts={part})
    job = ModelInstallJob(id=99999, source=source, config_in=ModelRecordChanges(), local_path=tmp_path)
    staging = _stage(job, tmp_path)
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=8)

    monkeypatch.setattr(mm2_installer, "_multifile_download", lambda **_: download_job)
    submit_multifile_download = MagicMock()
    monkeypatch.setattr(mm2_installer._download_queue, "submit_multifile_download", submit_multifile_download)
    try:
        mm2_installer._enqueue_remote_download(
            job=job,
            source=source,
            remote_files=[remote_file],
            metadata=None,
        )

        part.resume_required = True
        mm2_installer._download_cancelled_callback(download_job)

        assert job.status == InstallStatus.PAUSED
        assert job.model_dump(mode="json")["download_parts"][0]["resume_required"] is True
        marker = _read_marker(tmp_path)
        assert marker is not None
        assert marker["files"][0]["etag"] == '"model-etag"'
        assert marker["files"][0]["resume_required"] is True
        submit_multifile_download.assert_called_once_with(download_job)

        monkeypatch.setattr(
            mm2_installer, "_remote_files_from_source", lambda _source, revision=None: ([remote_file], None)
        )
        enqueue_remote_download = MagicMock()
        monkeypatch.setattr(mm2_installer, "_enqueue_remote_download", enqueue_remote_download)
        if operation == "restart_failed":
            mm2_installer.restart_failed(job)
        else:
            mm2_installer.restart_file(job, str(source.url))

        assert job.status == InstallStatus.WAITING
        enqueue_remote_download.assert_called_once()
        assert enqueue_remote_download.call_args.kwargs["restart_from_zero"] == {str(source.url)}
    finally:
        staging.release_claim()


@pytest.mark.parametrize(
    ("validator_field", "validator_value"),
    [("etag", '"original-etag"'), ("last_modified", "Wed, 01 Jan 2025 00:00:00 GMT")],
)
def test_resume_restored_partial_keeps_if_range_when_part_fails_before_started_callback(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    monkeypatch: pytest.MonkeyPatch,
    validator_field: str,
    validator_value: str,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    source = URLModelSource(url=Url("https://test.com/resume/model.safetensors"))
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}resume-validator-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    partial_path = tmpdir / "model.safetensors.downloading"
    partial_path.write_bytes(b"part")

    old_part = DownloadJob(
        source=source.url,
        dest=tmpdir / "model.safetensors",
        download_path=tmpdir / "model.safetensors",
        canonical_url=str(source.url),
        expected_total_bytes=100,
        bytes=4,
        **{validator_field: validator_value},
    )
    paused_job = ModelInstallJob(
        id=98765,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
        download_parts={old_part},
    )
    _stage(paused_job, tmpdir)
    mm2_installer._write_install_marker(paused_job, status=InstallStatus.PAUSED)

    class CapturingErrorAdapter(TestAdapter):
        def __init__(self) -> None:
            super().__init__(b"server error", status=500)
            self.requests = []

        def send(self, request, **kwargs):
            self.requests.append(request)
            return super().send(request, **kwargs)

    adapter = CapturingErrorAdapter()
    mm2_session.mount(str(source.url), adapter)
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=100)
    restored_events = TestEventService()
    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=restored_events,
        session=mm2_session,
    )
    monkeypatch.setattr(
        restored_installer, "_remote_files_from_source", lambda _source, revision=None: ([remote_file], None)
    )

    try:
        restored_installer._restore_incomplete_installs()
        [restored_job] = restored_installer.list_jobs()
        assert restored_job.paused

        restored_installer.resume_job(restored_job)
        mm2_download_queue.join()

        assert len(adapter.requests) == 1
        assert adapter.requests[0].headers["Range"] == "bytes=4-"
        assert adapter.requests[0].headers["If-Range"] == validator_value
        assert not any(isinstance(event, ModelInstallDownloadStartedEvent) for event in restored_events.events)
        assert restored_job.status == InstallStatus.PAUSED
        marker = _read_marker(tmpdir)
        assert marker is not None
        assert marker["files"][0][validator_field] == validator_value
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize(
    ("validator_field", "validator_value"),
    [("etag", '"original-etag"'), ("last_modified", "Wed, 01 Jan 2025 00:00:00 GMT")],
)
def test_resume_live_paused_partial_sends_if_range(
    mm2_installer: ModelInstallServiceBase,
    mm2_download_queue,
    mm2_session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    validator_field: str,
    validator_value: str,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    source = URLModelSource(url=Url("https://test.com/resume/live-model.safetensors"))
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}live-resume-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    partial_path = tmpdir / "model.safetensors.downloading"
    partial_path.write_bytes(b"part")
    part = DownloadJob(
        source=source.url,
        dest=tmpdir / "model.safetensors",
        download_path=tmpdir / "model.safetensors",
        canonical_url=str(source.url),
        expected_total_bytes=100,
        bytes=4,
        **{validator_field: validator_value},
    )
    download_job = MultiFileDownloadJob(id=98766, dest=tmpdir, download_parts={part})
    install_job = ModelInstallJob(
        id=download_job.id,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(install_job, tmpdir)
    install_job._multifile_job = download_job
    install_job.download_parts = download_job.download_parts
    mm2_installer._download_cache[download_job.id] = install_job
    mm2_installer._download_error_callback(download_job, RequestsConnectionError("connection reset"))

    assert install_job.status == InstallStatus.PAUSED
    assert install_job.download_parts == {part}
    marker = _read_marker(tmpdir)
    assert marker is not None
    assert marker["files"][0][validator_field] == validator_value

    class CapturingErrorAdapter(TestAdapter):
        def __init__(self) -> None:
            super().__init__(b"server error", status=500)
            self.requests = []

        def send(self, request, **kwargs):
            self.requests.append(request)
            return super().send(request, **kwargs)

    adapter = CapturingErrorAdapter()
    mm2_session.mount(str(source.url), adapter)
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=100)
    monkeypatch.setattr(
        mm2_installer, "_remote_files_from_source", lambda _source, revision=None: ([remote_file], None)
    )

    try:
        mm2_installer.resume_job(install_job)
        mm2_download_queue.join()

        assert len(adapter.requests) == 1
        assert adapter.requests[0].headers["Range"] == "bytes=4-"
        assert adapter.requests[0].headers["If-Range"] == validator_value
        assert install_job.status == InstallStatus.PAUSED
        marker = _read_marker(tmpdir)
        assert marker is not None
        assert marker["files"][0][validator_field] == validator_value
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("callback_name", ["_download_error_callback", "_download_cancelled_callback"])
def test_download_terminal_callbacks_preserve_recovery_protected_staging(
    callback_name: str, mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}callback-recovery-{callback_name}"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors"
    payload.write_bytes(b"recovery data")
    _recovery_path(tmpdir).write_text("preserve", encoding="utf-8")

    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=payload)
    download_job = MultiFileDownloadJob(id=456, dest=tmpdir, download_parts={part})
    install_job = ModelInstallJob(
        id=456,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(install_job, tmpdir).claim()
    install_job._multifile_job = download_job
    installer._download_cache[download_job.id] = install_job
    monkeypatch.setattr(installer._download_queue, "cancel_job", MagicMock())

    if callback_name == "_download_error_callback":
        installer._download_error_callback(download_job, RuntimeError("download failed"))
    else:
        installer._download_cancelled_callback(download_job)

    assert _recovery_path(tmpdir).exists()
    assert payload.read_bytes() == b"recovery data"
    # The recovery mark protects the data from here on; a leftover claim would block cleanup until restart.
    assert not _claim_path(tmpdir).exists()


def test_download_completion_during_shutdown_preserves_staging_for_restore(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}shutdown-download-complete"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors"
    payload.write_bytes(b"downloaded model")

    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=payload)
    part.status = DownloadJobStatus.COMPLETED
    download_job = MultiFileDownloadJob(id=457, dest=tmpdir, download_parts={part})
    download_job.status = DownloadJobStatus.COMPLETED
    install_job = ModelInstallJob(
        id=457,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(install_job, tmpdir)
    install_job._multifile_job = download_job
    install_job._staging.claim()
    installer._install_jobs.append(install_job)
    installer._download_cache[download_job.id] = install_job
    monkeypatch.setattr(installer._download_queue, "cancel_job", MagicMock())
    installer._stop_event.set()

    callback_errors: list[BaseException] = []
    callback_done = threading.Event()

    def complete_download() -> None:
        try:
            installer._download_complete_callback(download_job)
        except BaseException as e:
            callback_errors.append(e)
        finally:
            callback_done.set()

    callback_thread = threading.Thread(target=complete_download, daemon=True)
    callback_thread.start()
    callback_thread.join(timeout=2)

    try:
        assert callback_done.is_set(), "download completion deadlocked while cancelling during shutdown"
        assert not callback_thread.is_alive()
        assert not callback_errors
        assert install_job.downloads_done
        assert tmpdir.exists()
        marker = _read_marker(tmpdir)
        assert marker is not None
        assert marker["status"] == InstallStatus.DOWNLOADS_DONE.value
        assert not _claim_path(tmpdir).exists()
    finally:
        # A deadlocked daemon callback is expected to survive a failed assertion in the regression case; keep fixture
        # teardown from waiting on the same broken lock path.
        installer._running = False
        if installer._install_thread is not None:
            installer._install_thread.join(timeout=2)


def test_stop_releases_claim_for_completed_downloads_waiting_to_install(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}shutdown-completed-download"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors"
    payload.write_bytes(b"downloaded model")
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=payload)
    part.status = DownloadJobStatus.COMPLETED
    download_job = MultiFileDownloadJob(id=458, dest=tmpdir, download_parts={part})
    download_job.status = DownloadJobStatus.COMPLETED
    install_job = ModelInstallJob(
        id=458,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADS_DONE,
    )
    _stage(install_job, tmpdir)
    install_job._staging.claim()
    install_job._multifile_job = download_job
    installer._install_jobs.append(install_job)

    installer.stop()

    try:
        assert install_job.downloads_done
        assert tmpdir.exists()
        marker = _read_marker(tmpdir)
        assert marker is not None
        assert marker["status"] == InstallStatus.DOWNLOADS_DONE.value
        assert not _claim_path(tmpdir).exists()
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_paused_remote_install_stays_hidden_from_orphan_cleanup(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    from invokeai.app.services.orphaned_models import OrphanedModelsService

    installer = mm2_installer
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}paused-install-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors"
    payload.write_bytes(b"paused model")
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=payload)
    part.pause()
    part.status = DownloadJobStatus.PAUSED
    download_job = MultiFileDownloadJob(id=461, dest=tmpdir, download_parts={part})
    download_job.pause()
    download_job.status = DownloadJobStatus.PAUSED
    job = ModelInstallJob(
        id=461,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    installer._download_cache[download_job.id] = job
    orphan_service = OrphanedModelsService(config=mm2_app_config, store=installer.record_store)

    try:
        installer._download_cancelled_callback(download_job)

        assert _claim_path(tmpdir).exists()
        assert tmpdir.name not in {orphan.path for orphan in orphan_service.find_orphaned_models()}
        result = orphan_service.delete_orphaned_models([tmpdir.name])[tmpdir.name]
        assert "reserved" in result
        assert payload.exists()
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_cancel_active_remote_install_waits_for_download_queue_cleanup(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}cancel-active-download"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors.downloading"
    payload.write_bytes(b"partial download")
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmpdir / "model.safetensors")
    part.status = DownloadJobStatus.RUNNING
    download_job = MultiFileDownloadJob(id=460, dest=tmpdir, download_parts={part})
    download_job.status = DownloadJobStatus.RUNNING
    job = ModelInstallJob(
        id=460,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    installer._install_jobs.append(job)
    installer._download_cache[download_job.id] = job
    cancel_download = MagicMock()
    monkeypatch.setattr(installer._download_queue, "cancel_job", cancel_download)

    installer.cancel_job(job)

    try:
        assert cancel_download.call_args.args == (download_job,)
        assert tmpdir.exists()
        assert payload.exists()
        assert _claim_path(tmpdir).exists()
        assert installer._download_cache.get(download_job.id) is job

        # Cancellation may race an interrupted part being marked resumable by the queue.
        part.resume_required = True
        installer._download_cancelled_callback(download_job)

        assert job.cancelled
        assert not tmpdir.exists()
        assert not _claim_path(tmpdir).exists()
        assert download_job.id not in installer._download_cache
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("terminal_callback", ["complete", "error"])
def test_cancel_waits_for_pending_terminal_download_callback(
    terminal_callback: str,
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}cancel-pending-{terminal_callback}"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors"
    payload.write_bytes(b"downloaded model")
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=payload)
    part.status = DownloadJobStatus.COMPLETED if terminal_callback == "complete" else DownloadJobStatus.ERROR
    download_job = MultiFileDownloadJob(id=4587, dest=tmpdir, download_parts={part})
    download_job.status = part.status
    job = ModelInstallJob(
        id=4587,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    job.download_parts = download_job.download_parts
    installer._install_jobs.append(job)
    installer._download_cache[download_job.id] = job
    cancel_download = MagicMock()
    monkeypatch.setattr(installer._download_queue, "cancel_job", cancel_download)

    try:
        installer.cancel_job(job)

        assert job.cancelled
        assert tmpdir.exists()
        assert payload.exists()
        assert _claim_path(tmpdir).exists()
        cancel_download.assert_called_once_with(download_job)

        if terminal_callback == "complete":
            installer._download_complete_callback(download_job)
        else:
            installer._download_error_callback(download_job, RuntimeError("late download error"))

        assert job.cancelled
        assert download_job.id not in installer._download_cache
        assert installer._install_queue.qsize() == 0
        assert not tmpdir.exists()
        assert not _claim_path(tmpdir).exists()
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("terminal_callback", ["complete", "error"])
def test_pause_survives_pending_terminal_download_callback(
    terminal_callback: str,
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}pause-pending-{terminal_callback}"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors"
    payload.write_bytes(b"downloaded model")
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=payload)
    part.status = DownloadJobStatus.COMPLETED if terminal_callback == "complete" else DownloadJobStatus.ERROR
    download_job = MultiFileDownloadJob(id=4588, dest=tmpdir, download_parts={part})
    download_job.status = part.status
    job = ModelInstallJob(
        id=4588,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    job.download_parts = download_job.download_parts
    installer._install_jobs.append(job)
    installer._download_cache[download_job.id] = job
    monkeypatch.setattr(installer._download_queue, "pause_job", MagicMock())

    try:
        installer.pause_job(job)

        if terminal_callback == "complete":
            installer._download_complete_callback(download_job)
        else:
            installer._download_error_callback(download_job, RuntimeError("late download error"))

        assert job.paused
        assert download_job.id not in installer._download_cache
        assert installer._install_queue.qsize() == 0
        assert tmpdir.exists()
        assert payload.exists()
        assert _claim_path(tmpdir).exists()
        marker = _read_marker(tmpdir)
        assert marker is not None and marker["status"] == InstallStatus.PAUSED.value
    finally:
        installer.cancel_job(job)
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_stop_preserves_staging_claim_until_download_pause_callback(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}shutdown-active-download"
    tmpdir.mkdir()
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmpdir / "model.safetensors")
    part.status = DownloadJobStatus.RUNNING
    download_job = MultiFileDownloadJob(id=459, dest=tmpdir, download_parts={part})
    job = ModelInstallJob(
        id=459,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    installer._install_jobs.append(job)
    installer._download_cache[download_job.id] = job

    installer.stop()

    try:
        assert job.paused
        assert installer._download_cache.get(download_job.id) is job
        assert _claim_path(tmpdir).exists()

        installer._download_cancelled_callback(download_job)

        assert download_job.id not in installer._download_cache
        assert not _claim_path(tmpdir).exists()
        assert tmpdir.exists()
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)


def test_shutdown_releases_claim_when_pause_callback_already_ran(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}shutdown-after-pause-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmpdir / "model.safetensors")
    part.status = DownloadJobStatus.PAUSED
    download_job = MultiFileDownloadJob(id=4581, dest=tmpdir, download_parts={part})
    download_job.status = DownloadJobStatus.PAUSED
    job = ModelInstallJob(
        id=4581,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    installer._install_jobs.append(job)
    installer._download_cache[download_job.id] = job

    try:
        # The pause callback proves the queue has stopped touching staging, but a live user-paused job
        # intentionally keeps its claim until shutdown.
        installer._download_cancelled_callback(download_job)
        assert download_job.id not in installer._download_cache
        assert _claim_path(tmpdir).exists()

        installer.stop()

        assert not _claim_path(tmpdir).exists()
        marker = json.loads((tmpdir / INSTALL_MARKER_FILENAME).read_text(encoding="utf-8"))
        assert marker["status"] == InstallStatus.PAUSED.value
        assert tmpdir.exists()
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_cancel_after_pause_callback_cleans_staging(mm2_installer: ModelInstallServiceBase, tmp_path: Path) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}cancel-after-pause"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors.downloading"
    payload.write_bytes(b"partial model")
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmpdir / "model.safetensors")
    part.status = DownloadJobStatus.PAUSED
    download_job = MultiFileDownloadJob(id=4583, dest=tmpdir, download_parts={part})
    download_job.status = DownloadJobStatus.PAUSED
    job = ModelInstallJob(
        id=4583,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    installer._install_jobs.append(job)
    installer._download_cache[download_job.id] = job

    try:
        installer._download_cancelled_callback(download_job)
        assert _claim_path(tmpdir).exists()

        installer.cancel_job(job)

        assert job.cancelled
        assert not tmpdir.exists()
        assert not _claim_path(tmpdir).exists()
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("operation", ["resume", "restart_failed", "restart_file"])
def test_remote_download_replacement_waits_for_previous_callback(
    operation: str,
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    target = tmp_path / "model.safetensors"
    partial = target.with_name(target.name + ".downloading")
    partial.write_bytes(b"partial data")
    part = DownloadJob(source=source.url, dest=target)
    part.bytes = len(b"partial data")
    part.download_path = target
    part.resume_required = True
    old_download = MultiFileDownloadJob(id=4582, dest=tmp_path, download_parts={part})
    old_download.status = DownloadJobStatus.RUNNING
    job = ModelInstallJob(
        id=4582,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=InstallStatus.PAUSED if operation == "resume" else InstallStatus.ERROR,
    )
    _stage(job, tmp_path)
    job._multifile_job = old_download
    job.download_parts = old_download.download_parts
    installer._download_cache[old_download.id] = job
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=64)
    monkeypatch.setattr(installer, "_remote_files_from_source", lambda _source, revision=None: ([remote_file], None))
    monkeypatch.setattr(installer._download_queue, "submit_multifile_download", MagicMock())

    with pytest.raises(InstallDownloadConflictError, match="previous download"):
        if operation == "resume":
            installer.resume_job(job)
        elif operation == "restart_failed":
            installer.restart_failed(job)
        else:
            installer.restart_file(job, str(source.url))

    assert job._multifile_job is old_download
    assert installer._download_cache[old_download.id] is job
    assert partial.read_bytes() == b"partial data"


def test_concurrent_restart_requests_are_serialized(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    job = ModelInstallJob(
        id=4584,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=InstallStatus.ERROR,
    )
    _stage(job, tmp_path)
    job._staging.claim()
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=64)
    metadata_started = threading.Event()
    release_metadata = threading.Event()

    def blocked_metadata(_source: URLModelSource, revision: str | None = None) -> tuple[list[RemoteModelFile], None]:
        metadata_started.set()
        assert release_metadata.wait(timeout=5)
        return [remote_file], None

    monkeypatch.setattr(installer, "_remote_files_from_source", blocked_metadata)
    submit_download = MagicMock()
    monkeypatch.setattr(installer._download_queue, "submit_multifile_download", submit_download)
    errors: list[BaseException] = []

    def restart() -> None:
        try:
            installer.restart_file(job, str(source.url))
        except BaseException as error:
            errors.append(error)

    first_request = threading.Thread(target=restart)
    first_request.start()
    try:
        assert metadata_started.wait(timeout=5)
        with pytest.raises(InstallDownloadConflictError, match="previous download"):
            installer.restart_file(job, str(source.url))
    finally:
        release_metadata.set()
        first_request.join(timeout=5)

    assert not first_request.is_alive()
    assert errors == []
    submit_download.assert_called_once()
    job._staging.release_claim()
    (tmp_path / INSTALL_MARKER_FILENAME).unlink(missing_ok=True)


def test_concurrent_resume_requests_are_serialized(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    job = ModelInstallJob(
        id=4586,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmp_path)
    job._staging.claim()
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=64)
    metadata_started = threading.Event()
    release_metadata = threading.Event()

    def blocked_metadata(_source: URLModelSource, revision: str | None = None) -> tuple[list[RemoteModelFile], None]:
        metadata_started.set()
        assert release_metadata.wait(timeout=5)
        return [remote_file], None

    monkeypatch.setattr(installer, "_remote_files_from_source", blocked_metadata)
    submit_download = MagicMock()
    monkeypatch.setattr(installer._download_queue, "submit_multifile_download", submit_download)
    errors: list[BaseException] = []

    def resume() -> None:
        try:
            installer.resume_job(job)
        except BaseException as error:
            errors.append(error)

    first_request = threading.Thread(target=resume)
    first_request.start()
    try:
        assert metadata_started.wait(timeout=5)
        with pytest.raises(InstallDownloadConflictError, match="previous download"):
            installer.resume_job(job)
    finally:
        release_metadata.set()
        first_request.join(timeout=5)

    assert not first_request.is_alive()
    assert errors == []
    submit_download.assert_called_once()
    installer._download_cache.pop(job._multifile_job.id)
    job._staging.release_claim()
    (tmp_path / INSTALL_MARKER_FILENAME).unlink(missing_ok=True)


@pytest.mark.parametrize(
    ("operation", "initial_status"),
    [
        ("resume", InstallStatus.PAUSED),
        ("restart_failed", InstallStatus.ERROR),
        ("restart_file", InstallStatus.ERROR),
    ],
)
def test_remote_download_preparation_failure_preserves_retryable_state(
    operation: str,
    initial_status: InstallStatus,
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmp_path / "model.safetensors")
    part.resume_required = True
    job = ModelInstallJob(
        id=4589,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=initial_status,
        download_parts={part},
    )
    _stage(job, tmp_path)
    job._multifile_job = MultiFileDownloadJob(id=4589, dest=tmp_path, download_parts={part})
    monkeypatch.setattr(
        installer,
        "_remote_files_from_source",
        MagicMock(side_effect=RuntimeError("transient metadata failure")),
    )

    with pytest.raises(RuntimeError, match="transient metadata failure"):
        if operation == "resume":
            installer.resume_job(job)
        elif operation == "restart_failed":
            installer.restart_failed(job)
        else:
            installer.restart_file(job, str(source.url))

    assert job.status == initial_status
    assert job.id not in installer._remote_download_operations
    assert not installer._download_cache


@pytest.mark.parametrize(
    ("operation", "initial_status"),
    [("resume", InstallStatus.PAUSED), ("restart_failed", InstallStatus.ERROR)],
)
def test_remote_download_retry_with_no_matching_files_preserves_retryable_state(
    operation: str,
    initial_status: InstallStatus,
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmp_path / "model.safetensors")
    part.resume_required = True
    job = ModelInstallJob(
        id=4590,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=initial_status,
        download_parts={part},
    )
    _stage(job, tmp_path)
    job._multifile_job = MultiFileDownloadJob(id=4590, dest=tmp_path, download_parts={part})
    monkeypatch.setattr(installer, "_remote_files_from_source", lambda _source, revision=None: ([], None))

    with pytest.raises(RuntimeError, match="No remote files are available to download"):
        if operation == "resume":
            installer.resume_job(job)
        else:
            installer.restart_failed(job)

    assert job.status == initial_status
    assert job.id not in installer._remote_download_operations
    assert not installer._download_cache


@pytest.mark.parametrize("install_worker_started", [False, True])
def test_pause_conflicts_after_download_install_handoff(
    install_worker_started: bool,
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}pause-install-handoff-{install_worker_started}"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors"
    payload.write_bytes(b"downloaded model")
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=payload)
    part.status = DownloadJobStatus.COMPLETED
    download_job = MultiFileDownloadJob(id=4587, dest=tmpdir, download_parts={part})
    download_job.status = DownloadJobStatus.COMPLETED
    job = ModelInstallJob(
        id=4587,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    job.download_parts = download_job.download_parts
    installer._install_jobs.append(job)
    installer._download_cache[download_job.id] = job
    queue_install_job = MagicMock(return_value=True)
    monkeypatch.setattr(installer, "_queue_install_job_locked", queue_install_job)

    try:
        installer._download_complete_callback(download_job)
        expected_status = InstallStatus.DOWNLOADS_DONE
        if install_worker_started:
            job.status = InstallStatus.WAITING
            job._install_phase = "preflight"
            installer._active_install_job = job
            expected_status = InstallStatus.WAITING

        with pytest.raises(InstallDownloadConflictError, match="cannot be paused"):
            installer.pause_job(job)

        assert job.status == expected_status
        queue_install_job.assert_called_once_with(job)
        assert tmpdir.exists()
        assert _claim_path(tmpdir).exists()
    finally:
        installer._active_install_job = None
        job._install_phase = None
        job.status = InstallStatus.DOWNLOADS_DONE
        installer.cancel_job(job)
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("action", ["cancel", "pause"])
def test_install_state_changes_conflict_during_remote_download_handoff(
    action: str,
    mm2_installer: ModelInstallServiceBase,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}handoff-{action}"
    tmpdir.mkdir()
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmpdir / "model.safetensors")
    part.status = DownloadJobStatus.PAUSED
    download_job = MultiFileDownloadJob(id=4585, dest=tmpdir, download_parts={part})
    download_job.status = DownloadJobStatus.PAUSED
    job = ModelInstallJob(
        id=4585,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    job.download_parts = download_job.download_parts
    installer._install_jobs.append(job)
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=64)
    metadata_started = threading.Event()
    release_metadata = threading.Event()

    def blocked_metadata(_source: URLModelSource, revision: str | None = None) -> tuple[list[RemoteModelFile], None]:
        metadata_started.set()
        assert release_metadata.wait(timeout=5)
        return [remote_file], None

    monkeypatch.setattr(installer, "_remote_files_from_source", blocked_metadata)
    submit_download = MagicMock()
    monkeypatch.setattr(installer._download_queue, "submit_multifile_download", submit_download)
    operation_errors: list[BaseException] = []

    def resume() -> None:
        try:
            installer.resume_job(job)
        except BaseException as error:
            operation_errors.append(error)

    operation_thread = threading.Thread(target=resume)
    operation_thread.start()
    try:
        assert metadata_started.wait(timeout=5)
        with pytest.raises(InstallDownloadConflictError, match="being prepared"):
            if action == "cancel":
                installer.cancel_job(job)
            else:
                installer.pause_job(job)
        assert tmpdir.exists()
        assert _claim_path(tmpdir).exists()
    finally:
        release_metadata.set()
        operation_thread.join(timeout=5)

    assert not operation_thread.is_alive()
    assert operation_errors == []
    submit_download.assert_called_once()
    assert not job.cancelled
    installer._download_cache.pop(job._multifile_job.id)
    job._staging.release_claim()
    (tmpdir / INSTALL_MARKER_FILENAME).unlink(missing_ok=True)
    _claim_path(tmpdir).unlink(missing_ok=True)


def test_shutdown_waits_for_remote_download_handoff_and_preserves_pause(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}shutdown-handoff-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmpdir / "model.safetensors")
    part.status = DownloadJobStatus.PAUSED
    download_job = MultiFileDownloadJob(id=4586, dest=tmpdir, download_parts={part})
    download_job.status = DownloadJobStatus.PAUSED
    job = ModelInstallJob(
        id=4586,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmpdir)
    job._staging.claim()
    job._multifile_job = download_job
    job.download_parts = download_job.download_parts
    installer._install_jobs.append(job)
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=64)
    metadata_started = threading.Event()
    release_metadata = threading.Event()
    stop_finished = threading.Event()

    def blocked_metadata(_source: URLModelSource, revision: str | None = None) -> tuple[list[RemoteModelFile], None]:
        metadata_started.set()
        assert release_metadata.wait(timeout=5)
        return [remote_file], None

    monkeypatch.setattr(installer, "_remote_files_from_source", blocked_metadata)
    submit_download = MagicMock()
    monkeypatch.setattr(installer._download_queue, "submit_multifile_download", submit_download)
    operation_errors: list[BaseException] = []

    def resume() -> None:
        try:
            installer.resume_job(job)
        except BaseException as error:
            operation_errors.append(error)

    operation_thread = threading.Thread(target=resume)
    stop_thread = threading.Thread(target=lambda: (installer.stop(), stop_finished.set()))
    operation_thread.start()
    try:
        assert metadata_started.wait(timeout=5)
        stop_thread.start()
        assert installer._stop_event.wait(timeout=5)
    finally:
        release_metadata.set()
        operation_thread.join(timeout=5)
        if stop_thread.ident is not None:
            stop_thread.join(timeout=5)

    assert not operation_thread.is_alive()
    assert not stop_thread.is_alive()
    assert stop_finished.is_set()
    assert len(operation_errors) == 1
    assert isinstance(operation_errors[0], InstallDownloadConflictError)
    submit_download.assert_not_called()
    assert job.paused
    assert tmpdir.exists()
    assert not _claim_path(tmpdir).exists()
    marker = json.loads((tmpdir / INSTALL_MARKER_FILENAME).read_text(encoding="utf-8"))
    assert marker["status"] == InstallStatus.PAUSED.value
    shutil.rmtree(tmpdir, ignore_errors=True)


def test_remote_staging_is_claimed_before_download_submission(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}claim-before-download"
    tmpdir.mkdir()
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    payload = tmpdir / "model.safetensors"
    part = DownloadJob(source=source.url, dest=payload)
    download_job = MultiFileDownloadJob(id=457, dest=tmpdir, download_parts={part})
    job = ModelInstallJob(id=457, source=source, config_in=ModelRecordChanges(), local_path=tmpdir)
    _stage(job, tmpdir)
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=8)
    monkeypatch.setattr(installer, "_multifile_download", lambda **_: download_job)

    def assert_claimed_before_submit(submitted_job: MultiFileDownloadJob) -> None:
        assert submitted_job is download_job
        assert _claim_path(tmpdir).exists()
        assert job._staging.claimed

    monkeypatch.setattr(installer._download_queue, "submit_multifile_download", assert_claimed_before_submit)

    installer._enqueue_remote_download(
        job=job,
        source=source,
        remote_files=[remote_file],
        metadata=None,
    )

    assert _claim_path(tmpdir).exists()
    # The fixture does not run a download worker for this synthetic job.
    installer._download_cache.pop(download_job.id)
    job._staging.release(preserve_recovery=False, completed=False)


def test_install_worker_preserves_remote_staging_when_claim_conflicts(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}claim-conflict"
    tmpdir.mkdir()
    payload = tmpdir / "model.safetensors"
    payload.write_bytes(b"owned by another install")
    HeldClaim(tmpdir)

    job = ModelInstallJob(
        id=458,
        source=URLModelSource(url=Url("https://example.com/model.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADS_DONE,
    )
    _stage(job, tmpdir)
    installer._install_queue.put(job)

    def attempt_transfer(queued_job: ModelInstallJob) -> None:
        installer._begin_install_transfer(queued_job)

    try:
        monkeypatch.setattr(installer, "_register_or_install", attempt_transfer)
        installer._install_queue.put(job)
        installer._install_queue.join()

        assert job.errored
        assert payload.read_bytes() == b"owned by another install"
        assert _claim_path(tmpdir).exists()
    finally:
        # This sidecar belongs to the simulated competing operation.
        _claim_path(tmpdir).unlink(missing_ok=True)


def test_resume_reports_restart_from_scratch_on_fresh_parts(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resuming replaces download_parts; a vanished partial file must still be reported on the new parts."""
    assert isinstance(mm2_installer, ModelInstallService)
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    old_part = DownloadJob(source=source.url, dest=tmp_path / "model.safetensors")
    old_part.bytes = 4
    old_part.download_path = tmp_path / "model.safetensors"  # no .downloading file on disk
    job = ModelInstallJob(id=4242, source=source, config_in=ModelRecordChanges(), local_path=tmp_path)
    staging = _stage(job, tmp_path)
    job.download_parts = {old_part}
    job.status = InstallStatus.PAUSED
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=8)
    monkeypatch.setattr(
        mm2_installer, "_remote_files_from_source", lambda _source, revision=None: ([remote_file], None)
    )
    submit_multifile_download = MagicMock()
    monkeypatch.setattr(mm2_installer._download_queue, "submit_multifile_download", submit_multifile_download)

    try:
        mm2_installer.resume_job(job)

        submit_multifile_download.assert_called_once()
        assert old_part not in job.download_parts
        parts = job.model_dump(mode="json")["download_parts"]
        assert len(parts) == 1
        assert parts[0]["resume_from_scratch"] is True
        assert "Partial file missing" in parts[0]["resume_message"]
    finally:
        staging.release_claim()


@pytest.mark.parametrize("etag", ['"v1"', None], ids=["validated", "unvalidated"])
def test_resume_reports_restart_from_scratch_only_for_a_partial_it_cannot_validate(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, etag: str | None
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    old_part = DownloadJob(source=source.url, dest=tmp_path / "model.safetensors", etag=etag)
    old_part.bytes = 4
    old_part.download_path = tmp_path / "model.safetensors"
    partial = tmp_path / "model.safetensors.downloading"
    partial.write_bytes(b"1234")
    job = ModelInstallJob(id=4243, source=source, config_in=ModelRecordChanges(), local_path=tmp_path)
    staging = _stage(job, tmp_path)
    job.download_parts = {old_part}
    job.status = InstallStatus.PAUSED
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=8)
    monkeypatch.setattr(
        mm2_installer, "_remote_files_from_source", lambda _source, revision=None: ([remote_file], None)
    )
    monkeypatch.setattr(mm2_installer._download_queue, "submit_multifile_download", MagicMock())

    try:
        mm2_installer.resume_job(job)

        parts = job.model_dump(mode="json")["download_parts"]
        assert len(parts) == 1
        if etag is not None:
            assert parts[0]["resume_from_scratch"] is False
            assert parts[0]["etag"] == etag
            assert partial.read_bytes() == b"1234"
        else:
            assert parts[0]["resume_from_scratch"] is True
            assert parts[0]["resume_message"]
            assert not partial.exists()
    finally:
        staging.release_claim()


def test_404_download(mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig) -> None:
    source = URLModelSource(url=Url("https://test.com/missing_model.safetensors"))
    job = mm2_installer.import_model(source)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status == InstallStatus.ERROR
    assert job.errored
    assert job.error_type == "HTTPError"
    assert job.error
    assert "NOT FOUND" in job.error
    assert job.error_traceback is not None
    assert job.error_traceback.startswith("Traceback")
    bus = mm2_installer.event_bus
    assert bus is not None
    assert hasattr(bus, "events")  # the dummyeventservice has this
    event_types = [type(x) for x in bus.events]
    assert ModelInstallErrorEvent in event_types


def test_other_error_during_install(
    monkeypatch: pytest.MonkeyPatch, mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    def raise_runtime_error(*args, **kwargs):
        raise RuntimeError("Test error")

    monkeypatch.setattr(
        "invokeai.app.services.model_install.model_install_default.ModelInstallService._register_or_install",
        raise_runtime_error,
    )
    source = LocalModelSource(path=Path("tests/data/embedding/test_embedding.safetensors"))
    job = mm2_installer.import_model(source)
    mm2_installer.wait_for_installs(timeout=10)
    assert job.status == InstallStatus.ERROR
    assert job.errored
    assert job.error_type == "RuntimeError"
    assert job.error == "Test error"


GOOD_URL = "https://test.com/aaa_good_part.safetensors"
BAD_URL = "https://test.com/zzz_bad_part.safetensors"


class _WaitObservingEvent(threading.Event):
    """The installer's wake-up event; `waiting` is set once wait_for_job() first blocks on it."""

    def __init__(self) -> None:
        super().__init__()
        self.waiting = threading.Event()

    def wait(self, timeout: float | None = None) -> bool:
        self.waiting.set()
        return super().wait(timeout)


class _GatedAdapter(BaseAdapter):
    """Holds a request until the test is blocked in wait_for_job(), so the failure has to wake it."""

    def __init__(self, inner: BaseAdapter, gate: threading.Event) -> None:
        super().__init__()
        self._inner = inner
        self._gate = gate

    def send(self, request, **kwargs):
        assert self._gate.wait(timeout=10)
        return self._inner.send(request, **kwargs)

    def close(self) -> None:
        self._inner.close()


class _RaisingAdapter(BaseAdapter):
    def __init__(self, excp: Exception) -> None:
        super().__init__()
        self._excp = excp

    def send(self, request, **kwargs):
        raise self._excp

    def close(self) -> None:
        pass


class _BrokenStream:
    """A response body that yields `body` and then drops the connection with `error`."""

    def __init__(self, body: bytes, error: Exception) -> None:
        self._body = body
        self._error = error

    def stream(self, chunk_size: int, decode_content: bool = True):
        if self._body:
            yield self._body
        raise self._error

    def close(self) -> None:
        pass


class _BrokenStreamAdapter(BaseAdapter):
    def __init__(
        self,
        body: bytes = b"partial-progress-bytes",
        total: int = 100,
        error: Exception | None = None,
        etag: str | None = None,
    ) -> None:
        super().__init__()
        self._body = body
        self._total = total
        self._error = error or ProtocolError("Connection broken: IncompleteRead")
        self._etag = etag

    def send(self, request, **kwargs):
        response = Response()
        response.status_code = 200
        response.headers["Content-Length"] = str(self._total)
        if self._etag is not None:
            response.headers["ETag"] = self._etag
        response.url = request.url
        response.request = request
        response.raw = _BrokenStream(self._body, self._error)
        return response

    def close(self) -> None:
        pass


def _install_with_failing_part(
    installer: ModelInstallService,
    session,
    monkeypatch: pytest.MonkeyPatch,
    failing_adapter: BaseAdapter,
    completed_part_data: bytes | None,
) -> tuple[ModelInstallJob, ModelInstallJob, Path]:
    """Install a model whose last part fails while the caller is blocked in wait_for_job().

    Parts download one at a time in URL order, so the optional good part completes before the failing one starts.
    """
    files = []
    if completed_part_data is not None:
        session.mount(
            GOOD_URL,
            TestAdapter(
                completed_part_data,
                headers={"Content-Type": "application/octet-stream", "Content-Length": len(completed_part_data)},
            ),
        )
        files.append(
            RemoteModelFile(url=Url(GOOD_URL), path=Path("good_part.safetensors"), size=len(completed_part_data))
        )
    files.append(RemoteModelFile(url=Url(BAD_URL), path=Path("bad_part.safetensors"), size=100))
    monkeypatch.setattr(installer, "_remote_files_from_source", lambda _source, revision=None: (files, None))

    # Without a wake-up signal wait_for_job() would sleep a whole poll and then hit its timeout.
    wake = _WaitObservingEvent()
    monkeypatch.setattr(installer, "_install_completed_event", wake)
    monkeypatch.setattr("invokeai.app.services.model_install.model_install_default._JOB_WAIT_POLL_SECONDS", 30.0)
    session.mount(BAD_URL, _GatedAdapter(failing_adapter, wake.waiting))

    job = installer.import_model(URLModelSource(url=Url(BAD_URL)))
    tmpdir = job._staging.tmpdir
    assert tmpdir is not None
    returned = installer.wait_for_job(job, timeout=10)
    # The callback that settled the job may still be cleaning up; let the download worker finish it.
    installer._download_queue.join()
    return job, returned, tmpdir


def test_wait_for_paused_job_waits_for_download_callback(
    mm2_installer: ModelInstallServiceBase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    installer = mm2_installer
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmp_path / "model.safetensors")
    download_job = MultiFileDownloadJob(id=6101, dest=tmp_path, download_parts={part})
    job = ModelInstallJob(
        id=6101,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmp_path)
    job._multifile_job = download_job
    installer._download_cache[download_job.id] = job

    wake = _WaitObservingEvent()
    monkeypatch.setattr(installer, "_install_completed_event", wake)
    monkeypatch.setattr("invokeai.app.services.model_install.model_install_default._JOB_WAIT_POLL_SECONDS", 30.0)
    returned: list[ModelInstallJob] = []
    waiter = threading.Thread(target=lambda: returned.append(installer.wait_for_job(job, timeout=10)))
    waiter.start()
    try:
        assert wake.waiting.wait(timeout=5)
        assert waiter.is_alive()
        installer._download_cancelled_callback(download_job)
        waiter.join(timeout=5)
        assert not waiter.is_alive()
        assert returned == [job]
        assert job.paused
        assert download_job.id not in installer._download_cache
    finally:
        if waiter.is_alive():
            wake.set()
            waiter.join(timeout=5)


def test_resume_and_wait_honours_its_timeout_while_a_download_callback_is_pending(
    mm2_installer: ModelInstallService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    part = DownloadJob(source=source.url, dest=tmp_path / "model.safetensors")
    pending_callback = MultiFileDownloadJob(id=6104, dest=tmp_path, download_parts={part})
    job = ModelInstallJob(
        id=6104, source=source, config_in=ModelRecordChanges(), local_path=tmp_path, status=InstallStatus.PAUSED
    )
    _stage(job, tmp_path)
    job._multifile_job = pending_callback
    mm2_installer._download_cache[pending_callback.id] = job
    # Only the timeout can end this wait: nothing signals, and the poll is longer than the test allows.
    monkeypatch.setattr("invokeai.app.services.model_install.model_install_default._JOB_WAIT_POLL_SECONDS", 30.0)
    try:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            mm2_installer.resume_and_wait_for_job(job, timeout=0.2)
        assert time.monotonic() - started < 5
        assert job.paused
    finally:
        mm2_installer._download_cache.pop(pending_callback.id, None)


def test_resume_and_wait_returns_a_paused_job_while_the_service_is_stopping(
    mm2_installer: ModelInstallService, tmp_path: Path
) -> None:
    job = ModelInstallJob(
        id=6105,
        source=URLModelSource(url=Url("https://example.com/model.safetensors")),
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmp_path)
    mm2_installer._stop_event.set()
    try:
        # A stopping service refuses every resume; retrying would spin until the timeout.
        assert mm2_installer.resume_and_wait_for_job(job, timeout=2) is job
        assert job.paused
    finally:
        mm2_installer._stop_event.clear()


def test_resume_and_wait_returns_a_paused_job_whose_partial_cannot_be_deleted(
    mm2_installer: ModelInstallService, mm2_app_config: InvokeAIAppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resume refused because a partial it must restart is locked (Windows) is not retried in a loop."""
    url = "https://example.com/model.safetensors"
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}locked-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    partial = tmpdir / "model.safetensors.downloading"
    partial.write_bytes(b"x" * 10)
    job = ModelInstallJob(
        id=98771,
        source=URLModelSource(url=Url(url)),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmpdir).claim()
    # No validator was recorded, so the resume must delete the partial before downloading again.
    job._resume_metadata = {url: {"url": url, "download_path": (tmpdir / "model.safetensors").as_posix()}}
    calls: list[str] = []

    def remote_files(_source: ModelSource, revision: str | None = None) -> tuple[list[RemoteModelFile], None]:
        calls.append(str(_source))
        return [RemoteModelFile(url=Url(url), path=Path("model.safetensors"), size=10)], None

    monkeypatch.setattr(mm2_installer, "_remote_files_from_source", remote_files)
    real_unlink = Path.unlink

    def locked_unlink(self: Path, *args: Any, **kwargs: Any) -> None:
        if self == partial:
            raise PermissionError(13, "The process cannot access the file", str(self))
        real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked_unlink)
    mm2_installer._install_jobs.append(job)
    try:
        started = time.monotonic()
        assert mm2_installer.resume_and_wait_for_job(job, timeout=10) is job
        assert time.monotonic() - started < 5
        assert job.paused
        assert len(calls) == 1
        assert partial.exists()
    finally:
        monkeypatch.undo()
        mm2_installer._install_jobs.remove(job)
        job._staging.release_claim()
        shutil.rmtree(tmpdir, ignore_errors=True)


def _tls_eof_mid_stream() -> Urllib3SSLError:
    """The urllib3 error a CDN closing TLS without close_notify raises while the body streams."""
    return Urllib3SSLError(ssl.SSLEOFError(8, "EOF occurred in violation of protocol"))


@pytest.mark.parametrize(
    ("failing_adapter", "completed_part", "error_type"),
    [
        (lambda: TestAdapter(b"forbidden", status=403), True, "HTTPError"),
        (lambda: TestAdapter(b"missing", status=404), True, "HTTPError"),
        (lambda: TestAdapter(b"", headers={"Content-Length": str(2**62)}), True, "RuntimeError"),
        (lambda: _RaisingAdapter(RequestsConnectionError("connection refused")), False, "ConnectionError"),
        (lambda: _BrokenStreamAdapter(body=b""), False, "ChunkedEncodingError"),
        # A resume deletes a partial its server sent no validator for, so it is nothing to keep.
        (_BrokenStreamAdapter, False, "ChunkedEncodingError"),
    ],
    ids=[
        "http-403",
        "http-404",
        "out-of-disk",
        "transient-with-nothing-staged",
        "transient-with-empty-partial",
        "transient-with-unvalidated-partial",
    ],
)
def test_part_error_fails_install_unless_transient_with_staged_data(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_adapter: Callable[[], BaseAdapter],
    completed_part: bool,
    error_type: str,
) -> None:
    tmpdir: Path | None = None
    try:
        job, returned, tmpdir = _install_with_failing_part(
            mm2_installer,
            mm2_session,
            monkeypatch,
            failing_adapter(),
            embedding_file.read_bytes() if completed_part else None,
        )

        assert returned is job
        assert job.status == InstallStatus.ERROR
        assert job.error_type == error_type
        assert not tmpdir.exists()
        events = mm2_installer.event_bus
        assert isinstance(events, TestEventService)
        assert any(isinstance(event, ModelInstallErrorEvent) and event.id == job.id for event in events.events)
        assert not any(isinstance(event, ModelInstallPausedEvent) for event in events.events)
    finally:
        if tmpdir is not None:
            _claim_path(tmpdir).unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize(
    ("failing_adapter", "completed_part", "failed_part_error_type"),
    [
        (lambda: TestAdapter(b"server error", status=503), True, "HTTPError("),
        (lambda: _RaisingAdapter(RequestsConnectionError("connection reset")), True, "ConnectionError("),
        (lambda: _BrokenStreamAdapter(etag=_FILE_ETAG), False, "ChunkedEncodingError("),
        (lambda: _BrokenStreamAdapter(error=_tls_eof_mid_stream(), etag=_FILE_ETAG), False, "SSLError("),
    ],
    ids=[
        "http-503-after-completed-part",
        "connection-error-after-completed-part",
        "dropped-stream-partial-only",
        "tls-dropped-mid-stream-partial-only",
    ],
)
def test_transient_part_error_pauses_install_and_keeps_staging(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_adapter: Callable[[], BaseAdapter],
    completed_part: bool,
    failed_part_error_type: str,
) -> None:
    """Issue #9481: a transient part failure keeps completed parts and resumable partials for resume or retry."""
    good_data = embedding_file.read_bytes()
    tmpdir: Path | None = None
    try:
        job, returned, tmpdir = _install_with_failing_part(
            mm2_installer, mm2_session, monkeypatch, failing_adapter(), good_data if completed_part else None
        )

        assert returned is job
        assert job.status == InstallStatus.PAUSED
        assert job.error is None
        if completed_part:
            assert (tmpdir / "good_part.safetensors").read_bytes() == good_data
        else:
            assert (tmpdir / "bad_part.safetensors.downloading").read_bytes() == b"partial-progress-bytes"
        marker = _read_marker(tmpdir)
        assert marker is not None and marker["status"] == InstallStatus.PAUSED.value

        # The list-installs route serializes the job, so the UI can name the failed part and its cause.
        [failed_part] = [part for part in job.model_dump(mode="json")["download_parts"] if part["source"] == BAD_URL]
        assert failed_part["status"] == DownloadJobStatus.ERROR.value
        assert failed_part["error_type"].startswith(failed_part_error_type)
        assert failed_part["error"]

        events = mm2_installer.event_bus
        assert isinstance(events, TestEventService)
        assert any(isinstance(event, ModelInstallPausedEvent) and event.id == job.id for event in events.events)
        assert not any(isinstance(event, ModelInstallErrorEvent) for event in events.events)
    finally:
        if tmpdir is not None:
            _claim_path(tmpdir).unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)


def test_retry_that_fails_again_keeps_parts_completed_by_earlier_attempt(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retrying only re-downloads unfinished files, so a repeat failure must not judge staging by those alone."""
    good_data = embedding_file.read_bytes()
    tmpdir: Path | None = None
    try:
        job, _, tmpdir = _install_with_failing_part(
            mm2_installer, mm2_session, monkeypatch, TestAdapter(b"server error", status=503), good_data
        )
        assert job.paused

        mm2_session.mount(BAD_URL, _RaisingAdapter(RequestsConnectionError("network still down")))
        mm2_installer.restart_failed(job)
        mm2_installer.wait_for_job(job, timeout=10)
        mm2_installer._download_queue.join()

        assert job.status == InstallStatus.PAUSED
        assert {str(part.source) for part in job.download_parts} == {BAD_URL}
        assert (tmpdir / "good_part.safetensors").read_bytes() == good_data
    finally:
        if tmpdir is not None:
            _claim_path(tmpdir).unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)


_FILE_ETAG = '"file-v1"'


class _DropThenResumeAdapter(BaseAdapter):
    """Drops the first transfer of `data` after `cut` bytes, then serves the rest to a range request.

    Every response carries the file's ETag, which a resume sends back as If-Range.
    """

    def __init__(self, data: bytes, cut: int) -> None:
        super().__init__()
        self._data = data
        self._cut = cut
        self.requests: list = []

    def send(self, request, **kwargs):
        self.requests.append(request)
        if len(self.requests) == 1:
            return _BrokenStreamAdapter(body=self._data[: self._cut], total=len(self._data), etag=_FILE_ETAG).send(
                request
            )
        if "Range" not in request.headers or request.headers.get("If-Range") != _FILE_ETAG:
            return TestAdapter(self._data, headers={"Content-Length": len(self._data), "ETag": _FILE_ETAG}).send(
                request, **kwargs
            )
        rest = self._data[self._cut :]
        return TestAdapter(
            rest,
            status=206,
            headers={
                "Content-Range": f"bytes {self._cut}-{len(self._data) - 1}/{len(self._data)}",
                "Content-Length": len(rest),
                "ETag": _FILE_ETAG,
            },
        ).send(request, **kwargs)

    def close(self) -> None:
        pass


def test_transient_pause_resumes_to_completed_install(
    mm2_installer: ModelInstallService,
    mm2_session,
    mm2_app_config: InvokeAIAppConfig,
    diffusers_dir: Path,
) -> None:
    unet_config = (diffusers_dir / "unet" / "config.json").read_bytes()
    cut = 100
    flaky = _DropThenResumeAdapter(unet_config, cut)
    mm2_session.mount(
        f"https://huggingface.co/stabilityai/sdxl-turbo/resolve/{SDXL_TURBO_COMMIT}/unet/config.json", flaky
    )

    job = mm2_installer.import_model(URLModelSource(url=Url("https://huggingface.co/stabilityai/sdxl-turbo")))
    mm2_installer.wait_for_job(job, timeout=10)
    mm2_installer._download_queue.join()
    assert job.status == InstallStatus.PAUSED
    tmpdir = job._staging.tmpdir
    assert tmpdir is not None
    [staged_index] = tmpdir.rglob("model_index.json")
    # An old timestamp shows whether the resume rewrote this already-downloaded file.
    os.utime(staged_index, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))

    mm2_installer.resume_job(job)
    mm2_installer.wait_for_job(job, timeout=10)

    assert job.status == InstallStatus.COMPLETED
    assert len(flaky.requests) == 2
    assert flaky.requests[1].headers["Range"] == f"bytes={cut}-"
    assert job.config_out is not None
    installed = mm2_app_config.models_path / job.config_out.path
    assert (installed / "unet" / "config.json").read_bytes() == unet_config
    assert (installed / "model_index.json").stat().st_mtime_ns == 1_000_000_000_000_000_000


class _CountingAdapter(BaseAdapter):
    def __init__(self, inner: BaseAdapter) -> None:
        super().__init__()
        self._inner = inner
        self.requests: list = []

    def send(self, request, **kwargs):
        self.requests.append(request)
        return self._inner.send(request, **kwargs)

    def close(self) -> None:
        self._inner.close()


_SDXL_TURBO_URL = "https://huggingface.co/stabilityai/sdxl-turbo"
_SDXL_TURBO_API = "https://huggingface.co/api/models/stabilityai/sdxl-turbo"
_NEWER_COMMIT = "1111111111111111111111111111111111111111"


def _pause_sdxl_turbo_install_in_unet_config(
    installer: ModelInstallService, session, unet_config: bytes, cut: int, source: ModelSource | None = None
):
    """Start the sdxl-turbo install and let unet/config.json drop after `cut` bytes, pausing the install."""
    flaky = _DropThenResumeAdapter(unet_config, cut)
    session.mount(f"{_SDXL_TURBO_URL}/resolve/{SDXL_TURBO_COMMIT}/unet/config.json", flaky)
    job = installer.import_model(source or URLModelSource(url=Url(_SDXL_TURBO_URL)))
    installer.wait_for_job(job, timeout=10)
    installer._download_queue.join()
    assert job.status == InstallStatus.PAUSED
    return job, flaky


class _RepoFilesAdapter(BaseAdapter):
    """Serves repository files under `prefix` from `files` (relative path -> bytes), recording each request.

    Like the Hugging Face CDN, it honours a Range request and sends an ETag (`_FILE_ETAG`, whatever the contents), so
    a resume can send If-Range and has it accepted.
    """

    def __init__(self, prefix: str, files: dict[str, bytes]) -> None:
        super().__init__()
        self._prefix = prefix
        self._files = files
        self.requests: list = []

    def send(self, request, **kwargs):
        self.requests.append(request)
        data = self._files.get(request.url.removeprefix(self._prefix))
        if data is None:
            return TestAdapter(b"", status=404).send(request, **kwargs)
        if match := re.fullmatch(r"bytes=(\d+)-", request.headers.get("Range", "")):
            start = int(match.group(1))
            headers = {
                "Content-Length": len(data) - start,
                "Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}",
                "ETag": _FILE_ETAG,
            }
            return TestAdapter(data[start:], status=206, headers=headers).send(request, **kwargs)
        return TestAdapter(data, headers={"Content-Length": len(data), "ETag": _FILE_ETAG}).send(request, **kwargs)

    def close(self) -> None:
        pass


def _move_sdxl_turbo_main_to_newer_commit(session, diffusers_dir: Path) -> list[_RepoFilesAdapter]:
    """Point main at a newer commit whose files keep their sizes but change their contents."""
    newer_metadata = RepoHFMetadata1.replace(SDXL_TURBO_COMMIT.encode(), _NEWER_COMMIT.encode())
    # These match unpinned metadata requests only (the default variant asks for "/revision/" with no name); a pinned
    # request names the commit after "/revision/".
    for unpinned in (f"{_SDXL_TURBO_API}?", f"{_SDXL_TURBO_API}/revision/?"):
        session.mount(unpinned, TestAdapter(newer_metadata, headers={"Content-Length": len(newer_metadata)}))
    changed = {  # same sizes, different bytes
        path.relative_to(diffusers_dir).as_posix(): bytes(b ^ 0x20 for b in path.read_bytes())
        for path in diffusers_dir.rglob("*")
        if path.is_file()
    }
    newer_files = []
    for revision in (_NEWER_COMMIT, "main"):
        prefix = f"{_SDXL_TURBO_URL}/resolve/{revision}/"
        newer_files.append(_RepoFilesAdapter(prefix, changed))
        for name in changed:  # outrank the fixture's per-file mounts
            session.mount(prefix + name, newer_files[-1])
    return newer_files


@pytest.mark.parametrize("operation", ["resume", "restart_failed", "restart_file"])
@pytest.mark.parametrize(
    "source",
    [
        URLModelSource(url=Url(_SDXL_TURBO_URL)),
        HFModelSource(repo_id="stabilityai/sdxl-turbo", variant=ModelRepoVariant.Default),
    ],
    ids=["url-source", "hf-source"],
)
def test_resume_keeps_the_hugging_face_commit_the_install_started_from(
    mm2_installer: ModelInstallService,
    mm2_session,
    mm2_app_config: InvokeAIAppConfig,
    diffusers_dir: Path,
    source: ModelSource,
    operation: str,
) -> None:
    """A repo whose main moves while an install is paused must not get files from both commits."""
    unet_config = (diffusers_dir / "unet" / "config.json").read_bytes()
    job, flaky = _pause_sdxl_turbo_install_in_unet_config(
        mm2_installer, mm2_session, unet_config, cut=100, source=source
    )
    assert job._staging.tmpdir is not None
    marker = _read_marker(job._staging.tmpdir)
    assert marker is not None and marker["revision"] == SDXL_TURBO_COMMIT

    newer_files = _move_sdxl_turbo_main_to_newer_commit(mm2_session, diffusers_dir)
    pinned_metadata = _CountingAdapter(TestAdapter(RepoHFMetadata1, headers={"Content-Length": len(RepoHFMetadata1)}))
    mm2_session.mount(f"{_SDXL_TURBO_API}/revision/{SDXL_TURBO_COMMIT}", pinned_metadata)

    if operation == "resume":
        mm2_installer.resume_job(job)
    elif operation == "restart_failed":
        mm2_installer.restart_failed(job)
    else:
        mm2_installer.restart_file(job, f"{_SDXL_TURBO_URL}/resolve/{SDXL_TURBO_COMMIT}/unet/config.json")
    mm2_installer.wait_for_job(job, timeout=10)

    assert job.status == InstallStatus.COMPLETED, job.error
    assert len(pinned_metadata.requests) == 1
    assert [adapter.requests for adapter in newer_files] == [[], []]
    if operation == "resume":
        assert flaky.requests[1].headers["Range"] == "bytes=100-"
    assert job.config_out is not None
    installed = mm2_app_config.models_path / job.config_out.path
    installed_files = [path for path in installed.rglob("*") if path.is_file()]
    assert installed / "unet" / "config.json" in installed_files
    for path in installed_files:
        assert path.read_bytes() == (diffusers_dir / path.relative_to(installed)).read_bytes(), path


@pytest.mark.parametrize(
    ("staged_revision", "reused"), [(SDXL_TURBO_COMMIT, True), ("0" * 40, False)], ids=["same-commit", "other-commit"]
)
def test_new_install_reuses_staging_only_from_the_same_commit(
    mm2_installer: ModelInstallService, mm2_app_config: InvokeAIAppConfig, staged_revision: str, reused: bool
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    staged = mm2_app_config.models_path / f"{TMPDIR_PREFIX}staged-{uuid.uuid4().hex}"
    staged.mkdir()
    staged_job = ModelInstallJob(
        id=98768,
        source=URLModelSource(url=Url(_SDXL_TURBO_URL)),
        config_in=ModelRecordChanges(),
        local_path=staged,
        status=InstallStatus.PAUSED,
    )
    _stage(staged_job, staged)
    staged_job._source_revision = staged_revision
    mm2_installer._write_install_marker(staged_job, status=InstallStatus.PAUSED)
    try:
        job = mm2_installer.import_model(URLModelSource(url=Url(_SDXL_TURBO_URL)))
        assert (job._staging.tmpdir == staged) is reused
        mm2_installer.wait_for_job(job, timeout=10)
        assert job.complete, job.error
    finally:
        _claim_path(staged).unlink(missing_ok=True)
        shutil.rmtree(staged, ignore_errors=True)


_VANISHED_REVISION_ERROR = "changed after this download started"


@pytest.mark.parametrize("operation", ["resume", "restart_failed", "restart_file"])
def test_resume_errors_an_install_pinned_to_a_vanished_commit(
    mm2_installer: ModelInstallService, mm2_session, diffusers_dir: Path, operation: str
) -> None:
    """Staged files from a commit that no longer exists can never be completed, so the install ends in error."""
    unet_config = (diffusers_dir / "unet" / "config.json").read_bytes()
    job, flaky = _pause_sdxl_turbo_install_in_unet_config(mm2_installer, mm2_session, unet_config, cut=100)
    tmpdir = job._staging.tmpdir
    assert tmpdir is not None
    _move_sdxl_turbo_main_to_newer_commit(mm2_session, diffusers_dir)
    mm2_session.mount(f"{_SDXL_TURBO_API}/revision/{SDXL_TURBO_COMMIT}", TestAdapter(b"", status=404))

    with pytest.raises(ModelRevisionUnavailableError, match=_VANISHED_REVISION_ERROR):
        if operation == "resume":
            mm2_installer.resume_job(job)
        elif operation == "restart_failed":
            mm2_installer.restart_failed(job)
        else:
            mm2_installer.restart_file(job, f"{_SDXL_TURBO_URL}/resolve/{SDXL_TURBO_COMMIT}/unet/config.json")

    assert job.status == InstallStatus.ERROR
    assert job.error is not None and _VANISHED_REVISION_ERROR in job.error
    assert not tmpdir.exists()
    assert not _claim_path(tmpdir).exists()
    assert len(flaky.requests) == 1
    events = mm2_installer.event_bus
    assert isinstance(events, TestEventService)
    assert any(isinstance(event, ModelInstallErrorEvent) and event.id == job.id for event in events.events)


@pytest.mark.parametrize("staging_removed", [True, False], ids=["staging-removed", "staging-left-behind"])
def test_retry_after_a_vanished_commit_starts_a_new_install_at_the_current_head(
    mm2_installer: ModelInstallService,
    mm2_session,
    diffusers_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    staging_removed: bool,
) -> None:
    """The errored install keeps no parts, so Retry resubmits the source instead of restarting the vanished commit.

    That holds even when its staging could not be removed (a Windows file lock fails the removal silently).
    """
    unet_config = (diffusers_dir / "unet" / "config.json").read_bytes()
    job, flaky = _pause_sdxl_turbo_install_in_unet_config(mm2_installer, mm2_session, unet_config, cut=100)
    staging = job._staging.tmpdir
    assert staging is not None
    if not staging_removed:
        monkeypatch.setattr(install_staging_ledger, "_remove_tree", lambda _path, _logger: None)
    newer_files = _move_sdxl_turbo_main_to_newer_commit(mm2_session, diffusers_dir)
    vanished = _CountingAdapter(TestAdapter(b"", status=404))
    mm2_session.mount(f"{_SDXL_TURBO_API}/revision/{SDXL_TURBO_COMMIT}", vanished)
    with pytest.raises(ModelRevisionUnavailableError, match=_VANISHED_REVISION_ERROR):
        mm2_installer.restart_failed(job)
    assert job.status == InstallStatus.ERROR
    assert job.download_parts == set()
    assert staging.exists() is not staging_removed

    # Nothing is left to restart: these leave the errored job alone instead of asking for the vanished commit again.
    mm2_installer.resume_job(job)
    mm2_installer.restart_failed(job)
    mm2_installer.restart_file(job, f"{_SDXL_TURBO_URL}/resolve/{SDXL_TURBO_COMMIT}/unet/config.json")
    assert job.status == InstallStatus.ERROR
    assert len(vanished.requests) == 1
    assert len(flaky.requests) == 1

    fresh = mm2_installer.import_model(URLModelSource(url=Url(_SDXL_TURBO_URL)))
    try:
        assert fresh is not job
        assert fresh._source_revision == _NEWER_COMMIT
        assert fresh._staging.tmpdir != job._staging.tmpdir
        assert fresh.download_parts
        assert all(f"/resolve/{_NEWER_COMMIT}/" in str(part.source) for part in fresh.download_parts)
        mm2_installer.wait_for_job(fresh, timeout=10)
        assert newer_files[0].requests
    finally:
        if not fresh.in_terminal_state:
            mm2_installer.cancel_job(fresh)
            mm2_installer.wait_for_job(fresh, timeout=10)
        shutil.rmtree(staging, ignore_errors=True)


def test_auto_install_of_a_vanished_commit_fails_once_then_installs_afresh(
    mm2_installer: ModelInstallService, mm2_session, diffusers_dir: Path
) -> None:
    unet_config = (diffusers_dir / "unet" / "config.json").read_bytes()
    job, _ = _pause_sdxl_turbo_install_in_unet_config(mm2_installer, mm2_session, unet_config, cut=100)
    _move_sdxl_turbo_main_to_newer_commit(mm2_session, diffusers_dir)
    mm2_session.mount(f"{_SDXL_TURBO_API}/revision/{SDXL_TURBO_COMMIT}", TestAdapter(b"", status=404))
    context = SimpleNamespace(
        models=SimpleNamespace(search_by_attrs=lambda **_kwargs: []),
        logger=MagicMock(),
        _services=SimpleNamespace(model_manager=SimpleNamespace(install=mm2_installer)),
    )

    with pytest.raises(RuntimeError, match=rf"turbo-encoder.*'error'.*{_VANISHED_REVISION_ERROR}"):
        IPAdapterInvocation.get_clip_image_encoder(context, _SDXL_TURBO_URL, "turbo-encoder")
    assert job.status == InstallStatus.ERROR

    # The next run is no longer tied to the errored job: it starts a new install at the repository's new head.
    fresh = mm2_installer.heuristic_import(_SDXL_TURBO_URL)
    try:
        assert fresh is not job
        assert fresh._source_revision == _NEWER_COMMIT
    finally:
        mm2_installer.cancel_job(fresh)
        mm2_installer.wait_for_job(fresh, timeout=10)


def test_restored_install_resumes_from_its_pinned_commit(
    mm2_installer: ModelInstallService,
    mm2_session,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    diffusers_dir: Path,
) -> None:
    unet_config = (diffusers_dir / "unet" / "config.json").read_bytes()
    job, flaky = _pause_sdxl_turbo_install_in_unet_config(mm2_installer, mm2_session, unet_config, cut=100)
    # A restart: the old process's job and claim go away; its staging and marker stay for the next one to restore.
    mm2_installer._install_jobs.remove(job)
    job._staging.release_claim()
    newer_files = _move_sdxl_turbo_main_to_newer_commit(mm2_session, diffusers_dir)
    pinned_metadata = _CountingAdapter(TestAdapter(RepoHFMetadata1, headers={"Content-Length": len(RepoHFMetadata1)}))
    mm2_session.mount(f"{_SDXL_TURBO_API}/revision/{SDXL_TURBO_COMMIT}", pinned_metadata)

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    restored_installer.start()
    try:
        assert restored_installer._wait_for_restore_complete(timeout=10)
        [restored_job] = restored_installer.list_jobs()
        assert restored_job.paused
        restored_installer.resume_job(restored_job)
        restored_installer.wait_for_job(restored_job, timeout=10)

        assert restored_job.status == InstallStatus.COMPLETED, restored_job.error
        assert len(pinned_metadata.requests) == 1
        assert [adapter.requests for adapter in newer_files] == [[], []]
        assert flaky.requests[1].headers["Range"] == "bytes=100-"
        assert restored_job.config_out is not None
        installed = mm2_app_config.models_path / restored_job.config_out.path
        installed_files = [path for path in installed.rglob("*") if path.is_file()]
        assert installed / "unet" / "config.json" in installed_files
        for path in installed_files:
            assert path.read_bytes() == (diffusers_dir / path.relative_to(installed)).read_bytes(), path
    finally:
        restored_installer.stop()


_MIRROR = "https://hf-mirror.example"


@pytest.mark.parametrize(
    ("marker_revision", "file_url", "restored_revision", "endpoint"),
    [
        (SDXL_TURBO_COMMIT, f"{_SDXL_TURBO_URL}/resolve/{SDXL_TURBO_COMMIT}/model_index.json", SDXL_TURBO_COMMIT, None),
        # A marker written before installs were pinned names no commit: its staging is discarded and the resume
        # pins the commit it fetches.
        ("<absent>", f"{_SDXL_TURBO_URL}/resolve/main/model_index.json", None, None),
        ("<absent>", f"{_MIRROR}/stabilityai/sdxl-turbo/resolve/main/model_index.json", None, _MIRROR),
        # An install from a source without repository revisions stays unpinned.
        (None, "https://example.com/model_index.json", None, None),
    ],
    ids=["pinned", "legacy-marker", "legacy-marker-from-mirror", "unpinned"],
)
def test_restore_keeps_the_revision_an_install_is_pinned_to(
    mm2_installer: ModelInstallService,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    monkeypatch: pytest.MonkeyPatch,
    marker_revision: str | None,
    file_url: str,
    restored_revision: str | None,
    endpoint: str | None,
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    if endpoint is not None:
        monkeypatch.setattr(
            "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
            endpoint + "/{repo_id}/resolve/{revision}/{filename}",
        )
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}pinned-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    part = DownloadJob(source=Url(file_url), dest=tmpdir / "sdxl-turbo" / "model_index.json")
    paused_job = ModelInstallJob(
        id=98767,
        source=URLModelSource(url=Url(_SDXL_TURBO_URL)),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.PAUSED,
        download_parts={part},
    )
    _stage(paused_job, tmpdir)
    paused_job._source_revision = None if marker_revision == "<absent>" else marker_revision
    mm2_installer._write_install_marker(paused_job, status=InstallStatus.PAUSED)
    if marker_revision == "<absent>":
        marker_path = tmpdir / INSTALL_MARKER_FILENAME
        marker = json.loads(marker_path.read_text())
        del marker["revision"]
        marker_path.write_text(json.dumps(marker))

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    try:
        restored_installer._restore_incomplete_installs()
        [restored_job] = restored_installer.list_jobs()
        assert restored_job.paused
        assert restored_job._source_revision == restored_revision
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def _write_legacy_marker(
    installer: ModelInstallService,
    tmpdir: Path,
    source: ModelSource,
    status: InstallStatus,
    staged: dict[str, Path],
    revision: str | None = "<absent>",
) -> None:
    """Write an install marker that names no commit; `staged` maps file url -> dest.

    By default it has no "revision", as versions before pinning wrote it; `revision` writes that value instead.
    """
    parts = set()
    for url, dest in staged.items():
        part = DownloadJob(source=Url(url), dest=dest)
        part.download_path = dest
        part.etag = _FILE_ETAG  # what the server sent for the partial, so a resume may send If-Range
        parts.add(part)
    job = ModelInstallJob(
        id=98770,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=status,
        download_parts=parts,
    )
    _stage(job, tmpdir)
    installer._write_install_marker(job, status=status)
    marker_path = tmpdir / INSTALL_MARKER_FILENAME
    marker = json.loads(marker_path.read_text())
    if revision == "<absent>":
        del marker["revision"]
    else:
        marker["revision"] = revision
    marker_path.write_text(json.dumps(marker))


@pytest.mark.parametrize(
    "source",
    [
        URLModelSource(url=Url(_SDXL_TURBO_URL)),
        HFModelSource(repo_id="stabilityai/sdxl-turbo", variant=ModelRepoVariant.Default),
    ],
    ids=["url-source", "hf-source"],
)
@pytest.mark.parametrize(
    ("files_endpoint", "marker_revision"),
    [
        (_SDXL_TURBO_URL, "<absent>"),
        ("https://old-mirror.example/stabilityai/sdxl-turbo", "<absent>"),
        (_SDXL_TURBO_URL, None),
        (_SDXL_TURBO_URL, "main"),
    ],
    ids=["pre-pinning-marker", "pre-pinning-marker-from-another-endpoint", "null-revision", "branch-revision"],
)
def test_restore_discards_a_download_not_pinned_to_a_commit(
    mm2_installer: ModelInstallService,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    diffusers_dir: Path,
    source: ModelSource,
    files_endpoint: str,
    marker_revision: str | None,
) -> None:
    """A marker that names no commit holds files from a branch that may have moved since they were staged.

    Here the branch has moved: the staged files came from an older commit than the one the restore downloads, and
    keeping them would install a model mixing both, so the download starts over.
    """
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}legacy-{uuid.uuid4().hex}"
    staged_root = tmpdir / "sdxl-turbo"
    old_endpoint = f"{files_endpoint}/resolve/main"
    complete = staged_root / "vae" / "config.json"
    partial = staged_root / "unet" / "config.json"
    complete.parent.mkdir(parents=True)
    partial.parent.mkdir(parents=True)
    # The older commit's bytes: the same sizes as the current commit's files, different contents.
    complete.write_bytes(bytes(b ^ 0x20 for b in (diffusers_dir / "vae" / "config.json").read_bytes()))
    stale_prefix = bytes(b ^ 0x20 for b in (diffusers_dir / "unet" / "config.json").read_bytes()[:100])
    partial.with_name("config.json.downloading").write_bytes(stale_prefix)
    _write_legacy_marker(
        mm2_installer,
        tmpdir,
        source,
        InstallStatus.DOWNLOADING,
        {f"{old_endpoint}/vae/config.json": complete, f"{old_endpoint}/unet/config.json": partial},
        revision=marker_revision,
    )
    current = {
        path.relative_to(diffusers_dir).as_posix(): path.read_bytes()
        for path in diffusers_dir.rglob("*")
        if path.is_file()
    }
    prefix = f"{_SDXL_TURBO_URL}/resolve/{SDXL_TURBO_COMMIT}/"
    served = _RepoFilesAdapter(prefix, current)
    for name in current:
        mm2_session.mount(prefix + name, served)

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    restored_installer.start()
    try:
        assert restored_installer._wait_for_restore_complete(timeout=10)
        [restored_job] = restored_installer.list_jobs()
        restored_installer.wait_for_job(restored_job, timeout=10)

        assert restored_job.status == InstallStatus.COMPLETED, restored_job.error
        assert restored_job._source_revision == SDXL_TURBO_COMMIT
        requested = {request.url.removeprefix(prefix) for request in served.requests}
        assert {"vae/config.json", "unet/config.json"} <= requested
        assert [request.url for request in served.requests if "Range" in request.headers] == []
        assert restored_job.config_out is not None
        installed = mm2_app_config.models_path / restored_job.config_out.path
        installed_files = [path for path in installed.rglob("*") if path.is_file()]
        assert installed / "vae" / "config.json" in installed_files
        for path in installed_files:
            assert path.read_bytes() == (diffusers_dir / path.relative_to(installed)).read_bytes(), path
    finally:
        restored_installer.stop()
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_restore_keeps_the_partial_download_of_a_source_without_revisions(
    mm2_installer: ModelInstallService, mm2_app_config: InvokeAIAppConfig, mm2_download_queue, mm2_session
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}legacy-url-{uuid.uuid4().hex}"
    dest = tmpdir / "model.safetensors"
    tmpdir.mkdir()
    dest.with_name("model.safetensors.downloading").write_bytes(b"partial")
    url = "https://example.com/model.safetensors"
    _write_legacy_marker(mm2_installer, tmpdir, URLModelSource(url=Url(url)), InstallStatus.PAUSED, {url: dest})

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    try:
        restored_installer._restore_incomplete_installs()
        [restored_job] = restored_installer.list_jobs()
        assert restored_job.paused
        assert restored_job._resume_metadata is not None and url in restored_job._resume_metadata
        assert dest.with_name("model.safetensors.downloading").read_bytes() == b"partial"
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


_TI_REPO = "https://huggingface.co/InvokeAI-test/textual_inversion_tests"
_TI_FILE = "learned_embeds-steps-1000.safetensors"
_TI_COMMIT = TEXTUAL_INVERSION_TESTS_COMMIT


class _HFFileAdapter(BaseAdapter):
    """One Hugging Face file URL. A HEAD gets `head_status` and, like the hub, the commit the URL's revision names in
    `X-Repo-Commit`; a GET is answered by `get`, or with the whole file."""

    def __init__(
        self,
        data: bytes,
        commit: str | None = None,
        head_status: int = 200,
        get: BaseAdapter | None = None,
        head_headers: dict[str, str] | None = None,
    ) -> None:
        """`head_headers` can carry a `Location`, with a 3xx `head_status`, to redirect the HEAD."""
        super().__init__()
        self._data = data
        self._commit = commit
        self._head_status = head_status
        self._get = get
        self._head_headers = head_headers or {}
        self.requests: list = []

    @property
    def heads(self) -> list:
        return [r for r in self.requests if r.method == "HEAD"]

    @property
    def gets(self) -> list:
        return [r for r in self.requests if r.method == "GET"]

    def send(self, request, **kwargs):
        self.requests.append(request)
        if request.method == "HEAD":
            headers = {**({"X-Repo-Commit": self._commit} if self._commit else {}), **self._head_headers}
            return TestAdapter(b"", status=self._head_status, headers=headers).send(request, **kwargs)
        if self._get is not None:
            return self._get.send(request, **kwargs)
        return TestAdapter(self._data, headers={"Content-Length": len(self._data)}).send(request, **kwargs)

    def close(self) -> None:
        pass


def _ti_url(revision: str, repo: str = _TI_REPO) -> str:
    return f"{repo}/resolve/{revision}/{_TI_FILE}"


def _pause_single_file_hf_install(
    installer: ModelInstallService, session, data: bytes, cut: int, revision: str = "main"
) -> tuple[ModelInstallJob, _DropThenResumeAdapter, _HFFileAdapter]:
    """Install a Hugging Face file by a branch or tag URL and drop its download after `cut` bytes, pausing it."""
    flaky = _DropThenResumeAdapter(data, cut)
    pinned = _HFFileAdapter(data, _TI_COMMIT, get=flaky)
    session.mount(_ti_url(revision), _HFFileAdapter(data, _TI_COMMIT))
    session.mount(_ti_url(_TI_COMMIT), pinned)
    job = installer.import_model(URLModelSource(url=Url(_ti_url(revision))))
    installer.wait_for_job(job, timeout=10)
    installer._download_queue.join()
    assert job.status == InstallStatus.PAUSED, job.error
    return job, flaky, pinned


def _move_textual_inversion_branch(session, data: bytes, revision: str = "main") -> list[_HFFileAdapter]:
    """Point the branch at a newer commit whose file has the same size but other contents."""
    newer = bytes(b ^ 0x20 for b in data)
    adapters = [_HFFileAdapter(newer, _NEWER_COMMIT), _HFFileAdapter(newer, _NEWER_COMMIT)]
    session.mount(_ti_url(revision), adapters[0])
    session.mount(_ti_url(_NEWER_COMMIT), adapters[1])
    return adapters


@pytest.mark.parametrize("revision", ["main", "v1+fix", "refs/pr/1"], ids=["branch", "tag-with-plus", "pull-request"])
@pytest.mark.parametrize("operation", ["resume", "restart_failed", "restart_file"])
def test_single_file_hugging_face_install_keeps_the_commit_it_started_from(
    mm2_installer: ModelInstallService,
    mm2_session,
    mm2_app_config: InvokeAIAppConfig,
    embedding_file: Path,
    operation: str,
    revision: str,
) -> None:
    """A file URL naming a branch or tag is downloaded from the commit it named at install start, however it moves."""
    data = embedding_file.read_bytes()
    job, flaky, pinned = _pause_single_file_hf_install(mm2_installer, mm2_session, data, cut=1000, revision=revision)
    assert job._staging.tmpdir is not None
    marker = _read_marker(job._staging.tmpdir)
    assert marker is not None and marker["revision"] == _TI_COMMIT
    [part] = job.download_parts
    assert str(part.source) == _ti_url(_TI_COMMIT)
    newer = _move_textual_inversion_branch(mm2_session, data, revision)

    if operation == "resume":
        mm2_installer.resume_job(job)
    elif operation == "restart_failed":
        mm2_installer.restart_failed(job)
    else:
        mm2_installer.restart_file(job, _ti_url(_TI_COMMIT))
    mm2_installer.wait_for_job(job, timeout=10)

    assert job.status == InstallStatus.COMPLETED, job.error
    assert str(job.source) == _ti_url(revision)
    assert len(flaky.requests) == 2
    if operation == "resume":
        assert flaky.requests[1].headers["Range"] == "bytes=1000-"
    assert [adapter.requests for adapter in newer] == [[], []]
    assert job.config_out is not None
    assert job.config_out.source == _ti_url(revision)
    assert (mm2_app_config.models_path / job.config_out.path).read_bytes() == data


# What the hub answers a HEAD of a file at a commit: a vanished commit is a 404 with EntryNotFound (RevisionNotFound
# from the API). Anything else is left to the download: a repo the token cannot see, a gated repo, or a bare 404
# from a mirror or proxy that says nothing about the commit.
_PINNED_HEAD_ANSWERS = pytest.mark.parametrize(
    ("head_status", "error_code", "vanished"),
    [
        (404, "EntryNotFound", True),
        (404, "RevisionNotFound", True),
        (404, "RepoNotFound", False),
        (401, "GatedRepo", False),
        (404, None, False),
    ],
    ids=["entry-not-found", "revision-not-found", "repo-not-found", "gated", "bare-404"],
)


@_PINNED_HEAD_ANSWERS
def test_single_file_hugging_face_resume_errors_only_when_the_hub_reports_its_commit_gone(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    head_status: int,
    error_code: str | None,
    vanished: bool,
) -> None:
    data = embedding_file.read_bytes()
    job, flaky, _ = _pause_single_file_hf_install(mm2_installer, mm2_session, data, cut=1000)
    tmpdir = job._staging.tmpdir
    assert tmpdir is not None
    _move_textual_inversion_branch(mm2_session, data)
    headers = {"X-Error-Code": error_code} if error_code else {}
    mm2_session.mount(
        _ti_url(_TI_COMMIT), _HFFileAdapter(data, head_status=head_status, head_headers=headers, get=flaky)
    )

    if vanished:
        with pytest.raises(ModelRevisionUnavailableError, match=_VANISHED_REVISION_ERROR):
            mm2_installer.resume_job(job)
        assert job.status == InstallStatus.ERROR
        assert job.download_parts == set()
        assert not tmpdir.exists()
        assert len(flaky.requests) == 1
    else:
        mm2_installer.resume_job(job)
        mm2_installer.wait_for_job(job, timeout=10)
        assert job.status == InstallStatus.COMPLETED, job.error
        assert flaky.requests[1].headers["Range"] == "bytes=1000-"


@pytest.mark.parametrize(
    ("head_status", "head_headers"),
    [(200, {}), (401, {}), (404, {"X-Error-Code": "EntryNotFound"})],
    ids=["no-commit-header", "refused", "not-found"],
)
def test_single_file_hugging_face_install_the_host_cannot_pin_downloads_the_url_as_given(
    mm2_installer: ModelInstallService,
    mm2_session,
    mm2_app_config: InvokeAIAppConfig,
    embedding_file: Path,
    head_status: int,
    head_headers: dict[str, str],
) -> None:
    data = embedding_file.read_bytes()
    branch = _HFFileAdapter(data, head_status=head_status, head_headers=head_headers)
    mm2_session.mount(_ti_url("main"), branch)

    job = mm2_installer.import_model(URLModelSource(url=Url(_ti_url("main"))))
    mm2_installer.wait_for_job(job, timeout=10)

    assert job._source_revision is None
    assert [str(part.source) for part in job.download_parts] == [_ti_url("main")]
    assert len(branch.gets) == 1
    assert job.status == InstallStatus.COMPLETED, job.error


def test_single_file_hugging_face_resume_does_not_append_a_moved_unpinned_branch(
    mm2_installer: ModelInstallService,
    mm2_session,
    mm2_app_config: InvokeAIAppConfig,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = embedding_file.read_bytes()
    moved_data = bytes(b ^ 0x20 for b in data)
    cut = 1000
    transfer = _DropThenResumeAdapter(data, cut)
    branch = _HFFileAdapter(data, get=transfer)
    mm2_session.mount(_ti_url("main"), branch)

    real_probe = mm2_installer._probe

    def probe_fixture_file(
        _path: Path, config: ModelRecordChanges | None = None, *, weight_storage_if_supported: bool = False
    ):
        return real_probe(embedding_file, config, weight_storage_if_supported=weight_storage_if_supported)

    monkeypatch.setattr(mm2_installer, "_probe", probe_fixture_file)

    job = mm2_installer.import_model(URLModelSource(url=Url(_ti_url("main"))))
    mm2_installer.wait_for_job(job, timeout=10)
    mm2_installer._download_queue.join()
    assert job.status == InstallStatus.PAUSED
    assert job._source_revision is None
    assert len(branch.heads) == 1

    # The same branch now serves another commit, with no validator that could make Range safe.
    transfer._data = moved_data
    mm2_installer.resume_job(job)
    mm2_installer.wait_for_job(job, timeout=10)

    assert job.status == InstallStatus.COMPLETED, job.error
    assert len(transfer.requests) == 2
    assert "Range" not in transfer.requests[1].headers
    assert job.config_out is not None
    installed = mm2_app_config.models_path / job.config_out.path
    assert installed.read_bytes() == moved_data


def test_restore_does_not_reuse_direct_hf_file_staging_from_an_old_endpoint(
    mm2_installer: ModelInstallService,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    old_endpoint = "https://old-hf-mirror.example"
    new_endpoint = "https://new-hf-mirror.example"
    monkeypatch.setattr(
        "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
        old_endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    url = f"{old_endpoint}/InvokeAI-test/textual_inversion_tests/resolve/main/{_TI_FILE}"
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}old-endpoint-file-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    dest = tmpdir / _TI_FILE
    data = embedding_file.read_bytes()
    moved_data = bytes(b ^ 0x20 for b in data)
    dest.with_name(dest.name + ".downloading").write_bytes(data[:1000])
    source = URLModelSource(url=Url(url))
    _write_legacy_marker(mm2_installer, tmpdir, source, InstallStatus.DOWNLOADING, {url: dest}, revision=None)
    monkeypatch.setattr(
        "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
        new_endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    served = _RepoFilesAdapter(url, {"": moved_data})
    mm2_session.mount(url, served)

    real_probe = mm2_installer._probe
    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )

    def probe_fixture_file(
        _path: Path, config: ModelRecordChanges | None = None, *, weight_storage_if_supported: bool = False
    ):
        return real_probe(embedding_file, config, weight_storage_if_supported=weight_storage_if_supported)

    monkeypatch.setattr(restored_installer, "_probe", probe_fixture_file)
    restored_installer.start()
    try:
        assert restored_installer._wait_for_restore_complete(timeout=10)
        [restored_job] = restored_installer.list_jobs()
        restored_installer.wait_for_job(restored_job, timeout=10)

        assert restored_job.status == InstallStatus.COMPLETED, restored_job.error
        get_requests = [request for request in served.requests if request.method == "GET"]
        assert len(get_requests) == 1
        assert "Range" not in get_requests[0].headers
        assert restored_job.config_out is not None
        installed = mm2_app_config.models_path / restored_job.config_out.path
        assert installed.read_bytes() == moved_data
    finally:
        restored_installer.stop()
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_restore_direct_hf_file_uses_recorded_old_mirror_endpoint(
    mm2_installer: ModelInstallService,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    old_endpoint = "https://old-pinned-mirror.example/prefix"
    new_endpoint = "https://new-pinned-mirror.example"
    monkeypatch.setattr(
        "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
        old_endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    branch_url = f"{old_endpoint}/InvokeAI-test/textual_inversion_tests/resolve/main/{_TI_FILE}"
    commit_url = f"{old_endpoint}/InvokeAI-test/textual_inversion_tests/resolve/{_TI_COMMIT}/{_TI_FILE}"
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}old-pinned-endpoint-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    data = embedding_file.read_bytes()
    partial = tmpdir / _TI_FILE
    partial.with_name(partial.name + ".downloading").write_bytes(data[:1000])
    job = ModelInstallJob(
        id=98768,
        source=URLModelSource(url=Url(branch_url)),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(job, tmpdir)
    job._source_revision = _TI_COMMIT
    # The validator the server sent for the partial, which lets the resume continue it.
    job.download_parts = {DownloadJob(source=Url(commit_url), dest=partial, etag=_FILE_ETAG)}
    mm2_installer._write_install_marker(job, status=InstallStatus.DOWNLOADING)
    monkeypatch.setattr(
        "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
        new_endpoint + "/{repo_id}/resolve/{revision}/{filename}",
    )
    pinned = _HFFileAdapter(data, _TI_COMMIT, get=_RepoFilesAdapter(commit_url, {"": data}))
    mm2_session.mount(commit_url, pinned)

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    real_probe = restored_installer._probe

    def probe_fixture_file(
        _path: Path, config: ModelRecordChanges | None = None, *, weight_storage_if_supported: bool = False
    ):
        return real_probe(embedding_file, config, weight_storage_if_supported=weight_storage_if_supported)

    monkeypatch.setattr(restored_installer, "_probe", probe_fixture_file)
    restored_installer.start()
    try:
        assert restored_installer._wait_for_restore_complete(timeout=10)
        [restored_job] = restored_installer.list_jobs()
        restored_installer.wait_for_job(restored_job, timeout=10)

        assert restored_job.status == InstallStatus.COMPLETED, restored_job.error
        assert restored_job._source_revision == _TI_COMMIT
        assert [str(part.source) for part in restored_job.download_parts] == [commit_url]
        assert [request.headers.get("Range") for request in pinned.gets] == ["bytes=1000-"]
    finally:
        restored_installer.stop()
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_restore_keeps_partial_for_legacy_ordinary_url_with_hf_shaped_path(
    mm2_installer: ModelInstallService,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    url = "https://downloads.example/InvokeAI-test/model/resolve/main/weights.safetensors"
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}ordinary-url-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    dest = tmpdir / "weights.safetensors"
    partial = dest.with_name(dest.name + ".downloading")
    partial.write_bytes(b"valid ordinary URL partial")
    _write_legacy_marker(
        mm2_installer,
        tmpdir,
        URLModelSource(url=Url(url)),
        InstallStatus.DOWNLOADING,
        {url: dest},
        revision=None,
    )

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    try:
        restored_installer._restore_incomplete_installs()
        [restored_job] = restored_installer.list_jobs()

        assert restored_job._source_hf_endpoint is None
        assert restored_job._resume_metadata is not None
        assert partial.read_bytes() == b"valid ordinary URL partial"
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)
        restored_installer.stop()


def test_hugging_face_metadata_branch_revision_is_not_a_pinned_download_revision(
    mm2_installer: ModelInstallService,
) -> None:
    metadata = HuggingFaceMetadata(
        name="model",
        id="org/model",
        files=[
            RemoteModelFile(
                url=Url("https://huggingface.co/org/model/resolve/main/weights.safetensors"),
                path=Path("weights.safetensors"),
                size=10,
            )
        ],
    )
    assert metadata.revision == "main"

    assert mm2_installer._download_revision(metadata, metadata.files) is None


def test_failed_partial_cleanup_does_not_submit_a_restart(
    mm2_installer: ModelInstallService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    destination = tmp_path / "model.safetensors"
    partial = destination.with_name(destination.name + ".downloading")
    partial.write_bytes(b"stale partial")
    job = ModelInstallJob(
        id=98769,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=InstallStatus.ERROR,
    )
    _stage(job, tmp_path)
    remote_file = RemoteModelFile(url=source.url, path=Path("model.safetensors"), size=10)
    submit = MagicMock()
    monkeypatch.setattr(mm2_installer._download_queue, "submit_multifile_download", submit)
    original_unlink = Path.unlink

    def _unlink(path: Path, *args: Any, **kwargs: Any) -> None:
        if path == partial:
            raise PermissionError("partial file is locked")
        original_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _unlink)

    with pytest.raises(InstallDownloadConflictError, match="partial file is locked"):
        mm2_installer._enqueue_remote_download(
            job=job,
            source=source,
            remote_files=[remote_file],
            metadata=None,
            restart_from_zero={str(source.url)},
        )

    submit.assert_not_called()
    assert job.status == InstallStatus.ERROR
    assert partial.read_bytes() == b"stale partial"


@pytest.mark.parametrize("failure", [503, 429, "connection"])
def test_single_file_hugging_face_install_fails_to_start_while_its_host_is_unavailable(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path, failure: int | str
) -> None:
    data = embedding_file.read_bytes()
    if failure == "connection":
        adapter: BaseAdapter = _RaisingAdapter(RequestsConnectionError("unreachable"))
    else:
        adapter = _HFFileAdapter(data, head_status=int(failure))
    mm2_session.mount(_ti_url("main"), adapter)

    with pytest.raises(ModelMetadataUnavailableError):
        mm2_installer.import_model(URLModelSource(url=Url(_ti_url("main"))))
    assert mm2_installer.get_job_by_source(URLModelSource(url=Url(_ti_url("main")))) == []


def test_download_and_cache_model_never_looks_up_a_commit(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    """Runtime downloads of auxiliary files must not depend on an extra request to the hub."""
    data = embedding_file.read_bytes()
    branch = _HFFileAdapter(data, _TI_COMMIT)
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, branch)

    path = mm2_installer.download_and_cache_model(url)

    assert path.read_bytes() == data
    assert branch.heads == []
    assert len(branch.gets) == 1


class _StallMidBodyAdapter(BaseAdapter):
    """Serves `data`, but its body stops after `first` bytes until `release` is set.

    `first_chunk_sent` is set once the client came back for more, so the first bytes are already written to disk.
    """

    def __init__(self, data: bytes, first: int) -> None:
        super().__init__()
        self._data = data
        self._first = first
        self.release = threading.Event()
        self.first_chunk_sent = threading.Event()
        self.gets = 0

    def send(self, request, **kwargs):
        self.gets += 1
        remaining = [self._data[: self._first], self._data[self._first :]]
        adapter = self

        class _Body:
            def read(self, amt: Optional[int] = None) -> bytes:
                if not remaining:
                    return b""
                if len(remaining) == 1:
                    adapter.first_chunk_sent.set()
                    adapter.release.wait(timeout=30)
                return remaining.pop(0)

            def close(self) -> None:
                pass

        response = Response()
        response.status_code = 200
        response.headers["Content-Length"] = str(len(self._data))
        response.url = request.url
        response.request = request
        response.raw = _Body()
        return response

    def close(self) -> None:
        pass


def test_download_and_cache_model_ignores_a_partial_left_by_an_earlier_run(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    """A `.downloading` file in the cache, as an older version leaves it, is never returned; once the finished entry is
    published it is superseded and removed, however young."""
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    cache_dir.mkdir(parents=True)
    (cache_dir / f"{_TI_FILE}.downloading").write_bytes(b"\x00\x01")

    path = mm2_installer.download_and_cache_model(url)

    assert path == cache_dir / _TI_FILE
    assert path.read_bytes() == data
    assert [p.name for p in cache_dir.iterdir()] == [_TI_FILE]
    assert _staging_dirs(cache_dir) == []


def _staging_root(cache_dir: Path) -> Path:
    return cache_dir.parent / ".staging"


# Names the installer gives its staging directories: `dl-` and 32 hex digits.
_OLD_DL, _FRESH_DL, _LIVE_DL, _DEAD_DL = (f"dl-{c * 32}" for c in "abcd")


def _age(path: Path, days: float = 2) -> None:
    then = time.time() - days * 24 * 3600
    os.utime(path, (then, then))


def _staging_dirs(cache_dir: Path) -> list[str]:
    """Names of the staging directories; lock files, which POSIX leaves behind, are not counted."""
    root = _staging_root(cache_dir)
    return sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []


def _seed_interrupted_repo_download(cache_dir: Path, diffusers_dir: Path) -> Path:
    """The layout an older version left behind: a finished part next to a partial one."""
    repo_dir = cache_dir / "sdxl-turbo"
    (repo_dir / "vae").mkdir(parents=True)
    (repo_dir / "model_index.json").write_bytes((diffusers_dir / "model_index.json").read_bytes())
    (repo_dir / "vae" / "diffusion_pytorch_model.fp16.safetensors.downloading").write_bytes(b"partial")
    return repo_dir


def _assert_complete_repo(path: Path, cache_dir: Path, diffusers_dir: Path) -> None:
    assert [p.name for p in (path / "vae").iterdir() if p.name.endswith(".safetensors")]
    assert (path / "model_index.json").read_bytes() == (diffusers_dir / "model_index.json").read_bytes()
    assert not [p for p in cache_dir.rglob("*") if p.name.endswith(".downloading")]


def test_download_and_cache_model_retries_a_repo_after_its_metadata_was_unavailable(
    mm2_installer: ModelInstallService, mm2_session, diffusers_dir: Path
) -> None:
    """A failed metadata fetch must not leave a directory the next call returns as a finished download."""
    cache_dir = ModelInstallService._download_cache_path("stabilityai/sdxl-turbo", mm2_installer.app_config)
    repo_dir = _seed_interrupted_repo_download(cache_dir, diffusers_dir)
    api = "https://huggingface.co/api/models/stabilityai/sdxl-turbo"
    online = mm2_session.get_adapter(api)
    mm2_session.mount(api, _RaisingAdapter(RequestsConnectionError("offline")))

    with pytest.raises(ModelMetadataUnavailableError):
        mm2_installer.download_and_cache_model("stabilityai/sdxl-turbo")
    assert mm2_installer._completed_cache_entry(cache_dir) is None
    assert _staging_dirs(cache_dir) == []

    mm2_session.mount(api, online)
    path = mm2_installer.download_and_cache_model("stabilityai/sdxl-turbo")

    assert path == repo_dir
    _assert_complete_repo(path, cache_dir, diffusers_dir)


def test_download_and_cache_model_never_reuses_files_of_an_earlier_attempt(
    mm2_installer: ModelInstallService, mm2_session, diffusers_dir: Path
) -> None:
    """A stale file of the same size as the current one must not survive from an interrupted attempt."""
    cache_dir = ModelInstallService._download_cache_path("stabilityai/sdxl-turbo", mm2_installer.app_config)
    remote = (diffusers_dir / "model_index.json").read_bytes()
    stale = bytes([remote[0] ^ 1]) + remote[1:]
    repo_dir = _seed_interrupted_repo_download(cache_dir, diffusers_dir)
    (repo_dir / "model_index.json").write_bytes(stale)

    path = mm2_installer.download_and_cache_model("stabilityai/sdxl-turbo")

    assert path == repo_dir
    assert (path / "model_index.json").read_bytes() == remote


def test_download_and_cache_model_waits_for_a_download_that_has_written_a_chunk(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A second request for a source whose download is under way waits for it instead of taking its partial file."""
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    stalled = _StallMidBodyAdapter(data, first=len(data) // 2)
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT, get=stalled))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    results: dict[str, Path] = {}
    errors: list[BaseException] = []
    second_waits = threading.Event()
    entered: list[str] = []
    in_process_lock = mm2_installer._download_cache_lock

    class _AnnouncedLock:
        """The per-process lock, announcing the second request that is about to wait on it."""

        def __init__(self, lock: threading.Lock) -> None:
            self._lock = lock

        def __enter__(self) -> None:
            entered.append(threading.current_thread().name)
            if len(entered) == 2:
                second_waits.set()
            self._lock.acquire()

        def __exit__(self, *exc: object) -> None:
            self._lock.release()

    monkeypatch.setattr(mm2_installer, "_download_cache_lock", lambda key: _AnnouncedLock(in_process_lock(key)))

    def _request(name: str) -> None:
        try:
            results[name] = mm2_installer.download_and_cache_model(url)
        except BaseException as excp:  # surfaced by the assertions below
            errors.append(excp)

    first = threading.Thread(target=_request, args=("first",), name="first")
    second = threading.Thread(target=_request, args=("second",), name="second")
    first.start()
    try:
        assert stalled.first_chunk_sent.wait(timeout=10)
        # A download under way lives in a private staging directory, never in the cache directory proper.
        assert not cache_dir.exists()
        assert len(_staging_dirs(cache_dir)) == 1

        second.start()
        # The second request is about to wait on the in-process lock, which the first releases only after it has
        # published. It started no download of its own (`gets == 1` below).
        assert second_waits.wait(timeout=10)
    finally:
        stalled.release.set()
        first.join(timeout=10)
        if second.ident is not None:
            second.join(timeout=10)

    assert errors == []
    assert not first.is_alive() and not second.is_alive()
    assert results["first"] == results["second"]
    assert results["second"].read_bytes() == data
    assert stalled.gets == 1
    assert [p.name for p in cache_dir.iterdir()] == [_TI_FILE]


def test_download_and_cache_model_reaps_day_old_orphans_only_on_a_miss(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    """A miss removes leftovers nothing has written to for a day, of any source; a hit touches nothing."""
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    staging_root = _staging_root(cache_dir)
    two_days_ago = time.time() - 2 * 24 * 3600

    def _seed_orphans() -> None:
        for name in (_OLD_DL, _FRESH_DL):
            (staging_root / name).mkdir(parents=True, exist_ok=True)
            (staging_root / name / "x.downloading").write_bytes(b"x")
        for path in (staging_root / _OLD_DL / "x.downloading", staging_root / _OLD_DL):
            os.utime(path, (two_days_ago, two_days_ago))

    _seed_orphans()
    cache_dir.mkdir(parents=True)
    legacy_partial = cache_dir / "legacy.bin.downloading"
    legacy_partial.write_bytes(b"x")
    os.utime(legacy_partial, (two_days_ago, two_days_ago))

    mm2_installer.download_and_cache_model(url)

    assert sorted(p.name for p in cache_dir.iterdir()) == [_TI_FILE]
    assert _staging_dirs(cache_dir) == [_FRESH_DL]

    _seed_orphans()
    path = mm2_installer.download_and_cache_model(url)

    assert path.read_bytes() == data
    assert _staging_dirs(cache_dir) == [_OLD_DL, _FRESH_DL]


def test_download_and_cache_model_keeps_the_staging_directory_of_a_live_writer(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    """A day-old staging directory is not reaped while its writer holds its lock file."""
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    two_days_ago = time.time() - 2 * 24 * 3600
    for name in (_LIVE_DL, _DEAD_DL):
        directory = _staging_root(cache_dir) / name
        directory.mkdir(parents=True)
        (directory / "x.downloading").write_bytes(b"x")
        os.utime(directory / "x.downloading", (two_days_ago, two_days_ago))
        os.utime(directory, (two_days_ago, two_days_ago))

    with FileLock(_staging_root(cache_dir) / f"{_LIVE_DL}.lock"):
        mm2_installer.download_and_cache_model(url)

    # The unlocked sibling shows the reaper ran, so the held one was spared by its lock alone.
    assert _staging_dirs(cache_dir) == [_LIVE_DL]
    assert (_staging_root(cache_dir) / _LIVE_DL / "x.downloading").read_bytes() == b"x"


def test_download_and_cache_model_reaps_only_what_the_installer_owns(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    """In a shared or custom cache, an old directory under `.staging` is not the installer's just because it is old."""
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    root = _staging_root(cache_dir)
    for name in ("someone-elses-data", "dl-not-a-uuid", _OLD_DL):
        (root / name).mkdir(parents=True)
        (root / name / "notes.txt").write_bytes(b"keep")
        _age(root / name / "notes.txt")
        _age(root / name)

    mm2_installer.download_and_cache_model(url)

    assert _staging_dirs(cache_dir) == ["dl-not-a-uuid", "someone-elses-data"]
    assert (root / "someone-elses-data" / "notes.txt").read_bytes() == b"keep"


def _make_dir_link(link: Path, target: Path, kind: str) -> None:
    """A directory symlink, or a Windows junction (which needs no privilege)."""
    if kind == "junction":
        if os.name != "nt":
            pytest.skip("junctions exist on Windows only")
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
        return
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("cannot create symlinks here")


def _remove_dir_link(link: Path) -> None:
    try:
        os.unlink(link)
    except OSError:
        os.rmdir(link)


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_download_and_cache_model_never_follows_links_when_reaping(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path, tmp_path: Path, kind: str
) -> None:
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    root = _staging_root(cache_dir)
    elsewhere = tmp_path / "elsewhere"
    foreign = elsewhere / _OLD_DL
    foreign.mkdir(parents=True)
    (foreign / "notes.txt").write_bytes(b"keep")
    _age(foreign / "notes.txt")
    _age(foreign)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    root.mkdir()
    _make_dir_link(root / _OLD_DL, foreign, kind)
    other_url = url + "&again=1"  # a miss, so the reaper runs again
    mm2_session.mount(other_url, _HFFileAdapter(data, _TI_COMMIT))
    mm2_installer.download_and_cache_model(other_url)

    assert (foreign / "notes.txt").read_bytes() == b"keep"


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_a_link_inside_an_aged_staging_orphan_does_not_keep_it_alive(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path, tmp_path: Path, kind: str
) -> None:
    """What a link leads to is somebody else's and may be fresh or huge: it neither keeps the orphan nor is walked."""
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (fresh / "model.bin").write_bytes(b"keep")
    orphan = _staging_root(cache_dir) / _OLD_DL
    orphan.mkdir(parents=True)
    (orphan / "x.downloading").write_bytes(b"x")
    _make_dir_link(orphan / "linked", fresh, kind)
    _age(orphan / "x.downloading")
    _age(orphan)

    mm2_installer.download_and_cache_model(url)

    assert _staging_dirs(cache_dir) == []
    assert (fresh / "model.bin").read_bytes() == b"keep"


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_discard_removes_a_link_and_never_what_it_points_to(tmp_path: Path, kind: str) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "keep.txt").write_bytes(b"keep")
    link = tmp_path / "link"
    _make_dir_link(link, target, kind)

    ModelInstallService._discard(link)

    assert not os.path.lexists(link)
    assert (target / "keep.txt").read_bytes() == b"keep"


def test_download_and_cache_model_reaps_old_set_aside_files_and_lock_files_without_an_entry(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    root = _staging_root(cache_dir)
    root.mkdir(parents=True)
    old_file, young_file = root / _OLD_DL, root / _FRESH_DL
    old_file.write_bytes(b"set-aside partial")
    young_file.write_bytes(b"set-aside partial")
    _age(old_file)
    lock_without_entry = root / f"{_DEAD_DL}.lock"
    lock_without_entry.write_bytes(b"")

    mm2_installer.download_and_cache_model(url)

    # (The reaper leaves a lock file of its own beside an entry it spared.)
    assert sorted(p.name for p in root.iterdir() if p.name not in (f"{_FRESH_DL}.lock",)) == [_FRESH_DL]


@pytest.mark.parametrize("source", ["/.staging", "/.locks", "..", "/"])
def test_download_and_cache_model_rejects_a_source_named_like_a_shared_directory(
    mm2_installer: ModelInstallService, tmp_path: Path, source: str
) -> None:
    root = mm2_installer.app_config.download_cache_path
    (root / ".staging").mkdir(parents=True)
    (root / ".staging" / "dl-someone").mkdir()
    before = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))

    with pytest.raises(ValueError, match="cannot be used"):
        mm2_installer.download_and_cache_model(source)

    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*")) == before


def test_download_and_cache_model_leaves_nothing_behind_when_the_download_fails(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT, get=TestAdapter(b"", status=503)))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)

    with pytest.raises(Exception, match="SERVICE UNAVAILABLE"):
        mm2_installer.download_and_cache_model(url)

    assert not cache_dir.exists()
    assert _staging_dirs(cache_dir) == []
    if os.name == "nt":  # POSIX leaves lock files behind by design
        assert list(_staging_root(cache_dir).iterdir()) == []


def test_download_and_cache_model_hit_writes_nothing(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    url = _ti_url("main") + "?download=true"
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    cache_dir.mkdir(parents=True)
    (cache_dir / _TI_FILE).write_bytes(b"cached")

    def _listing() -> list[tuple[str, int]]:
        return sorted(
            (p.relative_to(cache_dir.parent).as_posix(), p.stat().st_mtime_ns) for p in cache_dir.parent.rglob("*")
        )

    before = _listing()

    assert mm2_installer.download_and_cache_model(url) == cache_dir / _TI_FILE
    assert _listing() == before
    assert not (cache_dir.parent / ".locks").exists() and not (cache_dir.parent / ".staging").exists()


def test_download_and_cache_model_publishes_by_rename_and_never_copies(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    monkeypatch.setattr(model_install_default, "_MOVE_RETRY_DELAY_SECONDS", 0.0)
    real_rename = os.rename
    failures = {"left": 10**6}
    publishes: list[int] = []

    def _locked_rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if Path(dst).parent == cache_dir:
            publishes.append(1)
            if failures["left"] > 0:
                failures["left"] -= 1
                raise PermissionError(13, "held by a scanner", str(src))
        real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", _locked_rename)

    # A rename that keeps failing propagates: no entry, in particular no copy, appears in the cache directory.
    with pytest.raises(PermissionError):
        mm2_installer.download_and_cache_model(url)
    assert len(publishes) == 5
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []

    # A rename that fails once is retried.
    failures["left"] = 1
    path = mm2_installer.download_and_cache_model(url)
    assert path == cache_dir / _TI_FILE
    assert path.read_bytes() == data


@pytest.mark.parametrize("unreadable_during", ["first lookup", "publication"])
def test_publishing_never_adds_a_second_entry_beside_one_it_could_not_read(
    mm2_installer: ModelInstallService,
    mm2_session,
    monkeypatch: pytest.MonkeyPatch,
    unreadable_during: str,
) -> None:
    """An I/O error while inspecting the first winner must end in that winner or in an error, never in a second file
    published beside it (two downloads of one source name their file differently)."""
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"second"], ["two.bin"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    winner = cache_dir / "one.bin"
    real_exists = Path.exists
    failures = {"left": 0}

    def _exists(path: Path, *args: Any, **kwargs: Any) -> bool:
        if path == winner and failures["left"]:
            failures["left"] -= 1
            raise OSError(errno.EIO, "disk error")
        return real_exists(path, *args, **kwargs)

    monkeypatch.setattr(Path, "exists", _exists)

    if unreadable_during == "first lookup":
        # The lock-free lookup meets one I/O error on the winner; it must fall through to the locked lookup, which
        # finds the winner, instead of failing or downloading.
        cache_dir.mkdir(parents=True)
        winner.write_bytes(b"first")
        failures["left"] = 1
        assert mm2_installer.download_and_cache_model(url) == winner
        assert adapter.gets == 0
    else:
        # The winner is published by somebody else while this call downloads, and cannot be read when this call
        # comes to publish its own file.
        real_download = mm2_installer._multifile_download

        def _download(*args: Any, **kwargs: Any) -> MultiFileDownloadJob:
            job = real_download(*args, **kwargs)
            winner.parent.mkdir(parents=True, exist_ok=True)
            winner.write_bytes(b"first")
            failures["left"] = 10**6
            return job

        monkeypatch.setattr(mm2_installer, "_multifile_download", _download)
        with pytest.raises(OSError, match="complete"):
            mm2_installer.download_and_cache_model(url)
        assert adapter.gets == 1

    assert [p.name for p in cache_dir.iterdir()] == ["one.bin"]
    assert winner.read_bytes() == b"first"


@pytest.mark.parametrize("fault", ["unreadable part", "dangling link"])
def test_an_unreadable_cache_entry_fails_the_call_before_anything_is_downloaded(
    mm2_installer: ModelInstallService, mm2_session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    if fault == "unreadable part":
        (cache_dir / "repo" / "vae").mkdir(parents=True)
        (cache_dir / "repo" / "vae" / "model.safetensors").write_bytes(b"ok")
        _deny_listing(monkeypatch, "vae")
        broken, errno_, hint = cache_dir / "repo" / "vae", errno.EACCES, "permissions"
    else:
        cache_dir.mkdir(parents=True)
        broken, errno_, hint = cache_dir / "repo", errno.ENOENT, "dangling link"
        try:
            broken.symlink_to(tmp_path / "gone", target_is_directory=True)
        except OSError:
            pytest.skip("cannot create symlinks here")

    for _ in range(2):  # a retry fails the same way, and fast
        with pytest.raises(OSError, match=hint) as raised:
            mm2_installer.download_and_cache_model(url)
        assert raised.value.errno == errno_
        assert str(broken) in str(raised.value) and str(cache_dir / "repo") in str(raised.value)
        assert isinstance(raised.value.__cause__, OSError)

    assert adapter.gets == 0
    assert [p.name for p in cache_dir.iterdir()] == ["repo"]


def test_download_and_cache_model_keeps_a_file_whose_name_starts_with_a_dot(
    mm2_installer: ModelInstallService, mm2_session
) -> None:
    """What is published is found again: a second call returns the first file and never replaces it."""
    url = "https://example.test/.weights.onnx"
    payloads = [b"first payload", b"second payload!"]
    adapter = _NumberedPayloadAdapter(payloads)
    mm2_session.mount(url, adapter)

    first = mm2_installer.download_and_cache_model(url)
    first_bytes = first.read_bytes()
    second = mm2_installer.download_and_cache_model(url)

    assert first.name == ".weights.onnx"
    assert second == first
    assert first_bytes == payloads[0]
    assert second.read_bytes() == first_bytes
    assert adapter.gets == 1


@pytest.mark.parametrize("name", ["model.safetensors.downloading", "Thumbs.db"])
def test_download_and_cache_model_refuses_a_name_that_lookup_never_returns(
    mm2_installer: ModelInstallService, mm2_session, name: str
) -> None:
    url = f"https://example.test/{name}"
    mm2_session.mount(url, _NumberedPayloadAdapter([b"x"]))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)

    with pytest.raises(ValueError, match="cannot be cached"):
        mm2_installer.download_and_cache_model(url)

    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []


@pytest.mark.parametrize("fails", [False, True])
def test_a_cache_entry_set_aside_while_a_reader_looks_is_a_miss(
    mm2_installer: ModelInstallService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    """A reader that listed an unfinished repo must not return its path after a publisher moved it aside, whether or
    not the publisher's second rename (the finished repo into place) succeeds."""
    cache_dir = tmp_path / "cache" / "source"
    unfinished = cache_dir / "repo"
    (unfinished / "vae").mkdir(parents=True)
    (unfinished / "vae" / "weights.safetensors.downloading").write_bytes(b"partial")
    staging = tmp_path / "cache" / ".staging" / "dl-0"
    (staging / "repo").mkdir(parents=True)
    (staging / "repo" / "model_index.json").write_bytes(b"done")

    listed, proceed = threading.Event(), threading.Event()
    real_iterdir = Path.iterdir

    def _iterdir(path: Path) -> Any:
        entries = list(real_iterdir(path))
        if path == cache_dir and threading.current_thread().name == "reader":
            listed.set()
            assert proceed.wait(timeout=30)
        return iter(entries)

    monkeypatch.setattr(Path, "iterdir", _iterdir)
    found: list[Optional[Path]] = []
    reader = threading.Thread(
        target=lambda: found.append(mm2_installer._completed_cache_entry(cache_dir)), name="reader"
    )
    reader.start()
    assert listed.wait(timeout=30)

    real_rename = ModelInstallService._rename_with_retries
    calls: list[Path] = []

    def _rename(src: Path, dst: Path, attempts: int = 5) -> None:
        calls.append(src)
        if len(calls) == 2:
            # The unfinished repo is aside and the finished one not yet in place: let the reader look now.
            proceed.set()
            reader.join(timeout=30)
            if fails:
                raise PermissionError(13, "held by a scanner", str(src))
        real_rename(src, dst, attempts)

    monkeypatch.setattr(ModelInstallService, "_rename_with_retries", staticmethod(_rename))
    try:
        if fails:
            with pytest.raises(PermissionError):
                mm2_installer._publish_cache_entry(staging / "repo", cache_dir, staging)
        else:
            assert mm2_installer._publish_cache_entry(staging / "repo", cache_dir, staging) == unfinished
    finally:
        proceed.set()
        reader.join(timeout=30)

    assert found == [None]
    assert (mm2_installer._completed_cache_entry(cache_dir) is None) == fails


@pytest.mark.parametrize("download_fails", [False, True])
def test_download_and_cache_model_survives_a_denied_lock_file_removal(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    download_fails: bool,
) -> None:
    """On Windows a reaper holding the staging lock file denies its removal; that is neither the result nor the error."""
    data = embedding_file.read_bytes()
    url = _ti_url("main") + "?download=true"
    get = TestAdapter(b"", status=503) if download_fails else None
    mm2_session.mount(url, _HFFileAdapter(data, _TI_COMMIT, get=get))
    real_unlink = Path.unlink

    def _unlink(path: Path, *args: Any, **kwargs: Any) -> None:
        if path.suffix == ".lock" and path.parent.name == ".staging":
            raise PermissionError(13, "held by a reaper", str(path))
        real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _unlink)

    if download_fails:
        with pytest.raises(Exception, match="SERVICE UNAVAILABLE"):
            mm2_installer.download_and_cache_model(url)
    else:
        assert mm2_installer.download_and_cache_model(url).read_bytes() == data


def test_download_and_cache_model_handles_a_source_name_at_the_filename_limit(
    mm2_installer: ModelInstallService, mm2_session
) -> None:
    """The cache directory is named after the whole source, so a long query makes its name as long as a name can be;
    the lock file beside it must not need a longer one."""
    head = "https://example.test/a.bin?q="
    probe = ModelInstallService._download_cache_path(head, mm2_installer.app_config).name
    url = head + "x" * (251 - len(probe))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    assert len(cache_dir.name.encode()) == 251
    try:
        cache_dir.mkdir(parents=True)
        (cache_dir / "a.bin").write_bytes(b"")
    except OSError:
        pytest.skip("paths this long are not supported here (Windows without long paths enabled)")
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
    mm2_session.mount("https://example.test/a.bin", _NumberedPayloadAdapter([b"payload"]))

    path = mm2_installer.download_and_cache_model(url)

    assert path == cache_dir / "a.bin"
    assert path.read_bytes() == b"payload"


class _NumberedPayloadAdapter(BaseAdapter):
    """Serves a different payload to each GET: `payloads[n]` to the n-th. Other requests get `payloads[0]`."""

    def __init__(self, payloads: list[bytes], filenames: Optional[list[str]] = None) -> None:
        """`filenames[n]`, if given, is the content-disposition file name of the n-th GET."""
        super().__init__()
        self._payloads = payloads
        self._filenames = filenames
        self.gets = 0
        self._guard = threading.Lock()

    def send(self, request, **kwargs):
        with self._guard:
            index = self.gets % len(self._payloads) if request.method == "GET" else 0
            data = self._payloads[index]
            if request.method == "GET":
                self.gets += 1
        response = Response()
        response.status_code = 200
        response.headers["Content-Length"] = str(len(data))
        if self._filenames:
            response.headers["Content-Disposition"] = f'attachment; filename="{self._filenames[index]}"'
        response.url = request.url
        response.request = request
        response.raw = io.BytesIO(data)
        return response

    def close(self) -> None:
        pass


def _second_installer(mm2_installer: ModelInstallService, mm2_session) -> ModelInstallService:
    """Another service on the same cache directory: its own in-process lock, as a second server process has."""
    return ModelInstallService(
        app_config=mm2_installer.app_config,
        record_store=MagicMock(),
        download_queue=mm2_installer._download_queue,
        session=mm2_session,
    )


def _finish_downloads_together(installers: list[ModelInstallService], monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every installer wait, once its download has finished, until all of them have finished theirs: none can
    publish before all have fetched their own copy."""
    barrier = threading.Barrier(len(installers), timeout=30)
    for installer in installers:
        download = installer._multifile_download

        def _synchronized(
            *args: Any, _download: Any = download, _queue: Any = installer._download_queue, **kwargs: Any
        ) -> MultiFileDownloadJob:
            job = _download(*args, **kwargs)
            _queue.wait_for_job(job)
            barrier.wait()
            return job

        monkeypatch.setattr(installer, "_multifile_download", _synchronized)


def _run_two_writers(
    first: Callable[[], Path],
    second: Callable[[], Path],
    during: Optional[Callable[[], None]] = None,
) -> tuple[Path, Path]:
    """Run `first` and `second` in threads, call `during` from the test thread meanwhile, and return both results."""
    results: dict[str, Path] = {}
    errors: list[BaseException] = []

    def _run(name: str, fn: Callable[[], Path]) -> None:
        try:
            results[name] = fn()
        except BaseException as excp:  # surfaced by the assertions below
            errors.append(excp)

    threads = [
        threading.Thread(target=_run, args=("first", first)),
        threading.Thread(target=_run, args=("second", second)),
    ]
    for thread in threads:
        thread.start()
    try:
        if during is not None:
            during()
    finally:
        for thread in threads:
            thread.join(timeout=30)
    assert errors == [] and not any(t.is_alive() for t in threads)
    return results["first"], results["second"]


def test_download_and_cache_model_keeps_the_first_published_file_when_a_second_download_finishes(
    mm2_installer: ModelInstallService, mm2_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://example.test/asset.bin"
    payloads = [b"A" * 100_000, b"B" * 120_000]
    # The two downloads name their file differently, so a second publisher that did not re-check the cache would add
    # a second entry instead of colliding with the first.
    adapter = _NumberedPayloadAdapter(payloads, ["one.bin", "two.bin"])
    mm2_session.mount(url, adapter)
    other = _second_installer(mm2_installer, mm2_session)
    # Both have downloaded their own copy before either may publish.
    _finish_downloads_together([mm2_installer, other], monkeypatch)

    snapshots: list[tuple[bytes, tuple[int, int]]] = []

    def _writer(installer: ModelInstallService) -> Callable[[], Path]:
        def _run() -> Path:
            path = installer.download_and_cache_model(url)
            stat = path.stat()
            snapshots.append((path.read_bytes(), (stat.st_ino, stat.st_mtime_ns)))
            return path

        return _run

    first, second = _run_two_writers(_writer(mm2_installer), _writer(other))

    assert adapter.gets == 2
    assert first == second
    # Two different downloads finished, but one complete payload is in place, not a mixture of them, and what each
    # writer got when it returned is what is there now: nothing was replaced afterwards.
    final = first.stat()
    assert first.read_bytes() in payloads
    assert [snapshot[0] for snapshot in snapshots] == [first.read_bytes()] * 2
    assert [snapshot[1] for snapshot in snapshots] == [(final.st_ino, final.st_mtime_ns)] * 2
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    assert [p.name for p in cache_dir.iterdir()] == [first.name]


def test_download_and_cache_model_keeps_a_repo_published_by_another_writer_recovering_the_same_interruption(
    mm2_installer: ModelInstallService, mm2_session, diffusers_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Writer B is about to set the unfinished legacy entry aside and publish, then writer A tries to publish.

    Without a lock around B's check and move, A sets aside B's finished repo and the path B returned changes under
    it. Here A cannot enter while B holds the cache's lock, and B's repo, published first, stays as it is.
    """
    cache_dir = ModelInstallService._download_cache_path("stabilityai/sdxl-turbo", mm2_installer.app_config)
    repo_dir = _seed_interrupted_repo_download(cache_dir, diffusers_dir)
    other = _second_installer(mm2_installer, mm2_session)
    b_checked, b_release = threading.Event(), threading.Event()

    # A starts downloading only once B has made its publish check; B makes it only once A has missed the cache and
    # is downloading, so both writers take the download path whichever thread the scheduler runs first.
    a_download = mm2_installer._multifile_download

    a_downloaded: list[bool] = []
    a_entered = threading.Event()

    def _a_download(*args: Any, **kwargs: Any) -> MultiFileDownloadJob:
        a_entered.set()
        assert b_checked.wait(timeout=30)
        a_downloaded.append(True)
        return a_download(*args, **kwargs)

    monkeypatch.setattr(mm2_installer, "_multifile_download", _a_download)

    b_download = other._multifile_download

    def _b_download(*args: Any, **kwargs: Any) -> MultiFileDownloadJob:
        job = b_download(*args, **kwargs)
        assert a_entered.wait(timeout=30)  # outside the cache's lock, which A needs for its own check
        return job

    monkeypatch.setattr(other, "_multifile_download", _b_download)

    # B holds the cache's lock from entering the publication, before it has looked at the unfinished entry, until the
    # test releases it.
    b_publish = other._publish_cache_entry

    def _paused_publish(*args: Any, **kwargs: Any) -> Path:
        b_checked.set()
        assert b_release.wait(timeout=30)
        return b_publish(*args, **kwargs)

    monkeypatch.setattr(other, "_publish_cache_entry", _paused_publish)

    def _identity(path: Path) -> dict[str, tuple[int, int]]:
        return {
            p.relative_to(path).as_posix(): (p.stat().st_ino, p.stat().st_mtime_ns)
            for p in path.rglob("*")
            if p.is_file()
        }

    snapshots: dict[str, dict[str, tuple[int, int]]] = {}

    def _writer(name: str, installer: ModelInstallService) -> Callable[[], Path]:
        def _run() -> Path:
            path = installer.download_and_cache_model("stabilityai/sdxl-turbo")
            snapshots[name] = _identity(path)
            return path

        return _run

    def _while_b_publishes() -> None:
        assert b_checked.wait(timeout=30)
        # Nobody else gets in while B holds the lock, however many instances share the directory.
        with pytest.raises(FileLockTimeout):
            ModelInstallService._cache_file_lock(cache_dir).acquire(timeout=0)
        b_release.set()

    first, second = _run_two_writers(_writer("a", mm2_installer), _writer("b", other), during=_while_b_publishes)

    assert a_downloaded == [True]  # A had its own download to publish, and lost the race
    assert first == second == repo_dir
    # The files A returned are the ones B published: nothing was moved away or replaced.
    assert snapshots["a"] == snapshots["b"] == _identity(first)
    _assert_complete_repo(first, cache_dir, diffusers_dir)


@pytest.mark.parametrize("kind", ["symlink", "junction"])
@pytest.mark.parametrize("linked", ["source", ".staging", ".locks"])
def test_download_and_cache_model_refuses_a_linked_cache_directory_and_touches_nothing_behind_it(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    tmp_path: Path,
    kind: str,
    linked: str,
) -> None:
    """A link to somebody's directory is refused before any cleanup, set-aside or publication: a `.downloading` file
    behind it survives, and nothing is added to it."""
    url = _ti_url("main") + "?download=true"
    mm2_session.mount(url, _HFFileAdapter(embedding_file.read_bytes(), _TI_COMMIT))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    external = elsewhere / "other.downloading"
    external.write_bytes(b"keep")
    _age(external)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    link = cache_dir if linked == "source" else cache_dir.parent / linked
    _make_dir_link(link, elsewhere, kind)

    with pytest.raises(ValueError, match="symlink or junction"):
        mm2_installer.download_and_cache_model(url)

    assert [p.name for p in elsewhere.iterdir()] == ["other.downloading"]
    assert external.read_bytes() == b"keep"


def _seed_repo_with_vae(cache_dir: Path) -> Path:
    (cache_dir / "repo" / "vae").mkdir(parents=True)
    (cache_dir / "repo" / "vae" / "model.safetensors").write_bytes(b"ok")
    return cache_dir / "repo"


def test_an_entry_renamed_away_during_the_scan_is_a_miss_and_the_call_goes_on_to_download(
    mm2_installer: ModelInstallService, mm2_session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A publisher in another process sets an unfinished entry aside while the locked lookup scans it: the scan then
    fails with FileNotFoundError, which is no fault of the entry."""
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"], ["asset.bin"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    repo = _seed_repo_with_vae(cache_dir)
    (repo / "vae" / "weights.safetensors.downloading").write_bytes(b"partial")  # unfinished: the first lookup misses
    real_scandir = os.scandir
    moved: list[Path] = []
    scans: list[str] = []

    def _scandir(path: Any = ".") -> Any:
        is_vae = isinstance(path, (str, os.PathLike)) and Path(os.fspath(path)).name == "vae"
        if is_vae:
            scans.append(os.fspath(path))
        # The first scan is the lock-free lookup's; the entry goes away during the locked lookup's.
        if is_vae and len(scans) == 2:
            moved.append(tmp_path / "moved")
            os.rename(repo, moved[0])
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _scandir)

    assert mm2_installer.download_and_cache_model(url) == cache_dir / "asset.bin"
    assert adapter.gets == 1
    assert moved and moved[0].exists()


def test_a_path_that_cannot_be_opened_while_its_entry_is_still_there_fails_the_call_before_downloading(
    mm2_installer: ModelInstallService, mm2_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listed path that cannot be opened (a name Windows refuses, a path past MAX_PATH) fails the same way on every
    call: it is a fault to report, never a vanished entry, and the hint is not about permissions."""
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    repo = _seed_repo_with_vae(cache_dir)
    real_scandir = os.scandir

    def _scandir(path: Any = ".") -> Any:
        if isinstance(path, (str, os.PathLike)) and Path(os.fspath(path)).name == "vae":
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _scandir)

    with pytest.raises(OSError, match="remove or rename it") as raised:
        mm2_installer.download_and_cache_model(url)

    assert raised.value.errno == errno.ENOENT
    assert str(repo / "vae") in str(raised.value)
    assert "permissions" not in str(raised.value)
    assert adapter.gets == 0


def test_an_unreadable_source_directory_fails_the_call_before_downloading_with_a_message_that_says_what_to_fix(
    mm2_installer: ModelInstallService, mm2_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    cache_dir.mkdir(parents=True)
    real_iterdir = Path.iterdir

    def _iterdir(path: Path) -> Any:
        if path == cache_dir:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_iterdir(path)

    monkeypatch.setattr(Path, "iterdir", _iterdir)

    with pytest.raises(OSError, match="Cannot tell whether") as raised:
        mm2_installer.download_and_cache_model(url)

    assert raised.value.errno == errno.EACCES
    assert str(cache_dir) in str(raised.value) and "permissions" in str(raised.value)
    assert isinstance(raised.value.__cause__, PermissionError)
    assert adapter.gets == 0


def test_a_leftover_that_vanishes_before_it_is_set_aside_stops_the_publication(
    mm2_installer: ModelInstallService, mm2_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a held file (PermissionError) is left behind. If an older version finished `x.downloading` into `x` just
    now, publishing beside the fresh `x` would put two entries in the directory."""
    url = "https://example.test/asset.bin"
    mm2_session.mount(url, _NumberedPayloadAdapter([b"payload"], ["asset.bin"]))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    cache_dir.mkdir(parents=True)
    leftover = cache_dir / "x.downloading"
    leftover.write_bytes(b"partial")
    real_rename = os.rename

    def _rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if Path(src) == leftover:
            real_rename(src, cache_dir / "x")  # the older writer finishes first
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(src))
        real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", _rename)

    with pytest.raises(FileNotFoundError):
        mm2_installer.download_and_cache_model(url)

    assert [p.name for p in cache_dir.iterdir()] == ["x"]


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_a_linked_source_directory_holding_a_finished_entry_is_a_hit_that_writes_nothing(
    mm2_installer: ModelInstallService, mm2_session, tmp_path: Path, kind: str
) -> None:
    """Hits write nothing, so a link the user made to a directory holding the finished model is served as before."""
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "asset.bin").write_bytes(b"kept")
    (elsewhere / "other.downloading").write_bytes(b"keep")
    _age(elsewhere / "other.downloading")
    before = sorted((p.name, p.stat().st_mtime_ns) for p in elsewhere.iterdir())
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    _make_dir_link(cache_dir, elsewhere, kind)

    path = mm2_installer.download_and_cache_model(url)

    assert path.read_bytes() == b"kept"
    assert adapter.gets == 0
    assert sorted((p.name, p.stat().st_mtime_ns) for p in elsewhere.iterdir()) == before
    assert not (cache_dir.parent / ".staging").exists()


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_a_source_directory_swapped_for_a_link_during_the_download_is_refused_at_publication(
    mm2_installer: ModelInstallService, mm2_session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "work").mkdir(parents=True)
    (elsewhere / "work" / "notes.txt").write_bytes(b"keep")
    (elsewhere / "other.downloading").write_bytes(b"keep")
    real_download = mm2_installer._multifile_download

    def _download(*args: Any, **kwargs: Any) -> MultiFileDownloadJob:
        job = real_download(*args, **kwargs)
        _make_dir_link(cache_dir, elsewhere, kind)  # the lookups before the download saw no link
        return job

    monkeypatch.setattr(mm2_installer, "_multifile_download", _download)

    with pytest.raises(ValueError, match="symlink or junction"):
        mm2_installer.download_and_cache_model(url)

    assert sorted(p.name for p in elsewhere.iterdir()) == ["other.downloading", "work"]
    assert (elsewhere / "other.downloading").read_bytes() == b"keep"
    assert (elsewhere / "work" / "notes.txt").read_bytes() == b"keep"


@pytest.mark.parametrize("held", ["top-level file", "unfinished directory"])
def test_publication_survives_a_held_leftover_file_but_not_a_held_unfinished_directory(
    mm2_installer: ModelInstallService, mm2_session, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    """An older version's writer can still hold its `.downloading` file open (Windows refuses the rename). Such a file
    is only clutter that lookup skips; an unfinished directory would be taken for the entry by an older version, so
    the publication stops rather than publish beside it."""
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"], ["asset.bin"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    if held == "top-level file":
        stuck = cache_dir / "model.bin.downloading"
        cache_dir.mkdir(parents=True)
        stuck.write_bytes(b"partial")
    else:
        stuck = cache_dir / "repo"
        (stuck / "vae").mkdir(parents=True)
        (stuck / "vae" / "weights.safetensors.downloading").write_bytes(b"partial")
    monkeypatch.setattr(model_install_default, "_MOVE_RETRY_DELAY_SECONDS", 0.0)
    real_rename = os.rename

    def _rename(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        if Path(src) == stuck:
            raise PermissionError(13, "held by another writer", str(src))
        real_rename(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "rename", _rename)

    if held == "top-level file":
        path = mm2_installer.download_and_cache_model(url)
        assert path == cache_dir / "asset.bin"
        assert mm2_installer.download_and_cache_model(url) == path
        assert sorted(p.name for p in cache_dir.iterdir()) == ["asset.bin", "model.bin.downloading"]
        assert adapter.gets == 1
    else:
        with pytest.raises(PermissionError):
            mm2_installer.download_and_cache_model(url)
        assert [p.name for p in cache_dir.iterdir()] == ["repo"]
        assert (stuck / "vae" / "weights.safetensors.downloading").read_bytes() == b"partial"


def _deny_listing(monkeypatch: pytest.MonkeyPatch, directory_name: str) -> None:
    """Make the operating system refuse to enumerate directories of that name, as a missing read permission does."""
    real_scandir = os.scandir

    def _scandir(path: Any = ".") -> Any:
        if Path(os.fspath(path)).name == directory_name:
            raise PermissionError(errno.EACCES, "Permission denied", os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _scandir)


def test_an_unreadable_nested_directory_never_makes_a_cache_entry_look_complete(
    mm2_installer: ModelInstallService, diffusers_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache_dir = tmp_path / "cache" / "source"
    repo_dir = _seed_interrupted_repo_download(cache_dir, diffusers_dir)  # its unfinished file is inside `vae`
    staging = tmp_path / "cache" / ".staging" / "dl-0"
    (staging / "repo").mkdir(parents=True)
    (staging / "repo" / "model_index.json").write_bytes(b"done")
    _deny_listing(monkeypatch, "vae")

    # Lookup: not a hit. Publishing: neither replaces nor moves the entry whose state is unknown.
    assert mm2_installer._completed_cache_entry(cache_dir) is None
    with pytest.raises(OSError, match="complete"):
        mm2_installer._publish_cache_entry(staging / "repo", cache_dir, staging)

    assert [p.name for p in cache_dir.iterdir()] == [repo_dir.name]
    assert (repo_dir / "vae" / "diffusion_pytorch_model.fp16.safetensors.downloading").exists()
    assert (staging / "repo" / "model_index.json").exists()

    # A download with an unreadable part is not published either.
    (staging / "bad" / "vae").mkdir(parents=True)
    other_cache = tmp_path / "cache" / "other"
    with pytest.raises(ValueError, match="cannot be cached"):
        mm2_installer._publish_cache_entry(staging / "bad", other_cache, staging)
    assert not other_cache.exists()


def test_a_download_holding_an_unfinished_file_in_a_subdirectory_is_never_published(
    mm2_installer: ModelInstallService, tmp_path: Path
) -> None:
    """Lookup rejects any descendant ending in `.downloading`, so publishing must refuse the same layouts: what is
    published is a stable hit, and an earlier result is never replaced."""
    cache_dir = tmp_path / "cache" / "source"
    staging = tmp_path / "cache" / ".staging" / "dl-0"
    (staging / "good").mkdir(parents=True)
    (staging / "good" / "model.safetensors").write_bytes(b"ok")
    (staging / "bad" / "part.downloading").mkdir(parents=True)
    (staging / "bad" / "part.downloading" / "model.safetensors").write_bytes(b"ok")

    with pytest.raises(ValueError, match="cannot be cached"):
        mm2_installer._publish_cache_entry(staging / "bad", cache_dir, staging)
    assert not cache_dir.exists()

    first = mm2_installer._publish_cache_entry(staging / "good", cache_dir, staging)
    with pytest.raises(ValueError, match="cannot be cached"):
        mm2_installer._publish_cache_entry(staging / "bad", cache_dir, staging)

    assert [p.name for p in cache_dir.iterdir()] == ["good"]
    assert mm2_installer._completed_cache_entry(cache_dir) == first
    assert (first / "model.safetensors").read_bytes() == b"ok"


def test_single_file_hugging_face_install_sends_its_configured_token_to_the_pinned_url(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A `remote_api_tokens` entry written for the URL the user gave still authorizes the download of its commit."""
    data = embedding_file.read_bytes()
    monkeypatch.setattr(
        mm2_installer.app_config,
        "remote_api_tokens",
        [URLRegexTokenPair(url_regex=r"textual_inversion_tests/resolve/main/", token="configured-token")],
    )
    branch = _HFFileAdapter(data, _TI_COMMIT)
    pinned = _HFFileAdapter(data, _TI_COMMIT)
    mm2_session.mount(_ti_url("main"), branch)
    mm2_session.mount(_ti_url(_TI_COMMIT), pinned)
    # As in production, the installer has no session of its own: the commit lookup goes through the download
    # queue's session, with its proxy and address policy.
    monkeypatch.setattr(mm2_installer, "_session", None)

    job = mm2_installer.import_model(URLModelSource(url=Url(_ti_url("main"))))
    mm2_installer.wait_for_job(job, timeout=10)

    assert job.status == InstallStatus.COMPLETED, job.error
    assert [r.headers.get("Authorization") for r in branch.heads] == ["Bearer configured-token"]
    assert [r.headers.get("Authorization") for r in pinned.gets] == ["Bearer configured-token"]
    assert branch.gets == []


@pytest.mark.parametrize(
    ("repo", "endpoint"),
    [
        (f"{_MIRROR}/InvokeAI-test/textual_inversion_tests", _MIRROR),
        ("http://huggingface.co/InvokeAI-test/textual_inversion_tests", None),
    ],
    ids=["mirror", "http"],
)
def test_single_file_hugging_face_install_is_pinned_on_the_host_it_names(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    repo: str,
    endpoint: str | None,
) -> None:
    """The commit is asked of the URL's own host, and the download of a file page URL uses its download URL."""
    if endpoint is not None:
        monkeypatch.setattr(
            "huggingface_hub.constants.HUGGINGFACE_CO_URL_TEMPLATE",
            endpoint + "/{repo_id}/resolve/{revision}/{filename}",
        )
    data = embedding_file.read_bytes()
    branch = _HFFileAdapter(data, _TI_COMMIT)
    pinned = _HFFileAdapter(data, _TI_COMMIT)
    if repo.startswith("http://"):
        # The hub answers http with a 301 to https that names no commit.
        https_url = _ti_url("main", repo.replace("http://", "https://", 1)) + "?download=true"
        mm2_session.mount(https_url, branch)
        branch = _HFFileAdapter(data, head_status=301, head_headers={"Location": https_url})
    mm2_session.mount(_ti_url("main", repo) + "?download=true", branch)
    mm2_session.mount(_ti_url(_TI_COMMIT, repo) + "?download=true", pinned)
    source_url = f"{repo}/blob/main/{_TI_FILE}?download=true"

    job = mm2_installer.import_model(URLModelSource(url=Url(source_url)))
    mm2_installer.wait_for_job(job, timeout=10)

    assert job.status == InstallStatus.COMPLETED, job.error
    assert str(job.source) == source_url
    assert len(branch.heads) == 1 and branch.gets == []
    assert len(pinned.gets) == 1
    assert job._source_revision == _TI_COMMIT
    assert job._source_hf_endpoint == (endpoint + "/" if endpoint else "http://huggingface.co/")


def test_single_file_hugging_face_install_follows_a_renamed_repo_on_its_host_only(
    mm2_installer: ModelInstallService, mm2_session, embedding_file: Path
) -> None:
    """A renamed repo answers a relative redirect, followed for the commit; a redirect to another host is not, so the
    token stays on the hub."""
    data = embedding_file.read_bytes()
    renamed = "https://huggingface.co/InvokeAI-test/renamed"
    old_branch = _HFFileAdapter(
        data, head_status=307, head_headers={"Location": f"/InvokeAI-test/renamed/resolve/main/{_TI_FILE}"}
    )
    new_branch = _HFFileAdapter(data, _TI_COMMIT)
    mm2_session.mount(_ti_url("main"), old_branch)
    mm2_session.mount(_ti_url("main", renamed), new_branch)
    mm2_session.mount(_ti_url(_TI_COMMIT), _HFFileAdapter(data, _TI_COMMIT))
    source = URLModelSource(url=Url(_ti_url("main")), access_token="user-token")

    job = mm2_installer.import_model(source)
    mm2_installer.wait_for_job(job, timeout=10)
    assert job.status == InstallStatus.COMPLETED, job.error
    assert job._source_revision == _TI_COMMIT
    assert [r.headers.get("Authorization") for r in new_branch.heads] == ["Bearer user-token"]

    elsewhere = _HFFileAdapter(data, _TI_COMMIT)
    mm2_session.mount("https://elsewhere.example/file", elsewhere)
    mm2_session.mount(
        _ti_url("v2"),
        _HFFileAdapter(data, head_status=302, head_headers={"Location": "https://elsewhere.example/file"}),
    )
    unpinned = mm2_installer._pin_new_hf_file_download(
        URLModelSource(url=Url(_ti_url("v2")), access_token="user-token"),
        [RemoteModelFile(url=Url(_ti_url("v2")), path=Path("."), size=0)],
    )
    assert [str(f.url) for f in unpinned] == [_ti_url("v2")]
    assert elsewhere.requests == []

    downgraded = _HFFileAdapter(data, _TI_COMMIT)
    mm2_session.mount(_ti_url("v3", "http://huggingface.co/InvokeAI-test/textual_inversion_tests"), downgraded)
    mm2_session.mount(
        _ti_url("v3"),
        _HFFileAdapter(
            data,
            head_status=307,
            head_headers={"Location": _ti_url("v3", "http://huggingface.co/InvokeAI-test/textual_inversion_tests")},
        ),
    )
    unpinned = mm2_installer._pin_new_hf_file_download(
        URLModelSource(url=Url(_ti_url("v3")), access_token="user-token"),
        [RemoteModelFile(url=Url(_ti_url("v3")), path=Path("."), size=0)],
    )
    assert [str(f.url) for f in unpinned] == [_ti_url("v3")]
    assert downgraded.requests == []  # the token is never sent over plain http


def test_new_install_never_reuses_hugging_face_staging_from_a_branch(
    mm2_installer: ModelInstallService, mm2_app_config: InvokeAIAppConfig, mm2_session, embedding_file: Path
) -> None:
    """When the host names no commit, the install follows the branch; staging from that branch may be older."""
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    mm2_session.mount(_ti_url("main"), _HFFileAdapter(embedding_file.read_bytes()))
    source = URLModelSource(url=Url(_ti_url("main")))
    staged = mm2_app_config.models_path / f"{TMPDIR_PREFIX}branch-{uuid.uuid4().hex}"
    staged.mkdir()
    _write_legacy_marker(
        mm2_installer, staged, source, InstallStatus.PAUSED, {_ti_url("main"): staged / _TI_FILE}, revision="main"
    )
    try:
        job = mm2_installer.import_model(source)
        assert job._source_revision is None
        assert job._staging.tmpdir != staged
        mm2_installer.wait_for_job(job, timeout=10)
        assert job.complete, job.error
    finally:
        shutil.rmtree(staged, ignore_errors=True)


@pytest.mark.parametrize(
    ("marker_revision", "kept"),
    [(_TI_COMMIT, True), (None, False), ("main", False), ("<absent>", False)],
    ids=["commit", "null-revision", "branch-revision", "pre-pinning-marker"],
)
def test_restore_keeps_a_single_file_download_only_when_pinned_to_a_commit(
    mm2_installer: ModelInstallService,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    embedding_file: Path,
    marker_revision: str | None,
    kept: bool,
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    data = embedding_file.read_bytes()
    stale = bytes(b ^ 0x20 for b in data)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}single-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    dest = tmpdir / _TI_FILE
    staged_url = _ti_url(_TI_COMMIT if kept else "main")
    # A pinned partial holds the commit's own bytes; an unpinned one an older state of the branch.
    dest.with_name(_TI_FILE + ".downloading").write_bytes((data if kept else stale)[:1000])
    source = URLModelSource(url=Url(_ti_url("main")))
    _write_legacy_marker(
        mm2_installer, tmpdir, source, InstallStatus.DOWNLOADING, {staged_url: dest}, revision=marker_revision
    )
    pinned = _HFFileAdapter(data, _TI_COMMIT, get=_RepoFilesAdapter(_ti_url(_TI_COMMIT), {"": data}))
    mm2_session.mount(_ti_url("main"), _HFFileAdapter(stale, _TI_COMMIT))
    mm2_session.mount(_ti_url(_TI_COMMIT), pinned)

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    restored_installer.start()
    try:
        assert restored_installer._wait_for_restore_complete(timeout=10)
        [restored_job] = restored_installer.list_jobs()
        restored_installer.wait_for_job(restored_job, timeout=10)

        assert restored_job.status == InstallStatus.COMPLETED, restored_job.error
        assert restored_job._source_revision == _TI_COMMIT
        assert [r.headers.get("Range") for r in pinned.gets] == (["bytes=1000-"] if kept else [None])
        assert restored_job.config_out is not None
        assert (mm2_app_config.models_path / restored_job.config_out.path).read_bytes() == data
    finally:
        restored_installer.stop()
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


@_PINNED_HEAD_ANSWERS
def test_restore_errors_a_single_file_download_only_when_the_hub_reports_its_commit_gone(
    mm2_installer: ModelInstallService,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    embedding_file: Path,
    head_status: int,
    error_code: str | None,
    vanished: bool,
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    data = embedding_file.read_bytes()
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}single-vanished-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    dest = tmpdir / _TI_FILE
    dest.with_name(_TI_FILE + ".downloading").write_bytes(data[:1000])
    source = URLModelSource(url=Url(_ti_url("main")))
    _write_legacy_marker(
        mm2_installer, tmpdir, source, InstallStatus.DOWNLOADING, {_ti_url(_TI_COMMIT): dest}, revision=_TI_COMMIT
    )
    headers = {"X-Error-Code": error_code} if error_code else {}
    files = _RepoFilesAdapter(_ti_url(_TI_COMMIT), {"": data})
    pinned = _HFFileAdapter(data, head_status=head_status, head_headers=headers, get=files)
    mm2_session.mount(_ti_url(_TI_COMMIT), pinned)

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    restored_installer.start()
    try:
        assert restored_installer._wait_for_restore_complete(timeout=10)
        [restored_job] = restored_installer.list_jobs()
        restored_installer.wait_for_job(restored_job, timeout=10)
        if vanished:
            assert restored_job.status == InstallStatus.ERROR
            assert restored_job.error is not None and _VANISHED_REVISION_ERROR in restored_job.error
            assert not tmpdir.exists()
            assert pinned.gets == []
        else:
            assert restored_job.status == InstallStatus.COMPLETED, restored_job.error
            assert [r.headers.get("Range") for r in pinned.gets] == ["bytes=1000-"]
    finally:
        restored_installer.stop()
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_restore_errors_an_interrupted_install_pinned_to_a_vanished_commit(
    mm2_installer: ModelInstallService, mm2_app_config: InvokeAIAppConfig, mm2_download_queue, mm2_session
) -> None:
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}vanished-{uuid.uuid4().hex}"
    (tmpdir / "sdxl-turbo").mkdir(parents=True)
    (tmpdir / "sdxl-turbo" / "model_index.json").write_bytes(b"{}")
    interrupted_job = ModelInstallJob(
        id=98769,
        source=URLModelSource(url=Url(_SDXL_TURBO_URL)),
        config_in=ModelRecordChanges(),
        local_path=tmpdir,
        status=InstallStatus.DOWNLOADING,
    )
    _stage(interrupted_job, tmpdir)
    interrupted_job._source_revision = SDXL_TURBO_COMMIT
    mm2_installer._write_install_marker(interrupted_job, status=InstallStatus.DOWNLOADING)
    mm2_session.mount(f"{_SDXL_TURBO_API}/revision/{SDXL_TURBO_COMMIT}", TestAdapter(b"", status=404))

    restored_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        event_bus=TestEventService(),
        session=mm2_session,
    )
    try:
        restored_installer._restore_incomplete_installs()
        [restored_job] = restored_installer.list_jobs()
        assert restored_job.status == InstallStatus.ERROR
        assert restored_job.error is not None and _VANISHED_REVISION_ERROR in restored_job.error
        assert not tmpdir.exists()
    finally:
        _claim_path(tmpdir).unlink(missing_ok=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_auto_install_retries_a_paused_install_and_names_the_model_when_it_fails(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An invocation that auto-installs its encoder resumes the install an earlier run left paused."""
    good_data = embedding_file.read_bytes()
    tmpdir: Path | None = None
    try:
        job, _, tmpdir = _install_with_failing_part(
            mm2_installer, mm2_session, monkeypatch, TestAdapter(b"server error", status=503), good_data
        )
        assert job.paused
        pending_callback = job._multifile_job
        assert pending_callback is not None
        mm2_installer._download_cache[pending_callback.id] = job
        retry = _CountingAdapter(TestAdapter(b"server error", status=503))
        mm2_session.mount(BAD_URL, retry)
        context = SimpleNamespace(
            models=SimpleNamespace(search_by_attrs=lambda **_kwargs: []),
            logger=MagicMock(),
            _services=SimpleNamespace(model_manager=SimpleNamespace(install=mm2_installer)),
        )

        # The invocation's resume is refused while the callback is pending; it must wait it out, then resume.
        callback_wait = _WaitObservingEvent()
        monkeypatch.setattr(mm2_installer, "_install_completed_event", callback_wait)
        results: list[object] = []

        def invoke() -> None:
            try:
                results.append(IPAdapterInvocation.get_clip_image_encoder(context, BAD_URL, "missing-encoder"))
            except Exception as error:
                results.append(error)

        invocation = threading.Thread(target=invoke)
        invocation.start()
        blocked_on_callback = callback_wait.waiting.wait(timeout=10)
        was_waiting = invocation.is_alive()
        if pending_callback.id in mm2_installer._download_cache:
            mm2_installer._download_cancelled_callback(pending_callback)
        invocation.join(timeout=15)
        mm2_installer._download_queue.join()

        assert blocked_on_callback
        assert was_waiting
        assert not invocation.is_alive()
        assert len(results) == 1
        assert isinstance(results[0], RuntimeError)
        assert "missing-encoder" in str(results[0])
        assert "'paused'" in str(results[0]) and "Model Manager" in str(results[0])

        assert len(retry.requests) == 1
        assert mm2_installer.list_jobs() == [job]
        assert (tmpdir / "good_part.safetensors").read_bytes() == good_data
    finally:
        if tmpdir is not None:
            _claim_path(tmpdir).unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)


class _HeldFirstRequestAdapter(BaseAdapter):
    """Serves `data`, holding the first request until released so the test can act while it is in flight."""

    def __init__(self, data: bytes) -> None:
        super().__init__()
        self._data = data
        self.entered = threading.Event()
        self.release = threading.Event()
        self.requests: list = []

    def send(self, request, **kwargs):
        self.requests.append(request)
        if len(self.requests) == 1:
            self.entered.set()
            assert self.release.wait(timeout=10)
        return TestAdapter(self._data, headers={"Content-Length": len(self._data)}).send(request, **kwargs)

    def close(self) -> None:
        pass


def test_auto_install_resumes_a_user_pause_once_its_download_callback_settles(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = embedding_file.read_bytes()
    held = _HeldFirstRequestAdapter(data)
    mm2_session.mount(BAD_URL, held)
    files = [RemoteModelFile(url=Url(BAD_URL), path=Path("encoder.safetensors"), size=len(data))]
    monkeypatch.setattr(mm2_installer, "_remote_files_from_source", lambda _source, revision=None: (files, None))
    monkeypatch.setattr("invokeai.app.services.model_install.model_install_default._JOB_WAIT_POLL_SECONDS", 30.0)

    job = mm2_installer.import_model(URLModelSource(url=Url(BAD_URL)))
    assert held.entered.wait(timeout=10)
    # The download worker still owns the job, so its callback has not run when the pause lands.
    mm2_installer.pause_job(job)
    assert job.paused
    with pytest.raises(InstallDownloadConflictError):
        mm2_installer.resume_job(job)

    callback_wait = _WaitObservingEvent()
    monkeypatch.setattr(mm2_installer, "_install_completed_event", callback_wait)
    context = SimpleNamespace(
        models=SimpleNamespace(search_by_attrs=lambda **_kwargs: [job.config_out] if job.complete else []),
        logger=MagicMock(),
        _services=SimpleNamespace(model_manager=SimpleNamespace(install=mm2_installer)),
    )
    results: list[object] = []

    def invoke() -> None:
        try:
            results.append(IPAdapterInvocation.get_clip_image_encoder(context, BAD_URL, "paused-encoder"))
        except Exception as error:
            results.append(error)

    invocation = threading.Thread(target=invoke)
    invocation.start()
    assert callback_wait.waiting.wait(timeout=10)
    assert invocation.is_alive()
    held.release.set()
    invocation.join(timeout=15)

    assert not invocation.is_alive()
    assert job.complete
    assert results == [job.config_out]
    assert len(held.requests) == 2


@pytest.mark.parametrize("caller", ["ip_adapter", "flux_redux"])
def test_auto_install_timeout_uses_model_specific_error(
    caller: str, mm2_installer: ModelInstallService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = URLModelSource(url=Url(BAD_URL))
    job = ModelInstallJob(
        id=6103,
        source=source,
        config_in=ModelRecordChanges(),
        local_path=tmp_path,
        status=InstallStatus.PAUSED,
    )
    _stage(job, tmp_path)
    monkeypatch.setattr(mm2_installer, "heuristic_import", lambda *_args, **_kwargs: job)
    monkeypatch.setattr(
        mm2_installer, "resume_and_wait_for_job", MagicMock(side_effect=TimeoutError("Timeout exceeded"))
    )
    context = SimpleNamespace(
        models=SimpleNamespace(search_by_attrs=lambda **_kwargs: []),
        logger=MagicMock(),
        _services=SimpleNamespace(model_manager=SimpleNamespace(install=mm2_installer)),
    )

    with pytest.raises(RuntimeError) as exc_info:
        if caller == "ip_adapter":
            IPAdapterInvocation.get_clip_image_encoder(context, BAD_URL, "missing-encoder")
        else:
            FluxReduxInvocation.model_construct()._get_siglip_model(context)

    assert "status is 'paused'" in str(exc_info.value)
    assert "Timeout exceeded" not in str(exc_info.value)


@pytest.mark.parametrize("resume_succeeds", [True, False], ids=["resume-completes", "resume-fails"])
def test_concurrent_auto_installs_share_one_resume_of_a_paused_install(
    mm2_installer: ModelInstallService,
    mm2_session,
    embedding_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    resume_succeeds: bool,
) -> None:
    """A second invocation that loses the race to resume the install waits for that resume's outcome."""
    flaky = _DropThenResumeAdapter(embedding_file.read_bytes(), cut=100)
    tmpdir: Path | None = None
    try:
        job, _, tmpdir = _install_with_failing_part(mm2_installer, mm2_session, monkeypatch, flaky, None)
        assert job.paused

        # Hold the first resumer inside its metadata fetch, when it owns the resume but the job is still PAUSED.
        files = mm2_installer._remote_files_from_source(job.source)
        fetching, release = threading.Event(), threading.Event()

        def blocking_remote_files(_source, revision=None):
            fetching.set()
            assert release.wait(timeout=10)
            if not resume_succeeds:
                raise RuntimeError("metadata service unavailable")
            return files

        monkeypatch.setattr(mm2_installer, "_remote_files_from_source", blocking_remote_files)
        context = SimpleNamespace(
            models=SimpleNamespace(search_by_attrs=lambda **_kwargs: [job.config_out] if job.complete else []),
            logger=MagicMock(),
            _services=SimpleNamespace(model_manager=SimpleNamespace(install=mm2_installer)),
        )
        results: dict[str, object] = {}

        def invoke(name: str) -> None:
            try:
                results[name] = IPAdapterInvocation.get_clip_image_encoder(context, BAD_URL, "shared-encoder")
            except Exception as e:
                results[name] = e

        first = threading.Thread(target=invoke, args=("first",))
        first.start()
        assert fetching.wait(timeout=10)
        # Only the second invocation can block on this fresh event while the first is held in the fetch.
        second_waiting = _WaitObservingEvent()
        monkeypatch.setattr(mm2_installer, "_install_completed_event", second_waiting)
        second = threading.Thread(target=invoke, args=("second",))
        second.start()
        assert second_waiting.waiting.wait(timeout=10)
        release.set()
        first.join(timeout=15)
        second.join(timeout=15)

        assert not first.is_alive() and not second.is_alive()
        if resume_succeeds:
            assert job.complete
            assert results == {"first": job.config_out, "second": job.config_out}
            assert len(flaky.requests) == 2
        else:
            # The failed resume leaves the job paused with nothing else to signal; the second caller must not sleep
            # through a whole poll before reporting it.
            assert job.paused
            assert str(results["first"]) == "metadata service unavailable"
            assert isinstance(results["second"], RuntimeError)
            assert "shared-encoder" in str(results["second"]) and "'paused'" in str(results["second"])
            assert len(flaky.requests) == 1
    finally:
        if tmpdir is not None:
            _claim_path(tmpdir).unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)


def _http_error(status: int) -> HTTPError:
    response = Response()
    response.status_code = status
    return HTTPError(f"HTTP {status}", response=response)


def _tls_error_from_connect(cause: Exception) -> SSLError:
    """The shape requests raises when the TLS handshake fails: urllib3's SSLError as a MaxRetryError's reason."""
    return SSLError(MaxRetryError(None, "https://example.com/model.safetensors", reason=Urllib3SSLError(cause)))


def _tls_error_from_stream() -> SSLError:
    """The shape requests raises when TLS drops while the body streams, with the ssl error as cause and context."""
    try:
        try:
            raise ssl.SSLEOFError(8, "EOF occurred in violation of protocol")
        except ssl.SSLEOFError as eof:
            raise Urllib3SSLError(eof) from eof
    except Urllib3SSLError as wrapped:
        try:
            raise SSLError(wrapped)
        except SSLError as raised:
            return raised


@pytest.mark.parametrize(
    ("excp", "expected_status"),
    [
        (_http_error(408), InstallStatus.PAUSED),
        (_http_error(429), InstallStatus.PAUSED),
        (_http_error(500), InstallStatus.PAUSED),
        (Timeout("read timed out"), InstallStatus.PAUSED),
        (_tls_error_from_stream(), InstallStatus.PAUSED),
        # The download queue's rename of a vanished `.downloading` sidecar.
        (
            FileNotFoundError(errno.ENOENT, "No such file", "/x/model.downloading", None, "/x/model"),
            InstallStatus.PAUSED,
        ),
        (_http_error(401), InstallStatus.ERROR),
        (_http_error(416), InstallStatus.ERROR),
        (HTTPError("no response attached"), InstallStatus.ERROR),
        (
            _tls_error_from_connect(ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED]")),
            InstallStatus.ERROR,
        ),
        (_tls_error_from_connect(CertificateError("hostname 'a' doesn't match 'b'")), InstallStatus.ERROR),
        (FileNotFoundError(errno.ENOENT, "No such file", "/x/model.downloading"), InstallStatus.ERROR),
        (FileNotFoundError(errno.ENOENT, "No such file", "/x/model", None, "/y/model"), InstallStatus.ERROR),
        (OSError("[Errno 17] File /x/model exists"), InstallStatus.ERROR),
        (ValueError("Cannot derive a safe filename"), InstallStatus.ERROR),
    ],
    ids=[
        "http-408",
        "http-429",
        "http-500",
        "timeout",
        "tls-dropped-mid-stream",
        "sidecar-rename-race",
        "http-401",
        "http-416",
        "http-error-without-response",
        "tls-certificate-verification",
        "tls-hostname-mismatch",
        "missing-sidecar-without-rename",
        "rename-of-non-sidecar",
        "file-exists",
        "unsafe-filename",
    ],
)
def test_download_error_pauses_only_transient_failures(
    mm2_installer: ModelInstallService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    excp: Exception,
    expected_status: InstallStatus,
) -> None:
    tmpdir = tmp_path / f"{TMPDIR_PREFIX}classify"
    tmpdir.mkdir()
    completed = tmpdir / "config.json"
    completed.write_text("{}")
    source = URLModelSource(url=Url("https://example.com/model.safetensors"))
    done_part = DownloadJob(source=Url("https://example.com/config.json"), dest=completed)
    done_part.status = DownloadJobStatus.COMPLETED
    failed_part = DownloadJob(source=source.url, dest=tmpdir / "model.safetensors")
    failed_part.status = DownloadJobStatus.ERROR
    download_job = MultiFileDownloadJob(id=4600, dest=tmpdir, download_parts={done_part, failed_part})
    install_job = ModelInstallJob(
        id=4600, source=source, config_in=ModelRecordChanges(), local_path=tmpdir, status=InstallStatus.DOWNLOADING
    )
    _stage(install_job, tmpdir)
    install_job._multifile_job = download_job
    install_job.download_parts = download_job.download_parts
    mm2_installer._download_cache[download_job.id] = install_job
    monkeypatch.setattr(mm2_installer._download_queue, "cancel_job", MagicMock())

    mm2_installer._download_error_callback(download_job, excp)

    assert install_job.status == expected_status
    assert tmpdir.exists() is (expected_status == InstallStatus.PAUSED)
    assert mm2_installer.wait_for_job(install_job, timeout=1) is install_job


@pytest.mark.parametrize(
    "model_params",
    [
        # SDXL, Lora
        {
            "repo_id": "InvokeAI-test/textual_inversion_tests::learned_embeds-steps-1000.safetensors",
            "name": "test_lora",
            "type": "embedding",
        },
        # SDXL, Lora - incorrect type
        {
            "repo_id": "InvokeAI-test/textual_inversion_tests::learned_embeds-steps-1000.safetensors",
            "name": "test_lora",
            "type": "lora",
        },
    ],
)
@pytest.mark.timeout(timeout=10, method="thread")
def test_heuristic_import_with_type(mm2_installer: ModelInstallServiceBase, model_params: Dict[str, str]):
    """Test whether or not type is respected on configs when passed to heuristic import."""
    assert "name" in model_params and "type" in model_params
    config1: Dict[str, Any] = {
        "name": f"{model_params['name']}_1",
        "type": model_params["type"],
        "hash": "placeholder1",
    }
    config2: Dict[str, Any] = {
        "name": f"{model_params['name']}_2",
        "type": ModelType(model_params["type"]),
        "hash": "placeholder2",
    }
    assert "repo_id" in model_params
    install_job1 = mm2_installer.heuristic_import(source=model_params["repo_id"], config=config1)
    mm2_installer.wait_for_job(install_job1, timeout=10)
    if model_params["type"] != "embedding":
        assert install_job1.errored
        assert install_job1.error_type == "InvalidModelConfigException"
        return
    assert install_job1.complete
    assert install_job1.config_out if model_params["type"] == "embedding" else not install_job1.config_out

    install_job2 = mm2_installer.heuristic_import(source=model_params["repo_id"], config=config2)
    mm2_installer.wait_for_job(install_job2, timeout=10)
    assert install_job2.complete
    assert install_job2.config_out if model_params["type"] == "embedding" else not install_job2.config_out


def test_multifile_download_layout_with_explicit_files(mm2_installer: ModelInstallServiceBase, tmp_path: Path) -> None:
    """Explicit file entries in a multi-subfolder source keep their repo-relative paths: the root
    pipeline index lands at the model root and transformer/config.json stays inside transformer/
    (naive relative_to() matching would flatten it to the root), while plain subfolder entries keep
    the pre-existing one-directory-per-subfolder layout."""
    from invokeai.backend.model_manager.metadata.metadata_base import RemoteModelFile

    remote_files = [
        RemoteModelFile(url="https://example.com/root_index", path=Path("MiniMax-H3/modular_model_index.json")),
        RemoteModelFile(url="https://example.com/transformer_config", path=Path("MiniMax-H3/transformer/config.json")),
        RemoteModelFile(url="https://example.com/vae_config", path=Path("MiniMax-H3/vae/config.json")),
        RemoteModelFile(
            url="https://example.com/vae_weights", path=Path("MiniMax-H3/vae/diffusion_pytorch_model.safetensors")
        ),
    ]
    job = mm2_installer._multifile_download(  # pyright: ignore[reportAttributeAccessIssue]
        remote_files=remote_files,
        dest=tmp_path,
        subfolders=[Path("modular_model_index.json"), Path("transformer/config.json"), Path("vae")],
        submit_job=False,
    )
    top = Path("MiniMax-H3_modular_model_index_config_vae")
    assert {part.dest.relative_to(tmp_path.resolve()) for part in job.download_parts} == {
        top / "modular_model_index.json",
        top / "transformer" / "config.json",
        top / "vae" / "config.json",
        top / "vae" / "diffusion_pytorch_model.safetensors",
    }


def test_restore_keeps_a_legacy_marker_whose_key_predates_key_validation(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
) -> None:
    """A marker written before install keys were checked can carry a key that is not a plain filename. It must
    still be restored: dropping it strands the partial download forever, because no job is created to clean up
    the tmpdir and startup cleanup keeps any tmpdir whose marker is readable and non-terminal.
    Containment does not depend on this - `install_path()` checks the key at the join and errors the job."""
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)

    tmpdirs: list[Path] = []
    try:
        for repo_id, config_in in [
            ("stabilityai/legacy-key", ModelRecordChanges.model_construct(key="../escaped")),
            ("stabilityai/ordinary", ModelRecordChanges()),
        ]:
            tmpdir = mm2_app_config.models_path / f"tmpinstall_legacy_{uuid.uuid4().hex}"
            tmpdir.mkdir(parents=True, exist_ok=True)
            tmpdirs.append(tmpdir)
            job = ModelInstallJob(
                id=99999,
                source=HFModelSource(repo_id=repo_id, variant=ModelRepoVariant.Default),
                config_in=config_in,
                local_path=tmpdir,
            )
            _stage(job, tmpdir)
            job.status = InstallStatus.PAUSED
            _write_v1_marker(job, InstallStatus.PAUSED)

        restored_installer = ModelInstallService(
            app_config=mm2_app_config,
            record_store=mm2_installer.record_store,
            download_queue=mm2_download_queue,
            session=mm2_session,
        )
        restored_installer._restore_incomplete_installs()

        restored = {str(job.source) for job in restored_installer.list_jobs()}
        assert restored == {"stabilityai/legacy-key", "stabilityai/ordinary"}
    finally:
        for tmpdir in tmpdirs:
            _claim_path(tmpdir).unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)


def test_startup_restores_staging_whose_claim_a_crashed_process_left_behind(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue: Any,
    mm2_session: Any,
) -> None:
    """A process killed mid-download never released its claim; startup must prove it stale, then resume the install."""
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)
    tmpdir = mm2_app_config.models_path / f"{TMPDIR_PREFIX}crashed-{uuid.uuid4().hex}"
    tmpdir.mkdir()
    (tmpdir / "weights.safetensors.downloading").write_bytes(b"partial download")
    source = URLModelSource(url=Url("https://example.com/crashed.safetensors"))
    job = ModelInstallJob(id=99996, source=source, config_in=ModelRecordChanges(), local_path=tmpdir)
    _stage(job, tmpdir)
    _write_v1_marker(job, InstallStatus.PAUSED)
    _claim_path(tmpdir).write_text("2147483647 1.0\n", encoding="ascii")

    restarted_installer = ModelInstallService(
        app_config=mm2_app_config,
        record_store=mm2_installer.record_store,
        download_queue=mm2_download_queue,
        session=mm2_session,
    )
    restarted_installer.start()
    try:
        assert restarted_installer._wait_for_restore_complete(timeout=10)
        [restored] = restarted_installer.get_job_by_source(source)
        assert restored.status == InstallStatus.PAUSED
        assert _claim_path(tmpdir).read_text(encoding="ascii").split()[0] == str(os.getpid())
    finally:
        restarted_installer.stop()
    assert (tmpdir / "weights.safetensors.downloading").read_bytes() == b"partial download"
    shutil.rmtree(tmpdir)


def test_restore_skips_an_unparseable_marker_without_abandoning_the_rest(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
) -> None:
    """A marker whose stored config no longer validates must skip that one marker, not raise out of the loop and
    leave every interrupted install after it unrestored."""
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)

    tmpdirs: list[Path] = []
    try:
        bad_tmpdir = mm2_app_config.models_path / f"tmpinstall_bad_{uuid.uuid4().hex}"
        bad_tmpdir.mkdir(parents=True, exist_ok=True)
        tmpdirs.append(bad_tmpdir)
        bad_payload = bad_tmpdir / "weights.safetensors.downloading"
        bad_payload.write_bytes(b"partial download")
        bad_marker = json.dumps(
            {
                "version": INSTALL_MARKER_VERSION,
                "source": "stabilityai/unparseable",
                "config_in": {"base": "not-a-real-base"},
                "status": InstallStatus.PAUSED.value,
            }
        )
        (bad_tmpdir / INSTALL_MARKER_FILENAME).write_text(bad_marker)

        good_tmpdir = mm2_app_config.models_path / f"tmpinstall_good_{uuid.uuid4().hex}"
        good_tmpdir.mkdir(parents=True, exist_ok=True)
        tmpdirs.append(good_tmpdir)
        job = ModelInstallJob(
            id=99998,
            source=HFModelSource(repo_id="stabilityai/ordinary", variant=ModelRepoVariant.Default),
            config_in=ModelRecordChanges(),
            local_path=good_tmpdir,
        )
        _stage(job, good_tmpdir)
        job.status = InstallStatus.PAUSED
        _write_v1_marker(job, InstallStatus.PAUSED)

        restored_installer = ModelInstallService(
            app_config=mm2_app_config,
            record_store=mm2_installer.record_store,
            download_queue=mm2_download_queue,
            session=mm2_session,
        )
        restored_installer._restore_incomplete_installs()

        assert [str(job.source) for job in restored_installer.list_jobs()] == ["stabilityai/ordinary"]
        assert not _claim_path(bad_tmpdir).exists(), "a skipped marker must not be claimed"
        assert (bad_tmpdir / INSTALL_MARKER_FILENAME).read_text() == bad_marker
        assert bad_payload.read_bytes() == b"partial download"
    finally:
        for tmpdir in tmpdirs:
            _claim_path(tmpdir).unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)


@pytest.mark.parametrize("invalid_status", ["not-a-valid-status", ["not-a-valid-status"]])
def test_restore_skips_a_marker_with_an_invalid_status_without_claiming_it_or_abandoning_the_rest(
    mm2_installer: ModelInstallServiceBase,
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue,
    mm2_session,
    invalid_status: str | list[str],
) -> None:
    assert isinstance(mm2_installer, ModelInstallService)
    assert mm2_installer._wait_for_restore_complete(timeout=10)

    bad_tmpdir = mm2_app_config.models_path / f"tmpinstall_bad_status_{uuid.uuid4().hex}"
    good_tmpdir = mm2_app_config.models_path / f"tmpinstall_good_{uuid.uuid4().hex}"
    bad_tmpdir.mkdir(parents=True, exist_ok=True)
    good_tmpdir.mkdir(parents=True, exist_ok=True)
    try:
        (bad_tmpdir / INSTALL_MARKER_FILENAME).write_text(
            json.dumps(
                {
                    "version": INSTALL_MARKER_VERSION,
                    "source": "stabilityai/invalid-status",
                    "config_in": {},
                    "status": invalid_status,
                }
            )
        )

        job = ModelInstallJob(
            id=99997,
            source=HFModelSource(repo_id="stabilityai/ordinary", variant=ModelRepoVariant.Default),
            config_in=ModelRecordChanges(),
            local_path=good_tmpdir,
        )
        _stage(job, good_tmpdir)
        job.status = InstallStatus.PAUSED
        _write_v1_marker(job, InstallStatus.PAUSED)

        restored_installer = ModelInstallService(
            app_config=mm2_app_config,
            record_store=mm2_installer.record_store,
            download_queue=mm2_download_queue,
            session=mm2_session,
        )
        restored_installer._restore_incomplete_installs()

        assert [str(job.source) for job in restored_installer.list_jobs()] == ["stabilityai/ordinary"]
        assert not _claim_path(bad_tmpdir).exists()
    finally:
        for tmpdir in (bad_tmpdir, good_tmpdir):
            _claim_path(tmpdir).unlink(missing_ok=True)
            shutil.rmtree(tmpdir, ignore_errors=True)


def test_installed_pipeline_components_resolve_inside_the_installed_model(
    mm2_installer: ModelInstallServiceBase, mm2_app_config: InvokeAIAppConfig
) -> None:
    """Pipelines are identified where they are staged (a `tmpinstall_*` folder for downloads) and
    then moved into the models dir; the stored record must lead loading to the moved components."""
    from invokeai.backend.model_manager.load.load_default import resolve_submodel_path
    from invokeai.backend.model_manager.taxonomy import SubModelType
    from tests.backend.model_manager.configs.test_sdnq_flux1_submodel_discovery import _make_flux1_pipeline

    staging = mm2_app_config.models_path / "tmpinstall_test" / "pipeline"
    _make_flux1_pipeline(staging, component_keys={"text_encoder": "clip_encoder"})

    record = mm2_installer.record_store.get_model(mm2_installer.install_path(staging))
    # Stored relative to the model, so nothing in the record points back at the staging folder.
    assert record.submodels is not None
    assert record.submodels[SubModelType.TextEncoder].path_or_prefix == "clip_encoder"

    # The loader makes `path` absolute against the models dir before resolving components.
    record.path = (mm2_app_config.models_path / record.path).resolve().as_posix()
    text_encoder = resolve_submodel_path(record, SubModelType.TextEncoder, Path(record.path) / "text_encoder")
    assert text_encoder.parent == Path(record.path)
    assert (text_encoder / "config.json").is_file()


@pytest.mark.parametrize("strict", [False, True])
def test_a_cache_entry_removed_between_opening_and_reading_its_scan_is_never_a_hit(
    mm2_installer: ModelInstallService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, strict: bool
) -> None:
    """On POSIX a directory iterator opened before a publisher renamed the directory away and removed it yields
    nothing and raises nothing: the empty scan must not make the vanished entry look finished."""
    cache_dir = tmp_path / "cache" / "source"
    repo = _seed_repo_with_vae(cache_dir)
    real_scandir = os.scandir
    done: list[bool] = []

    def _scandir(path: Any = ".") -> Any:
        children = real_scandir(path)
        if isinstance(path, (str, os.PathLike)) and Path(os.fspath(path)) == repo and not done:
            done.append(True)
            aside = tmp_path / "cache" / ".staging" / "stale-0"
            aside.parent.mkdir(parents=True)
            try:
                os.rename(repo, aside)
            except PermissionError:
                children.close()
                pytest.skip("the operating system refuses to rename a directory that is open, so there is no race")
            shutil.rmtree(aside)
        return children

    monkeypatch.setattr(os, "scandir", _scandir)

    assert mm2_installer._completed_cache_entry(cache_dir, fail_on_unreadable=strict) is None
    assert done


def test_a_scan_that_fails_in_a_tree_replaced_by_a_publisher_is_a_miss_even_when_strict(
    mm2_installer: ModelInstallService, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The unfinished repo is set aside and a finished one of the same name published while a scan walks it: the scan's
    pending subdirectory is gone in the new tree, the name still exists, and that is no fault of the entry."""
    cache_dir = tmp_path / "cache" / "source"
    repo = _seed_repo_with_vae(cache_dir)
    (repo / "vae" / "weights.safetensors.downloading").unlink(missing_ok=True)
    real_scandir = os.scandir
    done: list[bool] = []

    def _scandir(path: Any = ".") -> Any:
        if isinstance(path, (str, os.PathLike)) and Path(os.fspath(path)) == repo / "vae" and not done:
            done.append(True)
            shutil.move(repo, tmp_path / "aside")
            repo.mkdir()
            (repo / "model_index.json").write_bytes(b"done")
            raise FileNotFoundError(errno.ENOENT, "No such file or directory", os.fspath(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", _scandir)

    assert mm2_installer._completed_cache_entry(cache_dir, fail_on_unreadable=True) is None
    assert done
    assert mm2_installer._completed_cache_entry(cache_dir) == repo


def _swap_staging_for_link(cache_dir: Path, staging_name: str, tmp_path: Path) -> tuple[Path, Path]:
    """Replace `.staging` by a link to a directory that holds a `dl-<same name>` of its own. The real one is moved
    aside (its lock file moves with it). Returns the external directory and the moved lock file."""
    root = cache_dir.parent / ".staging"
    moved = tmp_path / "real-staging"
    os.rename(root, moved)
    external = tmp_path / "external"
    (external / staging_name).mkdir(parents=True)
    (external / staging_name / "keep.txt").write_bytes(b"keep")
    (external / f"{staging_name}.lock").write_bytes(b"keep")
    root.symlink_to(external, target_is_directory=True)
    return external, moved / f"{staging_name}.lock"


def _snapshot(directory: Path) -> dict[str, Optional[bytes]]:
    return {str(p.relative_to(directory)): p.read_bytes() if p.is_file() else None for p in directory.rglob("*")}


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to rename `.staging` while a lock file in it is open")
@pytest.mark.parametrize("swapped_during", ["a failing download", "publication"])
def test_a_staging_directory_swapped_for_a_link_never_deletes_what_the_link_leads_to(
    mm2_installer: ModelInstallService,
    mm2_session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    swapped_during: str,
) -> None:
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"], ["asset.bin"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    staging_name = f"dl-{'e' * 32}"
    monkeypatch.setattr(model_install_default, "_new_staging_name", lambda: staging_name)
    swapped: list[tuple[Path, Path]] = []

    def _swap() -> None:
        swapped.append(_swap_staging_for_link(cache_dir, staging_name, tmp_path))

    if swapped_during == "a failing download":

        def _metadata(*args: Any, **kwargs: Any) -> Any:
            _swap()
            raise RuntimeError("metadata unavailable")

        monkeypatch.setattr(mm2_installer, "_remote_files_from_source", _metadata)
        expected: tuple[type[Exception], str] = (RuntimeError, "metadata unavailable")
    else:
        real_publish = mm2_installer._publish_cache_entry

        def _publish(*args: Any, **kwargs: Any) -> Path:
            _swap()
            (swapped[0][0] / staging_name / "asset.bin").write_bytes(b"decoy")  # what the swapped path then shows
            return real_publish(*args, **kwargs)

        monkeypatch.setattr(mm2_installer, "_publish_cache_entry", _publish)
        expected = (ValueError, "symlink or junction")

    with pytest.raises(expected[0], match=expected[1]) as raised:
        mm2_installer.download_and_cache_model(url)

    external, lock_file = swapped[0]
    assert (external / staging_name / "keep.txt").read_bytes() == b"keep"
    assert (external / f"{staging_name}.lock").read_bytes() == b"keep"
    assert sorted(p.name for p in external.iterdir()) == [staging_name, f"{staging_name}.lock"]
    # `raised` keeps the failed call's frames alive: a freed frame would let filelock's `__del__` release the lock.
    assert raised.value is not None
    with FileLock(lock_file).acquire(timeout=0):  # the call let go of its own lock
        pass


def _before_publication(mm2_installer: ModelInstallService, monkeypatch: pytest.MonkeyPatch, action: Any) -> None:
    """Run `action` once the download has finished, right before the publication lock is taken."""
    real = mm2_installer._holding_cache_file_lock

    def _hold(*args: Any, **kwargs: Any) -> Any:
        action()
        return real(*args, **kwargs)

    monkeypatch.setattr(mm2_installer, "_holding_cache_file_lock", _hold)


def _external_tree(tmp_path: Path) -> Path:
    external = tmp_path / "external"
    (external / "sub").mkdir(parents=True)
    (external / "asset.bin").write_bytes(b"external")
    (external / "sub" / "notes.txt").write_bytes(b"keep")
    return external


@pytest.mark.parametrize("replacement", ["symlink", "junction", "directory"])
def test_a_staging_child_replaced_after_the_download_is_never_published(
    mm2_installer: ModelInstallService,
    mm2_session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: str,
) -> None:
    """Only `dl-<uuid>` is replaced (by a link, or by a real directory with an `asset.bin` of its own); `.staging`
    stays what it was. Publishing must not rename that file into the cache and return its bytes."""
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"first", b"second"], ["asset.bin", "asset.bin"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    names = iter([f"dl-{'f' * 32}", f"dl-{'0' * 32}"])
    monkeypatch.setattr(model_install_default, "_new_staging_name", lambda: next(names))
    staging = _staging_root(cache_dir) / f"dl-{'f' * 32}"
    external = _external_tree(tmp_path)

    def _swap() -> None:
        os.rename(staging, tmp_path / "aside")
        if replacement == "directory":
            shutil.copytree(external, staging)
        else:
            _make_dir_link(staging, external, replacement)

    _before_publication(mm2_installer, monkeypatch, _swap)
    before = _snapshot(external)

    with pytest.raises(ValueError, match="replaced") as raised:
        mm2_installer.download_and_cache_model(url)

    assert _snapshot(external) == before
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []
    assert (tmp_path / "aside" / "asset.bin").read_bytes() == b"first"  # nothing was renamed out of the real one
    # `raised` keeps the failed call's frames alive: a freed frame would let filelock's `__del__` release the lock.
    assert raised.value is not None
    with mm2_installer._cache_file_lock(cache_dir).acquire(timeout=0):
        pass
    with FileLock(staging.with_name(f"{staging.name}.lock")).acquire(timeout=0):
        pass

    monkeypatch.undo()
    monkeypatch.setattr(model_install_default, "_new_staging_name", lambda: f"dl-{'1' * 32}")
    entry = mm2_installer.download_and_cache_model(url)
    assert entry.read_bytes() == b"second"


@pytest.mark.parametrize("kind", ["symlink", "junction", "file symlink"])
def test_a_download_replaced_by_a_link_is_never_published(
    mm2_installer: ModelInstallService, mm2_session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The top-level download inside the staging directory is swapped for a link to finished external data: the lookup
    would serve such a link, but publishing renames it, which would put a link to external data in the cache."""
    url = "https://example.test/asset.bin"
    mm2_session.mount(url, _NumberedPayloadAdapter([b"payload"], ["asset.bin"]))
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    names = iter([f"dl-{'f' * 32}", f"dl-{'0' * 32}"])
    monkeypatch.setattr(model_install_default, "_new_staging_name", lambda: next(names))
    downloaded = _staging_root(cache_dir) / f"dl-{'f' * 32}" / "asset.bin"
    external = _external_tree(tmp_path)

    def _swap() -> None:
        downloaded.unlink()
        if kind == "file symlink":
            try:
                downloaded.symlink_to(external / "asset.bin")
            except OSError:
                pytest.skip("cannot create symlinks here")
        else:
            _make_dir_link(downloaded, external, kind)

    _before_publication(mm2_installer, monkeypatch, _swap)
    before = _snapshot(external)

    with pytest.raises(ValueError, match="cannot be cached: it is a symlink or junction"):
        mm2_installer.download_and_cache_model(url)

    assert _snapshot(external) == before
    assert not cache_dir.exists() or list(cache_dir.iterdir()) == []


@pytest.mark.parametrize("kind", ["symlink", "junction"])
def test_a_linked_repo_directory_is_served_only_when_what_it_leads_to_is_finished(
    mm2_installer: ModelInstallService, mm2_session, tmp_path: Path, kind: str
) -> None:
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"], ["asset.bin"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    cache_dir.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "vae").mkdir(parents=True)
    (elsewhere / "vae" / "model.safetensors").write_bytes(b"ok")
    _make_dir_link(cache_dir / "repo", elsewhere, kind)

    assert mm2_installer.download_and_cache_model(url) == cache_dir / "repo"

    (elsewhere / "weights.downloading").write_bytes(b"partial")
    before = _snapshot(elsewhere)
    assert mm2_installer._completed_cache_entry(cache_dir) is None
    with pytest.raises(OSError, match="link") as raised:
        mm2_installer.download_and_cache_model(url)

    assert str(cache_dir / "repo") in str(raised.value)
    assert adapter.gets == 0
    assert _snapshot(elsewhere) == before
    assert [p.name for p in cache_dir.iterdir()] == ["repo"]
    assert not (cache_dir.parent / ".staging").exists()

    # A link to a file named like an unfinished one is not a finished download either.
    _remove_dir_link(cache_dir / "repo")
    _make_file_link(cache_dir / "model.safetensors", elsewhere / "model.safetensors.downloading")
    assert mm2_installer._completed_cache_entry(cache_dir) is None
    with pytest.raises(OSError, match="link"):
        mm2_installer.download_and_cache_model(url)
    assert adapter.gets == 0


def _make_file_link(link: Path, target: Path) -> None:
    target.write_bytes(b"partial")
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("cannot create symlinks here")


@pytest.mark.skipif(os.name == "nt", reason="needs POSIX directory permissions")
def test_a_source_directory_that_can_be_listed_but_not_searched_fails_the_call_before_downloading(
    mm2_installer: ModelInstallService, mm2_session
) -> None:
    """With read but no search permission, inspecting an entry fails with EACCES: that is no proof the entry is gone."""
    if os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    url = "https://example.test/asset.bin"
    adapter = _NumberedPayloadAdapter([b"payload"], ["asset.bin"])
    mm2_session.mount(url, adapter)
    cache_dir = ModelInstallService._download_cache_path(url, mm2_installer.app_config)
    (cache_dir / "repo").mkdir(parents=True)
    cache_dir.chmod(0o444)
    try:
        with pytest.raises(OSError, match="Cannot tell whether") as raised:
            mm2_installer.download_and_cache_model(url)
    finally:
        cache_dir.chmod(0o755)

    assert raised.value.errno == errno.EACCES
    assert adapter.gets == 0
