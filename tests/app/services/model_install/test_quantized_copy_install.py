"""Quantized-copy worker lifecycle on real records and filesystem paths."""

import errno
import gc
import json
import logging
import mmap
import multiprocessing
import os
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.services.model_install import install_staging_ledger, model_install_default
from invokeai.app.services.model_install.install_staging_ledger import (
    INSTALL_ACTIVE_SENTINEL,
    INSTALL_RECOVERY_SENTINEL,
    InstallStaging,
    InstallStagingLedger,
)
from invokeai.app.services.model_install.model_install_common import (
    InstallDownloadConflictError,
    InstallStatus,
    InvalidModelConfigException,
    LocalModelSource,
    ModelInstallJob,
)
from invokeai.app.services.model_operations import ModelOperationConflictError
from invokeai.app.services.model_records import DuplicateModelException
from invokeai.app.services.model_records.model_records_base import ModelRecordChanges
from invokeai.backend.ltx2.checkpoint_layout import ROLE_TRANSFORMER, TRANSFORMER_PREFIX
from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_LTX2_Config,
    Main_Checkpoint_ZImage_Config,
    Main_Diffusers_LTX2_Config,
)
from invokeai.backend.model_manager.load import quantized_copy
from invokeai.backend.model_manager.taxonomy import LTX2VariantType, ModelSourceType, ZImageVariantType


def _write_owned_quantized_staging_marker(
    path: Path, job_id: int, checkpoint_name: str = "checkpoint.safetensors"
) -> None:
    with (path / ".invokeai_quantized_copy_owner").open("xb") as marker:
        marker.write(f"invokeai-quantized-copy-staging-v1\n{job_id}\n{checkpoint_name}\n".encode("ascii"))


def _hold_quantized_copy_scratch_claim(
    models_root_text: str, job_id: int, suffix: str, ready, release, *, interrupt_claim_cleanup: bool = False
) -> None:
    models_root = Path(models_root_text)
    scratch_root = models_root / ".convert_tmp"
    scratch_root.mkdir(parents=True, exist_ok=True)
    ledger = InstallStagingLedger(models_root, logging.getLogger("test-quantized-copy-recovery"))
    claim_path = scratch_root.with_name(f".{scratch_root.name}{INSTALL_ACTIVE_SENTINEL}")
    real_unlink = Path.unlink

    def refuse_temp_claim_unlink(path: Path, *args, **kwargs) -> None:
        if (
            path.name.startswith(f".{claim_path.name}.")
            and path.suffix == ".tmp"
            and path.exists()
            and path.samefile(claim_path)
        ):
            raise PermissionError("Cannot unlink the published claim's temporary alias")
        real_unlink(path, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch, model_install_default._quantized_copy_scratch_lock(scratch_root):
        if interrupt_claim_cleanup:
            patch.setattr(Path, "unlink", refuse_temp_claim_unlink)
        with ledger.claim_locked_conversion_scratch(scratch_root):
            staging_path = scratch_root / f"quantized_copy_{job_id}_{suffix}"
            staging_path.mkdir()
            _write_owned_quantized_staging_marker(staging_path, job_id)
            (staging_path / "checkpoint.safetensors").write_bytes(b"partial checkpoint")
            ready.set()
            release.wait(timeout=120)


def _source_record(
    path: Path, key: str = "copy-source", name: str = "Source checkpoint"
) -> Main_Checkpoint_ZImage_Config:
    return Main_Checkpoint_ZImage_Config(
        key=key,
        name=name,
        path=str(path),
        hash=f"hash-{key}",
        file_size=path.stat().st_size,
        source=str(path),
        source_type=ModelSourceType.Path,
        variant=ZImageVariantType.Turbo,
        default_settings=MainModelDefaultSettings(weight_storage="fp8"),
    )


def _ltx_transformer_tensors() -> dict[str, torch.Tensor]:
    return {
        f"{TRANSFORMER_PREFIX}av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1.weight": torch.zeros(2, 2),
        f"{TRANSFORMER_PREFIX}transformer_blocks.0.ff.net.0.proj.weight": torch.zeros(2, 2),
        f"{TRANSFORMER_PREFIX}transformer_blocks.0.audio_ff.net.2.bias": torch.zeros(2),
        f"{TRANSFORMER_PREFIX}transformer_blocks.0.attn1.to_q.weight": torch.zeros(2, 2),
        f"{TRANSFORMER_PREFIX}keyframes_abs_pos_embedding": torch.zeros(1, 2),
    }


def _ltx_checkpoint_record(path: Path, key: str = "ltx-checkpoint-source") -> Main_Checkpoint_LTX2_Config:
    return Main_Checkpoint_LTX2_Config(
        key=key,
        name="LTX-2.5 Distilled Transformer",
        path=str(path),
        hash=f"hash-{key}",
        file_size=path.stat().st_size,
        source=str(path),
        source_type=ModelSourceType.Path,
        variant=LTX2VariantType.Distilled,
        generation="2.5",
        default_settings=MainModelDefaultSettings(weight_storage="default"),
    )


def _ltx_folder_record(models_path: Path, key: str = "ltx-folder-source") -> tuple[Main_Diffusers_LTX2_Config, Path]:
    folder = models_path / key
    folder.mkdir()
    transformer_name = "ltx-2.5-22b-distilled_diffusion_model_bf16.safetensors"
    save_file(_ltx_transformer_tensors(), folder / transformer_name)
    save_file({"vae.placeholder": torch.zeros(1)}, folder / "video_vae.safetensors")
    record = Main_Diffusers_LTX2_Config(
        key=key,
        name="LTX-2.5 Distilled Full Folder",
        path=key,
        hash=f"hash-{key}",
        file_size=sum(path.stat().st_size for path in folder.iterdir()),
        source=str(folder),
        source_type=ModelSourceType.Path,
        variant=LTX2VariantType.Distilled,
        generation="2.5",
        components={ROLE_TRANSFORMER: transformer_name, "video_vae": "video_vae.safetensors"},
        components_only=False,
        default_settings=MainModelDefaultSettings(weight_storage="default"),
    )
    return record, folder


@pytest.fixture
def installed_source(mm2_installer, tmp_path: Path):
    path = tmp_path / "source.safetensors"
    path.write_bytes(b"original checkpoint bytes")
    record = _source_record(path)
    mm2_installer.record_store.add_model(record)
    return record, path


def _install_fake_backend(monkeypatch: pytest.MonkeyPatch, installer, *, write=None, verify=None) -> list[torch.device]:
    execution_devices: list[torch.device] = []

    def fake_options(_config, _path, *, execution_device: torch.device, wait_for_model_lock: bool = True):
        execution_devices.append(execution_device)
        return {"fp8_invokeai": None, "int8": None, "nvfp4": None}

    monkeypatch.setattr(quantized_copy, "quantized_copy_options", fake_options)

    def default_write(_config, _source, destination, storage, *, check_cancelled, report_progress, **_kwargs):
        check_cancelled()
        report_progress(0.5)
        (Path(destination)).write_bytes(f"quantized {storage}".encode())
        report_progress(1)
        if write is not None:
            write()

    def default_verify(_config, staged_path, storage, *, probed_config=None, **_kwargs):
        assert Path(staged_path).read_bytes() == f"quantized {storage}".encode()
        assert probed_config is not None
        assert Path(probed_config.path).resolve() == Path(staged_path).resolve()
        if verify is not None:
            verify()

    monkeypatch.setattr(quantized_copy, "write_quantized_copy", default_write)
    monkeypatch.setattr(quantized_copy, "verify_quantized_copy", default_verify)
    installer._model_load = SimpleNamespace(ram_cache=SimpleNamespace(execution_device=torch.device("cpu")))

    def probe(model_path: Path, config: ModelRecordChanges, **_kwargs: object) -> Main_Checkpoint_ZImage_Config:
        return Main_Checkpoint_ZImage_Config(
            key=config.key or "copy-output-key",
            name=config.name,
            path=str(model_path),
            hash="copy-output-hash",
            file_size=model_path.stat().st_size,
            source=config.source or str(model_path),
            source_type=config.source_type or ModelSourceType.Path,
            description=config.description,
            source_url=config.source_url,
            source_urls=config.source_urls or [],
            variant=config.variant or ZImageVariantType.Turbo,
            trigger_phrases=config.trigger_phrases,
            default_settings=config.default_settings,
        )

    installer._probe = probe
    return execution_devices


def test_quantized_copy_uses_install_worker_and_keeps_source_settings(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    execution_devices = _install_fake_backend(monkeypatch, mm2_installer)
    options = mm2_installer.quantized_copy_options(source.key)
    assert options == {"fp8_invokeai": None, "int8": None, "nvfp4": None}

    job = mm2_installer.save_quantized_copy(source.key, "Source checkpoint FP8", "fp8_invokeai")
    assert job.operation == "quantized_copy"
    assert job.stage == "waiting"
    assert job.progress == 0
    assert job.source_model_key == source.key
    assert job.quantized_copy_weight_storage == "fp8_invokeai"

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.COMPLETED
    assert job.config_out is not None
    assert job.config_out.name == "Source checkpoint FP8"
    assert job.config_out.variant == source.variant
    assert job.config_out.default_settings is not None
    assert job.config_out.default_settings.weight_storage == "default"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert source_path.read_bytes() == b"original checkpoint bytes"
    copied_path = mm2_app_config.models_path / job.config_out.path
    assert copied_path.read_bytes() == b"quantized fp8_invokeai"
    assert job.stage == "registering"
    assert job.progress == 1
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []
    assert execution_devices == [torch.device("cpu"), torch.device("cpu")]


@pytest.mark.parametrize("source_alias", ["absolute", "relative", "symlink"])
def test_legacy_local_retry_cannot_move_a_registered_copy_source(
    source_alias: str,
    mm2_installer,
    installed_source,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    if source_alias == "relative":
        monkeypatch.chdir(source_path.parent)
        retry_path = Path(source_path.name)
    elif source_alias == "symlink":
        retry_path = tmp_path / "retry-alias.safetensors"
        try:
            retry_path.symlink_to(source_path)
        except (OSError, NotImplementedError):
            pytest.skip("This platform cannot create a symlink for the registered-source alias test.")
    else:
        retry_path = source_path

    retry = mm2_installer.import_model(LocalModelSource(path=retry_path), ModelRecordChanges(name="Legacy Retry"))
    mm2_installer.wait_for_installs(timeout=5)

    assert retry.status is InstallStatus.ERROR
    assert "registered" in (retry.error or "").lower()
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1


def test_legacy_local_retry_cannot_move_registered_source_through_symlink_dotdot(
    mm2_installer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered_dir = tmp_path / "registered"
    redirected_child = registered_dir / "child"
    redirected_child.mkdir(parents=True)
    source_path = registered_dir / "checkpoint.safetensors"
    source_path.write_bytes(b"original checkpoint bytes")
    source = _source_record(source_path)
    mm2_installer.record_store.add_model(source)
    _install_fake_backend(monkeypatch, mm2_installer)

    alias = tmp_path / "redirected-child"
    try:
        alias.symlink_to(redirected_child, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("This platform cannot create the directory symlink needed for the symlink/.. alias.")
    retry_path = alias / ".." / source_path.name
    try:
        if not retry_path.samefile(source_path):
            pytest.skip("This platform does not resolve the symlink/.. path to the registered source.")
    except OSError:
        pytest.skip("This platform cannot resolve the symlink/.. alias to the registered source.")

    retry = mm2_installer.import_model(
        LocalModelSource(path=retry_path), ModelRecordChanges(name="Symlink Dotdot Retry")
    )
    mm2_installer.wait_for_installs(timeout=5)

    assert retry.status is InstallStatus.ERROR
    assert "registered" in (retry.error or "").lower()
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1


def test_legacy_local_retry_cannot_move_symlink_entry_from_registered_directory(
    mm2_installer,
    mm2_app_config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, registered_dir = _ltx_folder_record(mm2_app_config.models_path, key="registered-folder-source")
    mm2_installer.record_store.add_model(source)
    target_path = tmp_path / "external-checkpoint.safetensors"
    target_path.write_bytes(b"external checkpoint bytes")
    retry_path = registered_dir / "external-checkpoint.safetensors"
    try:
        retry_path.symlink_to(target_path)
    except (OSError, NotImplementedError):
        pytest.skip("This platform cannot create a file symlink in a registered directory.")
    _install_fake_backend(monkeypatch, mm2_installer)

    retry = mm2_installer.import_model(
        LocalModelSource(path=retry_path), ModelRecordChanges(name="Folder Symlink Retry")
    )
    mm2_installer.wait_for_installs(timeout=5)

    assert retry.status is InstallStatus.ERROR
    assert "registered" in (retry.error or "").lower()
    assert retry_path.is_symlink()
    assert target_path.read_bytes() == b"external checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1


def test_legacy_local_retry_cannot_move_symlink_entry_through_directory_alias(
    mm2_installer,
    mm2_app_config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, registered_dir = _ltx_folder_record(mm2_app_config.models_path, key="aliased-registered-folder-source")
    mm2_installer.record_store.add_model(source)
    target_path = tmp_path / "external-aliased-checkpoint.safetensors"
    target_path.write_bytes(b"external checkpoint bytes")
    entry_name = "external-aliased-checkpoint.safetensors"
    registered_entry = registered_dir / entry_name
    directory_alias = tmp_path / "registered-directory-alias"
    try:
        registered_entry.symlink_to(target_path)
        directory_alias.symlink_to(registered_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("This platform cannot create the directory symlink needed for the aliased entry test.")
    retry_path = directory_alias / entry_name
    _install_fake_backend(monkeypatch, mm2_installer)

    retry = mm2_installer.import_model(
        LocalModelSource(path=retry_path), ModelRecordChanges(name="Aliased Folder Symlink Retry")
    )
    mm2_installer.wait_for_installs(timeout=5)

    assert retry.status is InstallStatus.ERROR
    assert "registered" in (retry.error or "").lower()
    assert registered_entry.is_symlink()
    assert target_path.read_bytes() == b"external checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1


def test_legacy_local_retry_cannot_move_file_through_an_alias_of_registered_directory(
    mm2_installer,
    mm2_app_config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, registered_dir = _ltx_folder_record(mm2_app_config.models_path, key="aliased-directory-source")
    mm2_installer.record_store.add_model(source)
    registered_file = registered_dir / source.components[ROLE_TRANSFORMER]
    directory_alias = tmp_path / "bind-mount-spelling"
    try:
        directory_alias.symlink_to(registered_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("This platform cannot create the directory alias needed for the ownership test.")
    retry_path = directory_alias / registered_file.name

    real_resolve = Path.resolve

    def preserve_alias_spelling(path: Path, strict: bool = False) -> Path:
        if path == directory_alias or path.is_relative_to(directory_alias):
            return path
        return real_resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", preserve_alias_spelling)
    _install_fake_backend(monkeypatch, mm2_installer)

    retry = mm2_installer.import_model(
        LocalModelSource(path=retry_path), ModelRecordChanges(name="Aliased Directory Retry")
    )
    mm2_installer.wait_for_installs(timeout=5)

    assert retry.status is InstallStatus.ERROR
    assert "registered" in (retry.error or "").lower()
    assert registered_file.is_file()
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1


def test_legacy_local_retry_cannot_move_alias_directory_containing_registered_file(
    mm2_installer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered_dir = tmp_path / "library-directory"
    registered_dir.mkdir()
    registered_file = registered_dir / "checkpoint.safetensors"
    registered_file.write_bytes(b"registered checkpoint bytes")
    source = _source_record(registered_file, key="registered-file-under-alias")
    mm2_installer.record_store.add_model(source)
    directory_alias = tmp_path / "import-directory-spelling"
    try:
        directory_alias.symlink_to(registered_dir, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("This platform cannot create the directory alias needed for the ownership test.")

    real_resolve = Path.resolve

    def preserve_alias_spelling(path: Path, strict: bool = False) -> Path:
        if path == directory_alias or path.is_relative_to(directory_alias):
            return path
        return real_resolve(path, strict=strict)

    monkeypatch.setattr(Path, "resolve", preserve_alias_spelling)
    _install_fake_backend(monkeypatch, mm2_installer)

    retry = mm2_installer.import_model(
        LocalModelSource(path=directory_alias), ModelRecordChanges(name="Aliased Directory With Registered File")
    )
    mm2_installer.wait_for_installs(timeout=5)

    assert retry.status is InstallStatus.ERROR
    assert "registered" in (retry.error or "").lower()
    assert registered_file.read_bytes() == b"registered checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1


def test_legacy_local_import_allows_unregistered_sibling_reached_through_dotdot(
    mm2_installer,
    mm2_app_config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered, registered_dir = _ltx_folder_record(mm2_app_config.models_path, key="registered-dotdot-parent")
    mm2_installer.record_store.add_model(registered)
    source_path = mm2_app_config.models_path / "unregistered-sibling.safetensors"
    source_path.write_bytes(b"unregistered sibling checkpoint")
    retry_path = registered_dir / ".." / source_path.name
    _install_fake_backend(monkeypatch, mm2_installer)

    retry = mm2_installer.import_model(
        LocalModelSource(path=retry_path), ModelRecordChanges(name="Allowed Dotdot Sibling")
    )
    mm2_installer.wait_for_installs(timeout=5)

    assert retry.status is InstallStatus.COMPLETED
    assert retry.config_out is not None
    assert not source_path.exists()
    published_path = mm2_app_config.models_path / retry.config_out.path
    assert published_path.read_bytes() == b"unregistered sibling checkpoint"
    assert mm2_installer.record_store.get_model(registered.key) == registered


def test_legacy_local_import_still_moves_an_unregistered_source(
    mm2_installer,
    mm2_app_config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "unregistered-checkpoint.safetensors"
    source_path.write_bytes(b"new local checkpoint bytes")
    _install_fake_backend(monkeypatch, mm2_installer)

    job = mm2_installer.import_model(
        LocalModelSource(path=source_path), ModelRecordChanges(name="Allowed Local Import")
    )
    mm2_installer.wait_for_installs(timeout=5)

    assert job.status is InstallStatus.COMPLETED
    assert job.config_out is not None
    assert not source_path.exists()
    published_path = mm2_app_config.models_path / job.config_out.path
    assert published_path.read_bytes() == b"new local checkpoint bytes"
    assert mm2_installer.record_store.get_model(job.config_out.key) == job.config_out


def test_quantized_copy_cleanup_failure_does_not_turn_registered_success_into_error(
    mm2_installer,
    installed_source,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    real_rmdir = Path.rmdir
    terminal_events: list[str] = []
    failed_cleanup: list[Path] = []

    class EventBus:
        def __getattr__(self, name: str):
            if name.startswith("emit_model_install_"):
                if name in {"emit_model_install_complete", "emit_model_install_error"}:
                    return lambda _job: terminal_events.append(name)
                return lambda _job: None
            raise AttributeError(name)

    def fail_staging_rmdir(path: Path) -> None:
        if path.name.startswith("quantized_copy_") and path.parent.name == ".convert_tmp":
            failed_cleanup.append(path)
            raise OSError("simulated quantized-copy staging cleanup failure")
        real_rmdir(path)

    monkeypatch.setattr(Path, "rmdir", fail_staging_rmdir)
    mm2_installer._event_bus = EventBus()
    job = mm2_installer.save_quantized_copy(source.key, "Registered before cleanup", "int8")
    mm2_installer.wait_for_installs(timeout=5)

    assert job.status is InstallStatus.COMPLETED
    assert len(failed_cleanup) == 1
    assert job.config_out is not None
    assert mm2_installer.record_store.get_model(job.config_out.key) == job.config_out
    assert mm2_installer.record_store.get_model(source.key) == source
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert terminal_events == ["emit_model_install_complete"]
    (staging,) = failed_cleanup
    assert (staging / ".invokeai_quantized_copy_owner").exists()
    monkeypatch.setattr(Path, "rmdir", real_rmdir)
    mm2_installer._recover_abandoned_quantized_copy_staging()
    assert not staging.exists()


def test_quantized_copy_destination_claim_release_failure_preserves_registered_success(
    mm2_installer,
    installed_source,
    mm2_app_config,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    real_drop_claim = install_staging_ledger._drop_claim
    models_root = mm2_app_config.models_path.resolve()
    real_probe = mm2_installer._probe
    probed_keys: list[str] = []
    failed_roots: list[Path] = []
    terminal_events: list[str] = []

    def record_probe(model_path: Path, config: ModelRecordChanges, **kwargs: object):
        info = real_probe(model_path, config, **kwargs)
        probed_keys.append(info.key)
        return info

    def drop_claim_with_destination_error(root: Path) -> None:
        if probed_keys and Path(root) == models_root / probed_keys[0]:
            failed_roots.append(Path(root))
            raise PermissionError("simulated destination active claim unlink failure")
        real_drop_claim(root)

    class EventBus:
        def __getattr__(self, name: str):
            if name.startswith("emit_model_install_"):
                if name in {"emit_model_install_complete", "emit_model_install_error"}:
                    return lambda _job: terminal_events.append(name)
                return lambda _job: None
            raise AttributeError(name)

    monkeypatch.setattr(install_staging_ledger, "_drop_claim", drop_claim_with_destination_error)
    monkeypatch.setattr(mm2_installer, "_probe", record_probe)
    mm2_installer._event_bus = EventBus()
    job = mm2_installer.save_quantized_copy(source.key, "Registered before claim release", "int8")
    mm2_installer.wait_for_installs(timeout=5)

    assert job.status is InstallStatus.COMPLETED
    assert job.config_out is not None
    assert len(failed_roots) == 1
    destination_dir = failed_roots[0]
    destination_claim = destination_dir.parent / f".{destination_dir.name}{INSTALL_ACTIVE_SENTINEL}"
    scratch_claim = models_root / f"..convert_tmp{INSTALL_ACTIVE_SENTINEL}"
    assert destination_claim.exists()
    assert not scratch_claim.exists()
    assert mm2_installer.record_store.get_model(job.config_out.key) == job.config_out
    assert mm2_installer.record_store.get_model(source.key) == source
    assert source_path.read_bytes() == b"original checkpoint bytes"
    published_path = models_root / job.config_out.path
    assert published_path.read_bytes() == b"quantized int8"
    assert terminal_events == ["emit_model_install_complete"]
    assert "simulated destination active claim unlink failure" in caplog.text


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8", "nvfp4"])
@pytest.mark.parametrize("source_kind", ["standalone", "folder"])
def test_ltx25_quantized_copy_passes_the_resolved_transformer_and_preserves_identity_fields(
    storage: str,
    source_kind: str,
    mm2_installer,
    mm2_app_config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if source_kind == "standalone":
        source_path = tmp_path / "ltx-2.5-22b-distilled_diffusion_model_bf16.safetensors"
        save_file(_ltx_transformer_tensors(), source_path)
        source = _ltx_checkpoint_record(source_path)
    else:
        source, folder = _ltx_folder_record(mm2_app_config.models_path)
        source_path = folder / source.components[ROLE_TRANSFORMER]
    source_bytes = source_path.read_bytes()
    mm2_installer.record_store.add_model(source)
    real_probe = mm2_installer._probe
    _install_fake_backend(monkeypatch, mm2_installer)
    mm2_installer._probe = real_probe

    calls: list[tuple[str, object, Path]] = []
    lock_waits: list[bool] = []
    fake_options = quantized_copy.quantized_copy_options

    def fake_write(_config, _source, destination, _storage, *, check_cancelled, report_progress, **_kwargs):
        check_cancelled()
        report_progress(0.5)
        save_file(_ltx_transformer_tensors(), Path(destination), metadata={"model_version": "2.5.0"})
        report_progress(1)

    def fake_verify(_config, staged_path, _storage, *, probed_config=None, **_kwargs):
        assert Path(staged_path).is_file()
        assert isinstance(probed_config, Main_Checkpoint_LTX2_Config)
        assert probed_config.variant is LTX2VariantType.Distilled
        assert probed_config.generation == "2.5"

    def capture_options(config, path, *, execution_device: torch.device, wait_for_model_lock: bool = True):
        calls.append(("options", config, Path(path)))
        lock_waits.append(wait_for_model_lock)
        return fake_options(config, path, execution_device=execution_device, wait_for_model_lock=wait_for_model_lock)

    def capture_write(config, path, destination, target_storage, **kwargs):
        calls.append(("write", config, Path(path)))
        return fake_write(config, path, destination, target_storage, **kwargs)

    monkeypatch.setattr(quantized_copy, "quantized_copy_options", capture_options)
    monkeypatch.setattr(quantized_copy, "write_quantized_copy", capture_write)
    monkeypatch.setattr(quantized_copy, "verify_quantized_copy", fake_verify)
    options = mm2_installer.quantized_copy_options(source.key)
    assert options == {"fp8_invokeai": None, "int8": None, "nvfp4": None}

    job = mm2_installer.save_quantized_copy(source.key, f"LTX copy {storage}", storage)
    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.COMPLETED
    assert [call[0] for call in calls] == ["options", "options", "write"]
    assert lock_waits == [False, True]
    assert all(call[1] == source for call in calls)
    assert all(call[2].resolve() == source_path.resolve() for call in calls)
    assert job.config_out is not None
    assert job.config_out.variant is LTX2VariantType.Distilled
    assert job.config_out.generation == "2.5"
    assert Path(job.config_out.path).name == "checkpoint-distilled.safetensors"
    reidentified = mm2_installer._probe(mm2_app_config.models_path / job.config_out.path)
    assert isinstance(reidentified, Main_Checkpoint_LTX2_Config)
    assert reidentified.variant is LTX2VariantType.Distilled
    assert reidentified.generation == "2.5"
    assert source_path.read_bytes() == source_bytes


@pytest.mark.parametrize("failure", ["missing-role", "traversal", "ambiguous", "symlink"])
def test_ltx25_quantized_copy_options_reject_unsafe_or_ambiguous_transformer_roles(
    failure: str,
    mm2_installer,
    mm2_app_config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, folder = _ltx_folder_record(mm2_app_config.models_path, key=f"ltx-{failure}")
    transformer_path = folder / source.components[ROLE_TRANSFORMER]
    if failure == "missing-role":
        source = source.model_copy(update={"components": {"video_vae": "video_vae.safetensors"}})
    elif failure == "traversal":
        source = source.model_copy(update={"components": {ROLE_TRANSFORMER: "../transformer.safetensors"}})
    elif failure == "ambiguous":
        save_file(_ltx_transformer_tensors(), folder / "ltx-2.5-22b-dev_diffusion_model_bf16.safetensors")
    elif failure == "symlink":
        external_transformer = tmp_path / "external.safetensors"
        save_file(_ltx_transformer_tensors(), external_transformer)
        transformer_path.unlink()
        try:
            transformer_path.symlink_to(external_transformer)
        except (OSError, NotImplementedError):
            pytest.skip("This platform cannot create a symlink for the path-safety test.")
    mm2_installer.record_store.add_model(source)
    _install_fake_backend(monkeypatch, mm2_installer)

    with pytest.raises(InvalidModelConfigException):
        mm2_installer.quantized_copy_options(source.key)


def test_quantized_copy_options_require_a_started_model_load_service(
    mm2_installer, installed_source, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    mm2_installer._model_load = None

    with pytest.raises(RuntimeError, match="model load service is unavailable"):
        mm2_installer.quantized_copy_options(source.key)
    with pytest.raises(RuntimeError, match="model load service is unavailable"):
        mm2_installer.save_quantized_copy(source.key, "Unavailable model load", "fp8_invokeai")
    assert not any(job.operation == "quantized_copy" for job in mm2_installer.list_jobs())


def test_quantized_copy_options_translate_model_construction_busy_to_retryable_conflict(
    mm2_installer, installed_source, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.app.services.model_operations import ModelOperationConflictError

    source, _ = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    lock_waits: list[bool] = []

    def busy(_config, _path, **kwargs):
        lock_waits.append(kwargs["wait_for_model_lock"])
        raise quantized_copy.QuantizedCopyBusyError(
            "Model construction is busy. Wait for it to finish and retry the options request."
        )

    monkeypatch.setattr(quantized_copy, "quantized_copy_options", busy)

    with pytest.raises(ModelOperationConflictError, match="retry the options request"):
        mm2_installer.quantized_copy_options(source.key)

    assert lock_waits == [False]


def test_quantized_copy_cancel_during_encoding_cleans_only_its_temporary_output(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    entered = threading.Event()
    resume = threading.Event()

    def block_writer() -> None:
        entered.set()
        assert resume.wait(timeout=5)

    _install_fake_backend(monkeypatch, mm2_installer, write=block_writer)
    job = mm2_installer.save_quantized_copy(source.key, "Cancelled copy", "int8")
    assert entered.wait(timeout=5)
    assert job.stage == "encoding"
    (staging_path,) = (mm2_app_config.models_path / ".convert_tmp").glob(f"quantized_copy_{job.id}_*")
    assert (staging_path / ".invokeai_quantized_copy_owner").read_bytes() == (
        f"invokeai-quantized-copy-staging-v1\n{job.id}\ncheckpoint.safetensors\n".encode("ascii")
    )
    ordinary_install = mm2_installer.import_model(
        LocalModelSource(path=source_path), ModelRecordChanges(name="Ordinary import")
    )
    assert ordinary_install.operation == "install"
    assert ordinary_install is not job
    mm2_installer.cancel_job(ordinary_install)
    mm2_installer.cancel_job(job)
    resume.set()

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.CANCELLED
    assert ordinary_install.status is InstallStatus.CANCELLED
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []
    with pytest.raises(InstallDownloadConflictError, match="cannot be retried"):
        mm2_installer.restart_failed(job)


def test_quantized_copy_recovery_preserves_live_writer_when_its_pid_is_invisible(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = installed_source
    entered = threading.Event()
    resume = threading.Event()

    def block_writer() -> None:
        entered.set()
        assert resume.wait(timeout=5)

    _install_fake_backend(monkeypatch, mm2_installer, write=block_writer)
    job = mm2_installer.save_quantized_copy(source.key, "Copy in another PID namespace", "int8")
    try:
        assert entered.wait(timeout=5)
        scratch_root = mm2_app_config.models_path / ".convert_tmp"
        (staging_path,) = scratch_root.glob(f"quantized_copy_{job.id}_*")
        claim_path = scratch_root.with_name(f".{scratch_root.name}{INSTALL_ACTIVE_SENTINEL}")
        real_process = install_staging_ledger.psutil.Process

        def process_from_other_namespace(pid: int | None = None):
            if pid == os.getpid():
                raise install_staging_ledger.psutil.NoSuchProcess(pid)
            return real_process(pid)

        with monkeypatch.context() as patch:
            patch.setattr(install_staging_ledger.psutil, "Process", process_from_other_namespace)
            mm2_installer._ledger.sweep_stale_claims()
        assert not claim_path.exists()

        mm2_installer._recover_abandoned_quantized_copy_staging()
        assert staging_path.is_dir()
    finally:
        resume.set()

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.COMPLETED


def test_quantized_copy_verification_failure_does_not_register_or_leave_staging(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source

    def fail_verification() -> None:
        raise ValueError("verification rejected staged model")

    _install_fake_backend(monkeypatch, mm2_installer, verify=fail_verification)
    job = mm2_installer.save_quantized_copy(source.key, "Rejected copy", "nvfp4")

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert "verification rejected staged model" in (job.error or "")
    assert job.stage == "verifying"
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []


@pytest.mark.parametrize(
    ("capture_in_closure", "refuse_cleanup"),
    [(False, False), (True, False), (True, True)],
    ids=["traceback-mapping", "closure-mapping", "cleanup-denied"],
)
def test_quantized_copy_verification_error_survives_mapped_checkpoint_cleanup(
    mm2_installer,
    installed_source,
    mm2_app_config,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    capture_in_closure: bool,
    refuse_cleanup: bool,
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    mapping: weakref.ReferenceType[mmap.mmap] | None = None
    cleanup_attempts = []
    real_unlink = os.unlink

    def mapped_loader(staged_path: Path) -> None:
        nonlocal mapping
        with staged_path.open("rb") as checkpoint:
            mapped_weights = mmap.mmap(checkpoint.fileno(), 0, access=mmap.ACCESS_READ)
        mapping = weakref.ref(mapped_weights)
        if capture_in_closure:

            def load() -> None:
                assert mapped_weights[:] == b"quantized int8"
                raise ValueError("Mapped weights could not be loaded")

            load()
        raise ValueError("Mapped weights could not be loaded")

    def fail_verification(_config, staged_path: Path, _storage, **_kwargs) -> None:
        try:
            mapped_loader(staged_path)
        except ValueError as exc:
            raise RuntimeError("Verification failed") from exc

    def unlink(path, *, dir_fd=None) -> None:
        if mapping is not None and Path(path).name == "checkpoint.safetensors":
            still_mapped = mapping() is not None
            cleanup_attempts.append(still_mapped)
            if refuse_cleanup or (still_mapped and os.name != "nt"):
                raise OSError(errno.EBUSY, "Cannot unlink the in-use staged checkpoint", path)
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(quantized_copy, "verify_quantized_copy", fail_verification)
    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", unlink)
        job = mm2_installer.save_quantized_copy(source.key, "Failed verification", "int8")
        mm2_installer.wait_for_installs(timeout=5)

    assert job.status is InstallStatus.ERROR
    assert job.error_type == "RuntimeError", job.error
    assert job.error == "Verification failed"
    assert "Mapped weights could not be loaded" in (job.error_traceback or "")
    assert mapping is not None and mapping() is None
    assert cleanup_attempts
    if not capture_in_closure:
        assert not any(cleanup_attempts)
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.all_models() == [source]

    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    staging_warnings = [
        record.message
        for record in caplog.records
        if record.levelno == logging.WARNING and str(scratch_root) in record.message
    ]
    if refuse_cleanup:
        (staging,) = scratch_root.iterdir()
        assert (staging / ".invokeai_quantized_copy_owner").exists()
        assert (staging / "checkpoint.safetensors").read_bytes() == b"quantized int8"
        assert len(staging_warnings) == 1 and str(staging) in staging_warnings[0]
        mm2_installer._recover_abandoned_quantized_copy_staging()
    else:
        assert not staging_warnings
    assert list(scratch_root.iterdir()) == []


@pytest.mark.parametrize(
    ("add_sibling", "verification_raises"),
    [(False, False), (False, True), (True, True)],
    ids=["verifier-returns", "verifier-replaces-and-raises", "verifier-adds-sibling-and-raises"],
)
def test_quantized_copy_preserves_changed_staging_after_verification(
    mm2_installer,
    installed_source,
    mm2_app_config,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    add_sibling: bool,
    verification_raises: bool,
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    real_verify = quantized_copy.verify_quantized_copy

    def replace_after_verify(config, staged_path, storage, **kwargs) -> None:
        real_verify(config, staged_path, storage, **kwargs)
        staged_path = Path(staged_path)
        if add_sibling:
            staged_path.with_name("desktop.ini").write_bytes(b"foreign sibling")
        else:
            staged_path.unlink()
            staged_path.write_bytes(b"invalid replacement!")
        if verification_raises:
            raise ValueError("Verification rejected the staged checkpoint")

    monkeypatch.setattr(quantized_copy, "verify_quantized_copy", replace_after_verify)
    job = mm2_installer.save_quantized_copy(source.key, "Changed verified copy", "int8")

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    mm2_installer.wait_for_installs(timeout=5)
    expected_error = (
        "Verification rejected the staged checkpoint" if verification_raises else "changed during verification"
    )
    assert expected_error in (job.error or "")
    assert not job._recovery_required
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1
    assert source_path.read_bytes() == b"original checkpoint bytes"
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    (staging_path,) = scratch_root.glob(f"quantized_copy_{job.id}_*")
    assert any(record.levelno == logging.WARNING and str(staging_path) in record.message for record in caplog.records)
    checkpoint = staging_path / "checkpoint.safetensors"
    for _ in range(2):
        mm2_installer._recover_abandoned_quantized_copy_staging()
        assert (staging_path / ".invokeai_quantized_copy_owner").exists()
        if add_sibling:
            assert (staging_path / "desktop.ini").read_bytes() == b"foreign sibling"
            assert checkpoint.read_bytes() == b"quantized int8"
        else:
            assert checkpoint.read_bytes() == b"invalid replacement!"


def test_quantized_copy_preserves_collision_at_staged_checkpoint(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    write_quantized_copy = quantized_copy.write_quantized_copy

    def write_with_collision(config, source, destination: Path, storage, **kwargs) -> None:
        write_quantized_copy(config, source, destination, storage, **kwargs)
        occupant = destination.parent.parent / destination.name
        with occupant.open("xb") as file:
            file.write(b"foreign checkpoint")

    monkeypatch.setattr(quantized_copy, "write_quantized_copy", write_with_collision)
    job = mm2_installer.save_quantized_copy(source.key, "Copy with staging collision", "int8")
    mm2_installer.wait_for_installs(timeout=5)

    assert job.status is InstallStatus.ERROR
    assert job.error_type == "FileExistsError"
    assert job.stage == "encoding"
    assert mm2_installer.record_store.all_models() == [source]
    assert source_path.read_bytes() == b"original checkpoint bytes"
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    (staging_path,) = scratch_root.glob(f"quantized_copy_{job.id}_*")
    occupant = staging_path / "checkpoint.safetensors"
    assert occupant.read_bytes() == b"foreign checkpoint"
    for _ in range(2):
        mm2_installer._recover_abandoned_quantized_copy_staging()
        assert occupant.read_bytes() == b"foreign checkpoint"


@pytest.mark.parametrize("replacement", ["directory", "missing"])
def test_quantized_copy_transfer_revalidates_staged_file_after_before_transfer(
    replacement: str,
    mm2_installer,
    installed_source,
    mm2_app_config,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    original_assert = mm2_installer._assert_quantized_copy_checkpoint_unchanged
    changed = False

    def change_after_publication_check(checkpoint_path: Path, expected_signature, stage: str) -> None:
        nonlocal changed
        original_assert(checkpoint_path, expected_signature, stage)
        if stage == "publication":
            changed = True
            checkpoint_path.unlink()
            if replacement == "directory":
                checkpoint_path.mkdir()
                (checkpoint_path / "unrecognized").write_bytes(b"must not be installed")

    monkeypatch.setattr(mm2_installer, "_assert_quantized_copy_checkpoint_unchanged", change_after_publication_check)
    job = mm2_installer.save_quantized_copy(source.key, f"Changed to {replacement}", "fp8_invokeai")

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert changed
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1
    assert source_path.read_bytes() == b"original checkpoint bytes"
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    if replacement == "directory":
        (staging,) = scratch_root.iterdir()
        assert (staging / "checkpoint.safetensors" / "unrecognized").read_bytes() == b"must not be installed"
        assert (staging / ".invokeai_quantized_copy_owner").exists()
    else:
        assert list(scratch_root.iterdir()) == []
    assert [
        path for path in mm2_app_config.models_path.iterdir() if path.is_dir() and path.name != ".convert_tmp"
    ] == []


def test_quantized_copy_error_keeps_text_without_retaining_exception_graph(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    retained_objects: list[weakref.ReferenceType[object]] = []

    class SerializationBuffer:
        pass

    def fail_serialization() -> None:
        error = OSError("No space left on device")
        error.serialization_buffer = SerializationBuffer()
        retained_objects.append(weakref.ref(error.serialization_buffer))
        raise error from ValueError("underlying serialization failure")

    _install_fake_backend(monkeypatch, mm2_installer, write=fail_serialization)
    job = mm2_installer.save_quantized_copy(source.key, "Disk-full copy", "int8")
    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR

    for _ in range(20):
        gc.collect()
        if retained_objects[0]() is None:
            break
        time.sleep(0.01)

    assert retained_objects[0]() is None
    assert job.error_type == "OSError"
    assert job.error_reason == "OSError"
    assert job.error == "No space left on device"
    assert "underlying serialization failure" in (job.error_traceback or "")
    assert "No space left on device" in (job.error_traceback or "")
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []
    with pytest.raises(InstallDownloadConflictError, match="cannot be retried"):
        mm2_installer.restart_failed(job)

    # The failed job releases its source claim, so a fresh request can use the same source safely.
    _install_fake_backend(monkeypatch, mm2_installer)
    retry = mm2_installer.save_quantized_copy(source.key, "Fresh disk-full retry", "int8")
    assert mm2_installer.wait_for_job(retry, timeout=5).status is InstallStatus.COMPLETED


def test_quantized_copy_shutdown_cancels_active_encoder_and_cleans_staging(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    entered = threading.Event()
    resume = threading.Event()

    def block_writer() -> None:
        entered.set()
        assert resume.wait(timeout=5)

    _install_fake_backend(monkeypatch, mm2_installer, write=block_writer)
    job = mm2_installer.save_quantized_copy(source.key, "Shutdown copy", "nvfp4")
    assert entered.wait(timeout=5)

    shutdown = threading.Thread(target=mm2_installer.stop)
    shutdown.start()
    assert mm2_installer._stop_event.wait(timeout=5)
    resume.set()
    shutdown.join(timeout=5)

    assert not shutdown.is_alive()
    assert job.status is InstallStatus.CANCELLED
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []


def test_quantized_copy_rejects_preexisting_trimmed_casefold_name_before_queue(
    mm2_installer, installed_source, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)

    with pytest.raises(DuplicateModelException):
        mm2_installer.save_quantized_copy(source.key, "  SOURCE CHECKPOINT  ", "fp8_invokeai")
    assert not any(job.operation == "quantized_copy" for job in mm2_installer.list_jobs())


def test_quantized_copy_rolls_back_output_when_name_collides_after_queue(
    mm2_installer, installed_source, mm2_app_config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    initial_models_entries = set(mm2_app_config.models_path.iterdir())
    entered = threading.Event()
    resume = threading.Event()

    def block_writer() -> None:
        entered.set()
        assert resume.wait(timeout=5)

    _install_fake_backend(monkeypatch, mm2_installer, write=block_writer)
    job = mm2_installer.save_quantized_copy(source.key, "Atomic collision", "fp8_invokeai")
    assert entered.wait(timeout=5)

    existing_path = tmp_path / "existing.safetensors"
    existing_path.write_bytes(b"existing")
    mm2_installer.record_store.add_model(_source_record(existing_path, key="existing-copy", name="atomic COLLISION"))
    resume.set()

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert job.error_type == "DuplicateModelException"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert len(mm2_installer.record_store.all_models()) == 2
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []
    assert set(mm2_app_config.models_path.iterdir()) == initial_models_entries | {
        mm2_app_config.models_path / ".convert_tmp",
        mm2_app_config.models_path / ".invokeai_quantized_copy.lock",
    }


def test_quantized_copy_does_not_replace_file_created_after_destination_directory(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    original_rename_noreplace = model_install_default.rename_noreplace
    injected = False

    def create_destination_before_transfer(staged_path: Path, destination_path: Path) -> None:
        nonlocal injected
        if (
            not injected
            and staged_path.parent.parent == mm2_app_config.models_path / ".convert_tmp"
            and destination_path.parent.parent == mm2_app_config.models_path
        ):
            injected = True
            destination_path.write_bytes(b"unrelated destination file")
        original_rename_noreplace(staged_path, destination_path)

    monkeypatch.setattr(model_install_default, "rename_noreplace", create_destination_before_transfer)
    job = mm2_installer.save_quantized_copy(source.key, "Destination race", "fp8_invokeai")

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert injected
    assert job._recovery_required
    destination_roots = [
        path for path in mm2_app_config.models_path.iterdir() if path.is_dir() and path.name != ".convert_tmp"
    ]
    assert len(destination_roots) == 1
    destination_root = destination_roots[0]
    assert (destination_root / "checkpoint.safetensors").read_bytes() == b"unrelated destination file"
    assert (mm2_app_config.models_path / f".{destination_root.name}{INSTALL_RECOVERY_SENTINEL}").exists()
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []


def test_quantized_copy_registration_rollback_preserves_replaced_destination(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    foreign_contents = b"unrelated replacement created after transfer"

    def replace_checkpoint_then_fail(config, **_kwargs) -> str:
        destination_path = mm2_app_config.models_path / config.path
        destination_path.unlink()
        destination_path.write_bytes(foreign_contents)
        raise DuplicateModelException("registration collision after replacement")

    monkeypatch.setattr(mm2_installer.record_store, "add_model", replace_checkpoint_then_fail)
    job = mm2_installer.save_quantized_copy(source.key, "Registration race", "nvfp4")

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert job.error_type == "InstallRecoveryRequiredError"
    assert job._recovery_required
    destination_roots = [
        path for path in mm2_app_config.models_path.iterdir() if path.is_dir() and path.name != ".convert_tmp"
    ]
    assert len(destination_roots) == 1
    destination_root = destination_roots[0]
    assert (destination_root / "checkpoint.safetensors").read_bytes() == foreign_contents
    assert (mm2_app_config.models_path / f".{destination_root.name}{INSTALL_RECOVERY_SENTINEL}").exists()
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []


def test_quantized_copy_waiting_job_detects_source_record_edit(
    mm2_installer, installed_source, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    entered = threading.Event()
    resume = threading.Event()

    def block_regular_install(job: ModelInstallJob) -> None:
        entered.set()
        assert resume.wait(timeout=5)
        job.cancel()

    mm2_installer._register_or_install = block_regular_install
    blocker = ModelInstallJob(
        id=mm2_installer._next_id(),
        source=LocalModelSource(path="/tmp/ordinary-install-source"),
        config_in=ModelRecordChanges(),
        local_path=Path("/tmp/ordinary-install-source"),
    )
    blocker._staging = InstallStaging(mm2_installer._ledger, None)
    with mm2_installer._install_condition:
        mm2_installer._install_jobs.append(blocker)
        assert mm2_installer._queue_install_job_locked(blocker)
    assert entered.wait(timeout=5)

    job = mm2_installer.save_quantized_copy(source.key, "Edited-source copy", "fp8_invokeai")
    edited_source = source.model_copy(update={"description": "edited while copy waited"})
    mm2_installer.record_store.replace_model(source.key, edited_source)
    resume.set()

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert "source model changed" in (job.error or "").lower()
    assert mm2_installer.record_store.get_model(source.key) == edited_source
    assert not any(record.name == "Edited-source copy" for record in mm2_installer.record_store.all_models())


def test_quantized_copy_reserves_active_names_and_releases_cancelled_name_for_retry(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    entered = threading.Event()
    resume = threading.Event()
    write_calls = 0

    def block_first_write() -> None:
        nonlocal write_calls
        write_calls += 1
        if write_calls == 1:
            entered.set()
            assert resume.wait(timeout=5)

    _install_fake_backend(monkeypatch, mm2_installer, write=block_first_write)
    job = mm2_installer.save_quantized_copy(source.key, "Named copy", "int8")
    assert entered.wait(timeout=5)

    with pytest.raises(DuplicateModelException):
        mm2_installer.save_quantized_copy(source.key, "  nAmEd COPY  ", "nvfp4")

    mm2_installer.cancel_job(job)
    resume.set()
    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.CANCELLED

    retry = mm2_installer.save_quantized_copy(source.key, "NAMED COPY", "nvfp4")
    assert mm2_installer.wait_for_job(retry, timeout=5).status is InstallStatus.COMPLETED
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert sum(record.name.casefold() == "named copy" for record in mm2_installer.record_store.all_models()) == 1
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []


def test_quantized_copy_startup_removes_only_abandoned_staging_and_is_idempotent(mm2_installer, mm2_app_config) -> None:
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    scratch_root.mkdir()
    abandoned = scratch_root / "quantized_copy_17_ab12cd34"
    abandoned.mkdir()
    abandoned_file = abandoned / "checkpoint.safetensors"
    abandoned_file.write_bytes(b"abandoned encoder output")
    _write_owned_quantized_staging_marker(abandoned, 17)

    active = scratch_root / "quantized_copy_18_ef56gh78"
    active.mkdir()
    active_file = active / "checkpoint.safetensors"
    active_file.write_bytes(b"live encoder output")
    _write_owned_quantized_staging_marker(active, 18)
    active_claim = mm2_installer._ledger.claim(active)

    protected = scratch_root / "quantized_copy_19_ij90kl12"
    protected.mkdir()
    protected_file = protected / "checkpoint.safetensors"
    protected_file.write_bytes(b"recovery data")
    _write_owned_quantized_staging_marker(protected, 19)
    mm2_installer._ledger.mark_recovery_required(protected)

    registered = scratch_root / "quantized_copy_20_mn34op56"
    registered.mkdir()
    registered_file = registered / "checkpoint.safetensors"
    registered_file.write_bytes(b"registered model")
    mm2_installer.record_store.add_model(_source_record(registered_file, key="registered-in-scratch"))

    invalid_registered = scratch_root / "quantized_copy_30_ee12ff34"
    invalid_registered.mkdir()
    invalid_registered_file = invalid_registered / "checkpoint.safetensors"
    invalid_registered_file.write_bytes(b"registered through invalid config")
    _write_owned_quantized_staging_marker(invalid_registered, 30)
    invalid_record = _source_record(invalid_registered_file, key="invalid-registered-in-scratch").model_dump(
        mode="json"
    )
    invalid_record["type"] = "from_the_future"
    mm2_installer.record_store._queries.models.insert(
        "invalid-registered-in-scratch",
        json.dumps(invalid_record),
    )
    assert str(invalid_registered_file) in mm2_installer.record_store.get_model_paths()

    unknown = scratch_root / "manual-review"
    unknown.mkdir()
    unknown_file = unknown / "keep.txt"
    unknown_file.write_bytes(b"unknown scratch data")
    ambiguous = scratch_root / "quantized_copy_21_not-a-temp-name"
    ambiguous.mkdir()
    ambiguous_file = ambiguous / "keep.txt"
    ambiguous_file.write_bytes(b"ambiguous scratch data")

    unowned = scratch_root / "quantized_copy_24_aa12bb34"
    unowned.mkdir()
    unowned_file = unowned / "checkpoint.safetensors"
    unowned_file.write_bytes(b"unowned matching-name data")

    unexpected = scratch_root / "quantized_copy_25_cc56dd78"
    unexpected.mkdir()
    _write_owned_quantized_staging_marker(unexpected, 25)
    nested_user_data = unexpected / "user-data"
    nested_user_data.mkdir()
    unexpected_file = nested_user_data / "keep.txt"
    unexpected_file.write_bytes(b"unexpected nested data")

    invalid_marker = scratch_root / "quantized_copy_28_ab_cd123"
    invalid_marker.mkdir()
    invalid_marker_path = invalid_marker / ".invokeai_quantized_copy_owner"
    invalid_marker_path.write_bytes(b"\xff" * 1024)

    def restart() -> None:
        service = model_install_default.ModelInstallService(
            mm2_app_config,
            mm2_installer.record_store,
            mm2_installer._download_queue,
            session=mm2_installer._session,
        )
        service.start()
        service.stop()

    try:
        restart()
        assert not abandoned.exists()
        assert active_file.read_bytes() == b"live encoder output"
        assert protected_file.read_bytes() == b"recovery data"
        assert registered_file.read_bytes() == b"registered model"
        assert invalid_registered_file.read_bytes() == b"registered through invalid config"
        assert unknown_file.read_bytes() == b"unknown scratch data"
        assert ambiguous_file.read_bytes() == b"ambiguous scratch data"
        assert unowned_file.read_bytes() == b"unowned matching-name data"
        assert unexpected_file.read_bytes() == b"unexpected nested data"
        assert invalid_marker_path.read_bytes() == b"\xff" * 1024

        restart()
        assert not abandoned.exists()
        assert active_file.read_bytes() == b"live encoder output"
        assert protected_file.read_bytes() == b"recovery data"
        assert registered_file.read_bytes() == b"registered model"
        assert invalid_registered_file.read_bytes() == b"registered through invalid config"
    finally:
        active_claim.release()


@pytest.mark.parametrize(
    "serializer_contents",
    [
        {".tmp4caeAB": b"interrupted serializer output"},
        {".tmp000000": b"must remain", "checkpoint.safetensors": b"preflight"},
    ],
    ids=["encoding", "preflight"],
)
def test_quantized_copy_startup_removes_only_owned_serializer_temporary_files(
    mm2_installer, mm2_app_config, serializer_contents: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    scratch_root.mkdir()
    unowned_empty = scratch_root / "quantized_copy_33_aa11bb22"
    unowned_empty.mkdir()
    monkeypatch.setattr(mm2_installer.record_store, "get_model_paths", lambda: [str(unowned_empty)])
    interrupted = scratch_root / "quantized_copy_34_ab12cd34"
    interrupted.mkdir()
    _write_owned_quantized_staging_marker(interrupted, 34)
    serializer_dir = interrupted / ".serializer"
    serializer_dir.mkdir()
    (serializer_dir / ".invokeai_quantized_copy_serializer_owner").write_bytes(
        b"invokeai-quantized-copy-serializer-v1\n34\ncheckpoint.safetensors\n"
    )
    for name, contents in serializer_contents.items():
        (serializer_dir / name).write_bytes(contents)

    unsafe = scratch_root / "quantized_copy_35_cd34ef56"
    unsafe.mkdir()
    _write_owned_quantized_staging_marker(unsafe, 35)
    unsafe_serializer_dir = unsafe / ".serializer"
    unsafe_serializer_dir.mkdir()
    (unsafe_serializer_dir / ".invokeai_quantized_copy_serializer_owner").write_bytes(
        b"invokeai-quantized-copy-serializer-v1\n35\ncheckpoint.safetensors\n"
    )
    unknown_file = unsafe_serializer_dir / "user-data"
    unknown_file.write_bytes(b"preserve unrecognized serializer data")

    symlinked = scratch_root / "quantized_copy_36_ef56gh78"
    symlinked.mkdir()
    _write_owned_quantized_staging_marker(symlinked, 36)
    symlinked_serializer_dir = symlinked / ".serializer"
    symlinked_serializer_dir.mkdir()
    (symlinked_serializer_dir / ".invokeai_quantized_copy_serializer_owner").write_bytes(
        b"invokeai-quantized-copy-serializer-v1\n36\ncheckpoint.safetensors\n"
    )
    outside_file = mm2_app_config.models_path / "serializer-target"
    outside_file.write_bytes(b"preserve symlink target")
    serializer_symlink = symlinked_serializer_dir / "interrupted-output"
    try:
        serializer_symlink.symlink_to(outside_file)
    except (OSError, NotImplementedError):
        serializer_symlink = None

    mm2_installer._recover_abandoned_quantized_copy_staging()

    assert not interrupted.exists()
    assert unowned_empty.exists()
    assert unknown_file.read_bytes() == b"preserve unrecognized serializer data"
    assert unsafe.exists()
    assert outside_file.read_bytes() == b"preserve symlink target"
    if serializer_symlink is not None:
        assert symlinked.exists()


def test_quantized_copy_startup_does_not_follow_staging_symlink(mm2_installer, mm2_app_config, tmp_path: Path) -> None:
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    scratch_root.mkdir()
    target = tmp_path / "eligible-target"
    target.mkdir()
    checkpoint = target / "checkpoint.safetensors"
    checkpoint.write_bytes(b"external eligible checkpoint")
    _write_owned_quantized_staging_marker(target, 22)
    symlink = scratch_root / "quantized_copy_22_qr78st90"
    try:
        symlink.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("This platform cannot create a symlink for the staging path test.")

    service = model_install_default.ModelInstallService(
        mm2_app_config,
        mm2_installer.record_store,
        mm2_installer._download_queue,
        session=mm2_installer._session,
    )
    service.start()
    service.stop()

    assert symlink.is_symlink()
    assert checkpoint.read_bytes() == b"external eligible checkpoint"
    assert (target / ".invokeai_quantized_copy_owner").exists()


def test_quantized_copy_startup_preserves_recovery_protected_scratch_root(mm2_installer, mm2_app_config) -> None:
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    scratch_root.mkdir()
    staging_path = scratch_root / "quantized_copy_31_ee12ff34"
    staging_path.mkdir()
    checkpoint = staging_path / "checkpoint.safetensors"
    checkpoint.write_bytes(b"root recovery data")
    _write_owned_quantized_staging_marker(staging_path, 31)
    mm2_installer._ledger.mark_recovery_required(scratch_root)

    service = model_install_default.ModelInstallService(
        mm2_app_config,
        mm2_installer.record_store,
        mm2_installer._download_queue,
        session=mm2_installer._session,
    )
    service.start()
    service.stop()

    assert checkpoint.read_bytes() == b"root recovery data"
    assert (scratch_root / "quantized_copy_31_ee12ff34" / ".invokeai_quantized_copy_owner").exists()
    assert (scratch_root.parent / f".{scratch_root.name}{INSTALL_RECOVERY_SENTINEL}").exists()


def test_quantized_copy_startup_does_not_follow_changed_scratch_root_symlink(
    mm2_installer, mm2_app_config, tmp_path: Path
) -> None:
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    outside_root = tmp_path / "outside-scratch"
    outside_root.mkdir()
    abandoned = outside_root / "quantized_copy_23_uv12wx34"
    abandoned.mkdir()
    output = abandoned / "checkpoint.safetensors"
    output.write_bytes(b"outside eligible checkpoint")
    _write_owned_quantized_staging_marker(abandoned, 23)
    try:
        scratch_root.symlink_to(outside_root, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("This platform cannot create a symlink for the changed-root path test.")

    service = model_install_default.ModelInstallService(
        mm2_app_config,
        mm2_installer.record_store,
        mm2_installer._download_queue,
        session=mm2_installer._session,
    )
    service.start()
    service.stop()

    assert scratch_root.is_symlink()
    assert output.read_bytes() == b"outside eligible checkpoint"
    assert (abandoned / ".invokeai_quantized_copy_owner").exists()


@pytest.mark.parametrize(
    "protection", ["live", "malformed", "symlink", "hardlink", "lookalike-temp", "extra-hardlink", "recovery"]
)
def test_quantized_copy_preserves_unsafe_or_live_scratch_claims(
    mm2_installer, mm2_app_config, installed_source, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, protection: str
) -> None:
    source, _ = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    staging = scratch_root / "quantized_copy_72_aabbccdd"
    staging.mkdir(parents=True)
    _write_owned_quantized_staging_marker(staging, 72)
    checkpoint = staging / "checkpoint.safetensors"
    checkpoint.write_bytes(b"original staged bytes")

    claim = scratch_root.with_name(f".{scratch_root.name}{INSTALL_ACTIVE_SENTINEL}")
    unrelated = tmp_path / "unrelated-claim-payload"
    if protection == "lookalike-temp":
        unrelated = claim.with_name(f".{claim.name}.justforeign.tmp")
    stale_owner = f"{os.getpid()} 1.0\n".encode("ascii")
    unrelated.write_bytes(stale_owner)
    extra_name = claim.with_name(f".{claim.name}.aa12bb34.tmp")
    if protection == "live":
        started = install_staging_ledger.psutil.Process().create_time()
        claim.write_text(f"{os.getpid()} {started!r}\n", encoding="ascii")
    elif protection == "malformed":
        claim.write_bytes(b"unrecognized claim")
    elif protection == "recovery":
        claim.write_bytes(stale_owner)
        mm2_installer._ledger.mark_recovery_required(scratch_root)
    else:
        try:
            if protection == "symlink":
                claim.symlink_to(unrelated)
            else:
                claim.hardlink_to(unrelated)
                if protection == "extra-hardlink":
                    extra_name.hardlink_to(unrelated)
        except (OSError, NotImplementedError):
            pytest.skip(f"This filesystem cannot create a {protection}.")
    original_claim = claim.read_bytes()
    original_identity = claim.lstat().st_ino

    service = model_install_default.ModelInstallService(
        mm2_app_config, mm2_installer.record_store, mm2_installer._download_queue, session=mm2_installer._session
    )
    service.start()
    service.stop()

    job = mm2_installer.save_quantized_copy(source.key, "Copy with protected scratch", "int8")
    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert job.error_type == "ModelOperationConflictError"
    assert claim.lstat().st_ino == original_identity
    assert claim.read_bytes() == original_claim
    assert unrelated.read_bytes() == stale_owner
    if protection == "extra-hardlink":
        assert extra_name.read_bytes() == stale_owner
    assert checkpoint.read_bytes() == b"original staged bytes"


@pytest.mark.parametrize("spelling", ["exact", "symlink", "different-case"])
def test_ordinary_install_paths_use_shared_conversion_scratch_lock(
    mm2_installer, mm2_app_config, monkeypatch: pytest.MonkeyPatch, spelling: str
) -> None:
    _install_fake_backend(monkeypatch, mm2_installer)
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    scratch_root.mkdir()
    reserved = scratch_root
    if spelling == "symlink":
        reserved = scratch_root.with_name("scratch-alias")
        try:
            reserved.symlink_to(scratch_root, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("This filesystem cannot create a directory symlink.")
    elif spelling == "different-case":
        reserved = scratch_root.with_name(scratch_root.name.upper())
        if not reserved.exists():
            pytest.skip("This filesystem is case-sensitive.")

    real_probe = mm2_installer._probe
    claim_path = scratch_root.with_name(f".{scratch_root.name}{INSTALL_ACTIVE_SENTINEL}")
    probed: list[str] = []

    def probe(path: Path, config: ModelRecordChanges, **kwargs):
        assert claim_path.exists()
        with (
            pytest.raises(ModelOperationConflictError),
            model_install_default._quantized_copy_scratch_lock(scratch_root),
        ):
            pytest.fail("quantized-copy acquired the scratch lock during an ordinary install")
        probed.append(path.name)
        return real_probe(path, config, **kwargs)

    monkeypatch.setattr(mm2_installer, "_probe", probe)
    registered, installed, queued = (reserved / f"{kind}.safetensors" for kind in ("register", "install", "queue"))
    for staged_model in (registered, installed, queued):
        staged_model.write_bytes(b"staged model")
    mm2_installer.register_path(registered, ModelRecordChanges(key="register", name="Registered model"))
    mm2_installer.install_path(installed, ModelRecordChanges(key="install", name="Installed model"))
    job = mm2_installer.import_model(
        LocalModelSource(path=queued, inplace=False), config=ModelRecordChanges(key="queue", name="Queued model")
    )
    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.COMPLETED
    mm2_installer.wait_for_installs(timeout=5)

    assert probed == [path.name for path in (registered, installed, queued)]
    with model_install_default._quantized_copy_scratch_lock(scratch_root):
        assert not claim_path.exists()


def test_quantized_copy_startup_preserves_file_added_during_staging_cleanup(
    mm2_installer, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    scratch_root = mm2_app_config.models_path / ".convert_tmp"
    scratch_root.mkdir()
    staging_path = scratch_root / "quantized_copy_29_aa12bb34"
    staging_path.mkdir()
    _write_owned_quantized_staging_marker(staging_path, 29)
    checkpoint_path = staging_path / "checkpoint.safetensors"
    checkpoint_path.write_bytes(b"partial encoder output")
    late_file = staging_path / "late-user-file.txt"
    real_unlink = Path.unlink

    def add_late_file(path: Path, *args, **kwargs) -> None:
        real_unlink(path, *args, **kwargs)
        if path == checkpoint_path:
            late_file.write_bytes(b"must remain")

    monkeypatch.setattr(Path, "unlink", add_late_file)
    service = model_install_default.ModelInstallService(
        mm2_app_config,
        mm2_installer.record_store,
        mm2_installer._download_queue,
        session=mm2_installer._session,
    )
    service.start()
    service.stop()

    assert staging_path.is_dir()
    assert late_file.read_bytes() == b"must remain"


def test_quantized_copy_startup_reclaims_killed_owner_and_preserves_live_cross_process_claim(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = multiprocessing.get_context("spawn")

    def restart() -> None:
        service = model_install_default.ModelInstallService(
            mm2_app_config,
            mm2_installer.record_store,
            mm2_installer._download_queue,
            session=mm2_installer._session,
        )
        service.start()
        service.stop()

    killed_ready = context.Event()
    killed_release = context.Event()
    killed_owner = context.Process(
        target=_hold_quantized_copy_scratch_claim,
        args=(str(mm2_app_config.models_path), 26, "ee90ff12", killed_ready, killed_release),
        kwargs={"interrupt_claim_cleanup": True},
    )
    killed_owner.start()
    killed_staging = mm2_app_config.models_path / ".convert_tmp" / "quantized_copy_26_ee90ff12"
    try:
        assert killed_ready.wait(timeout=120)
        killed_owner.kill()
        killed_owner.join(timeout=30)
        assert not killed_owner.is_alive()
        scratch_root = killed_staging.parent
        claim_path = scratch_root.with_name(f".{scratch_root.name}{INSTALL_ACTIVE_SENTINEL}")
        legacy_owner = " ".join(claim_path.read_text(encoding="ascii").split()[:2])
        claim_path.write_text(f"{legacy_owner}\n", encoding="ascii")
        real_process = install_staging_ledger.psutil.Process

        def reused_pid(pid: int | None = None):
            if pid == killed_owner.pid:
                return real_process(os.getpid())
            return real_process(pid)

        # A replacement process is visible under the killed writer's PID at startup.
        with monkeypatch.context() as patch:
            patch.setattr(install_staging_ledger.psutil, "Process", reused_pid)
            restart()
            assert not claim_path.exists()
            assert not list(claim_path.parent.glob(f".{claim_path.name}.*.tmp"))
            assert not killed_staging.exists()

            # The writer could also have died after removing its staging directory, before releasing the claim.
            claim_path.write_text(f"{legacy_owner}\n", encoding="ascii")
            restart()
        assert not claim_path.exists()
        assert not killed_staging.exists()
    finally:
        if killed_owner.is_alive():
            killed_owner.kill()
            killed_owner.join(timeout=30)

    live_ready = context.Event()
    live_release = context.Event()
    live_owner = context.Process(
        target=_hold_quantized_copy_scratch_claim,
        args=(str(mm2_app_config.models_path), 27, "gg34hh56", live_ready, live_release),
    )
    live_owner.start()
    live_staging = mm2_app_config.models_path / ".convert_tmp" / "quantized_copy_27_gg34hh56"
    try:
        assert live_ready.wait(timeout=120)
        live_claim = claim_path.read_bytes()
        restart()
        assert claim_path.read_bytes() == live_claim
        assert (live_staging / "checkpoint.safetensors").read_bytes() == b"partial checkpoint"
        # Losing visibility of a live owner can remove its PID-based claim without releasing its kernel lock.
        claim_path.unlink()
        restart()
        assert (live_staging / "checkpoint.safetensors").read_bytes() == b"partial checkpoint"
        live_release.set()
        live_owner.join(timeout=30)
        assert not live_owner.is_alive()
        restart()
        assert not live_staging.exists()
    finally:
        live_release.set()
        if live_owner.is_alive():
            live_owner.terminate()
            live_owner.join(timeout=30)

    _install_fake_backend(monkeypatch, mm2_installer)
    source, _ = installed_source
    retry = mm2_installer.save_quantized_copy(source.key, "Copy after killed writer recovery", "int8")
    assert mm2_installer.wait_for_job(retry, timeout=5).status is InstallStatus.COMPLETED


@pytest.mark.parametrize("failure", ["unsupported", "replaces_collision"])
def test_quantized_copy_requires_atomic_noreplace_before_encoding(
    mm2_installer, installed_source, mm2_app_config, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    writer_called = threading.Event()
    _install_fake_backend(monkeypatch, mm2_installer, write=writer_called.set)

    real_rename = model_install_default.rename_noreplace

    def unsafe_rename(src: Path, dst: Path) -> None:
        if failure == "unsupported":
            raise OSError("atomic no-replace rename is unsupported")
        if dst.exists():
            src.replace(dst)
        else:
            real_rename(src, dst)

    monkeypatch.setattr(model_install_default, "rename_noreplace", unsafe_rename)
    job = mm2_installer.save_quantized_copy(source.key, "Unsupported filesystem", "int8")

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert not writer_called.is_set()
    assert "atomic no-replace" in (job.error or "").lower()
    assert "filesystem" in (job.error or "").lower()
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []


@pytest.mark.parametrize("lock_type", ["symlink", "hardlink", "fifo"])
def test_quantized_copy_rejects_an_unsafe_staging_lock(
    mm2_installer, installed_source, mm2_app_config, tmp_path: Path, lock_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, _ = installed_source
    writer_called = threading.Event()
    _install_fake_backend(monkeypatch, mm2_installer, write=writer_called.set)
    target = tmp_path / "unrelated"
    target.write_bytes(b"do not truncate")
    lock_path = mm2_app_config.models_path / ".invokeai_quantized_copy.lock"
    assert not lock_path.exists()
    if lock_type == "fifo" and not hasattr(os, "mkfifo"):
        pytest.skip("This platform cannot create a FIFO.")
    try:
        if lock_type == "symlink":
            lock_path.symlink_to(target)
        elif lock_type == "hardlink":
            lock_path.hardlink_to(target)
        else:
            os.mkfifo(lock_path)
    except (OSError, NotImplementedError):
        pytest.skip(f"This filesystem cannot create a {lock_type}.")
    lock_stat = lock_path.lstat()

    job = mm2_installer.save_quantized_copy(source.key, "Unsafe staging lock", "int8")

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert not writer_called.is_set()
    assert lock_path.lstat() == lock_stat
    assert target.read_bytes() == b"do not truncate"
