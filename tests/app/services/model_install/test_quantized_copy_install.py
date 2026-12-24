"""Quantized-copy worker lifecycle on real records and filesystem paths."""

import gc
import threading
import time
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.services.model_install import model_install_default
from invokeai.app.services.model_install.install_staging_ledger import (
    INSTALL_RECOVERY_SENTINEL,
    InstallStaging,
)
from invokeai.app.services.model_install.model_install_common import (
    InstallDownloadConflictError,
    InstallStatus,
    InvalidModelConfigException,
    LocalModelSource,
    ModelInstallJob,
)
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

    def fake_options(_config, _path, *, execution_device: torch.device):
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

    def probe(model_path: Path, config: ModelRecordChanges) -> Main_Checkpoint_ZImage_Config:
        return Main_Checkpoint_ZImage_Config(
            key=config.key,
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

    def capture_options(config, path, *, execution_device: torch.device):
        calls.append(("options", config, Path(path)))
        return fake_options(config, path, execution_device=execution_device)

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


def test_quantized_copy_rejects_staged_replacement_after_verification(
    mm2_installer, installed_source, mm2_app_config, monkeypatch: pytest.MonkeyPatch
) -> None:
    source, source_path = installed_source
    _install_fake_backend(monkeypatch, mm2_installer)
    real_verify = quantized_copy.verify_quantized_copy

    def replace_after_verify(config, staged_path, storage, **kwargs) -> None:
        real_verify(config, staged_path, storage, **kwargs)
        staged_path = Path(staged_path)
        staged_path.unlink()
        staged_path.write_bytes(b"invalid replacement!")
        assert staged_path.stat().st_size == 20

    monkeypatch.setattr(quantized_copy, "verify_quantized_copy", replace_after_verify)
    job = mm2_installer.save_quantized_copy(source.key, "Changed verified copy", "int8")

    assert mm2_installer.wait_for_job(job, timeout=5).status is InstallStatus.ERROR
    assert "changed during verification" in (job.error or "")
    assert not job._recovery_required
    assert mm2_installer.record_store.get_model(source.key) == source
    assert len(mm2_installer.record_store.all_models()) == 1
    assert source_path.read_bytes() == b"original checkpoint bytes"
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []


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
    assert list((mm2_app_config.models_path / ".convert_tmp").iterdir()) == []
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
        mm2_app_config.models_path / ".convert_tmp"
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
