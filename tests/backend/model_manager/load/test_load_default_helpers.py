"""Two invariants that belong to model loading in general, not to any one loader.

Both were repeatedly got wrong per-loader, so they now live at the single choke point every loader
passes through (`put_in_eval_mode`) or in one shared resolver (`resolve_submodel_path`).
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.main import Main_Checkpoint_FLUX_Config
from invokeai.backend.model_manager.load.load_default import put_in_eval_mode, resolve_submodel_path
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.taxonomy import FluxVariantType, ModelFormat, ModelType, SubModelType
from tests.fixtures.tokenizer_admission import AdmissionCache, make_loader


class TestPutInEvalMode:
    def test_a_hand_built_module_tree_comes_back_in_inference_mode(self) -> None:
        """`init_empty_weights` + `load_state_dict` leaves `training` True, unlike `from_pretrained`."""
        module = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.Dropout(0.5), torch.nn.BatchNorm1d(2))
        module.train()
        assert module.training

        returned = put_in_eval_mode(module)

        assert returned is module
        assert all(not child.training for child in module.modules())

    def test_it_is_idempotent(self) -> None:
        """Loaders that already call `.eval()` themselves must be unaffected."""
        module = torch.nn.Linear(2, 2).eval()

        assert not put_in_eval_mode(module).training

    @pytest.mark.parametrize(
        "value",
        [
            "a tokenizer stand-in",
            {"scheduler": "config"},
            SimpleNamespace(name="an IP-Adapter wrapper"),
            None,
        ],
    )
    def test_non_modules_pass_through_untouched(self, value) -> None:
        """Loaders also return tokenizers, schedulers and plain wrappers."""
        assert put_in_eval_mode(value) is value


class TestResolveSubmodelPath:
    def _config(self, submodels: dict | None) -> SimpleNamespace:
        return SimpleNamespace(path="/models/pipeline", submodels=submodels)

    def test_a_relative_record_follows_the_model_folder(self) -> None:
        """Components are recorded relative to the model, so moving the model moves them too."""
        config = self._config({SubModelType.TextEncoder: SimpleNamespace(path_or_prefix="clip_encoder")})

        resolved = resolve_submodel_path(config, SubModelType.TextEncoder, Path("/models/pipeline/text_encoder"))

        assert resolved == Path("/models/pipeline/clip_encoder")

    def test_it_rebases_a_legacy_absolute_record_after_the_pipeline_is_moved(self, tmp_path: Path) -> None:
        """Older records hold the identification-time path: the download's `tmpinstall_*` staging dir."""
        staging_root = tmp_path / "tmpinstall_pipeline"
        discovered_component = staging_root / "clip_encoder"
        discovered_component.mkdir(parents=True)

        installed_root = tmp_path / "models" / "pipeline"
        installed_root.parent.mkdir()
        staging_root.rename(installed_root)
        config = SimpleNamespace(
            # The loader makes `config.path` absolute before any component is resolved.
            path=installed_root.as_posix(),
            submodels={SubModelType.TextEncoder: SimpleNamespace(path_or_prefix=discovered_component.as_posix())},
        )

        resolved = resolve_submodel_path(config, SubModelType.TextEncoder, installed_root / "text_encoder")

        assert resolved == installed_root / "clip_encoder"

    def test_a_legacy_absolute_record_loses_to_the_models_own_component(self, tmp_path: Path) -> None:
        """A copy left at the recorded location (an install source, a copied models dir) may have
        been replaced since; the model's own folder is the one that belongs to this record."""
        elsewhere = tmp_path / "Downloads" / "pipeline" / "text_encoder"
        own = tmp_path / "models" / "key" / "text_encoder"
        elsewhere.mkdir(parents=True)
        own.mkdir(parents=True)
        config = SimpleNamespace(
            path=str(tmp_path / "models" / "key"),
            submodels={SubModelType.TextEncoder: SimpleNamespace(path_or_prefix=elsewhere.as_posix())},
        )

        assert resolve_submodel_path(config, SubModelType.TextEncoder, Path("/unused")) == own

    def test_a_legacy_record_of_a_symlinked_component_keeps_its_target(self, tmp_path: Path) -> None:
        """Identification resolved symlinks, so the record names the target, which the model folder lacks."""
        target = tmp_path / "shared" / "te_weights"
        target.mkdir(parents=True)
        model = tmp_path / "pipeline"
        model.mkdir()
        (model / "text_encoder").symlink_to(target)
        config = SimpleNamespace(
            path=str(model),
            submodels={SubModelType.TextEncoder: SimpleNamespace(path_or_prefix=target.as_posix())},
        )

        assert resolve_submodel_path(config, SubModelType.TextEncoder, Path("/unused")) == target

    def test_the_model_folder_is_the_root_whatever_the_fallback(self, tmp_path: Path) -> None:
        """The transformer loaders fall back to the model folder itself when it has no `transformer/`,
        so the fallback's parent is the models dir; the root must come from the config instead."""
        (tmp_path / "models" / "key" / "dit").mkdir(parents=True)
        (tmp_path / "models" / "dit").mkdir()  # a namesake beside the model must not be picked up
        model = tmp_path / "models" / "key"
        stale = (tmp_path / "models" / "tmpinstall_x" / "pipeline" / "dit").as_posix()
        config = SimpleNamespace(
            path=str(model), submodels={SubModelType.Transformer: SimpleNamespace(path_or_prefix=stale)}
        )

        assert resolve_submodel_path(config, SubModelType.Transformer, model) == model / "dit"

    def test_a_missing_component_is_reported_inside_the_model_folder(self, tmp_path: Path) -> None:
        """When neither location exists, the failure names the installed model's folder rather than a
        long-gone staging path, which Transformers would misreport as an invalid Hub repo id."""
        missing_component = tmp_path / "tmpinstall_x" / "clip_encoder"
        installed_root = tmp_path / "pipeline"
        installed_root.mkdir()
        config = SimpleNamespace(
            path=installed_root.as_posix(),
            submodels={SubModelType.TextEncoder: SimpleNamespace(path_or_prefix=missing_component.as_posix())},
        )

        resolved = resolve_submodel_path(config, SubModelType.TextEncoder, installed_root / "text_encoder")

        assert resolved == installed_root / "clip_encoder"

    def test_it_falls_back_when_the_slot_was_not_discovered(self) -> None:
        """Configs persisted before submodel discovery existed carry no map."""
        fallback = Path("/models/pipeline/text_encoder")

        assert resolve_submodel_path(self._config(None), SubModelType.TextEncoder, fallback) == fallback
        assert resolve_submodel_path(self._config({}), SubModelType.TextEncoder, fallback) == fallback

    def test_it_falls_back_for_a_slot_the_map_does_not_cover(self) -> None:
        """A partial pipeline records only some components; the rest keep the conventional name."""
        config = self._config({SubModelType.VAE: SimpleNamespace(path_or_prefix="/models/pipeline/autoencoder")})
        fallback = Path("/models/pipeline/text_encoder")

        assert resolve_submodel_path(config, SubModelType.TextEncoder, fallback) == fallback

    def test_it_tolerates_a_config_without_a_submodels_attribute(self) -> None:
        """Most model configs have no `submodels` field at all."""
        fallback = Path("/models/single-file")

        assert resolve_submodel_path(SimpleNamespace(path="/x"), SubModelType.Transformer, fallback) == fallback


class TestGetSizeFs:
    """Cache admission must size the folder loading will actually read.

    `make_room()` runs before the component is constructed, so a size of 0 reserves nothing and the
    real model read lands on top of whatever was already resident.
    """

    @pytest.fixture(autouse=True)
    def _not_windows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # These sizes are the integer peaks. Windows adds a mapped-read demand, tested below.
        monkeypatch.setattr(memory_manager.MappedSafetensors, "applies", staticmethod(lambda: False))

    def _loader(self):
        from invokeai.backend.model_manager.load.load_default import ModelLoader

        loader = ModelLoader.__new__(ModelLoader)
        loader._torch_dtype = torch.float32
        loader._torch_device = torch.device("cpu")
        return loader

    def _flux_loader(self):
        from invokeai.backend.model_manager.load.model_loaders.flux import FluxCheckpointModel

        return object.__new__(FluxCheckpointModel)

    def _qwen_loader(self, model_format: ModelFormat):
        from invokeai.backend.model_manager.load.model_loaders.qwen_image import (
            QwenVLEncoderCheckpointLoader,
            QwenVLEncoderGGUFLoader,
        )

        loader_cls = (
            QwenVLEncoderCheckpointLoader if model_format is ModelFormat.Checkpoint else QwenVLEncoderGGUFLoader
        )
        return object.__new__(loader_cls)

    def _component(self, root: Path, name: str, size: int) -> Path:
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}", encoding="utf-8")
        (folder / "model.safetensors").write_bytes(b"\x00" * size)
        return folder

    def test_it_sizes_a_nonstandard_component_key(self, tmp_path: Path) -> None:
        self._component(tmp_path, "clip_encoder", 4096)
        config = SimpleNamespace(
            path=str(tmp_path),
            repo_variant=None,
            submodels={SubModelType.TextEncoder: SimpleNamespace(path_or_prefix="clip_encoder")},
        )

        size = self._loader().get_size_fs(config, tmp_path, SubModelType.TextEncoder)

        assert size >= 4096

    def test_the_conventional_layout_is_unchanged(self, tmp_path: Path) -> None:
        self._component(tmp_path, "text_encoder", 2048)
        config = SimpleNamespace(path=str(tmp_path), repo_variant=None, submodels=None)

        size = self._loader().get_size_fs(config, tmp_path, SubModelType.TextEncoder)

        assert size >= 2048

    def test_a_missing_component_still_sizes_to_zero(self, tmp_path: Path) -> None:
        """A diffusers pipeline that merely lacks a subfolder must keep returning 0."""
        (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
        config = SimpleNamespace(path=str(tmp_path), repo_variant=None, submodels=None)

        assert self._loader().get_size_fs(config, tmp_path, SubModelType.TextEncoder) == 0

    @pytest.mark.parametrize("model_format", [ModelFormat.Checkpoint, ModelFormat.GGUFQuantized])
    def test_qwen_vl_single_file_tokenizer_does_not_size_the_checkpoint(
        self, tmp_path: Path, model_format: ModelFormat
    ) -> None:
        """The checkpoint is unrelated to the vendored tokenizer loaded for this component."""
        checkpoint = tmp_path / "qwen_vl.safetensors"
        checkpoint.write_bytes(b"\x00" * 8192)
        config = SimpleNamespace(
            path=str(checkpoint),
            repo_variant=None,
            type=ModelType.QwenVLEncoder,
            format=model_format,
        )
        loader = self._qwen_loader(model_format)

        assert loader.get_size_fs(config, checkpoint, SubModelType.Tokenizer) == 0
        assert loader.get_size_fs(config, checkpoint, SubModelType.TextEncoder) == checkpoint.stat().st_size
        assert self._loader().get_size_fs(config, checkpoint, SubModelType.Tokenizer) == checkpoint.stat().st_size

    @pytest.mark.parametrize("model_format", [ModelFormat.Checkpoint, ModelFormat.GGUFQuantized])
    def test_qwen_vl_single_file_admits_cold_vendored_tokenizer_parse_then_skips_warm_parse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_format: ModelFormat
    ) -> None:
        """Cold admission reserves the vendored tokenizer folder's own bytes plus the family
        allowance; the checkpoint itself never sizes the tokenizer, and a warm cache skips the parse.
        The fixture counts the shipped tokenizer.json.gz and tokenizer_config.json, not the weight
        file. The expected bytes are independent of the production sizing helper."""
        from invokeai.backend.qwen2_5_vl import qwen2_5_vl_assets

        checkpoint = tmp_path / "qwen_vl.safetensors"
        checkpoint.write_bytes(b"\x00" * 8192)
        config = SimpleNamespace(
            path=str(checkpoint),
            repo_variant=None,
            type=ModelType.QwenVLEncoder,
            format=model_format,
        )
        loader = self._qwen_loader(model_format)

        tokenizer_dir = tmp_path / "tokenizer_assets"
        tokenizer_dir.mkdir()
        (tokenizer_dir / "tokenizer.json.gz").write_bytes(b"\0" * 1000)
        (tokenizer_dir / "tokenizer_config.json").write_bytes(b"\0" * 2000)
        (tokenizer_dir / "model.safetensors").write_bytes(b"\0" * 4096)
        monkeypatch.setattr(qwen2_5_vl_assets, "_TOKENIZER_DIR", tokenizer_dir)
        monkeypatch.setattr(
            qwen2_5_vl_assets.load_bundled_qwen2_5_vl_tokenizer, "cache_info", lambda: SimpleNamespace(currsize=0)
        )

        assert loader.get_size_fs(config, checkpoint, SubModelType.Tokenizer) == 0
        assert loader._get_host_bytes_needed(config, checkpoint, SubModelType.Tokenizer) == 3000 + 130 * 2**20

        monkeypatch.setattr(
            qwen2_5_vl_assets.load_bundled_qwen2_5_vl_tokenizer, "cache_info", lambda: SimpleNamespace(currsize=1)
        )
        assert loader.get_size_fs(config, checkpoint, SubModelType.Tokenizer) == 0
        assert loader._get_host_bytes_needed(config, checkpoint, SubModelType.Tokenizer) == 0

    def test_flux_bundle_sizes_only_the_selected_transformer_payload(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "flux-bundle.safetensors"
        marker = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
        save_file(
            {
                marker: torch.zeros(4),
                "model.diffusion_model.img_in.weight": torch.zeros(32),
                "text_encoders.clip.weight": torch.zeros(4096),
                "vae.decoder.weight": torch.zeros(4096),
            },
            checkpoint,
        )
        config = Main_Checkpoint_FLUX_Config.model_construct(
            path=str(checkpoint), variant=FluxVariantType.Dev, repo_variant=None, name="bundle"
        )

        selected = self._flux_loader().get_size_fs(config, checkpoint, SubModelType.Transformer)

        assert selected == (4 + 32) * torch.float32.itemsize

    def test_flux_bundle_reserves_selected_scale_conversion_bytes_separately(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "flux-bundle.safetensors"
        marker = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
        save_file(
            {
                marker: torch.zeros(4),
                "model.diffusion_model.double_blocks.0.img_attn.norm.query.scale": torch.zeros(32),
                "text_encoders.clip.scale": torch.zeros(4096),
                "vae.decoder.scale": torch.zeros(4096),
            },
            checkpoint,
        )
        config = Main_Checkpoint_FLUX_Config.model_construct(
            path=str(checkpoint), variant=FluxVariantType.Dev, repo_variant=None
        )

        selected_source_bytes = (4 + 32) * torch.float32.itemsize
        assert self._flux_loader()._get_load_size_estimates(
            config, checkpoint, SubModelType.Transformer, include_host=True
        ) == (
            selected_source_bytes,
            selected_source_bytes + (4 + 32) * 2,
        )

    def test_flux_non_bundle_does_not_reserve_scale_conversion_bytes(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "flux.safetensors"
        save_file({"double_blocks.0.img_attn.norm.key_norm.scale": torch.zeros(32)}, checkpoint)
        config = Main_Checkpoint_FLUX_Config.model_construct(
            path=str(checkpoint), variant=FluxVariantType.Dev, repo_variant=None
        )

        assert self._flux_loader()._get_load_size_estimates(
            config, checkpoint, SubModelType.Transformer, include_host=True
        ) == (checkpoint.stat().st_size, None)

    def test_flux_bundle_marker_counts_scale_conversion_even_when_all_keys_are_selected(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "flux-bundle.safetensors"
        marker = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
        save_file(
            {
                marker: torch.zeros(4),
                "model.diffusion_model.single_blocks.0.linear.scale": torch.zeros(8),
            },
            checkpoint,
        )
        config = Main_Checkpoint_FLUX_Config.model_construct(
            path=str(checkpoint), variant=FluxVariantType.Dev, repo_variant=None
        )

        selected_source_bytes = (4 + 8) * torch.float32.itemsize
        assert self._flux_loader()._get_load_size_estimates(
            config, checkpoint, SubModelType.Transformer, include_host=True
        ) == (
            selected_source_bytes,
            selected_source_bytes + (4 + 8) * torch.bfloat16.itemsize,
        )

    @pytest.mark.parametrize("include_host", [False, True])
    def test_flux_on_windows_reports_the_whole_file_mapping_with_or_without_host_admission(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_host: bool
    ) -> None:
        monkeypatch.setattr(memory_manager.MappedSafetensors, "applies", staticmethod(lambda: True))
        loader = self._flux_loader()
        monkeypatch.setattr(loader, "_decision", lambda *_: SimpleNamespace(layerwise_storage=False))
        marker = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
        bundle = tmp_path / "flux-bundle.safetensors"
        save_file({marker: torch.zeros(4), "text_encoders.clip.weight": torch.zeros(4096)}, bundle)
        plain = tmp_path / "flux.safetensors"
        save_file({"img_in.weight": torch.zeros(32)}, plain)
        config = Main_Checkpoint_FLUX_Config.model_construct(
            path=str(plain), variant=FluxVariantType.Dev, repo_variant=None
        )

        # A plain file: two mappings of it, built from the file's own size (below 1 GiB).
        size, demand = loader._get_load_size_estimates(
            config, plain, SubModelType.Transformer, include_host=include_host
        )
        assert (size, demand) == (plain.stat().st_size, memory_manager.MappedSafetensors(plain.stat().st_size, size))
        # A bundle: the whole file is mapped. Construction is the larger of the converted scales (none) and
        # min(1 GiB, file) = the file here.
        size, demand = loader._get_load_size_estimates(
            config, bundle, SubModelType.Transformer, include_host=include_host
        )
        assert size == 4 * torch.float32.itemsize
        expected_construction = bundle.stat().st_size
        assert demand == memory_manager.MappedSafetensors(bundle.stat().st_size, expected_construction)

    def test_flux_bundle_sizes_cache_and_host_peak_from_one_header(self, tmp_path: Path, monkeypatch) -> None:
        from invokeai.backend.model_manager.load.model_loaders import flux

        checkpoint = tmp_path / "flux-bundle.safetensors"
        marker = "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale"
        save_file(
            {
                marker: torch.zeros(4),
                "model.diffusion_model.img_in.weight": torch.zeros(32),
                "model.diffusion_model.single_blocks.0.linear.scale": torch.zeros(8),
                "text_encoders.clip.weight": torch.zeros(4096),
            },
            checkpoint,
        )
        config = Main_Checkpoint_FLUX_Config.model_construct(
            path=str(checkpoint), variant=FluxVariantType.Dev, repo_variant=None, name="bundle"
        )
        cache = AdmissionCache(integrated=True, headroom=2**20)
        loader = make_loader(flux.FluxCheckpointModel, cache)
        loader._load_model = MagicMock(return_value=object())  # type: ignore[method-assign]
        reads = MagicMock(wraps=flux.read_safetensors_header)
        monkeypatch.setattr(flux, "read_safetensors_header", reads)
        loader._load_and_cache(config, SubModelType.Transformer)

        selected = (4 + 32 + 8) * torch.float32.itemsize
        converted = (4 + 8) * torch.bfloat16.itemsize
        assert cache.requests == [(selected, selected + converted)]
        assert reads.call_count == 1


def test_cpu_path_load_succeeds_when_host_headroom_is_low(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.backend.model_manager.load.load_default import ModelLoader
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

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
    host_available = MagicMock(return_value=0)
    monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)
    loader = ModelLoader.__new__(ModelLoader)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    loader._ram_cache = cache
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda _config: tmp_path  # type: ignore[method-assign]
    loader.get_size_fs = lambda *_args: 123  # type: ignore[method-assign]
    loader._get_host_bytes_needed = lambda *_args: 2 * 1024**3  # type: ignore[method-assign]
    loader._load_model = MagicMock(return_value=torch.nn.Linear(1, 1))  # type: ignore[method-assign]
    loader._report_inert_fp8_request = lambda *_args: None  # type: ignore[method-assign]
    config = SimpleNamespace(
        base="base",
        type="type",
        name="model",
        key="model",
        path=str(tmp_path),
        repo_variant=None,
        submodels=None,
    )

    claim = None
    try:
        record, claim = loader._load_and_cache(config)
        assert record.cached_model.model is not None
        assert claim is not None
        host_available.assert_not_called()
    finally:
        if claim is not None:
            claim.release()
        cache.shutdown()


@pytest.mark.parametrize(
    ("model_gib", "refuses", "submodel_type", "loader_memory_error"),
    [
        (1, False, None, False),
        (3, True, None, False),
        (3, True, SubModelType.TextEncoder, False),
        (1, True, SubModelType.TextEncoder, True),
    ],
)
def test_generic_integrated_cold_load_uses_model_size_for_host_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_gib: int,
    refuses: bool,
    submodel_type: SubModelType | None,
    loader_memory_error: bool,
) -> None:
    """The model's own size is the host admission request: against 2 GiB of live headroom a 1 GiB
    cold load is admitted and a 3 GiB one refused. A host of 0 would refuse at any size and prove
    nothing about the sizing."""
    from invokeai.backend.model_manager.load.load_default import ModelLoader
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

    gib = 1024**3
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
    cache.memory_manager._release_allocator_blocks_for_reserve = lambda *_args, **_kwargs: False  # type: ignore[method-assign]
    host_available = MagicMock(return_value=2 * gib)
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
    monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)
    loader = ModelLoader.__new__(ModelLoader)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cuda:0")
    loader._ram_cache = cache
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda _config: tmp_path  # type: ignore[method-assign]
    loader.get_size_fs = lambda *_args: model_gib * gib  # type: ignore[method-assign]
    loader._load_model = MagicMock(return_value=torch.nn.Linear(1, 1))  # type: ignore[method-assign]
    loader._report_inert_fp8_request = lambda *_args: None  # type: ignore[method-assign]
    config = SimpleNamespace(
        base="base",
        type="type",
        name="Anima Dream XL",
        key="model",
        path=str(tmp_path),
        repo_variant=None,
        submodels=None,
        cpu_only=True,
    )

    claim = None
    try:
        if loader_memory_error:
            loader._load_model.side_effect = MemoryError("conversion allocation refused")  # type: ignore[attr-defined]
        if refuses:
            message = "conversion allocation refused" if loader_memory_error else "host memory"
            with pytest.raises(torch.OutOfMemoryError, match=message) as exc_info:
                loader._load_and_cache(config, submodel_type)
            assert type(exc_info.value) is torch.OutOfMemoryError
            # The user needs to recognize the refused model and component, including when a loader's
            # own in-memory allocation fails after the outer admission check passes.
            error_message = str(exc_info.value)
            assert error_message.count(config.name) == 1
            assert f"Loading model '{config.name}" in error_message
            if submodel_type is not None:
                model_name = f"{config.name} ({submodel_type.value})"
                assert error_message.count(model_name) == 1
            if loader_memory_error:
                loader._load_model.assert_called_once()  # type: ignore[attr-defined]
            else:
                loader._load_model.assert_not_called()  # type: ignore[attr-defined]
        else:
            record, claim = loader._load_and_cache(config, submodel_type)
            assert record.cached_model.model is not None
            loader._load_model.assert_called_once()  # type: ignore[attr-defined]
        # Integrated CUDA samples live headroom for the admission decision either way.
        assert host_available.called
    finally:
        if claim is not None:
            claim.release()
        cache.shutdown()


def _byte_level_cold_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headroom_bytes: int
) -> tuple[MagicMock, MagicMock, SimpleNamespace]:
    """A ModelLoader on an integrated-CUDA cache whose host headroom is pinned to `headroom_bytes`,
    sizing a 2 MiB model so admission is decided by exact bytes, not a ratio."""
    from invokeai.backend.model_manager.load.load_default import ModelLoader
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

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
    cache.memory_manager._release_allocator_blocks_for_reserve = lambda *_args, **_kwargs: False  # type: ignore[method-assign]
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: True)
    monkeypatch.setattr(memory_manager, "_host_memory_available", lambda: headroom_bytes)
    loader = ModelLoader.__new__(ModelLoader)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cuda:0")
    loader._ram_cache = cache
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda _config: tmp_path  # type: ignore[method-assign]
    loader.get_size_fs = lambda *_args: 2 * 1024**2  # type: ignore[method-assign]
    loader._report_inert_fp8_request = lambda *_args: None  # type: ignore[method-assign]
    loader._load_model = MagicMock(return_value=torch.nn.Linear(1, 1))  # type: ignore[attr-defined]
    config = SimpleNamespace(
        base="base",
        type="type",
        name="Byte model",
        key="model",
        path=str(tmp_path),
        repo_variant=None,
        submodels=None,
        cpu_only=True,
    )
    return loader, cache, config  # type: ignore[return-value]


@pytest.mark.parametrize(("headroom_bytes", "admitted"), [(2 * 1024**2, True), (2 * 1024**2 - 1, False)])
def test_integrated_cold_load_admits_exact_fit_and_refuses_a_one_byte_shortfall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headroom_bytes: int, admitted: bool
) -> None:
    """Host admission is byte-exact: exactly the model's size is admitted, one byte less is refused
    before the model is constructed. The refusal is exactly torch.OutOfMemoryError naming the model,
    caused by the admission MemoryError — the contract every loader's reservation relies on."""
    loader, cache, config = _byte_level_cold_loader(tmp_path, monkeypatch, headroom_bytes)
    claim = None
    try:
        if admitted:
            record, claim = loader._load_and_cache(config, None)
            assert record.cached_model.model is not None
            loader._load_model.assert_called_once()  # type: ignore[attr-defined]
        else:
            with pytest.raises(torch.OutOfMemoryError, match="Insufficient host memory") as exc_info:
                loader._load_and_cache(config, None)
            refusal = exc_info.value
            assert type(refusal) is torch.OutOfMemoryError
            assert str(refusal).count("Byte model") == 1
            assert str(refusal).startswith("Loading model 'Byte model' failed:")
            # Refusal precedes construction, so nothing was read or built.
            loader._load_model.assert_not_called()  # type: ignore[attr-defined]
            # The refusal is caused by the admission MemoryError, not a bare re-raise.
            assert isinstance(refusal.__cause__, MemoryError)
    finally:
        if claim is not None:
            claim.release()
        cache.shutdown()


@pytest.mark.parametrize("stage", ["construction", "cache_wrapper"])
@pytest.mark.parametrize("error_type", [MemoryError, torch.OutOfMemoryError])
def test_integrated_cold_load_translates_post_admission_allocation_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, error_type: type[Exception]
) -> None:
    """Both construction and cache wrapping can fail after a successful host admission."""
    loader, cache, config = _byte_level_cold_loader(tmp_path, monkeypatch, 2 * 1024**2)
    error = error_type("allocation failed")
    if stage == "construction":
        loader._load_model.side_effect = error
    else:
        monkeypatch.setattr(model_cache_module, "apply_custom_layers_to_model", MagicMock(side_effect=error))

    try:
        with pytest.raises(torch.OutOfMemoryError, match="allocation failed") as exc_info:
            loader._load_and_cache(config, SubModelType.TextEncoder)
        if error_type is MemoryError:
            assert type(exc_info.value) is torch.OutOfMemoryError
            assert str(exc_info.value) == f"Loading model 'Byte model (text_encoder)' failed: {error}"
            assert exc_info.value.__cause__ is error
        else:
            assert exc_info.value is error
        loader._load_model.assert_called_once()
        with pytest.raises(IndexError):
            cache.get(loader._get_cache_key(config, SubModelType.TextEncoder))
    finally:
        cache.shutdown()


def test_integrated_cold_load_cache_hit_does_not_admit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A warm cache entry is returned without a second admission: neither make_room nor construction
    runs, so a cache hit never re-sizes or re-reads the model."""
    loader, cache, config = _byte_level_cold_loader(tmp_path, monkeypatch, 2 * 1024**2)
    cache_key = loader._get_cache_key(config, None)
    cache.put(cache_key, torch.nn.Linear(1, 1))
    make_room = MagicMock(side_effect=AssertionError("cache hit must not admit"))
    loader._ram_cache.make_room = make_room  # type: ignore[method-assign]
    claim = None
    try:
        record, claim = loader._load_and_cache(config, None)
        assert record.cached_model.model is not None
        make_room.assert_not_called()
        loader._load_model.assert_not_called()  # type: ignore[attr-defined]
    finally:
        if claim is not None:
            claim.release()
        cache.shutdown()


@pytest.mark.parametrize(("integrated_cuda", "estimated"), [(False, False), (True, True)])
def test_cold_load_estimates_host_bytes_only_where_host_admission_applies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, integrated_cuda: bool, estimated: bool
) -> None:
    """A loader's host-peak estimate is consumed only by an integrated-CUDA cache
    (`_make_room_internal` discards the figure otherwise), so the cold-load path must not run the
    loader-specific estimation — potentially a full metadata parse — for other devices."""
    from invokeai.backend.model_manager.load.load_default import ModelLoader
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache

    gib = 1024**3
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
    host_available = MagicMock(return_value=2 * gib)
    monkeypatch.setattr(memory_manager, "device_is_integrated_cuda", lambda _device: integrated_cuda)
    monkeypatch.setattr(memory_manager, "_host_memory_available", host_available)
    loader = ModelLoader.__new__(ModelLoader)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cuda:0")
    loader._ram_cache = cache
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda _config: tmp_path  # type: ignore[method-assign]
    loader.get_size_fs = lambda *_args: 1 * gib  # type: ignore[method-assign]
    host_estimate = MagicMock(return_value=None)
    loader._get_host_bytes_needed = host_estimate  # type: ignore[method-assign]
    loader._load_model = MagicMock(return_value=torch.nn.Linear(1, 1))  # type: ignore[method-assign]
    loader._report_inert_fp8_request = lambda *_args: None  # type: ignore[method-assign]
    config = SimpleNamespace(
        base="base",
        type="type",
        name="Anima Dream XL",
        key="model",
        path=str(tmp_path),
        repo_variant=None,
        submodels=None,
        cpu_only=True,
    )

    claim = None
    try:
        record, claim = loader._load_and_cache(config)
        assert record.cached_model.model is not None
        assert host_estimate.called is estimated
        assert host_available.called is integrated_cuda
    finally:
        if claim is not None:
            claim.release()
        cache.shutdown()
