"""The copy seam reuses family mappings and normal probes Diffusers-namespace outputs."""

import json
import threading
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.backend.ltx2 import component_configs as ltx2_configs
from invokeai.backend.model_manager.configs.base import Config_Base
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Krea2_Config,
    Main_Checkpoint_LTX2_Config,
    Main_Checkpoint_SDXL_Config,
    Main_Checkpoint_ZImage_Config,
    Main_Config_Base,
    Main_Diffusers_LTX2_Config,
)
from invokeai.backend.model_manager.load import quantized_copy
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.taxonomy import (
    Krea2VariantType,
    LTX2VariantType,
    SubModelType,
    ZImageVariantType,
)
from invokeai.backend.quantization.dense_weights import DENSE_STORAGES, read_dense_weights
from invokeai.backend.quantization.fp8_scaled import INVOKEAI_GENERATED_FP8_HINT, QUANT_METADATA_KEY
from invokeai.backend.quantization.int8_convrot import dequantize_convrot_weight, read_comfy_quant_markers
from tests.backend.model_manager.load.ltx2_transformer_fixture import (
    K_QUANT_TRANSFORMER,
    official_name,
    tiny_transformer,
)
from tests.backend.model_manager.load.quantized_copy_cache import fake_ram_cache

_LAYER_SHAPE = (128, 256)


def test_quantized_copy_options_return_busy_when_meta_model_construction_lock_is_occupied() -> None:
    build_called = False

    def build_model() -> torch.nn.Module:
        nonlocal build_called
        build_called = True
        return torch.nn.Linear(1, 1)

    recipe = SimpleNamespace(build_model=build_model)

    with quantized_copy.MODEL_LOAD_LOCK.write_lock():
        with pytest.raises(quantized_copy.QuantizedCopyBusyError, match="Wait for it to finish"):
            quantized_copy._build_meta_model(recipe, wait_for_lock=False)

    assert not build_called
    assert quantized_copy.MODEL_LOAD_LOCK._writers_waiting == 0


def test_quantized_copy_model_construction_waits_for_global_lock_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    built = threading.Event()
    waiting = threading.Event()
    original_wait = quantized_copy.MODEL_LOAD_LOCK._cond.wait

    def build_model() -> torch.nn.Module:
        built.set()
        return torch.nn.Linear(1, 1)

    def observe_wait(timeout=None):
        if threading.current_thread().name == "copy-builder":
            waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(quantized_copy.MODEL_LOAD_LOCK._cond, "wait", observe_wait)
    result: list[torch.nn.Module] = []
    worker = threading.Thread(
        name="copy-builder",
        target=lambda: result.append(quantized_copy._build_meta_model(SimpleNamespace(build_model=build_model))),
    )
    try:
        with quantized_copy.MODEL_LOAD_LOCK.write_lock():
            worker.start()
            assert waiting.wait(timeout=2), "copy builder did not queue for the model construction lock"
            assert not built.is_set()
    finally:
        if worker.ident is not None:
            worker.join(timeout=2)

    assert not worker.is_alive()
    assert built.is_set()
    assert len(result) == 1


class _KreaTinyTransformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([torch.nn.Module()])
        self.transformer_blocks[0].attn = torch.nn.Module()
        self.transformer_blocks[0].attn.to_q = torch.nn.Linear(_LAYER_SHAPE[1], _LAYER_SHAPE[0], bias=False)


class _ZImageTinyTransformer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].attention = torch.nn.Module()
        self.layers[0].attention.to_q = torch.nn.Linear(_LAYER_SHAPE[1], _LAYER_SHAPE[0], bias=False)
        self.layers[0].attention.to_k = torch.nn.Linear(_LAYER_SHAPE[1], _LAYER_SHAPE[0], bias=False)


def _meta_model(model_type: type[torch.nn.Module]) -> torch.nn.Module:
    with torch.device("meta"):
        return model_type()


def _source_state_dict(family: str) -> dict[str, torch.Tensor]:
    weight = torch.randn(_LAYER_SHAPE, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(11))
    if family == "krea2":
        return {
            "transformer_blocks.0.attn.to_q.weight": weight,
            "text_fusion.layerwise_blocks.0.projector.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            "img_in.weight": torch.ones((2, 2), dtype=torch.bfloat16),
            # The source has an unrelated bundled FP8 encoder and hint. Neither belongs in the copy.
            "text_encoder.unrelated.weight": torch.ones((2, 2), dtype=torch.float8_e4m3fn),
            "text_encoder.unrelated.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        }
    return {
        "layers.0.attention.to_q.weight": weight,
        "layers.0.attention.to_k.weight": weight.clone(),
        "cap_embedder.0.weight": torch.ones((2, 2), dtype=torch.bfloat16),
    }


def _config(family: str, source_path) -> Main_Checkpoint_Krea2_Config | Main_Checkpoint_ZImage_Config:
    if family == "krea2":
        return Main_Checkpoint_Krea2_Config.model_construct(path=str(source_path), variant=Krea2VariantType.Turbo)
    return Main_Checkpoint_ZImage_Config.model_construct(path=str(source_path), variant=ZImageVariantType.Turbo)


def _ltx2_source(tmp_path, *, folder: bool, variant: LTX2VariantType, relative_config: bool = False):
    if folder:
        folder_path = tmp_path / "ltx2-folder"
        folder_path.mkdir()
        source_path = folder_path / "transformer.safetensors"
        config = Main_Diffusers_LTX2_Config.model_construct(
            path=folder_path.name if relative_config else str(folder_path),
            components={"transformer": source_path.name},
            components_only=False,
            generation="2.5",
            variant=variant,
        )
    else:
        source_path = tmp_path / "ltx2_source.safetensors"
        config = Main_Checkpoint_LTX2_Config.model_construct(
            path=source_path.name if relative_config else str(source_path),
            generation="2.5",
            variant=variant,
            fp8_storage=None,
        )
    state_dict = {
        official_name(key): tensor.detach().to(torch.bfloat16)
        for key, tensor in tiny_transformer(K_QUANT_TRANSFORMER, keyframe_embedding=True, seed=17).state_dict().items()
    }
    state_dict[official_name("video_embeddings_connector.learnable_registers")] = torch.ones(4, dtype=torch.bfloat16)
    save_file(state_dict, source_path, metadata={"model_version": "2.5.0"})
    return config, source_path


def _krea2_tiny_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from invokeai.backend.model_manager.load.model_loaders import krea2

    monkeypatch.setattr(krea2, "_build_krea2_transformer", lambda: _meta_model(_KreaTinyTransformer))
    source_path = tmp_path / "source_krea2.safetensors"
    save_file(
        _source_state_dict("krea2"),
        source_path,
        metadata={QUANT_METADATA_KEY: json.dumps({"layers": {"text_encoder.unrelated": {"format": "float8_e4m3fn"}}})},
    )
    return _config("krea2", source_path), source_path


def _z_image_tiny_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from invokeai.backend.model_manager.load.model_loaders import z_image

    monkeypatch.setattr(z_image, "_build_z_image_transformer", lambda: _meta_model(_ZImageTinyTransformer))
    source_path = tmp_path / "source_z_image.safetensors"
    save_file(_source_state_dict("z_image"), source_path)
    return _config("z_image", source_path), source_path


def _ltx2_tiny_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, folder: bool):
    monkeypatch.setattr(ltx2_configs, "LTX2_5_TRANSFORMER_CONFIG", K_QUANT_TRANSFORMER)
    return _ltx2_source(tmp_path, folder=folder, variant=LTX2VariantType.Dev)


# A tiny dense source per config class a copy can be written for. A new savable class must add its own here.
_TINY_SOURCES: dict[type, Callable[[Path, pytest.MonkeyPatch], tuple[object, Path]]] = {
    Main_Checkpoint_Krea2_Config: _krea2_tiny_source,
    Main_Checkpoint_ZImage_Config: _z_image_tiny_source,
    Main_Checkpoint_LTX2_Config: lambda tmp_path, monkeypatch: _ltx2_tiny_source(tmp_path, monkeypatch, folder=False),
    Main_Diffusers_LTX2_Config: lambda tmp_path, monkeypatch: _ltx2_tiny_source(tmp_path, monkeypatch, folder=True),
}


def _main_config_classes() -> list[type]:
    return [config_class for config_class in Config_Base.CONFIG_CLASSES if issubclass(config_class, Main_Config_Base)]


def _savable_config_classes() -> list[type]:
    """The config classes whose declared choices include a format a copy can be written in."""
    return sorted(
        (
            config_class
            for config_class in _main_config_classes()
            if config_class.WEIGHT_STORAGE_OPTIONS is not None
            and set(config_class.WEIGHT_STORAGE_OPTIONS) & set(DENSE_STORAGES)
        ),
        key=lambda config_class: config_class.__name__,
    )


def _loader_for(config_class: type) -> type[ModelLoader]:
    fields = config_class.model_fields
    key = ModelLoaderRegistry._to_registry_key(fields["base"].default, fields["type"].default, fields["format"].default)
    return ModelLoaderRegistry._registry[key]


def _recipe_loaders() -> set[type[ModelLoader]]:
    return {
        loader
        for loader in ModelLoaderRegistry._registry.values()
        if loader.dense_weights_recipe.__func__ is not ModelLoader.dense_weights_recipe.__func__
    }


def test_a_class_with_copy_formats_is_served_by_a_loader_with_a_recipe_and_conversely() -> None:
    savable_loaders = {_loader_for(config_class) for config_class in _savable_config_classes()}

    assert savable_loaders == _recipe_loaders()


@pytest.mark.parametrize("storage", DENSE_STORAGES)
@pytest.mark.parametrize("config_class", _savable_config_classes(), ids=lambda config_class: config_class.__name__)
def test_a_copy_of_every_savable_class_is_identified_and_loaded_by_its_loader(
    monkeypatch, tmp_path, config_class: type, storage: str
) -> None:
    if storage not in config_class.WEIGHT_STORAGE_OPTIONS:
        pytest.skip(f"{config_class.__name__} does not declare {storage}")
    if config_class not in _TINY_SOURCES:
        pytest.fail(f"{config_class.__name__} can be saved as a quantized copy but has no tiny source here.")
    config, source_path = _TINY_SOURCES[config_class](tmp_path, monkeypatch)
    assert storage in quantized_copy.quantized_copy_formats(config)
    destination = tmp_path / f"copy_{storage}.safetensors"
    ram_cache = fake_ram_cache([])

    quantized_copy.write_quantized_copy(
        config,
        source_path,
        destination,
        storage,
        ram_cache=ram_cache,
        check_cancelled=lambda: None,
        report_progress=lambda _progress: None,
    )
    recipe = quantized_copy._recipe_for_copy(config, source_path)
    probed = quantized_copy.ModelConfigFactory.from_model_on_disk(destination, allow_unknown=False).config
    assert type(probed) is recipe.output_config_type

    quantized_copy.verify_quantized_copy(
        config,
        destination,
        storage,
        ram_cache=ram_cache,
        app_config=InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path),
        probed_config=probed,
    )


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8", "nvfp4"])
def test_krea2_export_scopes_markers_and_normal_probe_recognizes_output(monkeypatch, tmp_path, storage: str) -> None:
    config, source_path = _krea2_tiny_source(tmp_path, monkeypatch)

    choices = quantized_copy.quantized_copy_options(config, source_path, execution_device=torch.device("cpu"))
    assert choices == {"fp8_invokeai": None, "int8": None, "nvfp4": None}

    destination = tmp_path / f"krea2_{storage}.safetensors"
    admissions: list[tuple[int, int]] = []
    progress: list[float] = []
    quantized_copy.write_quantized_copy(
        config,
        source_path,
        destination,
        storage,
        ram_cache=fake_ram_cache(admissions),
        check_cancelled=lambda: None,
        report_progress=progress.append,
    )

    assert admissions and progress[-1] == 1.0
    with safe_open(destination, framework="pt", device="cpu", backend="pread") as file:
        keys = set(file.keys())
        metadata = file.metadata() or {}
    assert not any(key.startswith("text_encoder.") for key in keys)
    if storage == "fp8_invokeai":
        generated = json.loads(metadata[QUANT_METADATA_KEY])["layers"]
        assert set(generated) == {"transformer_blocks.0.attn.to_q"}
        assert generated[next(iter(generated))][INVOKEAI_GENERATED_FP8_HINT] is True
    else:
        assert "transformer_blocks.0.attn.to_q.comfy_quant" in keys

    classification = quantized_copy.ModelConfigFactory.from_model_on_disk(destination, allow_unknown=False)
    assert isinstance(classification.config, Main_Checkpoint_Krea2_Config)


def test_z_image_export_uses_diffusers_namespace_recognized_by_normal_probe(monkeypatch, tmp_path) -> None:
    config, source_path = _z_image_tiny_source(tmp_path, monkeypatch)

    choices = quantized_copy.quantized_copy_options(config, source_path, execution_device=torch.device("cpu"))
    assert choices["fp8_invokeai"] is None

    destination = tmp_path / "z_image_fp8.safetensors"
    quantized_copy.write_quantized_copy(
        config,
        source_path,
        destination,
        "fp8_invokeai",
        ram_cache=fake_ram_cache([]),
        check_cancelled=lambda: None,
        report_progress=lambda _progress: None,
    )
    classification = quantized_copy.ModelConfigFactory.from_model_on_disk(destination, allow_unknown=False)

    assert isinstance(classification.config, Main_Checkpoint_ZImage_Config)
    with safe_open(destination, framework="pt", device="cpu", backend="pread") as file:
        assert "layers.0.attention.to_q.weight" in file.keys()
        assert "layers.0.attention.to_q.weight_scale" in file.keys()


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8", "nvfp4"])
@pytest.mark.parametrize(
    ("folder", "variant", "relative_config"),
    [
        (False, LTX2VariantType.Dev, False),
        (True, LTX2VariantType.Distilled, False),
        (False, LTX2VariantType.Dev, True),
        (True, LTX2VariantType.Distilled, True),
    ],
    ids=["checkpoint-dev", "full-folder-distilled", "relative-checkpoint-dev", "relative-folder-distilled"],
)
def test_ltx2_export_writes_standalone_official_keys_and_preserves_identity(
    monkeypatch, tmp_path, storage: str, folder: bool, variant: LTX2VariantType, relative_config: bool
) -> None:
    monkeypatch.setattr(ltx2_configs, "LTX2_5_TRANSFORMER_CONFIG", K_QUANT_TRANSFORMER)
    config, source_path = _ltx2_source(tmp_path, folder=folder, variant=variant, relative_config=relative_config)
    choices = quantized_copy.quantized_copy_options(config, source_path, execution_device=torch.device("cpu"))

    assert choices[storage] is None
    destination = tmp_path / f"ltx-2.5-{variant.value}-{storage}.safetensors"
    quantized_copy.write_quantized_copy(
        config,
        source_path,
        destination,
        storage,
        ram_cache=fake_ram_cache([]),
        check_cancelled=lambda: None,
        report_progress=lambda _progress: None,
    )

    with safe_open(destination, framework="pt", device="cpu", backend="pread") as file:
        keys = set(file.keys())
        metadata = file.metadata() or {}
    assert keys and all(key.startswith("model.diffusion_model.") for key in keys)
    assert "model.diffusion_model.keyframes_abs_pos_embedding" in keys
    assert not any(key.startswith(("transformer_blocks.", "video_vae.", "audio_vae.", "vocoder.")) for key in keys)
    assert not any("video_embeddings_connector" in key for key in keys)
    assert metadata["model_version"] == "2.5.0"
    if storage == "fp8_invokeai":
        layers = json.loads(metadata[QUANT_METADATA_KEY])["layers"]
        assert layers and all(path.startswith("model.diffusion_model.") for path in layers)
        assert all(hints[INVOKEAI_GENERATED_FP8_HINT] is True for hints in layers.values())
    else:
        markers = read_comfy_quant_markers(destination)
        assert markers and all(path.startswith("model.diffusion_model.") for path in markers)

    probed = quantized_copy.ModelConfigFactory.from_model_on_disk(destination, allow_unknown=False).config
    assert isinstance(probed, Main_Checkpoint_LTX2_Config)
    assert probed.generation == "2.5"
    assert probed.variant is variant
    quantized_copy._verify_storage_markers(destination, storage, quantized_copy._recipe_for_copy(config, source_path))
    verified = quantized_copy._probe_staged_checkpoint(config, destination, probed)
    assert verified.path == str(destination.resolve())
    assert verified.generation == config.generation
    assert verified.variant is variant


@pytest.mark.parametrize("source_kind", ["already-quantized", "mixed-layout", "malformed"], ids=str)
def test_ltx2_options_decline_non_dense_or_ambiguous_sources(monkeypatch, tmp_path, source_kind: str) -> None:
    monkeypatch.setattr(ltx2_configs, "LTX2_5_TRANSFORMER_CONFIG", K_QUANT_TRANSFORMER)
    config_path = tmp_path / "ltx-2.5-dev.safetensors"
    if source_kind == "malformed":
        config_path.write_bytes(b"not a safetensors file")
    else:
        state_dict = {
            official_name(key): tensor.detach().to(torch.bfloat16)
            for key, tensor in tiny_transformer(K_QUANT_TRANSFORMER, seed=23).state_dict().items()
        }
        selected_weight = official_name("transformer_blocks.0.attn1.to_q.weight")
        if source_kind == "already-quantized":
            state_dict[selected_weight] = state_dict[selected_weight].to(torch.float8_e4m3fn)
            state_dict[selected_weight.removesuffix(".weight") + ".weight_scale"] = torch.tensor(0.5)
        else:
            state_dict[selected_weight.removeprefix("model.diffusion_model.")] = state_dict[selected_weight].clone()
        save_file(state_dict, config_path, metadata={"model_version": "2.5.0"})
    config = Main_Checkpoint_LTX2_Config.model_construct(
        path=str(config_path), generation="2.5", variant=LTX2VariantType.Dev, fp8_storage=None
    )

    choices = quantized_copy.quantized_copy_options(config, config_path, execution_device=torch.device("cpu"))

    assert set(choices) == {"fp8_invokeai", "int8", "nvfp4"}
    assert all(reason is not None for reason in choices.values())


def test_ltx2_options_reject_unsupported_generation_and_components_only_folder(tmp_path) -> None:
    source_path = tmp_path / "ltx.safetensors"
    save_file({"weight": torch.ones((1,), dtype=torch.bfloat16)}, source_path)
    wrong_generation = Main_Checkpoint_LTX2_Config.model_construct(
        path=str(source_path), generation="2.3", variant=LTX2VariantType.Dev, fp8_storage=None
    )
    components_only = Main_Diffusers_LTX2_Config.model_construct(
        path=str(tmp_path), components={}, components_only=True, generation="2.5", variant=LTX2VariantType.Dev
    )

    wrong_generation_options = quantized_copy.quantized_copy_options(
        wrong_generation, source_path, execution_device=torch.device("cpu")
    )
    components_only_options = quantized_copy.quantized_copy_options(
        components_only, source_path, execution_device=torch.device("cpu")
    )

    # The refusal comes from the options the record's config class narrows, not from the recipe.
    for options in (wrong_generation_options, components_only_options):
        assert set(options) == set(DENSE_STORAGES)
        assert all("include no quantized format" in (reason or "") for reason in options.values())


def test_a_record_without_copy_formats_is_refused_for_every_format(tmp_path) -> None:
    source_path = tmp_path / "sdxl.safetensors"
    save_file({"weight": torch.ones((1,), dtype=torch.bfloat16)}, source_path)
    config = Main_Checkpoint_SDXL_Config.model_construct(path=str(source_path))

    options = quantized_copy.quantized_copy_options(config, source_path, execution_device=torch.device("cpu"))

    assert set(options) == set(DENSE_STORAGES)
    assert all("include no quantized format" in (reason or "") for reason in options.values())


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8", "nvfp4"])
def test_ltx2_quantized_copy_loads_through_registered_transformer_path(monkeypatch, tmp_path, storage: str) -> None:
    import safetensors.torch

    from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
    from invokeai.backend.model_manager.load import load_default
    from invokeai.backend.model_manager.load.model_loaders import ltx2
    from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
    from invokeai.backend.quantization.nvfp4 import NVFP4Linear
    from tests.fixtures.loader_seams import Seam, prepare

    monkeypatch.setattr(ltx2_configs, "LTX2_5_TRANSFORMER_CONFIG", K_QUANT_TRANSFORMER)
    if storage == "fp8_invokeai":
        monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args: True)
    source_config, source_path = _ltx2_source(tmp_path, folder=False, variant=LTX2VariantType.Dev)
    destination = tmp_path / f"ltx-2.5-dev-{storage}.safetensors"
    quantized_copy.write_quantized_copy(
        source_config,
        source_path,
        destination,
        storage,
        ram_cache=fake_ram_cache([]),
        check_cancelled=lambda: None,
        report_progress=lambda _progress: None,
    )
    probed = quantized_copy.ModelConfigFactory.from_model_on_disk(destination, allow_unknown=False).config
    assert isinstance(probed, Main_Checkpoint_LTX2_Config)
    probed.default_settings = MainModelDefaultSettings(weight_storage=storage)
    run = prepare(
        Seam(
            loader=ltx2.LTX2CheckpointModel,
            module=ltx2,
            entry="_load_model",
            load_file_host=safetensors.torch,
            compute_dtype=torch.float32,
            patches_device=True,
            casts_fp8_storage=False,
        ),
        monkeypatch,
    )

    model = run.load(probed, SubModelType.Transformer)

    layer = model.transformer_blocks[0].attn1.to_q
    assert all(not parameter.is_meta for parameter in model.parameters())
    if storage == "fp8_invokeai":
        assert layer.weight.dtype is torch.float8_e4m3fn
        assert layer.weight_scale.numel() == 1
    elif storage == "int8":
        assert isinstance(layer, Int8ConvrotLinear)
        assert layer.weight.dtype is torch.int8
    else:
        assert isinstance(layer, NVFP4Linear)
        assert layer.weight.dtype is torch.uint8


def test_ltx2_generated_fp8_decodes_on_unsupported_device(monkeypatch, tmp_path) -> None:
    import safetensors.torch

    from invokeai.backend.model_manager.load import load_default
    from invokeai.backend.model_manager.load.model_loaders import ltx2
    from tests.fixtures.loader_seams import Seam, prepare

    monkeypatch.setattr(ltx2_configs, "LTX2_5_TRANSFORMER_CONFIG", K_QUANT_TRANSFORMER)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_args: False)
    source_config, source_path = _ltx2_source(tmp_path, folder=False, variant=LTX2VariantType.Dev)
    destination = tmp_path / "ltx-2.5-dev-fp8_scaled.safetensors"
    quantized_copy.write_quantized_copy(
        source_config,
        source_path,
        destination,
        "fp8_invokeai",
        ram_cache=fake_ram_cache([]),
        check_cancelled=lambda: None,
        report_progress=lambda _progress: None,
    )
    probed = quantized_copy.ModelConfigFactory.from_model_on_disk(destination, allow_unknown=False).config
    assert isinstance(probed, Main_Checkpoint_LTX2_Config)
    run = prepare(
        Seam(
            loader=ltx2.LTX2CheckpointModel,
            module=ltx2,
            entry="_load_model",
            load_file_host=safetensors.torch,
            compute_dtype=torch.float32,
            patches_device=True,
            casts_fp8_storage=False,
        ),
        monkeypatch,
    )

    model = run.load(probed, SubModelType.Transformer)

    assert model.transformer_blocks[0].attn1.to_q.weight.dtype is torch.float32


def _int8_overflow_weight(generator: torch.Generator) -> torch.Tensor:
    weight = torch.randn(_LAYER_SHAPE, generator=generator) * 5000
    weight[:, 0] = 65504
    return weight.to(torch.float16)


def test_krea2_copy_rejects_int8_overflow_on_pre_ampere(monkeypatch, tmp_path) -> None:
    from invokeai.backend.model_manager.load.model_loaders import krea2
    from tests.backend.model_manager.load.test_krea2_loader_boundaries import _pre_ampere_gpu

    initialized = torch.cuda.is_initialized()
    device = _pre_ampere_gpu(monkeypatch)
    monkeypatch.setattr(krea2, "_build_krea2_transformer", lambda: _meta_model(_KreaTinyTransformer))
    source_path = tmp_path / "krea2.safetensors"
    destination = tmp_path / "copy.safetensors"
    weight = _int8_overflow_weight(torch.Generator().manual_seed(73))
    save_file({"transformer_blocks.0.attn.to_q.weight": weight}, source_path)
    config = _config("krea2", source_path)
    ram_cache = fake_ram_cache([], execution_device=device)

    def write() -> None:
        quantized_copy.write_quantized_copy(
            config,
            source_path,
            destination,
            "int8",
            ram_cache=ram_cache,
            check_cancelled=lambda: None,
            report_progress=lambda _progress: None,
        )

    # Both GPUs accept BF16, but Krea-2 decodes into FP16 on the older one. Its only layer must stay dense.
    with pytest.raises(ValueError, match="No INT8 weights could be encoded safely"):
        write()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device: (8, 0))
    write()
    assert "transformer_blocks.0.attn.to_q" in read_comfy_quant_markers(destination)
    assert torch.cuda.is_initialized() is initialized


def test_export_uses_loader_safe_dtype_for_int8_overflow_fallback(monkeypatch, tmp_path) -> None:
    from invokeai.backend.model_manager.load.model_loaders import z_image

    monkeypatch.setattr(z_image, "_build_z_image_transformer", lambda: _meta_model(_ZImageTinyTransformer))
    monkeypatch.setattr(
        quantized_copy.TorchDevice,
        "choose_bfloat16_safe_dtype",
        lambda device: torch.float16 if device.type == "cuda" else torch.bfloat16,
    )
    generator = torch.Generator().manual_seed(73)
    to_q = _int8_overflow_weight(generator)
    to_k = (torch.randn(_LAYER_SHAPE, generator=generator) * 0.05).to(torch.float16)
    source_path = tmp_path / "source_z_image_fp16.safetensors"
    save_file(
        {
            "layers.0.attention.to_q.weight": to_q,
            "layers.0.attention.to_k.weight": to_k,
        },
        source_path,
    )
    config = _config("z_image", source_path)
    execution_device = torch.device("cuda")
    ram_cache = fake_ram_cache([], execution_device=execution_device)

    # The production loader's FP16-safe execution device keeps this layer dense. CPU BF16 validation would pack it,
    # and decoding those codes to FP16 produces non-finite values.
    recipe = quantized_copy._recipe_for_copy(config, source_path)

    def read_in_process(compute_dtype: torch.dtype):
        return read_dense_weights(
            source_path,
            _meta_model(_ZImageTinyTransformer),
            compute_dtype,
            storage="int8",
            device=execution_device,
            targets=recipe.targets,
            skip_patterns=(),
            reserve=lambda *_args, **_kwargs: None,
            select=recipe.select,
            convert=recipe.convert(),
        )

    incorrect_bf16_result = read_in_process(torch.bfloat16)
    assert incorrect_bf16_result is not None
    q_key = "layers.0.attention.to_q.weight"
    q_scale_key = "layers.0.attention.to_q.weight_scale"
    assert incorrect_bf16_result.state_dict[q_key].dtype is torch.int8
    decoded_bf16_result = dequantize_convrot_weight(
        incorrect_bf16_result.state_dict[q_key],
        incorrect_bf16_result.state_dict[q_scale_key],
        True,
        torch.float16,
    )
    assert not torch.isfinite(decoded_bf16_result).all()

    expected = read_in_process(torch.float16)
    assert expected is not None
    assert expected.state_dict[q_key].dtype is torch.float16
    assert f"{q_key.removesuffix('.weight')}.comfy_quant" not in expected.state_dict
    destination = tmp_path / "z_image_int8_fp16.safetensors"
    quantized_copy.write_quantized_copy(
        config,
        source_path,
        destination,
        "int8",
        ram_cache=ram_cache,
        check_cancelled=lambda: None,
        report_progress=lambda _progress: None,
    )

    with safe_open(destination, framework="pt", device="cpu") as file:
        saved = {key: file.get_tensor(key) for key in file.keys()}
    assert set(saved) == set(expected.state_dict)
    for key, expected_tensor in expected.state_dict.items():
        torch.testing.assert_close(saved[key], expected_tensor, rtol=0, atol=0)
    assert saved[q_key].dtype is torch.float16
    assert torch.isfinite(saved[q_key]).all()
    assert saved["layers.0.attention.to_k.weight"].dtype is torch.int8


def test_malformed_safetensors_report_unavailable_copy_choices_without_device_probe(monkeypatch, tmp_path) -> None:
    from invokeai.backend.model_manager.load.model_loaders import z_image

    monkeypatch.setattr(z_image, "_build_z_image_transformer", lambda: _meta_model(_ZImageTinyTransformer))
    dtype_devices: list[torch.device] = []

    def cpu_dtype_only(device: torch.device) -> torch.dtype:
        dtype_devices.append(device)
        assert device.type == "cpu"
        return torch.bfloat16

    monkeypatch.setattr(quantized_copy.TorchDevice, "choose_bfloat16_safe_dtype", cpu_dtype_only)
    source_path = tmp_path / "malformed.safetensors"
    source_path.write_bytes(b"this is not a safetensors file")

    options = quantized_copy.quantized_copy_options(
        _config("z_image", source_path), source_path, execution_device=torch.device("cpu")
    )

    assert set(options) == {"fp8_invokeai", "int8", "nvfp4"}
    assert all(reason and "not valid safetensors" in reason for reason in options.values())
    assert dtype_devices == [torch.device("cpu")]


@pytest.mark.parametrize("family", ["krea2", "z_image"])
def test_fp32_loader_dtype_disables_fp8_and_int8_options(monkeypatch, tmp_path, family: str) -> None:
    from invokeai.backend.model_manager.load.model_loaders import krea2, z_image

    monkeypatch.setattr(krea2, "_build_krea2_transformer", lambda: _meta_model(_KreaTinyTransformer))
    monkeypatch.setattr(z_image, "_build_z_image_transformer", lambda: _meta_model(_ZImageTinyTransformer))

    def fp32_for_loader(device: torch.device) -> torch.dtype:
        return torch.bfloat16 if device.type == "cpu" else torch.float32

    monkeypatch.setattr(quantized_copy.TorchDevice, "choose_bfloat16_safe_dtype", fp32_for_loader)
    source_path = tmp_path / f"source_{family}.safetensors"
    save_file(_source_state_dict(family), source_path)

    options = quantized_copy.quantized_copy_options(
        _config(family, source_path), source_path, execution_device=torch.device("mps")
    )

    assert "requires FP16 or BF16" in (options["fp8_invokeai"] or "")
    assert "requires FP16 or BF16" in (options["int8"] or "")
    assert options["nvfp4"] is None


def test_integrated_host_admission_lock_covers_copy_output_construction(monkeypatch, tmp_path) -> None:
    from invokeai.backend.model_manager.load.model_loaders import krea2

    monkeypatch.setattr(krea2, "_build_krea2_transformer", lambda: _meta_model(_KreaTinyTransformer))
    monkeypatch.setattr(quantized_copy.TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.bfloat16)
    source_path = tmp_path / "source.safetensors"
    save_file(_source_state_dict("krea2"), source_path)
    config = _config("krea2", source_path)
    conversion_ready = threading.Barrier(2)
    competitor_ready = threading.Barrier(2)
    release_conversion = threading.Event()
    competitor_acquired = threading.Event()
    errors: list[BaseException] = []

    def assert_global_lock_held() -> None:
        assert quantized_copy.MODEL_LOAD_LOCK.write_lock_held_by_current_thread()

    ram_cache = fake_ram_cache(
        [],
        host_admission_applies=True,
        on_admit=assert_global_lock_held,
    )

    def blocking_writer(*_args, **kwargs) -> None:
        assert_global_lock_held()
        kwargs["reserve"](0, host_bytes_needed=0)
        conversion_ready.wait(timeout=3)
        if not release_conversion.wait(timeout=3):
            raise TimeoutError("copy writer was not released")

    monkeypatch.setattr(quantized_copy, "write_quantized_checkpoint", blocking_writer)

    def write_copy() -> None:
        try:
            quantized_copy.write_quantized_copy(
                config,
                source_path,
                tmp_path / "copy.safetensors",
                "fp8_invokeai",
                ram_cache=ram_cache,
                check_cancelled=lambda: None,
                report_progress=lambda _progress: None,
            )
        except BaseException as error:
            errors.append(error)

    def acquire_competitor_lock() -> None:
        competitor_ready.wait(timeout=3)
        with quantized_copy.MODEL_LOAD_LOCK.write_lock():
            competitor_acquired.set()

    writer_thread = threading.Thread(target=write_copy, daemon=True)
    writer_thread.start()
    try:
        conversion_ready.wait(timeout=3)
        competitor_thread = threading.Thread(target=acquire_competitor_lock, daemon=True)
        competitor_thread.start()
        competitor_ready.wait(timeout=3)
        assert not competitor_acquired.wait(timeout=0.05)
    finally:
        release_conversion.set()
    writer_thread.join(timeout=3)
    competitor_thread.join(timeout=3)

    assert not writer_thread.is_alive()
    assert not competitor_thread.is_alive()
    assert competitor_acquired.is_set()
    assert errors == []


def test_nonintegrated_export_admits_under_lock_but_does_not_hold_it_during_output(monkeypatch, tmp_path) -> None:
    from invokeai.backend.model_manager.load.model_loaders import krea2

    monkeypatch.setattr(krea2, "_build_krea2_transformer", lambda: _meta_model(_KreaTinyTransformer))
    monkeypatch.setattr(quantized_copy.TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.bfloat16)
    source_path = tmp_path / "source.safetensors"
    save_file(_source_state_dict("krea2"), source_path)
    config = _config("krea2", source_path)

    def assert_global_lock_held() -> None:
        assert quantized_copy.MODEL_LOAD_LOCK.write_lock_held_by_current_thread()

    ram_cache = fake_ram_cache([], on_admit=assert_global_lock_held)

    def immediate_writer(*_args, **kwargs) -> None:
        assert not quantized_copy.MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
        kwargs["reserve"](0, host_bytes_needed=0)

    monkeypatch.setattr(quantized_copy, "write_quantized_checkpoint", immediate_writer)
    quantized_copy.write_quantized_copy(
        config,
        source_path,
        tmp_path / "copy.safetensors",
        "fp8_invokeai",
        ram_cache=ram_cache,
        check_cancelled=lambda: None,
        report_progress=lambda _progress: None,
    )


@pytest.mark.parametrize("fail_load", [False, True], ids=["success", "loader-failure"])
def test_verification_drops_fresh_cache_key_after_success_or_failure(monkeypatch, tmp_path, fail_load: bool) -> None:
    staged_path = tmp_path / "verified_krea2.safetensors"
    metadata = {
        QUANT_METADATA_KEY: json.dumps(
            {
                "layers": {
                    "transformer_blocks.0.attn.to_q": {
                        "format": "float8_e4m3fn",
                        INVOKEAI_GENERATED_FP8_HINT: True,
                    }
                }
            }
        )
    }
    output = {
        "transformer_blocks.0.attn.to_q.weight": torch.ones(_LAYER_SHAPE, dtype=torch.float8_e4m3fn),
        "transformer_blocks.0.attn.to_q.weight_scale": torch.tensor(0.5, dtype=torch.float32),
        "text_fusion.layerwise_blocks.0.projector.weight": torch.ones((2, 2), dtype=torch.bfloat16),
        "img_in.weight": torch.ones((2, 2), dtype=torch.bfloat16),
    }
    save_file(output, staged_path, metadata=metadata)
    probed_config = quantized_copy.ModelConfigFactory.from_model_on_disk(staged_path, allow_unknown=False).config
    assert isinstance(probed_config, Main_Checkpoint_Krea2_Config)

    source_config = _config("krea2", tmp_path / "installed_source.safetensors")
    cache_keys_dropped: list[str] = []
    ram_cache = SimpleNamespace(drop_model=cache_keys_dropped.append)
    observed: dict[str, object] = {}

    class _Loaded:
        @contextmanager
        def model_in_ram(self):
            yield torch.nn.Linear(2, 2)

    class _Loader:
        def __init__(self, **_kwargs) -> None:
            pass

        def load_model(self, model_config, submodel_type):
            observed["key"] = model_config.key
            observed["path"] = model_config.path
            observed["default_settings"] = model_config.default_settings
            observed["component"] = submodel_type
            if fail_load:
                raise ValueError("synthetic loader refusal")
            return _Loaded()

    real_get_implementation = quantized_copy.ModelLoaderRegistry.get_implementation

    def get_implementation(_cls, model_config, submodel_type):
        # The staged copy loads through the fake loader; the source record still resolves its real recipe.
        if model_config is source_config:
            return real_get_implementation(model_config, submodel_type)
        return _Loader, model_config, submodel_type

    monkeypatch.setattr(quantized_copy.ModelLoaderRegistry, "get_implementation", classmethod(get_implementation))
    monkeypatch.setattr(
        quantized_copy.ModelConfigFactory,
        "from_model_on_disk",
        lambda *_args, **_kwargs: pytest.fail("verification repeated the staged normal probe"),
    )

    if fail_load:
        with pytest.raises(ValueError, match="synthetic loader refusal"):
            quantized_copy.verify_quantized_copy(
                source_config,
                staged_path,
                "fp8_invokeai",
                ram_cache=ram_cache,
                app_config=object(),
                probed_config=probed_config,
            )
    else:
        quantized_copy.verify_quantized_copy(
            source_config,
            staged_path,
            "fp8_invokeai",
            ram_cache=ram_cache,
            app_config=object(),
            probed_config=probed_config,
        )

    assert observed["path"] == str(staged_path.resolve())
    assert observed["default_settings"] is None
    assert observed["key"] != probed_config.key
    assert cache_keys_dropped == [observed["key"]]
    assert observed["component"].value == "transformer"
