"""The copy seam reuses family mappings and normal probes Diffusers-namespace outputs."""

import json
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.main import Main_Checkpoint_Krea2_Config, Main_Checkpoint_ZImage_Config
from invokeai.backend.model_manager.load import quantized_copy
from invokeai.backend.model_manager.taxonomy import Krea2VariantType, ZImageVariantType
from invokeai.backend.quantization.dense_weights import read_dense_weights
from invokeai.backend.quantization.fp8_scaled import INVOKEAI_GENERATED_FP8_HINT, QUANT_METADATA_KEY
from invokeai.backend.quantization.int8_convrot import dequantize_convrot_weight

_LAYER_SHAPE = (128, 256)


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
        "cap_embedder.0.weight": torch.ones((2, 2), dtype=torch.bfloat16),
    }


def _config(family: str, source_path) -> Main_Checkpoint_Krea2_Config | Main_Checkpoint_ZImage_Config:
    if family == "krea2":
        return Main_Checkpoint_Krea2_Config.model_construct(path=str(source_path), variant=Krea2VariantType.Turbo)
    return Main_Checkpoint_ZImage_Config.model_construct(path=str(source_path), variant=ZImageVariantType.Turbo)


def _fake_ram_cache(
    admissions: list[tuple[int, int]],
    *,
    execution_device: torch.device = torch.device("cpu"),
    host_admission_applies: bool = False,
    on_admit=None,
):
    def admit(cache_bytes: int, *, host_bytes_needed: int) -> None:
        admissions.append((cache_bytes, host_bytes_needed))
        on_admit and on_admit()

    memory_manager = SimpleNamespace(
        admit_construction=admit,
        host_admission_applies=lambda: host_admission_applies,
    )
    return SimpleNamespace(memory_manager=memory_manager, execution_device=execution_device)


@pytest.mark.parametrize("storage", ["fp8_scaled", "int8", "nvfp4"])
def test_krea2_export_scopes_markers_and_normal_probe_recognizes_output(monkeypatch, tmp_path, storage: str) -> None:
    from invokeai.backend.model_manager.load.model_loaders import krea2

    monkeypatch.setattr(krea2, "_build_krea2_transformer", lambda: _meta_model(_KreaTinyTransformer))
    source_path = tmp_path / "source_krea2.safetensors"
    save_file(
        _source_state_dict("krea2"),
        source_path,
        metadata={QUANT_METADATA_KEY: json.dumps({"layers": {"text_encoder.unrelated": {"format": "float8_e4m3fn"}}})},
    )
    config = _config("krea2", source_path)

    choices = quantized_copy.quantized_copy_options(config, source_path, execution_device=torch.device("cpu"))
    assert choices == {"fp8_scaled": None, "int8": None, "nvfp4": None}

    destination = tmp_path / f"krea2_{storage}.safetensors"
    admissions: list[tuple[int, int]] = []
    progress: list[float] = []
    quantized_copy.write_quantized_copy(
        config,
        source_path,
        destination,
        storage,
        ram_cache=_fake_ram_cache(admissions),
        check_cancelled=lambda: None,
        report_progress=progress.append,
    )

    assert admissions and progress[-1] == 1.0
    with safe_open(destination, framework="pt", device="cpu", backend="pread") as file:
        keys = set(file.keys())
        metadata = file.metadata() or {}
    assert not any(key.startswith("text_encoder.") for key in keys)
    if storage == "fp8_scaled":
        generated = json.loads(metadata[QUANT_METADATA_KEY])["layers"]
        assert set(generated) == {"transformer_blocks.0.attn.to_q"}
        assert generated[next(iter(generated))][INVOKEAI_GENERATED_FP8_HINT] is True
    else:
        assert "transformer_blocks.0.attn.to_q.comfy_quant" in keys

    classification = quantized_copy.ModelConfigFactory.from_model_on_disk(destination, allow_unknown=False)
    assert isinstance(classification.config, Main_Checkpoint_Krea2_Config)


def test_z_image_export_uses_diffusers_namespace_recognized_by_normal_probe(monkeypatch, tmp_path) -> None:
    from invokeai.backend.model_manager.load.model_loaders import z_image

    monkeypatch.setattr(z_image, "_build_z_image_transformer", lambda: _meta_model(_ZImageTinyTransformer))
    source_path = tmp_path / "source_z_image.safetensors"
    save_file(_source_state_dict("z_image"), source_path)
    config = _config("z_image", source_path)

    choices = quantized_copy.quantized_copy_options(config, source_path, execution_device=torch.device("cpu"))
    assert choices["fp8_scaled"] is None

    destination = tmp_path / "z_image_fp8.safetensors"
    quantized_copy.write_quantized_copy(
        config,
        source_path,
        destination,
        "fp8_scaled",
        ram_cache=_fake_ram_cache([]),
        check_cancelled=lambda: None,
        report_progress=lambda _progress: None,
    )
    classification = quantized_copy.ModelConfigFactory.from_model_on_disk(destination, allow_unknown=False)

    assert isinstance(classification.config, Main_Checkpoint_ZImage_Config)
    with safe_open(destination, framework="pt", device="cpu", backend="pread") as file:
        assert "layers.0.attention.to_q.weight" in file.keys()
        assert "layers.0.attention.to_q.weight_scale" in file.keys()


def test_export_uses_loader_safe_dtype_for_int8_overflow_fallback(monkeypatch, tmp_path) -> None:
    from invokeai.backend.model_manager.load.model_loaders import z_image

    monkeypatch.setattr(z_image, "_build_z_image_transformer", lambda: _meta_model(_ZImageTinyTransformer))
    monkeypatch.setattr(
        quantized_copy.TorchDevice,
        "choose_bfloat16_safe_dtype",
        lambda device: torch.float16 if device.type == "cuda" else torch.bfloat16,
    )
    generator = torch.Generator().manual_seed(73)
    to_q = torch.randn(_LAYER_SHAPE, generator=generator) * 5000
    to_q[:, 0] = 65504
    to_q = to_q.to(torch.float16)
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
    ram_cache = _fake_ram_cache([], execution_device=execution_device)

    # The production loader's FP16-safe execution device keeps this layer dense. CPU BF16 validation would pack it,
    # and decoding those codes to FP16 produces non-finite values.
    family = quantized_copy._family_for_config(config)

    def read_in_process(compute_dtype: torch.dtype):
        return read_dense_weights(
            source_path,
            _meta_model(_ZImageTinyTransformer),
            compute_dtype,
            storage="int8",
            device=execution_device,
            targets=family.targets,
            skip_patterns=(),
            reserve=lambda *_args, **_kwargs: None,
            select=family.select,
            convert=family.convert(),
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

    assert set(options) == {"fp8_scaled", "int8", "nvfp4"}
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
        _config(family, source_path), source_path, execution_device=torch.device("cuda")
    )

    assert "requires FP16 or BF16" in (options["fp8_scaled"] or "")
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

    ram_cache = _fake_ram_cache(
        [],
        execution_device=torch.device("cuda"),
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
                "fp8_scaled",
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

    ram_cache = _fake_ram_cache([], on_admit=assert_global_lock_held)

    def immediate_writer(*_args, **kwargs) -> None:
        assert not quantized_copy.MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
        kwargs["reserve"](0, host_bytes_needed=0)

    monkeypatch.setattr(quantized_copy, "write_quantized_checkpoint", immediate_writer)
    quantized_copy.write_quantized_copy(
        config,
        source_path,
        tmp_path / "copy.safetensors",
        "fp8_scaled",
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

    monkeypatch.setattr(
        quantized_copy.ModelLoaderRegistry,
        "get_implementation",
        classmethod(lambda _cls, model_config, submodel_type: (_Loader, model_config, submodel_type)),
    )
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
                "fp8_scaled",
                ram_cache=ram_cache,
                app_config=object(),
                probed_config=probed_config,
            )
    else:
        quantized_copy.verify_quantized_copy(
            source_config,
            staged_path,
            "fp8_scaled",
            ram_cache=ram_cache,
            app_config=object(),
            probed_config=probed_config,
        )

    assert observed["path"] == str(staged_path.resolve())
    assert observed["default_settings"] is None
    assert observed["key"] != probed_config.key
    assert cache_keys_dropped == [observed["key"]]
    assert observed["component"].value == "transformer"
