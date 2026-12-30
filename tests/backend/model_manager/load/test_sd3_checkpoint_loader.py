"""Native SD3 checkpoints through the config factory and registered transformer loader."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from diffusers.loaders.single_file_utils import convert_sd3_transformer_checkpoint_to_diffusers
from diffusers.models.transformers.transformer_sd3 import SD3Transformer2DModel
from pydantic import TypeAdapter
from safetensors.torch import save_file

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.backend.model_manager import model_on_disk
from invokeai.backend.model_manager.configs.factory import AnyModelConfig, ModelConfigFactory
from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError, NotAMatchError
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_SD3_Config
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry
from invokeai.backend.model_manager.load.model_loaders import sd3
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, SubModelType
from invokeai.backend.sd3 import safetensors_checkpoint
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from tests.backend.model_manager.load.sd3_gguf_fixture import TINY_CONFIG, mmdit_shapes
from tests.fixtures.loader_seams import Seam, prepare
from tests.fixtures.safetensors_files import record_reads

_BUNDLE = {
    "first_stage_model.decoder.conv_in.weight": torch.zeros(64, 64),
    "text_encoders.clip_l.transformer.text_model.embeddings.token_embedding.weight": torch.zeros(64, 64),
}
_OFFICIAL_PREFIX = "model.diffusion_model."
_QKV = "joint_blocks.0.x_block.attn.qkv.weight"


def _checkpoint_state(geometry: dict[str, Any], dtype: torch.dtype) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(17)
    return {
        key: ((1 if ".ln_" in key else 0) + 0.1 * torch.randn(shape, generator=generator)).to(dtype)
        for key, shape in mmdit_shapes(geometry).items()
        if geometry["qk_norm"] or ".ln_" not in key
    }


def _identify(path: Path):
    return ModelConfigFactory.from_model_on_disk(ModelOnDisk(path), {}, allow_unknown=True)


@pytest.mark.parametrize(
    ("prefix", "qk_norm", "dual_attention", "dtype"),
    [
        (_OFFICIAL_PREFIX, "rms_norm", (), torch.bfloat16),
        ("diffusion_model.", "rms_norm", (0, 1), torch.float16),
        ("", None, (), torch.float32),
    ],
    ids=["sd35-large", "sd35-medium", "sd3-medium"],
)
def test_native_mmdit_installs_and_matches_diffusers_on_cpu(
    tmp_path, monkeypatch, prefix, qk_norm, dual_attention, dtype
):
    geometry = {
        **TINY_CONFIG,
        "in_channels": 16,
        "out_channels": 16,
        "attention_head_dim": 64,
        "num_attention_heads": 1,
        "qk_norm": qk_norm,
        "dual_attention_layers": dual_attention,
    }
    state = _checkpoint_state(geometry, dtype)
    path = tmp_path / "weights.safetensors"
    saved = {f"{prefix}{key}": tensor for key, tensor in state.items()}
    if dual_attention:
        saved[f"{prefix}pos_embed"] = state["pos_embed"][0]
    save_file(saved | (_BUNDLE if prefix else {}), path)

    result = _identify(path)
    assert result.match_count == 1
    assert isinstance(result.config, Main_Checkpoint_SD3_Config)
    assert (result.config.base, result.config.type, result.config.format) == (
        BaseModelType.StableDiffusion3,
        ModelType.Main,
        ModelFormat.Checkpoint,
    )
    config = TypeAdapter(AnyModelConfig).validate_json(result.config.model_dump_json())
    assert isinstance(config, Main_Checkpoint_SD3_Config)

    log = record_reads(monkeypatch, safetensors_checkpoint.__name__, model_on_disk.__name__)
    loader_class, config, submodel = ModelLoaderRegistry.get_implementation(config, SubModelType.Transformer)
    run = prepare(Seam(loader_class, sd3, entry="_load_model", casts_fp8_storage=False), monkeypatch)
    target = sum(t.numel() * 4 for t in state.values())
    scratch = max(t.numel() * 4 for t in state.values())
    assert run.loader.get_size_fs(config, path, submodel) == target + scratch
    model = run.load(config, submodel)
    assert log.backends == ["pread"]
    reads = [key for event, key in log.events if event == "read"]
    assert set(reads) == set(saved) and len(reads) == len(saved)
    assert all(t.dtype is torch.float32 for t in model.state_dict().values())

    reference = SD3Transformer2DModel(**geometry)
    reference.load_state_dict(convert_sd3_transformer_checkpoint_to_diffusers({k: v.float() for k, v in state.items()}))
    for key, tensor in reference.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], tensor, atol=0, rtol=0)

    generator = torch.Generator().manual_seed(73)
    inputs = {
        "hidden_states": torch.randn(1, 16, 8, 8, generator=generator),
        "encoder_hidden_states": torch.randn(1, 5, 4096, generator=generator),
        "pooled_projections": torch.randn(1, 2048, generator=generator),
        "timestep": torch.tensor([500.0]),
    }
    with torch.inference_mode():
        actual = model(**inputs).sample
        expected = reference(**inputs).sample
    assert expected.abs().mean() > 0.01
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("joint_blocks.1.x_block.mlp.fc1.weight", None, "incomplete"),
        (_QKV, torch.zeros(191, 64), "has shape"),
        ("pos_embed", torch.zeros(2, 32, 64), "has shape"),
        ("x_embedder.proj.weight", torch.zeros(64, 16, 2, 1), "has shape"),
        ("x_embedder.proj.weight", torch.zeros(64, 16, 4), "'x_embedder.proj.weight' must have rank 4"),
        ("pos_embed", torch.zeros(1, 1, 64, 64), "'pos_embed' must have rank 2 or 3"),
        ("final_layer.linear.weight", torch.zeros(()), "'final_layer.linear.weight' must have rank 2"),
        (
            "joint_blocks.0.x_block.attn.ln_q.weight",
            torch.zeros(()),
            "'joint_blocks.0.x_block.attn.ln_q.weight' must have rank 1",
        ),
        (_QKV, torch.zeros(192, 64, dtype=torch.uint8), "dtype U8"),
        (_QKV, torch.zeros(192, 64).to(torch.float8_e4m3fn), "dtype F8_E4M3"),
        ("joint_blocks.90000000.extra", torch.zeros(1), "numbered consecutively"),
        ("unexpected.weight", torch.zeros(1), "no place"),
    ],
)
def test_incomplete_or_unsupported_native_transformer_is_refused_at_install(tmp_path, key, value, reason):
    geometry = {**TINY_CONFIG, "in_channels": 16, "out_channels": 16}
    state = _checkpoint_state(geometry, torch.float16)
    if value is None:
        del state[key]
    else:
        state[key] = value
    path = tmp_path / "weights.safetensors"
    save_file(state, path)

    result = _identify(path)

    assert result.config is None
    refusal = result.details[Main_Checkpoint_SD3_Config.__name__]
    assert isinstance(refusal, InvalidMatchError)
    assert reason in str(refusal)


def test_sd35_medium_missing_first_image_qkv_is_refused_at_install(tmp_path):
    geometry = {
        **TINY_CONFIG,
        "in_channels": 16,
        "out_channels": 16,
        "attention_head_dim": 64,
        "num_attention_heads": 1,
    }
    state = {key: torch.zeros(shape, dtype=torch.float16) for key, shape in mmdit_shapes(geometry).items()}
    path = tmp_path / "sd3.5_medium.safetensors"
    save_file(state, path)
    assert isinstance(_identify(path).config, Main_Checkpoint_SD3_Config)

    del state[_QKV]
    save_file(state, path)
    result = _identify(path)

    assert result.config is None
    refusal = result.details[Main_Checkpoint_SD3_Config.__name__]
    assert isinstance(refusal, InvalidMatchError)
    assert f"1 tensor(s) are missing, e.g. '{_QKV}'" in str(refusal)


def test_mixed_transformer_namespaces_are_refused(tmp_path):
    geometry = {**TINY_CONFIG, "in_channels": 16, "out_channels": 16}
    state = _checkpoint_state(geometry, torch.float16)
    path = tmp_path / "weights.safetensors"
    save_file({f"{_OFFICIAL_PREFIX}{key}": tensor for key, tensor in state.items()} | {_QKV: state[_QKV].clone()}, path)

    result = _identify(path)

    assert result.config is None
    refusal = result.details[Main_Checkpoint_SD3_Config.__name__]
    assert isinstance(refusal, InvalidMatchError)
    assert "outside the SD3 transformer prefix" in str(refusal)


def test_native_checkpoint_identification_and_sizing_open_only_the_header(tmp_path, monkeypatch):
    geometry = {**TINY_CONFIG, "in_channels": 16, "out_channels": 16}
    state = _checkpoint_state(geometry, torch.float16)
    path = tmp_path / "weights.safetensors"
    save_file(state | _BUNDLE, path)
    mod = ModelOnDisk(path)
    fields = ModelConfigFactory.build_common_fields(mod)

    log = record_reads(monkeypatch, safetensors_checkpoint.__name__, model_on_disk.__name__)
    config = Main_Checkpoint_SD3_Config.from_model_on_disk(mod, fields)
    assert log.events == []

    run = prepare(Seam(sd3.SD3CheckpointModel, sd3, entry="_load_model", casts_fp8_storage=False), monkeypatch)
    expected = (sum(t.numel() for t in state.values()) + max(t.numel() for t in state.values())) * 4
    assert run.loader.get_size_fs(config, path, SubModelType.Transformer) == expected
    assert log.events == []


def test_sd3_probe_declines_an_unrelated_checkpoint_without_mapping_it(tmp_path, monkeypatch):
    path = tmp_path / "other.safetensors"
    header = b'{"blocks.0.weight":["U8",[1],[0,1]]}'
    path.write_bytes(len(header).to_bytes(8, "little") + header + b"1")
    log = record_reads(monkeypatch, safetensors_checkpoint.__name__, model_on_disk.__name__)

    with pytest.raises(NotAMatchError, match="not look like a native SD3"):
        Main_Checkpoint_SD3_Config.from_model_on_disk(ModelOnDisk(path), {})
    assert log.events == []


def test_truncated_native_checkpoint_is_refused_at_install(tmp_path):
    geometry = {**TINY_CONFIG, "in_channels": 16, "out_channels": 16}
    path = tmp_path / "weights.safetensors"
    save_file(_checkpoint_state(geometry, torch.float16), path)
    with path.open("r+b") as checkpoint:
        checkpoint.truncate(path.stat().st_size - 1)

    result = _identify(path)

    assert result.config is None
    refusal = result.details[Main_Checkpoint_SD3_Config.__name__]
    assert isinstance(refusal, InvalidMatchError)
    assert "invalid safetensors file" in str(refusal)
    assert str(path) not in str(refusal)  # The installer prefixes the refusal with the model path.
    assert "tensor data extends past the end of the file" in str(refusal)


def test_corrupt_header_fallback_never_reads_past_the_format_limit(tmp_path, monkeypatch):
    declared = 100_000_001
    path = tmp_path / "oversized-header.safetensors"
    path.write_bytes(declared.to_bytes(8, "little"))
    reads = []

    class GuardedHeader:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def fileno(self):
            return 0

        def read(self, size):
            reads.append(size)
            assert size == 8, f"attempted bulk read of {size:,} bytes"
            return path.read_bytes()

    # safe_open sees the tiny real file. Only the fallback's fstat simulates a large file.
    monkeypatch.setattr(model_on_disk, "open", lambda *args, **kwargs: GuardedHeader(), raising=False)
    monkeypatch.setattr(model_on_disk, "os", SimpleNamespace(fstat=lambda fd: SimpleNamespace(st_size=declared + 8)))

    with safetensors_checkpoint.open_sd3_checkpoint(path) as opened:
        assert opened is None
    assert reads == [8]


def test_checkpoint_loader_refuses_other_file_types_and_submodels(tmp_path, monkeypatch):
    geometry = {**TINY_CONFIG, "in_channels": 16, "out_channels": 16}
    path = tmp_path / "weights.ckpt"
    save_file(_checkpoint_state(geometry, torch.float16), path)
    with pytest.raises(NotAMatchError, match="native SD3 MMDiT safetensors"):
        Main_Checkpoint_SD3_Config.from_model_on_disk(ModelOnDisk(path), {})

    config = Main_Checkpoint_SD3_Config.model_construct(key="weights", name="weights", path=str(path))
    run = prepare(Seam(sd3.SD3CheckpointModel, sd3, entry="_load_model", casts_fp8_storage=False), monkeypatch)
    with pytest.raises(ValueError, match="not a native SD3 safetensors"):
        run.load(config, SubModelType.Transformer)
    with pytest.raises(ValueError, match="loads only the transformer"):
        run.load(config, SubModelType.VAE)


def test_checkpoint_cache_key_and_cast_use_the_same_dtype_decision(tmp_path, monkeypatch):
    geometry = {**TINY_CONFIG, "in_channels": 16, "out_channels": 16}
    path = tmp_path / "weights.safetensors"
    save_file(_checkpoint_state(geometry, torch.float16), path)
    config = Main_Checkpoint_SD3_Config.model_construct(key="weights", name="weights", path=str(path))
    seam = Seam(sd3.SD3CheckpointModel, sd3, entry="_load_model", casts_fp8_storage=False)
    half, full = prepare(seam, monkeypatch), prepare(seam, monkeypatch)
    selected = iter([torch.bfloat16, torch.float32])
    monkeypatch.setattr(TorchDevice, "choose_torch_dtype", lambda device: next(selected))

    component = SubModelType.Transformer
    assert half.loader._get_cache_key(config, component).endswith("full-bfloat16")
    assert full.loader._get_cache_key(config, component).endswith("full-float32")
    assert half.load(config, component).dtype is torch.bfloat16
    assert full.load(config, component).dtype is torch.float32


def test_transformer_quantization_declared_only_in_metadata_is_refused(tmp_path):
    geometry = {**TINY_CONFIG, "in_channels": 16, "out_channels": 16}
    path = tmp_path / "weights.safetensors"
    state = _checkpoint_state(geometry, torch.float16)
    hints = {"layers": {_OFFICIAL_PREFIX + _QKV.removesuffix(".weight"): {"format": "int8_tensorwise"}}}
    save_file(
        {f"{_OFFICIAL_PREFIX}{key}": value for key, value in state.items()},
        path,
        metadata={"_quantization_metadata": json.dumps(hints)},
    )

    result = _identify(path)

    assert result.config is None
    refusal = result.details[Main_Checkpoint_SD3_Config.__name__]
    assert isinstance(refusal, InvalidMatchError)
    assert "declares quantization" in str(refusal)


def test_public_loader_reserves_the_cast_peak_once_and_reuses_the_model(tmp_path, monkeypatch):
    geometry = {**TINY_CONFIG, "in_channels": 16, "out_channels": 16}
    state = _checkpoint_state(geometry, torch.float32)
    path = tmp_path / "weights.safetensors"
    save_file(state, path)
    config = _identify(path).config
    assert isinstance(config, Main_Checkpoint_SD3_Config)
    loader_class, config, component = ModelLoaderRegistry.get_implementation(config, SubModelType.Transformer)
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(TorchDevice, "choose_torch_dtype", lambda device=None: torch.float16)

    cache = ModelCache(
        execution_device_working_mem_gb=1,
        max_ram_cache_size_gb=1,
        shared_cpu_weights=None,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=InvokeAILogger.get_logger("test"),
    )
    reservations = []
    real_make_room = cache.make_room

    def record_reservation(size, *, host_bytes_needed):
        reservations.append((size, host_bytes_needed))
        return real_make_room(size, host_bytes_needed=host_bytes_needed)

    monkeypatch.setattr(cache, "make_room", record_reservation)
    expected = sum(t.numel() * 2 for t in state.values()) + max(t.nbytes for t in state.values())
    try:
        loader = loader_class(InvokeAIAppConfig(models_dir=tmp_path), InvokeAILogger.get_logger("test"), cache)
        with loader.load_model(config, component) as model:
            assert isinstance(model, SD3Transformer2DModel)
            assert model.dtype is torch.float16
        with loader.load_model(config, component) as second:
            assert model is second
        assert reservations == [(expected, expected)]
    finally:
        cache.shutdown()
