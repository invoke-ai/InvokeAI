"""`load_qwen3_5_text_encoder` reads a checkpoint's language model and nothing else, from a file or shards.

Written against small safetensors files in the real key layouts: a transformers `Qwen3_5Model` save as
MOSS-Image ships it (`language_model.*` beside a `visual.*` tower, final norm included) and Anima-3.8B's
encoder (bare keys, a projection head under `norm.*`, the last layer without its MLP).
"""

import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.roles import view_as
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.model_manager.load.model_loaders import qwen3_5_encoder as loader_module
from invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder import (
    Qwen35EncoderCheckpointLoader,
    load_qwen3_5_text_encoder,
)
from invokeai.backend.model_manager.taxonomy import ModelType, Qwen35VariantType, SubModelType
from invokeai.backend.quantization import single_file_checkpoint
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.qwen3_5.qwen3_5_encoder import (
    _TOKENIZER_DIR,
    Qwen35Encoder,
    qwen3_5_text_config_from_config_json,
)
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.model_roles import text_llm_file
from tests.fixtures.quantized_payloads import (
    comfy_quant_marker,
    mxfp8_marker,
    mxfp8_tensors,
    nvfp4_signed_tensors,
    quantize_convrot,
    quantize_scaled_fp8,
)

_LAST = 3
_PROJECTION_HEAD = {"norm.0.weight": [8, 32], "norm.0.bias": [8], "norm.1.weight": [8], "norm.3.weight": [8, 8]}
_VISION_TOWER = {"visual.patch_embed.proj.weight": [16, 3, 2, 2], "visual.blocks.0.attn.qkv.weight": [48, 16]}


def _config(**overrides: int) -> Qwen3_5TextConfig:
    return qwen3_5_text_config_from_config_json(
        {
            "text_config": {
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_hidden_layers": _LAST + 1,  # three linear-attention layers, then full attention
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 8,
                "linear_value_head_dim": 8,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 0.25,
                    "mrope_section": [1, 1, 0],
                    "mrope_interleaved": True,
                },
                **overrides,
            }
        }
    )


def _reference(final_norm: bool, **overrides: int) -> Qwen35Encoder:
    torch.manual_seed(0)
    reference = Qwen35Encoder(_config(**overrides), final_norm=final_norm).eval()
    for parameter in reference.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    return reference


def _random(shapes: dict[str, list[int]]) -> dict[str, torch.Tensor]:
    return {key: torch.randn(shape) for key, shape in shapes.items()}


def _bytes(tensors: dict[str, torch.Tensor]) -> int:
    """What the load must reserve: every tensor at float32, the dtype the fixture loads at."""
    return sum(tensor.numel() * 4 for tensor in tensors.values())


@pytest.fixture
def loader(monkeypatch: pytest.MonkeyPatch) -> Qwen35EncoderCheckpointLoader:
    monkeypatch.setattr(loader_module.TorchDevice, "choose_torch_device", staticmethod(lambda: torch.device("cpu")))
    monkeypatch.setattr(
        loader_module.TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.float32)
    )
    loader = object.__new__(Qwen35EncoderCheckpointLoader)
    loader._ram_cache = admission_cache()
    loader._logger = logging.getLogger(__name__)
    loader._torch_device = torch.device("cpu")
    return loader


@pytest.fixture
def tensors_read(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every tensor the loader reads from disk, by checkpoint key."""
    read: list[str] = []
    real_safe_open = loader_module.safe_open

    class _Recorder:
        def __init__(self, file) -> None:
            self._file = file

        def keys(self) -> list[str]:
            return self._file.keys()

        def metadata(self) -> dict[str, str] | None:
            return self._file.metadata()

        def get_tensor(self, key: str) -> torch.Tensor:
            read.append(key)
            return self._file.get_tensor(key)

    @contextmanager
    def recording_safe_open(path, **kwargs) -> Iterator[_Recorder]:
        with real_safe_open(path, **kwargs) as file:
            yield _Recorder(file)

    monkeypatch.setattr(loader_module, "safe_open", recording_safe_open)
    return read


def _assert_loaded(model: Qwen35Encoder, expected: dict[str, torch.Tensor]) -> None:
    loaded = model.state_dict()
    assert loaded.keys() == expected.keys()
    for name, tensor in expected.items():
        assert torch.equal(loaded[name], tensor), name


def test_a_multimodal_export_loads_its_language_model_and_never_reads_the_vision_tower(
    tmp_path: Path, loader, tensors_read: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    reservations: list[dict[str, object]] = []
    reserve_for_load = single_file_checkpoint.reserve_for_load

    def record_reservation(*args: object, **kwargs: object) -> None:
        reservations.append(kwargs)
        reserve_for_load(*args, **kwargs)

    monkeypatch.setattr(single_file_checkpoint, "reserve_for_load", record_reservation)

    weights = _reference(final_norm=True).state_dict()
    path = tmp_path / "qwen3_5_9b.safetensors"
    save_file({**{f"language_model.{k}": v for k, v in weights.items()}, **_random(_VISION_TOWER)}, path)

    model = load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=False, what="test")

    _assert_loaded(model, weights)
    assert [key for key in tensors_read if not key.startswith("language_model.")] == []
    loader._ram_cache.make_room.assert_called_once()
    assert loader._ram_cache.make_room.call_args.args == (_bytes(weights),)
    # The reader reports the actual mmap-backed storages, rather than claiming that every selected tensor is mapped.
    mapped_storage_ids = reservations[0]["source_tensors_mapped"]
    assert isinstance(mapped_storage_ids, set)
    assert mapped_storage_ids


def test_an_fp8_file_is_never_mapped(tmp_path: Path, loader, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its tensors are read with pread, so no Windows commit check runs for it: listing them must not map it either."""
    weights = _reference(final_norm=True).state_dict()
    name = next(k for k in weights if k.endswith("q_proj.weight"))
    path = tmp_path / "fp8.safetensors"
    save_file({f"language_model.{k}": v.to(torch.float8_e4m3fn) if k == name else v for k, v in weights.items()}, path)
    backends: list[str] = []

    def record_open(*args, **kwargs):
        backends.append(kwargs.get("backend", "mmap"))
        return safe_open(*args, **kwargs)

    monkeypatch.setattr(loader_module, "safe_open", record_open)

    load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=False, what="test")

    assert backends == ["pread"]


def test_shards_load_as_one_checkpoint(tmp_path: Path, loader, tensors_read: list[str]) -> None:
    # The embedding and layer 0's linear attention -- what locates the language model -- sit in
    # different shards, so neither shard's keys alone identify it.
    weights = _reference(final_norm=True).state_dict()
    keys = {f"language_model.{k}": v for k, v in weights.items()}
    first = {k: v for k, v in keys.items() if k == "language_model.embed_tokens.weight" or ".layers.3." in k}
    second = {k: v for k, v in keys.items() if k not in first} | _random(_VISION_TOWER)
    save_file(first, tmp_path / "model-00001-of-00002.safetensors")
    save_file(second, tmp_path / "model-00002-of-00002.safetensors")
    shards = sorted(tmp_path.glob("*.safetensors"))

    model = load_qwen3_5_text_encoder(loader, shards, _config(), final_norm=True, keep_fp8=False, what="test")

    _assert_loaded(model, weights)
    assert [key for key in tensors_read if key.startswith("visual.")] == []
    loader._ram_cache.make_room.assert_called_once()
    assert loader._ram_cache.make_room.call_args.args == (_bytes(weights),)


def test_a_checkpoint_without_its_final_norm_is_refused_when_the_norm_is_read(tmp_path: Path, loader) -> None:
    weights = _reference(final_norm=True).state_dict()
    del weights["norm.weight"]
    path = tmp_path / "qwen3_5_9b.safetensors"
    save_file({f"language_model.{k}": v for k, v in weights.items()}, path)

    with pytest.raises(RuntimeError, match="norm.weight"):
        load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=False, what="test")


def test_a_layer_without_its_mlp_is_refused_when_the_last_hidden_state_is_read(tmp_path: Path, loader) -> None:
    # Only a reader of intermediate layers may run a layer attention-only; the last hidden state runs it whole.
    weights = {k: v for k, v in _reference(final_norm=True).state_dict().items() if f"layers.{_LAST}.mlp." not in k}
    path = tmp_path / "qwen3_5_9b.safetensors"
    save_file({f"language_model.{k}": v for k, v in weights.items()}, path)

    with pytest.raises(RuntimeError, match=f"layers.{_LAST}.mlp"):
        load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=False, what="test")


def test_anima_3_8b_s_encoder_runs_its_last_layer_attention_only(tmp_path: Path, loader) -> None:
    """Bare keys, no MLP (or its norm) on the last layer, and a projection head where the final norm would be."""
    reference = _reference(final_norm=False)
    weights = {
        k: v
        for k, v in reference.state_dict().items()
        if not k.startswith((f"layers.{_LAST}.mlp.", f"layers.{_LAST}.post_attention_layernorm."))
    }
    path = tmp_path / "qwen35_4b.safetensors"
    save_file(weights | _random(_PROJECTION_HEAD), path)

    model = load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=False, keep_fp8=False, what="test")

    _assert_loaded(model, weights)
    assert model.norm is None
    assert model.lacks_last_mlp
    input_ids = torch.randint(0, 64, (1, 9))
    (expected,) = reference(input_ids, (_LAST,), last_layer_attention_only=True)
    (output,) = model(input_ids, (_LAST,))
    torch.testing.assert_close(output, expected)
    loader._ram_cache.make_room.assert_called_once()
    assert loader._ram_cache.make_room.call_args.args == (_bytes(weights),)


@pytest.mark.parametrize(
    ("variant", "loads_the_norm"), [(Qwen35VariantType.Qwen35_4B, False), (Qwen35VariantType.Qwen35_9B, True)]
)
def test_the_variant_decides_whether_a_single_file_loads_the_final_norm(
    tmp_path: Path, loader, monkeypatch: pytest.MonkeyPatch, variant: Qwen35VariantType, loads_the_norm: bool
) -> None:
    """MOSS-Image reads the 9B after its final norm; Anima-3.8B reads the 4B's intermediate layers."""
    monkeypatch.setattr("invokeai.backend.qwen3_5.qwen3_5_encoder.qwen3_5_text_config", lambda _variant: _config())
    loader._keep_fp8_weights = lambda _config, _submodel: False
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model
    weights = _reference(final_norm=True).state_dict()
    path = tmp_path / "encoder.safetensors"
    save_file({f"language_model.{k}": v for k, v in weights.items()}, path)
    config = Qwen35Encoder_Checkpoint_Config.model_construct(path=str(path), name="encoder", variant=variant)

    model = loader._load_model(config, SubModelType.TextEncoder)

    assert isinstance(model, Qwen35Encoder)
    assert ("norm.weight" in model.state_dict()) is loads_the_norm
    assert not model.lacks_last_mlp


def test_a_text_llm_record_viewed_as_the_encoder_loads_the_same_language_model_as_an_encoder_record(
    tmp_path: Path, loader, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("invokeai.backend.qwen3_5.qwen3_5_encoder.qwen3_5_text_config", lambda _variant: _config())
    loader._keep_fp8_weights = lambda _config, _submodel: False
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model
    weights = _reference(final_norm=True).state_dict()
    path = tmp_path / "whole.safetensors"
    save_file({f"{_PREFIX}{k}": v for k, v in weights.items()} | _random({"lm_head.weight": [64, 32]}), path)
    record = text_llm_file("llm").model_copy(update={"path": str(path)})
    native = Qwen35Encoder_Checkpoint_Config.model_construct(
        path=str(path), name="encoder", variant=Qwen35VariantType.Qwen35_9B
    )

    from_view = loader._load_model(view_as(record, ModelType.Qwen35Encoder), SubModelType.TextEncoder)
    from_native = loader._load_model(native, SubModelType.TextEncoder)

    _assert_loaded(from_view, weights)
    _assert_loaded(from_native, weights)


def test_a_role_view_caches_each_storage_variant_under_its_record(
    tmp_path: Path, loader: Qwen35EncoderCheckpointLoader, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("invokeai.backend.qwen3_5.qwen3_5_encoder.qwen3_5_text_config", lambda _variant: _config())
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda device: device.type == "cuda")
    monkeypatch.setattr(
        loader_module.TorchDevice,
        "choose_bfloat16_safe_dtype",
        staticmethod(lambda device: torch.bfloat16 if device.type == "cuda" else torch.float32),
    )
    projection = "layers.0.mlp.gate_proj.weight"
    weights = _reference(final_norm=True).state_dict()
    weights[projection] = weights[projection].to(torch.float8_e4m3fn)
    path = tmp_path / "whole.safetensors"
    save_file({f"{_PREFIX}{key}": tensor for key, tensor in weights.items()}, path)
    key = "aaaaaaaa-1111-2222-3333-444444444444"
    record = text_llm_file(key).model_copy(update={"path": str(path)})
    encoder = view_as(record, ModelType.Qwen35Encoder)
    loader._app_config = MagicMock(log_memory_usage=False, models_path=tmp_path)
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=loader._logger,
    )
    loader._ram_cache = cache
    try:
        folded = loader.load_model(encoder, SubModelType.TextEncoder)
        # Only the capability decision uses the simulated device. Model buffers stay on CPU.
        loader._torch_device = torch.device("cuda:0")
        packed = loader.load_model(encoder, SubModelType.TextEncoder)

        with folded.model_in_ram() as model:
            assert model.state_dict()[projection].dtype is torch.float32
        with packed.model_in_ram() as model:
            assert model.state_dict()[projection].dtype is torch.float8_e4m3fn
            assert model.state_dict()["embed_tokens.weight"].dtype is torch.bfloat16
        assert folded._cache_record.key == f"{key}:text_encoder:as_qwen3_5_encoder:storage=full-float32"
        assert packed._cache_record.key == f"{key}:text_encoder:as_qwen3_5_encoder:storage=fp8-bfloat16"
        assert cache.cached_model_keys() == {key}
        assert cache.drop_model(key) == 2
    finally:
        cache.shutdown()


# -- ComfyUI's int8_tensorwise build: the whole vision-language model, of which the encoder reads the language model. --

_PREFIX = "model.language_model."
_GROUP = 16
# What the build quantizes in the language model: every decoder Linear but the Gated DeltaNet's `in_proj_a/b`, and the
# embedding, which is not a Linear.
_DENSE_LINEARS = ("in_proj_a", "in_proj_b")


def _quantizable(reference: Qwen35Encoder) -> list[str]:
    return ["embed_tokens"] + [
        name
        for name, module in reference.named_modules()
        if name.startswith("layers.") and isinstance(module, torch.nn.Linear) and not name.endswith(_DENSE_LINEARS)
    ]


def _int8_whole_model_file(reference: Qwen35Encoder) -> dict[str, torch.Tensor]:
    """The reference as the int8 build stores it, with the vision tower, LM head and MTP head beside it.

    The reference is left holding the round trip, which is what a correct load computes.
    """
    sd = {f"{_PREFIX}{key}": value.detach().clone() for key, value in reference.state_dict().items()}
    for path in _quantizable(reference):
        payload = quantize_convrot(sd[f"{_PREFIX}{path}.weight"], group_size=_GROUP)
        sd[f"{_PREFIX}{path}.weight"], sd[f"{_PREFIX}{path}.weight_scale"] = payload.codes, payload.scale
        sd[f"{_PREFIX}{path}.comfy_quant"] = _marker()
        # W8A8 builds ship an activation scale the dequantizing layers have nothing to apply to.
        sd[f"{_PREFIX}{path}.input_scale"] = torch.tensor(0.5)
        with torch.no_grad():
            reference.get_submodule(path).weight.copy_(payload.dequantized)
    for path, shape in {"model.visual.blocks.0.attn.qkv": (48, 16), "lm_head": (64, 32), "mtp.fc": (32, 64)}.items():
        payload = quantize_convrot(torch.randn(shape), group_size=_GROUP)
        sd[f"{path}.weight"], sd[f"{path}.weight_scale"] = payload.codes, payload.scale
        sd[f"{path}.comfy_quant"] = _marker()
    return sd


def _marker() -> torch.Tensor:
    return comfy_quant_marker({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": _GROUP})


@pytest.mark.parametrize("final_norm", [True, False], ids=["9b, final norm", "4b, intermediate layers"])
def test_an_int8_whole_model_file_computes_what_its_dequantized_weights_compute(
    tmp_path: Path, loader, tensors_read: list[str], final_norm: bool
) -> None:
    reference = _reference(final_norm=final_norm)
    path = tmp_path / "qwen3.5_int8_convrot.safetensors"
    save_file(_int8_whole_model_file(reference), path)

    model = load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=final_norm, keep_fp8=False, what="test")

    kept = {name for name, module in model.named_modules() if isinstance(module, Int8ConvrotLinear)}
    assert kept == set(_quantizable(reference)) - {"embed_tokens"}
    # The embedding is widened: `Qwen35Encoder.dtype` reads it, and an int8 table would hand out codes.
    assert model.dtype is torch.float32 and not isinstance(model.embed_tokens, Int8ConvrotLinear)
    # Dense where the file is dense.
    assert type(model.layers[0].linear_attn.in_proj_a) is torch.nn.Linear
    assert model.layers[0].linear_attn.conv1d.weight.dtype is torch.float32
    # Neither the vision tower, the LM head nor the MTP head is read.
    assert all(key.startswith(_PREFIX) for key in tensors_read)

    input_ids = torch.randint(0, 64, (1, 9))
    if final_norm:
        expected = reference.last_hidden_state(input_ids)
        output = model.last_hidden_state(input_ids)
    else:
        (expected,) = reference(input_ids, (_LAST,))
        (output,) = model(input_ids, (_LAST,))
    assert expected.abs().max() > 0.1
    torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-5)
    # One reservation, for what the load ends with: marked Linears stay one byte per weight, and the activation
    # scales are not loaded.
    loader._ram_cache.make_room.assert_called_once()
    assert loader._ram_cache.make_room.call_args.args == (
        sum(t.nelement() * t.element_size() for t in model.state_dict().values()),
    )


def test_int8_precision_hint_survives_shard_merge_and_language_prefix_removal(tmp_path: Path, loader) -> None:
    sd = _int8_whole_model_file(_reference(final_norm=True))
    layer = f"{_PREFIX}layers.0.mlp.gate_proj"
    first, second = tmp_path / "first.safetensors", tmp_path / "second.safetensors"
    for shard, data, hint in ((first, {f"{layer}.weight": sd.pop(f"{layer}.weight")}, True), (second, sd, False)):
        header = {
            layer: {"full_precision_matrix_mult": hint},
            "model.visual.other": {"format": "float8_e4m3fn", "full_precision_matrix_mult": "unrelated"},
        }
        save_file(data, shard, metadata={"_quantization_metadata": json.dumps({"layers": header})})

    model = load_qwen3_5_text_encoder(loader, [first, second], _config(), final_norm=True, keep_fp8=False, what="test")

    assert model.layers[0].mlp.gate_proj.full_precision_matmul
    assert not model.layers[0].mlp.up_proj.full_precision_matmul


@pytest.mark.parametrize("sharded", [False, True], ids=["single_file", "sharded"])
def test_mixed_int8_and_raw_fp8_keeps_the_fp8_precision_hint(
    tmp_path: Path, loader, monkeypatch: pytest.MonkeyPatch, sharded: bool
) -> None:
    from invokeai.backend.quantization import fp8_scaled

    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", True)
    loader._fp8_kept_reason = lambda: "test safety hint"
    reference = _reference(final_norm=True)
    sd = _int8_whole_model_file(reference)
    layer = f"{_PREFIX}layers.0.mlp.gate_proj"
    sd[f"{layer}.weight"] = reference.layers[0].mlp.gate_proj.weight.detach().clone().to(torch.float8_e4m3fn)
    for suffix in (".weight_scale", ".input_scale", ".comfy_quant"):
        del sd[f"{layer}{suffix}"]

    header = {
        "layers": {
            layer: {"format": "float8_e4m3fn", "full_precision_matrix_mult": True},
        }
    }
    if sharded:
        fp8_path, int8_path = tmp_path / "fp8.safetensors", tmp_path / "int8.safetensors"
        fp8_file = {f"{layer}.weight": sd.pop(f"{layer}.weight")}
        save_file(fp8_file, fp8_path, metadata={"_quantization_metadata": json.dumps(header)})
        save_file(sd, int8_path)
        files = [fp8_path, int8_path]
    else:
        path = tmp_path / "mixed.safetensors"
        save_file(sd, path, metadata={"_quantization_metadata": json.dumps(header)})
        files = [path]

    model = load_qwen3_5_text_encoder(loader, files, _config(), final_norm=True, keep_fp8=True, what="test")

    projection = model.layers[0].mlp.gate_proj
    assert projection.weight.dtype is torch.float8_e4m3fn
    assert projection._fp8_full_precision_matmul


def test_a_dense_whole_model_file_loads_the_same_language_model_as_an_encoder_export(
    tmp_path: Path, loader, tensors_read: list[str]
) -> None:
    weights = _reference(final_norm=True).state_dict()
    path = tmp_path / "qwen3.5_9b_bf16.safetensors"
    save_file(
        {f"{_PREFIX}{k}": v for k, v in weights.items()}
        | _random(
            {"lm_head.weight": [64, 32], "mtp.fc.weight": [32, 64], "model.visual.blocks.0.attn.qkv.weight": [48, 16]}
        ),
        path,
    )

    model = load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=False, what="test")

    _assert_loaded(model, weights)
    assert all(key.startswith(_PREFIX) for key in tensors_read)


def test_an_int8_layer_without_an_int8_tensorwise_marker_is_refused(tmp_path: Path, loader) -> None:
    reference = _reference(final_norm=True)
    file = _int8_whole_model_file(reference)
    layer = f"{_PREFIX}layers.0.mlp.gate_proj"
    del file[f"{layer}.comfy_quant"]
    path = tmp_path / "qwen3.5_9b_int8_convrot.safetensors"
    header = {"layers": {layer: {"format": "int8_tensorwise", "convrot": True, "full_precision_matrix_mult": True}}}
    save_file(file, path, metadata={"_quantization_metadata": json.dumps(header)})

    with pytest.raises(ValueError, match="no readable int8_tensorwise marker"):
        load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=False, what="test")
    loader._ram_cache.make_room.assert_not_called()


def test_an_unmarked_int8_weight_for_an_unused_module_is_ignored(tmp_path: Path, loader) -> None:
    weights = _reference(final_norm=True).state_dict()
    path = tmp_path / "qwen3.5_9b.safetensors"
    save_file(
        {f"{_PREFIX}{key}": value for key, value in weights.items()}
        | {f"{_PREFIX}layers.0.mlp.training_projection.weight": torch.zeros(32, 32, dtype=torch.int8)},
        path,
    )

    model = load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=False, what="test")

    _assert_loaded(model, weights)


def test_a_w4a8_layer_is_refused_naming_its_format(tmp_path: Path, loader) -> None:
    reference = _reference(final_norm=True)
    file = _int8_whole_model_file(reference)
    file[f"{_PREFIX}layers.0.mlp.gate_proj.comfy_quant"] = comfy_quant_marker({"format": "asym_w4a8_int8"})
    path = tmp_path / "qwen3.5_9b_w4a8.safetensors"
    save_file(file, path)

    with pytest.raises(ValueError, match="asym_w4a8_int8"):
        load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=False, what="test")
    loader._ram_cache.make_room.assert_not_called()


# -- ComfyUI's float8 builds: scaled fp8, mxfp8 and nvfp4. --

_GATE = "layers.0.mlp.gate_proj"
# Wide enough for one whole nvfp4 and mxfp8 scale tile.
_WIDE = {"hidden_size": 128, "intermediate_size": 128}


def _whole_model(reference: Qwen35Encoder) -> dict[str, torch.Tensor]:
    return {f"{_PREFIX}{key}": value.detach().clone() for key, value in reference.state_dict().items()}


def _header(formats: dict[str, dict]) -> dict[str, str]:
    return {"_quantization_metadata": json.dumps({"format_version": "1.0", "layers": formats})}


def _assert_encodes_like(model: Qwen35Encoder, reference: Qwen35Encoder) -> None:
    apply_custom_layers_to_model(model)
    input_ids = torch.randint(0, 64, (1, 9))
    expected = reference.last_hidden_state(input_ids)
    assert expected.abs().max() > 0.1
    torch.testing.assert_close(model.last_hidden_state(input_ids), expected, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("keep_fp8", [True, False], ids=["kept", "folded"])
@pytest.mark.parametrize("evidence", ["marker", "header", "scales only"])
def test_a_scaled_fp8_whole_model_file_encodes_like_its_decoded_weights(
    tmp_path: Path, loader, tensors_read: list[str], evidence: str, keep_fp8: bool
) -> None:
    """Every Linear, `in_proj_a/b` included, and the embedding are quantized, as the published 9B builds do."""
    reference = _reference(final_norm=True)
    sd = _whole_model(reference)
    linears = {name for name, module in reference.named_modules() if isinstance(module, torch.nn.Linear)}
    formats = {}
    for path in [*linears, "embed_tokens"]:
        payload = quantize_scaled_fp8(sd[f"{_PREFIX}{path}.weight"])
        sd[f"{_PREFIX}{path}.weight"], sd[f"{_PREFIX}{path}.weight_scale"] = payload.codes, payload.scale
        sd[f"{_PREFIX}{path}.input_scale"] = torch.tensor(0.5)
        formats[f"{_PREFIX}{path}"] = {"format": "float8_e4m3fn"}
        with torch.no_grad():
            reference.get_submodule(path).weight.copy_(payload.dequantized)
    head = quantize_scaled_fp8(torch.randn(64, 32))
    sd |= {"lm_head.weight": head.codes, "lm_head.weight_scale": head.scale}
    formats["lm_head"] = {"format": "float8_e4m3fn"}
    if evidence == "marker":
        sd |= {f"{path}.comfy_quant": comfy_quant_marker(entry) for path, entry in formats.items()}
    path = tmp_path / "qwen3.5_9b_fp8_scaled.safetensors"
    save_file(sd, path, metadata=_header(formats) if evidence == "header" else None)

    model = load_qwen3_5_text_encoder(loader, [path], _config(), final_norm=True, keep_fp8=keep_fp8, what="test")

    kept = {name for name, tensor in model.named_parameters() if tensor.dtype is torch.float8_e4m3fn}
    assert kept == ({f"{name}.weight" for name in linears} if keep_fp8 else set())
    assert model.dtype is torch.float32
    if keep_fp8:
        # Held in float8, multiplied in the compute dtype: the fp8 matmul would quantize the activations too.
        assert all(model.get_submodule(name)._fp8_full_precision_matmul is True for name in linears)
    assert all(key.startswith(_PREFIX) for key in tensors_read)
    _assert_encodes_like(model, reference)


def test_a_raw_fp8_file_stays_in_float8_where_the_device_can_store_it(
    tmp_path: Path, loader, monkeypatch: pytest.MonkeyPatch
) -> None:
    """How Anima-3.8B's encoder ships. Storage alone decides here: the fp8 matmul is off."""
    monkeypatch.setattr("invokeai.backend.qwen3_5.qwen3_5_encoder.qwen3_5_text_config", lambda _variant: _config())
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: False)
    reference = _reference(final_norm=False)
    linears = {f"{name}.weight" for name, m in reference.named_modules() if isinstance(m, torch.nn.Linear)}
    path = tmp_path / "qwen35_4b.safetensors"
    save_file({k: v.to(torch.float8_e4m3fn) if k in linears else v for k, v in reference.state_dict().items()}, path)
    input_ids = torch.randint(0, 64, (1, 9))
    outputs, sizes = {}, {}
    for supported in (True, False):
        monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _d, _logger, answer=supported: answer)
        loader._ram_cache = admission_cache()
        # A new record per device, so the first one's storage decision is not reused.
        config = Qwen35Encoder_Checkpoint_Config.model_construct(
            path=str(path), name="encoder", variant=Qwen35VariantType.Qwen35_4B
        )

        model = loader._load_model(config, SubModelType.TextEncoder)

        assert isinstance(model, Qwen35Encoder)
        kept = {name for name, tensor in model.named_parameters() if tensor.dtype is torch.float8_e4m3fn}
        assert kept == (linears if supported else set())
        sizes[supported] = sum(t.nelement() * t.element_size() for t in model.state_dict().values())
        assert loader._ram_cache.make_room.call_args.args == (sizes[supported],)
        apply_custom_layers_to_model(model)
        (outputs[supported],) = model(input_ids, (_LAST,))

    assert sizes[False] - sizes[True] == 3 * sum(reference.get_parameter(name).numel() for name in linears)
    assert outputs[False].abs().max() > 0.1
    assert torch.equal(outputs[True], outputs[False])


@pytest.mark.parametrize("evidence", ["marker", "header"])
def test_nvfp4_layers_stay_packed_beside_scaled_fp8_ones(tmp_path: Path, loader, evidence: str) -> None:
    reference = _reference(final_norm=True, **_WIDE)
    sd = _whole_model(reference)
    nvfp4, decoded = nvfp4_signed_tensors(f"{_PREFIX}{_GATE}", torch.rand(128, 128) > 0.5)
    fp8_path = "layers.0.mlp.up_proj"
    fp8 = quantize_scaled_fp8(sd[f"{_PREFIX}{fp8_path}.weight"])
    sd |= nvfp4 | {f"{_PREFIX}{fp8_path}.weight": fp8.codes, f"{_PREFIX}{fp8_path}.weight_scale": fp8.scale}
    formats = {f"{_PREFIX}{_GATE}": {"format": "nvfp4"}, f"{_PREFIX}{fp8_path}": {"format": "float8_e4m3fn"}}
    if evidence == "marker":
        sd |= {f"{path}.comfy_quant": comfy_quant_marker(entry) for path, entry in formats.items()}
    with torch.no_grad():
        reference.get_submodule(_GATE).weight.copy_(decoded)
        reference.get_submodule(fp8_path).weight.copy_(fp8.dequantized)
    path = tmp_path / "qwen3.5_9b_nvfp4.safetensors"
    save_file(sd, path, metadata=_header(formats) if evidence == "header" else None)

    model = load_qwen3_5_text_encoder(loader, [path], _config(**_WIDE), final_norm=True, keep_fp8=True, what="test")

    assert [name for name, module in model.named_modules() if isinstance(module, NVFP4Linear)] == [_GATE]
    assert model.get_submodule(fp8_path).weight.dtype is torch.float8_e4m3fn
    _assert_encodes_like(model, reference)


def test_an_nvfp4_layer_nothing_names_is_refused_before_room_is_reserved(tmp_path: Path, loader) -> None:
    sd = _whole_model(_reference(final_norm=True, **_WIDE))
    sd |= nvfp4_signed_tensors(f"{_PREFIX}{_GATE}", torch.rand(128, 128) > 0.5)[0]
    path = tmp_path / "qwen3.5_9b_nvfp4.safetensors"
    save_file(sd, path)

    with pytest.raises(ValueError, match="nvfp4"):
        load_qwen3_5_text_encoder(loader, [path], _config(**_WIDE), final_norm=True, keep_fp8=False, what="test")
    loader._ram_cache.make_room.assert_not_called()


@pytest.mark.parametrize("evidence", ["marker", "header"])
def test_an_mxfp8_layer_is_decoded_with_its_block_scales(tmp_path: Path, loader, evidence: str) -> None:
    reference = _reference(final_norm=True, **_WIDE)
    sd = _whole_model(reference)
    mxfp8, scale = mxfp8_tensors(f"{_PREFIX}{_GATE}", torch.randint(122, 126, (128, 4)))
    sd |= mxfp8
    if evidence == "marker":
        sd[f"{_PREFIX}{_GATE}.comfy_quant"] = comfy_quant_marker(mxfp8_marker())
    with torch.no_grad():
        reference.get_submodule(_GATE).weight.copy_(scale.repeat_interleave(32, dim=1))
    path = tmp_path / "qwen3.5_9b_mxfp8.safetensors"
    save_file(sd, path, metadata=_header({f"{_PREFIX}{_GATE}": mxfp8_marker()}) if evidence == "header" else None)

    model = load_qwen3_5_text_encoder(loader, [path], _config(**_WIDE), final_norm=True, keep_fp8=True, what="test")

    _assert_encodes_like(model, reference)


def test_a_shard_with_float8_weights_is_read_into_owned_storage_and_a_plain_shard_stays_mapped(
    tmp_path: Path, loader, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anima-3.8B's encoder ships raw fp8: a view kept through the widening would pin its whole shard."""
    weights = _reference(final_norm=False).state_dict()
    fp8_keys = {key for key in weights if key.startswith("layers.0.") and key.endswith("proj.weight")}
    assert fp8_keys
    keys = sorted(weights)
    first, second = keys[: len(keys) // 2], keys[len(keys) // 2 :]
    fp8_shard, plain_shard = (
        tmp_path / "model-00001-of-00002.safetensors",
        tmp_path / "model-00002-of-00002.safetensors",
    )
    save_file({k: weights[k].to(torch.float8_e4m3fn) if k in fp8_keys else weights[k] for k in first}, fp8_shard)
    save_file({k: weights[k] for k in second if k not in fp8_keys}, plain_shard)
    assert fp8_keys <= set(first)

    backends: dict[Path, str] = {}
    real_safe_open = loader_module.safe_open

    def recording_safe_open(path, **kwargs):
        if "backend" in kwargs:
            backends[Path(path)] = kwargs["backend"]
        return real_safe_open(path, **kwargs)

    monkeypatch.setattr(loader_module, "safe_open", recording_safe_open)

    load_qwen3_5_text_encoder(
        loader, [fp8_shard, plain_shard], _config(), final_norm=False, keep_fp8=False, what="test"
    )

    assert backends == {fp8_shard: "pread", plain_shard: "mmap"}


def test_the_bundled_tokenizer_is_not_sized_as_the_whole_file(
    tmp_path: Path, loader, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.backend.qwen3_5.qwen3_5_encoder import load_bundled_qwen3_5_tokenizer

    monkeypatch.setattr(load_bundled_qwen3_5_tokenizer, "cache_info", lambda: MagicMock(currsize=0))
    path = tmp_path / "encoder.safetensors"
    save_file(_random({"language_model.embed_tokens.weight": [64, 32]}), path)
    config = Qwen35Encoder_Checkpoint_Config.model_construct(path=str(path), name="encoder")

    tokenizer_bytes = sum(
        (_TOKENIZER_DIR / name).stat().st_size for name in ("tokenizer.json.gz", "tokenizer_config.json")
    )
    assert loader.get_size_fs(config, path, SubModelType.Tokenizer) == tokenizer_bytes
    assert tokenizer_bytes != path.stat().st_size
    assert loader.get_size_fs(config, path, SubModelType.TextEncoder) == path.stat().st_size
