"""Validate the vendored SenseNova model against the released checkpoint."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from accelerate import init_empty_weights
from safetensors.torch import load_file, save_file

from invokeai.backend.sensenova._vendor.configuration_neo_chat import NEOChatConfig
from invokeai.backend.sensenova._vendor.modeling_neo_chat import NEOChatModel
from tests.backend.model_manager.load.state_dicts.sensenova_u16_keys import (
    model_config,
    state_dict_keys,
)


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "qwen3_moe"},
        {"architectures": ["Qwen3MoeForCausalLM"]},
        {"num_experts": 8},
    ],
)
def test_vendor_config_rejects_moe_backbone(overrides):
    declared = deepcopy(model_config)
    declared["llm_config"].update(overrides)

    with pytest.raises(ValueError, match="dense Qwen3 backbone"):
        NEOChatConfig.from_dict(declared)


def test_released_checkpoint_matches_model():
    config = NEOChatConfig.from_dict(deepcopy(model_config))

    with init_empty_weights():
        model = NEOChatModel(config)

    actual_shapes = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}

    expected_shapes = {name: shape for name, (shape, _) in state_dict_keys.items()}

    assert actual_shapes == expected_shapes


@pytest.fixture
def tiny_checkpoint(tmp_path: Path):
    declared = deepcopy(model_config)
    declared.update(
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    declared["llm_config"].update(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        max_window_layers=1,
        max_position_embeddings=128,
        max_position_embeddings_hw=128,
    )
    declared["vision_config"].update(
        hidden_size=32,
        llm_hidden_size=64,
        max_position_embeddings_vision=128,
    )

    config = NEOChatConfig.from_dict(deepcopy(declared))

    with init_empty_weights():
        model = NEOChatModel(config)

    weights = {
        name: torch.full(
            tensor.shape,
            (index % 17) / 16,
            dtype=torch.bfloat16,
        )
        for index, (name, tensor) in enumerate(model.state_dict().items())
    }

    names = sorted(weights)
    midpoint = len(names) // 2
    weight_map = {}

    for index, keys in enumerate((names[:midpoint], names[midpoint:]), start=1):
        filename = f"model-{index:05d}-of-00002.safetensors"

        save_file(
            {key: weights[key] for key in keys},
            tmp_path / filename,
        )

        weight_map.update(dict.fromkeys(keys, filename))

    (tmp_path / "config.json").write_text(json.dumps(declared), encoding="utf-8")

    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )

    return tmp_path, weights


def test_sensenova_expert_cache_records(tokenizer_checkpoint):
    import logging
    import math

    from invokeai.app.services.config.config_default import get_config
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.configs.main import Main_Diffusers_SenseNova_Config
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
    from invokeai.backend.model_manager.load.model_loaders.sensenova import SenseNovaModelLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType
    from invokeai.backend.sensenova.checkpoint import inspect_sensenova_checkpoint

    config = ModelConfigFactory.from_model_on_disk(tokenizer_checkpoint).config
    assert isinstance(config, Main_Diffusers_SenseNova_Config)
    _, _, shapes = inspect_sensenova_checkpoint(tokenizer_checkpoint)

    main_keys = {key for key in shapes if not key.startswith(("vision_model.", "language_model.lm_head."))}
    expected_understanding = {
        key for key in main_keys if key.startswith("language_model.model.") and "_mot_gen" not in key
    }
    expected_generation = main_keys - expected_understanding
    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=2,
        execution_device=torch.device("cpu"),
        shared_cpu_weights=None,
    )
    loader = SenseNovaModelLoader(app_config=get_config(), logger=logging.getLogger(__name__), ram_cache=cache)
    try:
        models = []
        for kind, expected in (
            (SubModelType.SenseNovaUnderstanding, expected_understanding),
            (SubModelType.SenseNovaGeneration, expected_generation),
            (None, main_keys),
        ):
            handle = loader.load_model(config, kind)
            if kind is not None:
                size = sum(2 * math.prod(shapes[key]) for key in expected)
                assert loader.get_size_fs(config, tokenizer_checkpoint, kind) == size
            with handle.model_on_device(working_mem_bytes=0) as (_, model):
                assert cache.locks_held() == 1
                assert set(model.state_dict()) == expected
                models.append(model)
            assert cache.locks_held() == 0
            with loader.load_model(config, kind).model_on_device(working_mem_bytes=0) as (_, reused):
                assert reused is model
            assert cache.locks_held() == 0
        assert len({id(model) for model in models}) == 3
    finally:
        cache.shutdown()


def test_native_checkpoint_loads_weights(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, expected = tiny_checkpoint
    model = load_sensenova_checkpoint(directory)

    assert not model.training

    actual = model.state_dict()

    unused_keys = {
        name for name in expected if name.startswith("vision_model.") or name.startswith("language_model.lm_head.")
    }
    assert unused_keys
    assert model.vision_model is None
    assert model.language_model.lm_head is None
    assert actual.keys() == expected.keys() - unused_keys

    for name, tensor in actual.items():
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.bfloat16
        assert torch.equal(tensor, expected[name]), name


def test_native_checkpoint_rejects_missing_shard(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, _ = tiny_checkpoint

    next(directory.glob("*.safetensors")).unlink()

    with pytest.raises(ValueError, match="Missing SenseNova checkpoint shard"):
        load_sensenova_checkpoint(directory)


def test_native_checkpoint_rejects_missing_tensor(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, _ = tiny_checkpoint
    index_path = directory / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))

    index["weight_map"].pop(next(iter(index["weight_map"])))

    index_path.write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(ValueError, match="index does not match"):
        load_sensenova_checkpoint(directory)


def test_native_checkpoint_rejects_wrong_shape(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, _ = tiny_checkpoint

    shard = next(directory.glob("*.safetensors"))
    weights = load_file(shard)

    name = next(iter(weights))
    weights[name] = torch.zeros((1,), dtype=torch.bfloat16)

    save_file(weights, shard)

    with pytest.raises(ValueError, match="has shape"):
        load_sensenova_checkpoint(directory)


def test_native_checkpoint_rejects_unsupported_dtype(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, _ = tiny_checkpoint

    shard = next(directory.glob("*.safetensors"))
    weights = load_file(shard)

    name = next(iter(weights))
    weights[name] = weights[name].float()

    save_file(weights, shard)

    with pytest.raises(ValueError, match="Unsupported SenseNova tensor dtype"):
        load_sensenova_checkpoint(directory)


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        ("../outside.safetensors", "not a relative path inside the model folder"),
        ("weights/model.safetensors", "Invalid SenseNova shard filename"),
        ("model.bin", "Invalid SenseNova shard filename"),
    ],
)
def test_native_checkpoint_rejects_invalid_shard_names(tiny_checkpoint, filename, message):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, _ = tiny_checkpoint
    index_path = directory / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))

    name = next(iter(index["weight_map"]))
    index["weight_map"][name] = filename

    index_path.write_text(json.dumps(index), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_sensenova_checkpoint(directory)


def test_checkpoint_inspection_reads_layout(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import inspect_sensenova_checkpoint

    directory, weights = tiny_checkpoint
    declared, shards, shapes = inspect_sensenova_checkpoint(directory)

    assert declared["model_type"] == "neo_chat"
    assert len(shards) == 2
    assert shapes == {name: list(tensor.shape) for name, tensor in weights.items()}


def test_checkpoint_inspection_rejects_truncated_shard(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import inspect_sensenova_checkpoint

    directory, _ = tiny_checkpoint
    shard = next(directory.glob("*.safetensors"))

    with shard.open("r+b") as file:
        file.truncate(shard.stat().st_size - 1)

    with pytest.raises(ValueError, match="invalid data offsets"):
        inspect_sensenova_checkpoint(directory)


def test_checkpoint_inspection_ignores_unindexed_files(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import inspect_sensenova_checkpoint

    directory, weights = tiny_checkpoint

    (directory / "unrelated.safetensors").write_bytes(b"not a checkpoint")

    _, shards, shapes = inspect_sensenova_checkpoint(directory)

    assert len(shards) == 2
    assert shapes.keys() == weights.keys()


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_pixel_head": False},
        {"fm_head_layers": 3},
        {"patch_size": 8},
        {"downsample_ratio": 1.0},
        {"concat_time_token_num": 1},
        {"time_schedule": "unsupported"},
        {"time_shift_type": "unsupported"},
        {"vision_config": {**model_config["vision_config"], "patch_size": 8}},
        {"vision_config": None},
        {"llm_config": {**model_config["llm_config"], "model_type": "qwen3_moe"}},
        {"llm_config": {**model_config["llm_config"], "architectures": ["Qwen3MoeForCausalLM"]}},
        {"llm_config": {**model_config["llm_config"], "architectures": []}},
    ],
)
def test_checkpoint_inspection_rejects_unsupported_generation_config(tiny_checkpoint, overrides):
    from invokeai.backend.sensenova.checkpoint import inspect_sensenova_checkpoint

    directory, _ = tiny_checkpoint
    config_path = directory / "config.json"

    declared = json.loads(config_path.read_text(encoding="utf-8"))
    declared.update(overrides)
    config_path.write_text(json.dumps(declared), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported SenseNova"):
        inspect_sensenova_checkpoint(directory)


@pytest.fixture
def tokenizer_checkpoint(tiny_checkpoint):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    directory, _ = tiny_checkpoint

    vocab = {
        "<pad>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<unk>": 3,
        "a": 4,
        "b": 5,
        "c": 6,
    }

    backend = Tokenizer(BPE(vocab=vocab, merges=[], unk_token="<unk>"))

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        model_max_length=128,
    )

    tokenizer.save_pretrained(directory)
    backend.model.save(str(directory))

    return directory


def test_factory_identifies_sensenova(tokenizer_checkpoint):
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.configs.main import Main_Diffusers_SenseNova_Config
    from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType

    result = ModelConfigFactory.from_model_on_disk(
        tokenizer_checkpoint,
        allow_unknown=True,
    )

    config = result.config

    assert isinstance(config, Main_Diffusers_SenseNova_Config)
    assert config.base == BaseModelType.SenseNova
    assert config.type == ModelType.Main
    assert config.format == ModelFormat.Diffusers


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"quantization_config": {"quant_method": "fp8"}},
            "Install the native SenseNova BF16 checkpoint",
        ),
        (
            {"architectures": ["UnsupportedModel"]},
            "Unsupported SenseNova model architecture",
        ),
    ],
)
def test_factory_refuses_unsupported_sensenova(tokenizer_checkpoint, overrides, message):
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError

    config_path = tokenizer_checkpoint / "config.json"
    declared = json.loads(config_path.read_text(encoding="utf-8"))
    declared.update(overrides)
    config_path.write_text(json.dumps(declared), encoding="utf-8")

    result = ModelConfigFactory.from_model_on_disk(
        tokenizer_checkpoint,
        allow_unknown=True,
    )

    assert result.config is None
    assert any(isinstance(error, InvalidMatchError) and message in str(error) for error in result.invalid_matches)


@pytest.mark.parametrize(
    ("filename", "message"),
    [
        (
            "merges.txt",
            "SenseNova tokenizer is incomplete",
        ),
        (
            "tokenizer_config.json",
            "SenseNova tokenizer is incomplete",
        ),
        (
            "vocab.json",
            "SenseNova tokenizer is incomplete",
        ),
    ],
)
def test_factory_refuses_incomplete_sensenova(tokenizer_checkpoint, filename, message):
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.configs.identification_utils import InvalidMatchError

    (tokenizer_checkpoint / filename).unlink()

    result = ModelConfigFactory.from_model_on_disk(
        tokenizer_checkpoint,
        allow_unknown=True,
    )

    assert result.config is None
    assert any(isinstance(error, InvalidMatchError) and message in str(error) for error in result.invalid_matches)


def test_checkpoint_inspection_rejects_wrong_model_type(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import inspect_sensenova_checkpoint

    directory, _ = tiny_checkpoint
    config_path = directory / "config.json"

    declared = json.loads(config_path.read_text(encoding="utf-8"))
    declared["model_type"] = "unsupported"
    config_path.write_text(json.dumps(declared), encoding="utf-8")

    with pytest.raises(ValueError, match="Not a SenseNova"):
        inspect_sensenova_checkpoint(directory)


def test_tokenizer_loader_preserves_conversation_template(tokenizer_checkpoint):
    import logging
    from unittest.mock import Mock

    from invokeai.app.services.config.config_default import get_config
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.configs.main import Main_Diffusers_SenseNova_Config
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
    from invokeai.backend.model_manager.load.model_loaders.sensenova import SenseNovaModelLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    config_path = tokenizer_checkpoint / "config.json"
    declared = json.loads(config_path.read_text(encoding="utf-8"))

    # Use a distinct value to ensure the loader reads the checkpoint's
    # template rather than supplying a hardcoded default.
    declared["template"] = "test-conversation-template"
    config_path.write_text(json.dumps(declared), encoding="utf-8")

    result = ModelConfigFactory.from_model_on_disk(tokenizer_checkpoint)
    config = result.config

    assert isinstance(config, Main_Diffusers_SenseNova_Config)

    loader = SenseNovaModelLoader(
        app_config=get_config(),
        logger=logging.getLogger(__name__),
        ram_cache=Mock(spec=ModelCache),
    )

    tokenizer = loader._load_model(config, SubModelType.Tokenizer)

    assert tokenizer.init_kwargs["sensenova_template"] == "test-conversation-template"
    assert tokenizer.encode("abc", add_special_tokens=False) == [4, 5, 6]


def test_factory_refuses_sensenova_without_weights(tokenizer_checkpoint):
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory

    (tokenizer_checkpoint / "model.safetensors.index.json").unlink()

    for shard in tokenizer_checkpoint.glob("*.safetensors"):
        shard.unlink()

    result = ModelConfigFactory.from_model_on_disk(
        tokenizer_checkpoint,
        allow_unknown=True,
    )

    assert result.config is None
    assert any(
        "Missing SenseNova checkpoint index" in str(error)
        and "Install the native SenseNova BF16 checkpoint" in str(error)
        for error in result.invalid_matches
    )


def test_vision_encoder_loader_loads_only_tower(tiny_checkpoint, tokenizer_checkpoint, monkeypatch):
    import logging
    from unittest.mock import Mock

    from invokeai.app.services.config.config_default import get_config
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.configs.main import Main_Diffusers_SenseNova_Config
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
    from invokeai.backend.model_manager.load.model_loaders.sensenova import SenseNovaModelLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType
    from invokeai.backend.quantization import fp8_scaled
    from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel

    directory, weights = tiny_checkpoint
    expected = {name: tensor for name, tensor in weights.items() if name.startswith("vision_model.")}
    config = ModelConfigFactory.from_model_on_disk(tokenizer_checkpoint).config
    assert isinstance(config, Main_Diffusers_SenseNova_Config)

    loader = SenseNovaModelLoader(
        app_config=get_config(),
        logger=logging.getLogger(__name__),
        ram_cache=Mock(spec=ModelCache),
    )

    original_load = fp8_scaled.load_safetensors_checkpoint
    loaded_keys = set()

    def record_load(*args, **kwargs):
        tensors = original_load(*args, **kwargs)
        loaded_keys.update(tensors)
        return tensors

    monkeypatch.setattr(fp8_scaled, "load_safetensors_checkpoint", record_load)

    assert loader.get_size_fs(config, directory, SubModelType.VisionEncoder) == sum(
        tensor.numel() * tensor.element_size() for tensor in expected.values()
    )
    tower = loader._load_model(config, SubModelType.VisionEncoder)

    assert isinstance(tower, NEOVisionModel)
    assert not tower.training
    assert loaded_keys == expected.keys()
    actual = tower.state_dict()
    assert actual.keys() == {name.removeprefix("vision_model.") for name in expected}
    for name, tensor in actual.items():
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.bfloat16
        assert torch.equal(tensor, expected[f"vision_model.{name}"]), name


@pytest.mark.parametrize(
    ("missing", "message"),
    [(True, "vision tower index does not match"), (False, "has shape")],
)
def test_vision_encoder_rejects_invalid_tensor(tiny_checkpoint, missing, message):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_vision_encoder

    directory, _ = tiny_checkpoint
    index_path = directory / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    name = next(name for name in index["weight_map"] if name.startswith("vision_model."))
    shard = directory / index["weight_map"][name]
    weights = load_file(shard)

    if missing:
        del weights[name]
        del index["weight_map"][name]
        index_path.write_text(json.dumps(index), encoding="utf-8")
    else:
        weights[name] = torch.zeros((1,), dtype=torch.bfloat16)

    save_file(weights, shard)

    with pytest.raises(ValueError, match=message):
        load_sensenova_vision_encoder(directory)


def test_language_head_loads_only_projection(tiny_checkpoint, monkeypatch):
    from invokeai.backend.quantization import fp8_scaled
    from invokeai.backend.sensenova.checkpoint import load_sensenova_language_head

    directory, weights = tiny_checkpoint
    key = "language_model.lm_head.weight"

    original_load = fp8_scaled.load_safetensors_checkpoint
    loaded_keys = set()

    def record_load(*args, **kwargs):
        tensors = original_load(*args, **kwargs)
        loaded_keys.update(tensors)
        return tensors

    monkeypatch.setattr(fp8_scaled, "load_safetensors_checkpoint", record_load)

    head = load_sensenova_language_head(directory)

    assert isinstance(head, torch.nn.Linear)
    assert not head.training
    assert head.bias is None
    assert head.weight.device.type == "cpu"
    assert head.weight.dtype == torch.bfloat16
    assert loaded_keys == {key}
    assert torch.equal(head.weight, weights[key])
    assert set(head.state_dict()) == {"weight"}

    # Use float32 for portable CPU numerical validation.
    hidden = torch.linspace(-1, 2, head.in_features).reshape(1, 1, -1)
    expected = torch.nn.functional.linear(hidden, weights[key].float())

    with torch.no_grad():
        actual = head.float()(hidden)

    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("missing", "message"),
    [(True, "language head index does not match"), (False, "has shape")],
)
def test_language_head_rejects_invalid_tensor(tiny_checkpoint, missing, message):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_language_head

    directory, _ = tiny_checkpoint
    key = "language_model.lm_head.weight"
    index_path = directory / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shard = directory / index["weight_map"][key]
    weights = load_file(shard)

    if missing:
        del weights[key]
        del index["weight_map"][key]
        index_path.write_text(json.dumps(index), encoding="utf-8")
    else:
        weights[key] = torch.zeros((1, 1), dtype=torch.bfloat16)

    save_file(weights, shard)

    with pytest.raises(ValueError, match=message):
        load_sensenova_language_head(directory)


def test_language_head_rejects_tied_embeddings(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_language_head

    directory, _ = tiny_checkpoint
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["llm_config"]["tie_word_embeddings"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="requires untied word embeddings"):
        load_sensenova_language_head(directory)


def test_language_head_is_cached_independently(tiny_checkpoint, tokenizer_checkpoint):
    import logging

    from invokeai.app.services.config.config_default import get_config
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
    from invokeai.backend.model_manager.load.model_loaders.sensenova import SenseNovaModelLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    directory, weights = tiny_checkpoint
    key = "language_model.lm_head.weight"
    expected = weights[key]

    config = ModelConfigFactory.from_model_on_disk(tokenizer_checkpoint).config
    config = config.model_copy(update={"path": str(directory)})

    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=False,
        max_ram_cache_size_gb=1,
        execution_device="cpu",
        shared_cpu_weights=None,
    )

    loader = SenseNovaModelLoader(
        app_config=get_config(),
        logger=logging.getLogger(__name__),
        ram_cache=cache,
    )

    assert (
        loader.get_size_fs(config, directory, SubModelType.LanguageModelHead)
        == expected.numel() * expected.element_size()
    )

    with loader.load_model(config).model_in_ram() as model:
        assert model.language_model.lm_head is None

        with loader.load_model(config, SubModelType.LanguageModelHead).model_in_ram() as head:
            assert torch.equal(head.weight, expected)
            assert model.language_model.lm_head is None

            with loader.load_model(config, SubModelType.LanguageModelHead).model_in_ram() as cached_head:
                assert cached_head is head

    with loader.load_model(config).model_in_ram() as cached_model:
        assert cached_model is model
        assert cached_model.language_model.lm_head is None

    assert cache.locks_held() == 0


@pytest.mark.parametrize(
    ("max_images", "cancel_phase"),
    [
        (1, None),
        (2, None),
        (2, "language"),
        (2, "denoise"),
        (2, "vision"),
        (2, "feedback"),
    ],
)
def test_self_correction_real_cache_lifecycle(tokenizer_checkpoint, monkeypatch, max_images, cancel_phase):
    import logging
    from types import SimpleNamespace

    from invokeai.app.invocations.sensenova import self_correction
    from invokeai.app.services.config.config_default import get_config
    from invokeai.app.services.session_processor.session_processor_common import CanceledException
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.model_manager.configs.main import Main_Diffusers_SenseNova_Config
    from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
    from invokeai.backend.model_manager.load.model_loaders.sensenova import SenseNovaModelLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType
    from invokeai.backend.sensenova._vendor.modeling_neo_vit import NEOVisionModel

    config = ModelConfigFactory.from_model_on_disk(tokenizer_checkpoint).config

    assert isinstance(config, Main_Diffusers_SenseNova_Config)

    cache = ModelCache(
        execution_device_working_mem_gb=0,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=2,
        execution_device=torch.device("cpu"),
        shared_cpu_weights=None,
    )

    loader = SenseNovaModelLoader(
        app_config=get_config(),
        logger=logging.getLogger(__name__),
        ram_cache=cache,
    )

    loaded = []
    cached_components = {}
    cancelled = False

    def load(identifier, submodel_type=None):
        handle = loader.load_model(config, submodel_type)
        loaded.append(submodel_type)

        if submodel_type in cached_components:
            assert handle.model is cached_components[submodel_type]
        else:
            cached_components[submodel_type] = handle.model

        return handle

    context = SimpleNamespace(
        models=SimpleNamespace(
            load=load,
            get_config=lambda identifier: config,
            get_absolute_path=lambda config: tokenizer_checkpoint,
        ),
    )

    def check_cancel():
        if cancelled:
            raise CanceledException

    # Keep this test focused on real checkpoint loading and cache
    # ownership. The miniature checkpoint has a small context limit,
    # so substitute short, valid prefix tensors.
    monkeypatch.setattr(
        self_correction,
        "tokenize_interleaved_prefixes",
        lambda *args, **kwargs: (
            torch.ones((1, 16), dtype=torch.long),
            torch.ones((1, 8), dtype=torch.long),
        ),
    )

    def generate(model, language_context, vision_context, tokenizer, prompt, **kwargs):
        nonlocal cancelled

        assert model is None
        assert cache.locks_held() == 1
        assert loaded == [SubModelType.Tokenizer, SubModelType.SenseNovaUnderstanding]
        expert_context = kwargs["expert_context"]

        with expert_context("prefill", 0, 0, 0, 0) as understanding:
            assert understanding is cached_components[SubModelType.SenseNovaUnderstanding]
            assert understanding.vision_model is None
            assert understanding.language_model.lm_head is None
            assert understanding.fm_modules is None
            assert loaded[-2:] == [SubModelType.LanguageModelHead, SubModelType.SenseNovaUnderstanding]
            assert cache.locks_held() == 3
            loaded_count = len(loaded)

            with language_context(0) as head:
                assert head is cached_components[SubModelType.LanguageModelHead]
                assert isinstance(head, torch.nn.Linear)
                assert head.weight.dtype == torch.bfloat16
                assert cache.locks_held() == 3

                if cancel_phase == "language":
                    cancelled = True
                    check_cancel()

            assert cache.locks_held() == 3
            assert len(loaded) == loaded_count

        assert cache.locks_held() == 1

        with expert_context("decode", 4096, 16, 8, kwargs["max_new_tokens"]) as understanding:
            assert understanding is cached_components[SubModelType.SenseNovaUnderstanding]
            assert loaded[-2:] == [SubModelType.LanguageModelHead, SubModelType.SenseNovaUnderstanding]
            assert cache.locks_held() == 3
            with language_context(4096) as head:
                assert head is cached_components[SubModelType.LanguageModelHead]
                assert cache.locks_held() == 3
            assert cache.locks_held() == 3

        assert cache.locks_held() == 1

        with expert_context("denoise", 8192, 17, 9, 0) as generation:
            assert generation is cached_components[SubModelType.SenseNovaGeneration]
            assert generation.language_model.model.embed_tokens is None
            assert cache.locks_held() == 2

            if cancel_phase == "denoise":
                cancelled = True
                check_cancel()

        assert cache.locks_held() == 1

        if kwargs["max_images"] > 1:
            with vision_context(4096, 17, 9) as (tower, device):
                assert isinstance(tower, NEOVisionModel)
                assert device.type == "cpu"
                assert cache.locks_held() == 2

                if cancel_phase == "vision":
                    cancelled = True
                    check_cancel()

            assert cache.locks_held() == 1

            with expert_context("feedback", 8192, 17, 9, 0) as understanding:
                assert understanding is cached_components[SubModelType.SenseNovaUnderstanding]
                assert loaded[-2:] == [SubModelType.LanguageModelHead, SubModelType.SenseNovaUnderstanding]
                assert cache.locks_held() == 3
                with language_context(8192) as head:
                    assert head is cached_components[SubModelType.LanguageModelHead]
                    assert cache.locks_held() == 3

                    if cancel_phase == "feedback":
                        cancelled = True
                        check_cancel()

                assert cache.locks_held() == 3

        assert cache.locks_held() == 1
        return torch.zeros((1, 3, 64, 64))

    monkeypatch.setattr(
        self_correction,
        "generate_self_corrected_image",
        generate,
    )

    def run():
        return self_correction.run_self_correction(
            context,
            object(),
            "A flower.",
            width=64,
            height=64,
            steps=2,
            cfg_scale=4.0,
            seed=42,
            max_images=max_images,
            max_new_tokens=8,
            check_cancel=check_cancel,
        )

    if cancel_phase is not None:
        with pytest.raises(CanceledException):
            run()
    else:
        assert run().shape == (1, 3, 64, 64)

    assert cache.locks_held() == 0

    if max_images == 1:
        assert SubModelType.VisionEncoder not in loaded
        assert SubModelType.VisionEncoder not in cached_components

    # Verify the next request succeeds after cancellation or completion
    # and reuses the previously admitted model components.
    cancel_phase = None
    cancelled = False
    loaded.clear()

    result = run()

    assert result.device.type == "cpu"
    assert result.shape == (1, 3, 64, 64)
    assert cache.locks_held() == 0

    assert None not in cached_components
    assert cached_components[SubModelType.SenseNovaUnderstanding].vision_model is None
    assert cached_components[SubModelType.SenseNovaUnderstanding].language_model.lm_head is None


@pytest.mark.parametrize("expert", ["understanding", "generation"])
def test_expert_checkpoint_loads_only_selected_weights(tiny_checkpoint, monkeypatch, expert):
    from invokeai.backend.quantization import fp8_scaled
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, weights = tiny_checkpoint
    understanding = {key for key in weights if key.startswith("language_model.model.") and "_mot_gen" not in key}
    generation = {key for key in weights if key.startswith("fm_modules.") or "_mot_gen" in key}
    auxiliary = {key for key in weights if key.startswith(("vision_model.", "language_model.lm_head."))}
    assert not (understanding & generation)
    assert understanding | generation | auxiliary == set(weights)
    expected = understanding if expert == "understanding" else generation

    original_load = fp8_scaled.load_safetensors_checkpoint
    loaded_keys = set()

    def record_load(*args, **kwargs):
        assert kwargs["owned"]
        tensors = original_load(*args, **kwargs)
        loaded_keys.update(tensors)
        return tensors

    monkeypatch.setattr(fp8_scaled, "load_safetensors_checkpoint", record_load)
    model = load_sensenova_checkpoint(directory, expert=expert)

    assert not model.training
    assert model.vision_model is None
    assert model.language_model.lm_head is None
    assert loaded_keys == expected
    assert set(model.state_dict()) == expected
    for name, tensor in model.state_dict().items():
        assert tensor.device.type == "cpu"
        assert tensor.dtype == torch.bfloat16
        assert torch.equal(tensor, weights[name]), name
    assert all(not buffer.is_meta for buffer in model.buffers())


def test_expert_checkpoint_validates_inactive_weights(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, _ = tiny_checkpoint
    for shard in directory.glob("*.safetensors"):
        weights = load_file(shard)
        key = next((name for name in weights if "_mot_gen" in name), None)
        if key is not None:
            weights[key] = torch.zeros((1,), dtype=torch.bfloat16)
            save_file(weights, shard)
            break
    else:
        pytest.fail("No generation expert tensor in fixture.")

    with pytest.raises(ValueError, match="has shape"):
        load_sensenova_checkpoint(directory, expert="understanding")


@torch.no_grad()
def test_separate_experts_preserve_interleaved_cache_and_output(tiny_checkpoint):
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint, load_sensenova_language_head
    from invokeai.backend.sensenova.sampling import (
        _prepare_denoise_cache,
        _release_denoise_cache,
        compact_denoise_prefix,
        sample_image_from_prefixes,
        shifted_timesteps,
    )
    from invokeai.backend.sensenova.text_generation import append_image_feedback, forward_text_tokens

    directory, _ = tiny_checkpoint
    # Use nonconstant weights so a wrong branch or cache cannot trivially
    # produce the same logits. Float32 CPU forwards isolate architecture parity.
    rng = torch.Generator().manual_seed(19)
    for shard in sorted(directory.glob("*.safetensors")):
        weights = load_file(shard)
        save_file(
            {
                name: (
                    torch.ones_like(tensor)
                    if "norm" in name and name.endswith(".weight")
                    else torch.randn(tensor.shape, generator=rng, dtype=torch.bfloat16) * 0.02
                )
                for name, tensor in weights.items()
            },
            shard,
        )

    unified = load_sensenova_checkpoint(directory).float()
    understanding = load_sensenova_checkpoint(directory, expert="understanding").float()
    generation = load_sensenova_checkpoint(directory, expert="generation").float()
    head = load_sensenova_language_head(directory).float()

    assert not (set(understanding.state_dict()) & set(generation.state_dict()))
    assert set(understanding.state_dict()) | set(generation.state_dict()) == set(unified.state_dict())

    device = torch.device("cpu")
    ids = torch.tensor([[1, 7, 8, 9]])
    features = torch.randn((4, 64), generator=rng)
    grid = torch.tensor([[4, 4]])

    def run(understanding_model, generation_model):
        backbone = understanding_model.language_model.model
        logits, cache = forward_text_tokens(backbone, head, ids, next_position=0)
        try:
            assert logits is not None
            prefix = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
            indexes = generation_model._build_t2i_image_indexes(2, 2, ids.shape[1], device=device)
            _prepare_denoise_cache(cache, 4)
            image = sample_image_from_prefixes(
                generation_model,
                width=64,
                height=64,
                timesteps=shifted_timesteps(2, 3.0, device),
                cfg_scale=1.0,
                img_cfg_scale=1.0,
                device=device,
                dtype=logits.dtype,
                generator=torch.Generator(device=device).manual_seed(42),
                positive_cache=cache,
                positive_indexes=indexes,
            )
            compact_denoise_prefix(cache)
            assert cache.get_seq_length() == ids.shape[1]
            for layer, (keys, values) in zip(cache.layers, prefix, strict=True):
                torch.testing.assert_close(layer.keys, keys, rtol=0, atol=0)
                torch.testing.assert_close(layer.values, values, rtol=0, atol=0)

            feedback, cache, position = append_image_feedback(
                backbone,
                head,
                features,
                grid,
                merge_size=2,
                image_end_token_id=10,
                next_position=ids.shape[1],
                cache=cache,
                device=device,
            )
            continuation, cache = forward_text_tokens(
                backbone, head, torch.tensor([[11]]), next_position=position, cache=cache
            )
            assert cache.get_seq_length() == ids.shape[1] + 6
            assert feedback is not None and continuation is not None
            return [
                logits,
                image,
                feedback,
                continuation,
                *(tensor.clone() for layer in cache.layers for tensor in (layer.keys, layer.values)),
            ]
        finally:
            _release_denoise_cache(cache)

    expected = run(unified, unified)
    actual = run(understanding, generation)
    for result, reference in zip(actual, expected, strict=True):
        assert torch.isfinite(result).all()
        torch.testing.assert_close(result, reference)


@pytest.mark.parametrize("cfg_scale", [1.0, 4.0])
@pytest.mark.parametrize("fail_phase", [None, "denoise", "feedback"])
def test_expert_phase_scopes(tiny_checkpoint, monkeypatch, cfg_scale, fail_phase):
    from contextlib import contextmanager, nullcontext
    from types import SimpleNamespace

    from invokeai.backend.sensenova import interleaved_sampling
    from invokeai.backend.sensenova.checkpoint import load_sensenova_checkpoint

    directory, _ = tiny_checkpoint
    unified = load_sensenova_checkpoint(directory).float()
    understanding = load_sensenova_checkpoint(directory, expert="understanding").float()
    generation = load_sensenova_checkpoint(directory, expert="generation").float()
    device = torch.device("cpu")
    tokenizer = SimpleNamespace(unk_token_id=0, convert_tokens_to_ids=lambda tokens: [2, 3, 4])
    monkeypatch.setattr(
        interleaved_sampling,
        "tokenize_interleaved_prefixes",
        lambda *args, **kwargs: (
            torch.tensor([[1, 7, 8]]),
            torch.tensor([[1, 9]]) if cfg_scale > 1 else None,
        ),
    )

    class ScriptedHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = iter([3, 11, 3])

        def forward(self, hidden):
            logits = hidden.new_zeros((*hidden.shape[:-1], 128))
            logits[..., next(self.tokens)] = 1
            return logits

    # Use fixed image features here; the separate vision component is tested
    # elsewhere. This exercises the actual expert backbones and image sampler.
    features = torch.randn((4, 64), generator=torch.Generator().manual_seed(17))
    grid = torch.tensor([[4, 4]])
    monkeypatch.setattr(interleaved_sampling, "encode_generated_image", lambda *args, **kwargs: (features, grid))
    active = []
    phases = []
    caches = []
    original_prepare = interleaved_sampling._prepare_denoise_cache

    def prepare(cache, *args, **kwargs):
        caches.append(cache)
        return original_prepare(cache, *args, **kwargs)

    monkeypatch.setattr(interleaved_sampling, "_prepare_denoise_cache", prepare)

    @contextmanager
    def expert_context(phase, live_bytes, positive_length, image_length, remaining_text_tokens):
        assert not active
        assert live_bytes >= 0
        assert (live_bytes == 0) == (phase == "prefill")
        expected = [
            ("prefill", 0, 0, 0),
            ("decode", 3, 2, 8),
            ("denoise", 4, 3, 0),
            ("feedback", 4, 3, 0),
            ("decode", 9, 8, 8),
            ("denoise", 11, 9, 0),
        ]
        expected_phase, positive, image, remaining = expected[len(phases)]
        assert phase == expected_phase
        assert positive_length == positive
        assert image_length == (image if cfg_scale > 1 else 0)
        assert remaining_text_tokens == remaining
        phases.append(phase)
        active.append(phase)
        model = generation if phase == "denoise" else understanding
        try:
            yield model
            if fail_phase == phase:
                raise RuntimeError("Expert phase failed")
        finally:
            active.pop()

    def run(model, scope=None):
        head = ScriptedHead()
        return interleaved_sampling.generate_self_corrected_image(
            model,
            lambda _: nullcontext(head),
            lambda _live, _positive, _image: nullcontext((None, device)),
            tokenizer,
            "A flower.",
            width=64,
            height=64,
            steps=2,
            cfg_scale=cfg_scale,
            seed=42,
            device=device,
            max_images=2,
            max_new_tokens=8,
            expert_context=scope,
        )

    if fail_phase is None:
        expected = run(unified)
        actual = run(None, expert_context)
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected)
        assert phases == ["prefill", "decode", "denoise", "feedback", "decode", "denoise"]
    else:
        with pytest.raises(RuntimeError, match="Expert phase failed"):
            run(None, expert_context)
        assert phases[-1] == fail_phase

    assert not active
    for cache in caches:
        for layer in cache.layers:
            assert layer.keys is None
            assert layer.values is None
            assert not hasattr(layer, "flash_k_cache")
            assert not hasattr(layer, "flash_v_cache")
