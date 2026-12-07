import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import sentencepiece as spm
import torch
from tokenizers import Tokenizer
from tokenizers.models import Unigram

from invokeai.backend.wan.tokenizer import load_wan_tokenizer

WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES = 896 * 1024**2


def _write_serialized_umt5_tokenizer(path: Path, with_config: bool = True) -> None:
    backend = Tokenizer(
        Unigram(
            [("<pad>", 0.0), ("</s>", 0.0), ("<s>", 0.0), ("<unk>", 0.0), ("music", -1.0)],
            unk_id=3,
        )
    )
    backend.save(str(path / "tokenizer.json"))
    if not with_config:
        return
    (path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "T5Tokenizer",
                "extra_ids": 0,
                "pad_token": "<pad>",
                "eos_token": "</s>",
                "bos_token": "<s>",
                "unk_token": "<unk>",
            }
        ),
        encoding="utf-8",
    )


def test_load_wan_tokenizer_preserves_serialized_unknown_token_id(tmp_path) -> None:
    """Unknown text must use UMT5's <unk> id, not its <s> id."""
    _write_serialized_umt5_tokenizer(tmp_path)

    tokenizer = load_wan_tokenizer(tmp_path)

    assert tokenizer.unk_token_id == 3
    assert tokenizer.encode("𝄞", add_special_tokens=False) == [3]


def test_load_wan_tokenizer_supplies_missing_umt5_special_token_config(tmp_path) -> None:
    _write_serialized_umt5_tokenizer(tmp_path, with_config=False)

    tokenizer = load_wan_tokenizer(tmp_path)

    assert tokenizer.pad_token_id == 0
    assert tokenizer.eos_token_id == 1
    assert tokenizer.bos_token_id == 2
    assert tokenizer.unk_token_id == 3
    encoded = tokenizer("music", padding="max_length", max_length=3)
    assert encoded["input_ids"] == [4, 1, 0]
    assert encoded["attention_mask"] == [1, 1, 0]


def test_load_wan_tokenizer_reconstructs_umt5_pipeline_without_tokenizer_json(tmp_path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("music melody video prompt\nhello world generation\na b\n", encoding="utf-8")
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=str(tokenizer_dir / "spiece"),
        model_type="unigram",
        vocab_size=300,
        hard_vocab_limit=False,
        byte_fallback=True,
        pad_id=0,
        pad_piece="<pad>",
        eos_id=1,
        eos_piece="</s>",
        bos_id=2,
        bos_piece="<s>",
        unk_id=3,
        unk_piece="<unk>",
        user_defined_symbols=["[eod]"],
        minloglevel=2,
    )
    sentencepiece = spm.SentencePieceProcessor(model_file=str(tokenizer_dir / "spiece.model"))

    tokenizer = load_wan_tokenizer(tokenizer_dir)

    # Fullwidth text only matches SentencePiece through the model's precompiled NFKC charsmap.
    for text in ("music", "  music", "[eod]", "a[eod]b", "ｍｕｓｉｃ"):
        expected = sentencepiece.encode(text, out_type=int)
        assert tokenizer.encode(text, add_special_tokens=False) == expected
        assert tokenizer.encode(text) == [*expected, sentencepiece.eos_id()]
    unknown_ids = tokenizer.encode("𝄞", add_special_tokens=False)
    assert unknown_ids[-1] == sentencepiece.unk_id() == 3
    assert 2 not in unknown_ids
    assert tokenizer.encode("𝄞") == [*unknown_ids, sentencepiece.eos_id()]
    assert tokenizer.unk_token_id == sentencepiece.unk_id() == 3


@pytest.mark.parametrize("nested", [True, False], ids=["nested", "flat"])
def test_wan_t5_encoder_loader_uses_serialized_tokenizer_pipeline(tmp_path, nested: bool) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "umt5"
    model_path.mkdir()
    if nested:
        text_encoder_dir = model_path / "text_encoder"
        text_encoder_dir.mkdir()
        (text_encoder_dir / "config.json").write_text(json.dumps({"model_type": "umt5"}), encoding="utf-8")
        tokenizer_dir = model_path / "tokenizer"
        tokenizer_dir.mkdir()
    else:
        (model_path / "config.json").write_text(json.dumps({"model_type": "umt5"}), encoding="utf-8")
        tokenizer_dir = model_path
    _write_serialized_umt5_tokenizer(tokenizer_dir)

    loader = object.__new__(WanT5EncoderLoader)
    tokenizer = loader._load_model(SimpleNamespace(path=str(model_path)), SubModelType.Tokenizer)

    assert tokenizer.unk_token_id == 3
    assert tokenizer.encode("𝄞", add_special_tokens=False) == [3]


def test_wan_diffusers_loader_uses_serialized_tokenizer_pipeline(tmp_path) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import WanDiffusersModel
    from invokeai.backend.model_manager.taxonomy import SubModelType

    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    _write_serialized_umt5_tokenizer(tokenizer_dir)
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "WanPipeline", "tokenizer": ["transformers", "T5TokenizerFast"]}),
        encoding="utf-8",
    )
    loader = object.__new__(WanDiffusersModel)
    tokenizer = loader._load_model(SimpleNamespace(path=str(tmp_path)), SubModelType.Tokenizer)

    assert tokenizer.unk_token_id == 3
    assert tokenizer.encode("𝄞", add_special_tokens=False) == [3]


@pytest.mark.parametrize(
    ("layout", "tokenizer_name"),
    [("flat", "tokenizer.json"), ("nested", "tokenizer.json"), ("encoder", "spiece.model")],
)
def test_wan_t5_encoder_loader_sizes_the_selected_tokenizer(tmp_path: Path, layout: str, tokenizer_name: str) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import (
        WanT5EncoderLoader,
    )
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "umt5"
    model_path.mkdir()
    if layout == "flat":
        tokenizer_path = model_path
        (model_path / "config.json").write_text(json.dumps({"model_type": "umt5"}), encoding="utf-8")
        (model_path / "model.safetensors").write_bytes(bytes(4096))
    else:
        text_encoder_path = model_path / "text_encoder"
        text_encoder_path.mkdir()
        (text_encoder_path / "config.json").write_text(json.dumps({"model_type": "umt5"}), encoding="utf-8")
        (text_encoder_path / "model.safetensors").write_bytes(bytes(4096))
        tokenizer_path = text_encoder_path if layout == "encoder" else model_path / "tokenizer"
        tokenizer_path.mkdir(exist_ok=True)
        if layout == "nested":
            (text_encoder_path / "spiece.model").write_bytes(bytes(1024))
    tokenizer_bytes = 37
    (tokenizer_path / tokenizer_name).write_bytes(bytes(tokenizer_bytes))
    metadata_bytes = 11 if tokenizer_name == "tokenizer.json" else 0
    if metadata_bytes:
        (tokenizer_path / "tokenizer_config.json").write_bytes(bytes(metadata_bytes))
        (tokenizer_path / "spiece.model").write_bytes(bytes(1024))
        (tokenizer_path / "tokenizer.json.gz").write_bytes(bytes(19))
    elif layout != "flat":
        (tokenizer_path / "tokenizer.json.gz").write_bytes(bytes(19))
    if layout != "flat":
        distracting = tokenizer_path / "tokenizer"
        distracting.mkdir()
        (distracting / "tokenizer.json").write_bytes(bytes(4096))

    loader = object.__new__(WanT5EncoderLoader)
    config = SimpleNamespace()
    expected_size = tokenizer_bytes + metadata_bytes

    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == expected_size
    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer) == (
        expected_size + WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES
    )


def test_wan_diffusers_loader_sizes_only_its_tokenizer_subfolder(tmp_path: Path) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import (
        WanDiffusersModel,
    )
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "wan"
    tokenizer_path = model_path / "tokenizer"
    text_encoder_path = model_path / "text_encoder"
    tokenizer_path.mkdir(parents=True)
    text_encoder_path.mkdir()
    tokenizer_bytes = 41
    (tokenizer_path / "tokenizer.json").write_bytes(bytes(tokenizer_bytes))
    metadata_bytes = 13
    (tokenizer_path / "tokenizer_config.json").write_bytes(bytes(metadata_bytes))
    (tokenizer_path / "spiece.model").write_bytes(bytes(1024))
    (tokenizer_path / "tokenizer.json.gz").write_bytes(bytes(19))
    (text_encoder_path / "model.safetensors").write_bytes(bytes(4096))

    loader = object.__new__(WanDiffusersModel)
    config = SimpleNamespace()
    expected_size = tokenizer_bytes + metadata_bytes

    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == expected_size
    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer) == (
        expected_size + WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES
    )


@pytest.mark.parametrize("tokenizer_name", ["tokenizer.json", "spiece.model"])
@pytest.mark.parametrize("fits", [True, False], ids=["exact-headroom", "insufficient-headroom"])
def test_wan_t5_tokenizer_admission_precedes_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, tokenizer_name: str, fits: bool
) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import (
        WanT5EncoderLoader,
    )
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "umt5"
    model_path.mkdir()
    (model_path / "config.json").write_text(json.dumps({"model_type": "umt5"}), encoding="utf-8")
    tokenizer_bytes = 37
    (model_path / tokenizer_name).write_bytes(bytes(tokenizer_bytes))
    metadata_bytes = 11 if tokenizer_name == "tokenizer.json" else 0
    chat_template_bytes = 0
    if metadata_bytes:
        (model_path / "tokenizer_config.json").write_bytes(bytes(metadata_bytes))
        (model_path / "spiece.model").write_bytes(bytes(1024))
        (model_path / "tokenizer.json.gz").write_bytes(bytes(19))
        (model_path / "vocab.json").write_bytes(bytes(4096))
        (model_path / "merges.txt").write_bytes(bytes(4096))
        (model_path / "tekken.json").write_bytes(bytes(4096))
        chat_template_bytes = 17
        (model_path / "chat_template.jinja").write_bytes(bytes(chat_template_bytes))
    elif tokenizer_name == "spiece.model":
        (model_path / "tokenizer.json.gz").write_bytes(bytes(19))
    config = SimpleNamespace(
        base="Any",
        type="WanT5Encoder",
        format="WanT5Encoder",
        key="wan",
        name="wan",
        path=str(model_path),
    )
    loader = object.__new__(WanT5EncoderLoader)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    loader._logger = MagicMock()
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader.config_check = None
    loader._get_model_path = lambda _config: model_path
    loader._get_cache_key = lambda *_args: "wan-tokenizer"
    parser = MagicMock(return_value=object())
    monkeypatch.setattr(loader, "_load_model", parser)
    expected_size = tokenizer_bytes + metadata_bytes + (chat_template_bytes if metadata_bytes else 0)
    expected_host_bytes = expected_size + WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES
    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == expected_size
    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer) == expected_host_bytes
    host_headroom = expected_host_bytes if fits else expected_host_bytes - 1

    cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(
            side_effect=[IndexError, IndexError, (object(), None)] if fits else [IndexError, IndexError]
        ),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=lambda _size, *, host_bytes_needed: SimpleNamespace(
            ram_headroom_satisfied=host_bytes_needed <= host_headroom
        ),
        put=MagicMock(return_value=SimpleNamespace(release=lambda: None)),
    )
    loader._ram_cache = cache

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_called_once()
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_not_called()


@pytest.mark.parametrize("fits", [True, False], ids=["exact-headroom", "insufficient-headroom"])
def test_wan_t5_tokenizer_admission_uses_selected_versioned_fast_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fits: bool
) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import (
        WanT5EncoderLoader,
    )
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "umt5"
    model_path.mkdir()
    root_tokenizer_bytes = 7
    selected_tokenizer_bytes = 29
    tokenizer_config_bytes = b'{"fast_tokenizer_files": ["tokenizer.json", "tokenizer.5.10.4.json"], "added_tokens_decoder": {"0": {"content": "<extra>"}}}'
    chat_template_bytes = 17
    (model_path / "tokenizer.json").write_bytes(bytes(root_tokenizer_bytes))
    (model_path / "tokenizer.5.10.4.json").write_bytes(bytes(selected_tokenizer_bytes))
    (model_path / "tokenizer_config.json").write_bytes(tokenizer_config_bytes)
    (model_path / "special_tokens_map.json").write_bytes(bytes(4096))
    (model_path / "added_tokens.json").write_bytes(bytes(4096))
    (model_path / "chat_template.jinja").write_bytes(bytes(chat_template_bytes))

    config = SimpleNamespace(
        base="Any",
        type="WanT5Encoder",
        format="WanT5Encoder",
        key="wan",
        name="wan",
        path=str(model_path),
    )
    loader = object.__new__(WanT5EncoderLoader)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    loader._logger = MagicMock()
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader.config_check = None
    loader._get_model_path = lambda _config: model_path
    loader._get_cache_key = lambda *_args: "wan-versioned-tokenizer"
    parser = MagicMock(return_value=object())
    monkeypatch.setattr(loader, "_load_model", parser)
    expected_size = root_tokenizer_bytes + selected_tokenizer_bytes + len(tokenizer_config_bytes) + chat_template_bytes
    expected_host_bytes = expected_size + WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES
    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == expected_size
    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer) == expected_host_bytes
    host_headroom = expected_host_bytes if fits else expected_host_bytes - 1

    cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(
            side_effect=[IndexError, IndexError, (object(), None)] if fits else [IndexError, IndexError]
        ),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=lambda _size, *, host_bytes_needed: SimpleNamespace(
            ram_headroom_satisfied=host_bytes_needed <= host_headroom
        ),
        put=MagicMock(return_value=SimpleNamespace(release=lambda: None)),
    )
    loader._ram_cache = cache

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_called_once()
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_not_called()


def test_wan_t5_oversized_config_refuses_host_admission_before_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import invokeai.backend.model_manager.load.model_loaders.wan as wan_loaders
    from invokeai.backend.model_manager.load.model_loaders.wan import (
        WanT5EncoderLoader,
    )
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "umt5"
    model_path.mkdir()
    root_tokenizer_bytes = 7
    largest_versioned_tokenizer_bytes = 41
    smaller_versioned_tokenizer_bytes = 29
    tokenizer_config_prefix = b'{"fast_tokenizer_files": ["tokenizer.5.10.4.json", "tokenizer.5.9.0.json"]}'
    config_limit = len(tokenizer_config_prefix)
    monkeypatch.setattr(wan_loaders, "_WAN_T5_TOKENIZER_CONFIG_MAX_BYTES", config_limit)
    tokenizer_config_bytes = tokenizer_config_prefix + b" "
    assert len(tokenizer_config_bytes) == config_limit + 1
    chat_template_bytes = 17
    additional_template_bytes = 19
    (model_path / "tokenizer.json").write_bytes(bytes(root_tokenizer_bytes))
    (model_path / "tokenizer.5.10.4.json").write_bytes(bytes(smaller_versioned_tokenizer_bytes))
    (model_path / "tokenizer.5.9.0.json").write_bytes(bytes(largest_versioned_tokenizer_bytes))
    (model_path / "tokenizer_config.json").write_bytes(tokenizer_config_bytes)
    (model_path / "special_tokens_map.json").write_bytes(bytes(4096))
    (model_path / "added_tokens.json").write_bytes(bytes(4096))
    (model_path / "chat_template.jinja").write_bytes(bytes(chat_template_bytes))
    additional_templates = model_path / "additional_chat_templates"
    additional_templates.mkdir()
    (additional_templates / "extra.jinja").write_bytes(bytes(additional_template_bytes))

    def fail_json_loads(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("oversized tokenizer_config.json must not be decoded")

    monkeypatch.setattr(wan_loaders.json, "loads", fail_json_loads)
    config = SimpleNamespace(
        base="Any",
        type="WanT5Encoder",
        format="WanT5Encoder",
        key="wan",
        name="wan",
        path=str(model_path),
    )
    loader = object.__new__(WanT5EncoderLoader)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    loader._logger = MagicMock()
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader.config_check = None
    loader._get_model_path = lambda _config: model_path
    loader._get_cache_key = lambda *_args: "wan-oversized-config-tokenizer"
    parser = MagicMock(return_value=object())
    monkeypatch.setattr(loader, "_load_model", parser)
    expected_size = (
        root_tokenizer_bytes
        + largest_versioned_tokenizer_bytes
        + len(tokenizer_config_bytes)
        + 4096
        + 4096
        + chat_template_bytes
        + additional_template_bytes
    )
    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == expected_size

    cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(),
        put=MagicMock(),
    )
    loader._ram_cache = cache

    with pytest.raises(ValueError, match=r"tokenizer_config\.json.*inspection limit"):
        loader._load_and_cache(config, SubModelType.Tokenizer)
    parser.assert_not_called()
    cache.make_room.assert_not_called()


def test_wan_t5_oversized_config_loads_nested_tokenizer_without_host_admission(tmp_path: Path) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "umt5"
    versions = model_path / "versions"
    versions.mkdir(parents=True)
    root = model_path / "tokenizer.json"
    root_backend = Tokenizer(
        WordLevel(
            {"<pad>": 0, "</s>": 1, "<s>": 2, "<unk>": 3, "root_unique": 4},
            unk_token="<unk>",
        )
    )
    root_backend.pre_tokenizer = Whitespace()
    root_backend.save(str(root))
    selected = versions / "tokenizer.5.10.4.json"
    selected_backend = Tokenizer(
        WordLevel(
            {"<pad>": 0, "</s>": 1, "<s>": 2, "<unk>": 3, "nested_unique": 4},
            unk_token="<unk>",
        )
    )
    selected_backend.pre_tokenizer = Whitespace()
    selected_backend.save(str(selected))
    config_bytes = json.dumps(
        {
            "fast_tokenizer_files": ["versions/tokenizer.5.10.4.json"],
            "tokenizer_class": "PreTrainedTokenizerFast",
            "pad_token": "<pad>",
            "eos_token": "</s>",
            "bos_token": "<s>",
            "unk_token": "<unk>",
            "oversized_metadata": "x" * (1 * 2**20),
        }
    ).encode()
    (model_path / "tokenizer_config.json").write_bytes(config_bytes)
    assert len(config_bytes) > 1 * 2**20

    config = SimpleNamespace(
        path=str(model_path), base="Any", type="WanT5Encoder", format="WanT5Encoder", key="umt5", name="umt5"
    )
    loader = object.__new__(WanT5EncoderLoader)
    expected_disk = root.stat().st_size + (model_path / "tokenizer_config.json").stat().st_size
    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == expected_disk
    with pytest.raises(ValueError, match=r"tokenizer_config\.json.*inspection limit"):
        loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    loader._logger = MagicMock()
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader.config_check = None
    loader._get_model_path = lambda _config: model_path
    loader._get_cache_key = lambda *_args: "wan-oversized-config-no-host-admission"
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: False,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(return_value=SimpleNamespace(release=lambda: None)),
    )
    loader._load_and_cache(config, SubModelType.Tokenizer)
    tokenizer = loader._ram_cache.put.call_args.kwargs["model"]

    assert tokenizer.get_vocab()["nested_unique"] == 4
    assert tokenizer.tokenize("nested_unique") == ["nested_unique"]
