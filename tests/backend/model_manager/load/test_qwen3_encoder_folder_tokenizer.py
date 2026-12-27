"""Which tokenizer a Qwen3 encoder folder loads with: its own where it has a vocabulary, else the bundled Qwen3 one."""

import base64
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3Config

from invokeai.backend.model_manager.configs.qwen3_encoder import Qwen3Encoder_Qwen3Encoder_Config
from invokeai.backend.model_manager.load.model_loaders.z_image import Qwen3EncoderLoader
from invokeai.backend.model_manager.taxonomy import SubModelType


def _encoder_folder(root: Path, *, nested: bool) -> Path:
    """An encoder folder without weights or tokenizer. Returns where the layout keeps its tokenizer files."""
    # The config.json matters: with it, AutoTokenizer returns an empty tokenizer instead of raising.
    Qwen3Config(vocab_size=32).save_pretrained(root / "text_encoder" if nested else root)
    tokenizer_dir = root / "tokenizer" if nested else root
    tokenizer_dir.mkdir(exist_ok=True)
    return tokenizer_dir


def _save_word_vocabulary(path: Path, a_id: int) -> None:
    """A fast tokenizer that encodes "a" as `a_id`; the bundled Qwen3 one encodes it as 64."""
    vocabulary = Tokenizer(models.WordLevel({"<|endoftext|>": 0, "a": a_id}, unk_token="<|endoftext|>"))
    vocabulary.pre_tokenizer = pre_tokenizers.Whitespace()
    vocabulary.save(str(path))


def _listing(*names: str) -> str:
    return json.dumps({"fast_tokenizer_files": list(names)})


def _load_tokenizer(root: Path) -> PreTrainedTokenizerBase:
    config = Qwen3Encoder_Qwen3Encoder_Config.model_construct(path=str(root), name="folder", key="folder")
    return object.__new__(Qwen3EncoderLoader)._load_model(config, SubModelType.Tokenizer)


@pytest.mark.parametrize(
    "nested, files",
    [
        (False, {}),
        (True, {}),
        (True, {"tokenizer_config.json": "{}"}),
        (False, {"vocab.json": '{"a": 0}'}),
        # AutoTokenizer reads none of the vocabulary files below and would return an empty tokenizer.
        (False, {"tokenizer.4.0.0.json": "{}"}),
        (False, {"tokenizer.4.0.0.json": "{}", "tokenizer_config.json": "{}"}),
        (False, {"tokenizer.999.0.0.json": "{}", "tokenizer_config.json": _listing("tokenizer.999.0.0.json")}),
        # AutoTokenizer would raise here, but there is no vocabulary to protect.
        (False, {"tokenizer_config.json": "{"}),
        (False, {"tokenizer_config.json": '{"fast_tokenizer_files": null}'}),
    ],
    ids=[
        "root-config-only",
        "nested-no-tokenizer",
        "nested-tokenizer-config-only",
        "vocab-without-merges",
        "versioned-file-without-tokenizer-config",
        "versioned-file-not-listed",
        "only-a-newer-versions-file",
        "unreadable-tokenizer-config-only",
        "invalid-file-list-only",
    ],
)
def test_a_folder_without_a_vocabulary_uses_the_bundled_qwen3_tokenizer(
    tmp_path: Path, nested: bool, files: dict[str, str]
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=nested)
    for name, content in files.items():
        (tokenizer_dir / name).write_text(content)

    tokenizer = _load_tokenizer(tmp_path)

    assert tokenizer.chat_template
    assert tokenizer("A cinematic photo of a cat").input_ids == [32, 64665, 6548, 315, 264, 8251]


def test_a_listed_but_missing_versioned_file_uses_the_bundled_tokenizer_despite_a_tokenizer_json(
    tmp_path: Path,
) -> None:
    """The first assertion pins the Transformers behavior the folder check relies on: it does not read a valid
    tokenizer.json here. If it fails after a Transformers upgrade, the folder check has to follow.
    """
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    _save_word_vocabulary(tokenizer_dir / "tokenizer.json", a_id=1)
    (tokenizer_dir / "tokenizer_config.json").write_text(_listing("tokenizer.4.0.0.json"))

    assert AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)("a").input_ids == []
    assert _load_tokenizer(tmp_path)("a").input_ids == [64]


@pytest.mark.parametrize(
    "nested, file_format",
    [(False, "tokenizer.json"), (True, "tokenizer.json"), (True, "with-tokenizer-config"), (False, "vocab-and-merges")],
    ids=["root", "nested", "nested-with-tokenizer-config", "vocab-and-merges"],
)
def test_a_folders_own_vocabulary_wins(tmp_path: Path, nested: bool, file_format: str) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=nested)
    if file_format == "vocab-and-merges":
        (tokenizer_dir / "vocab.json").write_text(json.dumps({"<|endoftext|>": 0, "a": 1}))
        (tokenizer_dir / "merges.txt").write_text("#version: 0.2\n")
    else:
        _save_word_vocabulary(tokenizer_dir / "tokenizer.json", a_id=1)
    if file_format == "with-tokenizer-config":
        (tokenizer_dir / "tokenizer_config.json").write_text("{}")

    assert _load_tokenizer(tmp_path)("a").input_ids == [1]


@pytest.mark.parametrize(
    "nested, files, expected_id",
    [
        (False, {"tokenizer.4.0.0.json": 2}, 2),
        (True, {"tokenizer.4.0.0.json": 2}, 2),
        (False, {"tokenizer.4.0.0.json": 2, "tokenizer.json": 1}, 2),
        (False, {"tokenizer.999.0.0.json": 2, "tokenizer.json": 1}, 1),
    ],
    ids=["root", "nested", "beside-tokenizer-json", "newer-versions-file-falls-back-to-tokenizer-json"],
)
def test_a_folders_versioned_vocabulary_is_picked_as_transformers_does(
    tmp_path: Path, nested: bool, files: dict[str, int], expected_id: int
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=nested)
    for name, a_id in files.items():
        _save_word_vocabulary(tokenizer_dir / name, a_id)
    listed = [name for name in files if name != "tokenizer.json"]
    (tokenizer_dir / "tokenizer_config.json").write_text(_listing(*listed))

    assert _load_tokenizer(tmp_path)("a").input_ids == [expected_id]


@pytest.mark.parametrize("vocabulary_file", ["tokenizer.json", "tokenizer.4.0.0.json"])
def test_an_unreadable_tokenizer_config_is_reported_for_a_folder_with_a_vocabulary(
    tmp_path: Path, vocabulary_file: str
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    _save_word_vocabulary(tokenizer_dir / vocabulary_file, a_id=1)
    (tokenizer_dir / "tokenizer_config.json").write_text("{")

    with pytest.raises(json.JSONDecodeError):
        _load_tokenizer(tmp_path)


@pytest.mark.parametrize("file_name", ["tokenizer.model", "tiktoken.model"])
def test_a_folders_own_tiktoken_vocabulary_wins(tmp_path: Path, file_name: str) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    # One ranked token per byte, so "a" is its byte value here and 64 in the Qwen3 vocabulary.
    ranks = "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
    (tokenizer_dir / file_name).write_text(ranks)

    assert _load_tokenizer(tmp_path)("a").input_ids == [97]
