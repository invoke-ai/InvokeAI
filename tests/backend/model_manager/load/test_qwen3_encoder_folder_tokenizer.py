"""Which tokenizer a Qwen3 encoder folder loads with: its own where it has a vocabulary, else the bundled Qwen3 one."""

import base64
import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerBase, Qwen3Config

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
    ],
    ids=["root-config-only", "nested-no-tokenizer", "nested-tokenizer-config-only", "vocab-without-merges"],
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


@pytest.mark.parametrize(
    "nested, file_format",
    [(False, "tokenizer.json"), (True, "tokenizer.json"), (False, "vocab-and-merges")],
    ids=["root", "nested", "vocab-and-merges"],
)
def test_a_folders_own_vocabulary_wins(tmp_path: Path, nested: bool, file_format: str) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=nested)
    vocab = {"<|endoftext|>": 0, "a": 1}
    if file_format == "tokenizer.json":
        own = Tokenizer(models.WordLevel(vocab, unk_token="<|endoftext|>"))
        own.pre_tokenizer = pre_tokenizers.Whitespace()
        own.save(str(tokenizer_dir / "tokenizer.json"))
    else:
        (tokenizer_dir / "vocab.json").write_text(json.dumps(vocab))
        (tokenizer_dir / "merges.txt").write_text("#version: 0.2\n")

    assert _load_tokenizer(tmp_path)("a").input_ids == [1]


@pytest.mark.parametrize("file_name", ["tokenizer.model", "tiktoken.model"])
def test_a_folders_own_tiktoken_vocabulary_wins(tmp_path: Path, file_name: str) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    # One ranked token per byte, so "a" is its byte value here and 64 in the Qwen3 vocabulary.
    ranks = "".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256))
    (tokenizer_dir / file_name).write_text(ranks)

    assert _load_tokenizer(tmp_path)("a").input_ids == [97]
