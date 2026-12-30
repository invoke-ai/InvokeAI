"""Which tokenizer a Qwen3 encoder folder loads with: its own where it has a vocabulary, else the bundled Qwen3 one.

A folder read as its own tokenizer is also sized as one.
"""

import base64
import errno
import json
import os
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen3Config

from invokeai.backend.model_manager.configs.qwen3_encoder import Qwen3Encoder_Qwen3Encoder_Config
from invokeai.backend.model_manager.load.model_loaders.z_image import Qwen3EncoderLoader
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.qwen3.qwen3_tokenizer import load_bundled_qwen3_tokenizer
from tests.fixtures.tokenizer_admission import AdmissionCache, make_loader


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


def _save_vocab_and_merges(tokenizer_dir: Path) -> None:
    """A slow tokenizer's two files, which encode "a" as 1."""
    (tokenizer_dir / "vocab.json").write_text(json.dumps({"<|endoftext|>": 0, "a": 1}))
    (tokenizer_dir / "merges.txt").write_text("#version: 0.2\n")


def _save_byte_ranks(path: Path) -> None:
    """A tiktoken vocabulary with one ranked token per byte, so "a" is its byte value, 97, and not Qwen3's 64."""
    path.write_text("".join(f"{base64.b64encode(bytes([i])).decode()} {i}\n" for i in range(256)))


def _listing(*names: str) -> str:
    return json.dumps({"fast_tokenizer_files": list(names)})


def _config(root: Path) -> Qwen3Encoder_Qwen3Encoder_Config:
    return Qwen3Encoder_Qwen3Encoder_Config.model_construct(path=str(root), name="folder", key="folder")


def _load_tokenizer(root: Path) -> PreTrainedTokenizerBase:
    return object.__new__(Qwen3EncoderLoader)._load_model(_config(root), SubModelType.Tokenizer)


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
        # Only a file directly in the tokenizer folder counts: sizing charges no other.
        (False, {"sub/tokenizer.4.0.0.json": "{}", "tokenizer_config.json": _listing("sub/tokenizer.4.0.0.json")}),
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
        "listed-file-in-a-subfolder",
    ],
)
def test_a_folder_without_a_vocabulary_uses_the_bundled_qwen3_tokenizer(
    tmp_path: Path, nested: bool, files: dict[str, str]
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=nested)
    for name, content in files.items():
        (tokenizer_dir / name).parent.mkdir(exist_ok=True)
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
    "vocabulary_file, listed_file, expected_id",
    [
        # The folder's parser would return an empty tokenizer for a config that lists a missing file.
        ("tokenizer.json", "tokenizer.4.0.0.json", 64),
        # Only the config makes this folder's vocabulary count.
        ("my_tokenizer.4.0.0.json", "my_tokenizer.4.0.0.json", 2),
    ],
    ids=["lists-a-missing-file", "selects-a-versioned-file"],
)
def test_a_tokenizer_config_the_file_system_finds_under_another_case_still_selects_the_vocabulary(
    tmp_path: Path, vocabulary_file: str, listed_file: str, expected_id: int
) -> None:
    """Transformers opens the config by name, so on a case-folding file system it reads this one."""
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    if not (tokenizer_dir / "CONFIG.JSON").is_file():
        pytest.skip("needs a file system that folds case")
    _save_word_vocabulary(tokenizer_dir / vocabulary_file, a_id=2)
    (tokenizer_dir / "Tokenizer_Config.json").write_text(_listing(listed_file))
    cache = AdmissionCache(integrated=True, headroom=1024 * 2**20)
    try:
        load_bundled_qwen3_tokenizer()  # warm, so that a request for memory comes from the folder
        loaded, _ = make_loader(Qwen3EncoderLoader, cache)._load_and_cache(_config(tmp_path), SubModelType.Tokenizer)
    finally:
        load_bundled_qwen3_tokenizer.cache_clear()

    assert loaded("a").input_ids == [expected_id]
    # A cold local parse in both cases: sizing opens no file, so a tokenizer.json is charged even when the config does
    # not select it.
    [(_, host)] = cache.requests
    assert host >= 119 * 2**20


@pytest.mark.parametrize(
    "nested, file_format",
    [(False, "tokenizer.json"), (True, "tokenizer.json"), (True, "with-tokenizer-config"), (False, "vocab-and-merges")],
    ids=["root", "nested", "nested-with-tokenizer-config", "vocab-and-merges"],
)
def test_a_folders_own_vocabulary_wins(tmp_path: Path, nested: bool, file_format: str) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=nested)
    if file_format == "vocab-and-merges":
        _save_vocab_and_merges(tokenizer_dir)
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


@pytest.mark.parametrize("stage", ["sizing", "load"])
def test_an_allocation_failure_while_looking_for_versioned_vocabularies_is_not_read_as_none_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    _save_word_vocabulary(tokenizer_dir / "tokenizer.4.0.0.json", a_id=1)
    (tokenizer_dir / "tokenizer_config.json").write_text("{")
    original_scandir = os.scandir
    error = OSError(errno.ENOMEM, "injected scandir allocation failure")

    def failing_scandir(path):
        if isinstance(path, (str, os.PathLike)) and Path(path) == tokenizer_dir:
            raise error
        return original_scandir(path)

    monkeypatch.setattr(os, "scandir", failing_scandir)

    cache = AdmissionCache(integrated=True, headroom=1024 * 2**20)

    # The cached load reports a host allocation failure as torch's out-of-memory error.
    expected = torch.OutOfMemoryError if stage == "sizing" else MemoryError
    with pytest.raises(expected, match="injected scandir allocation failure") as exc_info:
        if stage == "sizing":
            make_loader(Qwen3EncoderLoader, cache)._load_and_cache(_config(tmp_path), SubModelType.Tokenizer)
        else:
            _load_tokenizer(tmp_path)

    failure = exc_info.value.__cause__ if stage == "sizing" else exc_info.value
    assert failure.__cause__ is error
    assert cache.requests == []


@pytest.mark.parametrize("file_name", ["tokenizer.model", "tiktoken.model"])
def test_a_folders_own_tiktoken_vocabulary_wins(tmp_path: Path, file_name: str) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    _save_byte_ranks(tokenizer_dir / file_name)

    assert _load_tokenizer(tmp_path)("a").input_ids == [97]


@pytest.mark.parametrize(
    "layout, expected_id",
    [
        ("tokenizer.json", 1),
        ("vocab-and-merges", 1),
        ("tokenizer.model", 97),
        ("tiktoken.model", 97),
        ("config-selected", 2),
    ],
)
def test_a_folder_that_loads_its_own_vocabulary_is_charged_as_a_cold_local_parse(
    tmp_path: Path, layout: str, expected_id: int
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    if layout == "tokenizer.json":
        _save_word_vocabulary(tokenizer_dir / layout, a_id=1)
    elif layout == "vocab-and-merges":
        _save_vocab_and_merges(tokenizer_dir)
    elif layout == "config-selected":
        # Transformers searches, not full-matches, the versioned name, so this file is one it reads.
        _save_word_vocabulary(tokenizer_dir / "my_tokenizer.4.0.0.json", a_id=2)
        (tokenizer_dir / "tokenizer_config.json").write_text(_listing("my_tokenizer.4.0.0.json"))
    else:
        _save_byte_ranks(tokenizer_dir / layout)
    cache = AdmissionCache(integrated=True, headroom=1024 * 2**20)
    try:
        load_bundled_qwen3_tokenizer()  # warm, so that sizing the folder as bundled would charge nothing
        loaded, _ = make_loader(Qwen3EncoderLoader, cache)._load_and_cache(_config(tmp_path), SubModelType.Tokenizer)
    finally:
        load_bundled_qwen3_tokenizer.cache_clear()

    assert loaded("a").input_ids == [expected_id]
    [(_, host)] = cache.requests
    assert host >= 119 * 2**20


@pytest.mark.parametrize(
    "nested, file_name",
    [(False, "tokenizer_config.json"), (True, "tokenizer_config.json"), (False, "tokenizer.4.0.0.json")],
    ids=["root-config-only", "nested-config-only", "versioned-file-without-config"],
)
def test_a_folder_without_a_usable_vocabulary_costs_nothing_beside_a_warm_bundled_tokenizer(
    tmp_path: Path, nested: bool, file_name: str
) -> None:
    (_encoder_folder(tmp_path, nested=nested) / file_name).write_text("{}")
    cache = AdmissionCache(integrated=True, headroom=0)
    try:
        bundled = load_bundled_qwen3_tokenizer()
        loaded, _ = make_loader(Qwen3EncoderLoader, cache)._load_and_cache(_config(tmp_path), SubModelType.Tokenizer)
    finally:
        load_bundled_qwen3_tokenizer.cache_clear()

    assert loaded is bundled
    assert cache.requests == [(0, 0)]


def test_a_folder_with_only_a_tokenizer_config_is_charged_as_the_cold_bundled_tokenizer(tmp_path: Path) -> None:
    requests = []
    load_bundled_qwen3_tokenizer.cache_clear()
    for name, config_text in (("config-only", "{}"), ("no-tokenizer", None)):
        tokenizer_dir = _encoder_folder(tmp_path / name, nested=False)
        if config_text is not None:
            (tokenizer_dir / "tokenizer_config.json").write_text(config_text)
        cache = AdmissionCache(integrated=True, headroom=0)
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            make_loader(Qwen3EncoderLoader, cache)._load_and_cache(_config(tokenizer_dir), SubModelType.Tokenizer)
        requests.append(cache.requests)

    assert requests[0] == requests[1]
