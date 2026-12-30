"""Which tokenizer a Qwen3 encoder folder loads with: its own where it has a vocabulary, else the bundled Qwen3 one.

A folder read as its own tokenizer is also sized as one.
"""

import base64
import errno
import json
import logging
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


_UNLISTED = "my_tokenizer.4.0.0.json"


def _config(root: Path) -> Qwen3Encoder_Qwen3Encoder_Config:
    return Qwen3Encoder_Qwen3Encoder_Config.model_construct(path=str(root), name="folder", key="folder")


def _load_tokenizer(root: Path) -> PreTrainedTokenizerBase:
    loader = object.__new__(Qwen3EncoderLoader)
    loader._logger = logging.getLogger(__name__)
    return loader._load_model(_config(root), SubModelType.Tokenizer)


@pytest.mark.parametrize(
    "nested, files",
    [
        (False, {}),
        (True, {}),
        (True, {"tokenizer_config.json": "{}"}),
        (False, {"vocab.json": '{"a": 0}'}),
        # AutoTokenizer builds no vocabulary from any of the files below.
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
    """Transformers does not read the valid tokenizer.json here, and the tokenizer it returns has no vocabulary."""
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


@pytest.mark.parametrize(
    "broken_file, error",
    [("tokenizer_config.json", json.JSONDecodeError), ("tokenizer.json", Exception)],
    ids=["unreadable-config", "corrupt-tokenizer-json"],
)
def test_a_folders_broken_standard_tokenizer_is_reported(
    tmp_path: Path, broken_file: str, error: type[Exception]
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    _save_word_vocabulary(tokenizer_dir / "tokenizer.json", a_id=1)
    (tokenizer_dir / broken_file).write_text("{")

    with pytest.raises(error):
        _load_tokenizer(tmp_path)


@pytest.mark.parametrize(
    "nested, files",
    [
        (True, {"original/tokenizer.model": "x", "sub/tokenizer.json": "{"}),
        (True, {f"{_UNLISTED}": "{", "tokenizer_config.json": "{}"}),
        (False, {"sub/tokenizer.json": "{", "tokenizer_config.json": "{"}),
        (False, {"sub/tokenizer.4.0.0.json": "{", "tokenizer_config.json": _listing("sub/tokenizer.4.0.0.json")}),
    ],
    ids=["nested-only-without-config", "unlisted-versioned-file", "unreadable-config", "corrupt-listed-file"],
)
def test_a_failure_without_a_standard_vocabulary_uses_the_bundled_tokenizer_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, nested: bool, files: dict[str, str]
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=nested)
    for name, content in files.items():
        (tokenizer_dir / name).parent.mkdir(exist_ok=True)
        (tokenizer_dir / name).write_text(content)

    with caplog.at_level(logging.WARNING, logger=__name__):
        tokenizer = _load_tokenizer(tmp_path)

    assert tokenizer("a").input_ids == [_BUNDLED_A_ID]
    [warning] = [record.getMessage() for record in caplog.records if record.name == __name__]
    assert str(tokenizer_dir) in warning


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


@pytest.mark.parametrize(
    "files",
    [
        {"tokenizer_config.json": '{"tokenizer_class": "T5Tokenizer"}'},
        {"tokenizer_config.json": '{"tokenizer_class": "Qwen2Tokenizer", "unk_token": null, "eos_token": null}'},
        # The class would read vocab.txt, which is not one of the names a Qwen3 folder is parsed for.
        {"tokenizer_config.json": '{"tokenizer_class": "BertTokenizer"}', "vocab.txt": "[UNK]"},
    ],
    ids=["foreign-class", "null-special-tokens", "foreign-class-with-its-vocabulary"],
)
def test_a_folder_that_is_not_parsed_is_charged_as_the_bundled_tokenizer(tmp_path: Path, files: dict[str, str]) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    for name, content in files.items():
        (tokenizer_dir / name).write_text(content)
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


# Enough that a size estimate which includes a vocabulary this large cannot be mistaken for one without it.
_PADDING = 2**20
_BUNDLED_A_ID = 64


def _save_large_word_vocabulary(path: Path, a_id: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _save_word_vocabulary(path, a_id)
    with path.open("a") as file:
        file.write(" " * _PADDING)


def _load_and_size(root: Path) -> tuple[list[int], int]:
    """The IDs of "a" from the folder's tokenizer and the bytes charged for it beside a warm bundled one."""
    cache = AdmissionCache(integrated=True, headroom=1024 * 2**20)
    try:
        load_bundled_qwen3_tokenizer()
        loaded, _ = make_loader(Qwen3EncoderLoader, cache)._load_and_cache(_config(root), SubModelType.Tokenizer)
    finally:
        load_bundled_qwen3_tokenizer.cache_clear()
    [(size, _)] = cache.requests
    return loaded("a").input_ids, size


@pytest.mark.parametrize("nested", [False, True], ids=["root", "nested"])
def test_a_vocabulary_listed_with_a_path_is_loaded_and_sized(tmp_path: Path, nested: bool) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=nested)
    _save_large_word_vocabulary(tokenizer_dir / "nested" / "tokenizer.4.0.0.json", a_id=2)
    (tokenizer_dir / "tokenizer_config.json").write_text(_listing("nested/tokenizer.4.0.0.json"))

    ids, size = _load_and_size(tmp_path)

    assert ids == [2]
    assert size >= _PADDING


_VERSIONED = "tokenizer.4.0.0.json"
_WINDOWS = os.name == "nt"


@pytest.mark.parametrize(
    "file, listed, loads",
    [
        (f"a/b/{_VERSIONED}", f"a/b/{_VERSIONED}", True),
        (_VERSIONED, f"./{_VERSIONED}", True),
        (f"nested/{_VERSIONED}", "{tokenizer_dir}/nested/" + _VERSIONED, True),
        # A backslash separates folders, ".." cancels a folder that does not exist and a trailing dot is dropped on
        # Windows only.
        (f"nested/{_VERSIONED}", f"nested\\{_VERSIONED}", _WINDOWS),
        (_VERSIONED, f"gone/../{_VERSIONED}", _WINDOWS),
        (_VERSIONED, f"{_VERSIONED}.", _WINDOWS),
        (_VERSIONED, f"{_VERSIONED}/", False),
        (f"{_VERSIONED}/inside", _VERSIONED, False),
        (f"nested/{_VERSIONED}", f"elsewhere/{_VERSIONED}", False),
    ],
    ids=[
        "two-folders-down",
        "dot-prefix",
        "absolute",
        "backslash",
        "through-a-missing-folder",
        "trailing-dot",
        "trailing-slash",
        "a-folder-of-that-name",
        "not-at-the-listed-path",
    ],
)
def test_a_listed_path_is_used_exactly_where_the_parser_reads_it(
    tmp_path: Path, file: str, listed: str, loads: bool
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    _save_large_word_vocabulary(tokenizer_dir / file, a_id=2)
    listed = listed.replace("{tokenizer_dir}", tokenizer_dir.as_posix())
    (tokenizer_dir / "tokenizer_config.json").write_text(_listing(listed))

    ids, size = _load_and_size(tmp_path)

    if loads:
        assert ids == [2]
        assert size >= _PADDING
    else:
        assert ids == [_BUNDLED_A_ID]


@pytest.mark.parametrize("form", ["relative", "absolute", "tokenizer-file-key"])
def test_a_vocabulary_the_config_names_outside_a_parsed_folder_is_loaded(tmp_path: Path, form: str) -> None:
    tokenizer_dir = _encoder_folder(tmp_path / "model", nested=False)
    _save_word_vocabulary(tokenizer_dir / "tokenizer.json", a_id=1)
    outside = tmp_path / "outside" / _VERSIONED
    _save_large_word_vocabulary(outside, a_id=2)
    config = {
        "relative": _listing(f"../outside/{_VERSIONED}"),
        "absolute": _listing(outside.as_posix()),
        "tokenizer-file-key": json.dumps({"tokenizer_file": outside.as_posix()}),
    }[form]
    (tokenizer_dir / "tokenizer_config.json").write_text(config)

    assert _load_tokenizer(tmp_path / "model")("a").input_ids == [2]


# As Qwen3's own tokenizer_config.json does: tokens that are added to the vocabulary without being special.
_ADDED_TOKENS_CONFIG = json.dumps(
    {"added_tokens_decoder": {"151667": {"content": "<think>", "special": False}}, "eos_token": "<|endoftext|>"}
)


@pytest.mark.parametrize(
    "files",
    [
        # The parser takes the key over the folder's tokenizer.json, which also keeps it from the tokenizer.model.
        {
            "tokenizer.json": None,
            "tokenizer.model": None,
            "tokenizer_config.json": '{"tokenizer_file": "/no/such/tokenizer.json"}',
        },
        # A folder of the listed name keeps the parser from the tokenizer.model too.
        {f"{_VERSIONED}/inside": "", "tokenizer.model": None, "tokenizer_config.json": _listing(_VERSIONED)},
        # Parsed, and the vocabulary holds only tokens the config declares: "a" is its end-of-text token.
        {
            "tokenizer.json": None,
            "tokenizer_config.json": json.dumps(
                {"tokenizer_class": "BertTokenizer", "unk_token": "<|endoftext|>", "eos_token": "a"}
            ),
        },
        # Parsed for the nested file, which the parser does not read: this class then builds a vocabulary of its special
        # tokens alone, fewer than its vocab_size.
        {"sub/tokenizer.json": "", "tokenizer_config.json": '{"tokenizer_class": "DebertaV2Tokenizer"}'},
        # Not parsed.
        {"tokenizer_config.json": _ADDED_TOKENS_CONFIG},
        {"tokenizer_config.json": '{"tokenizer_class": "T5Tokenizer"}'},
        {"tokenizer_config.json": '{"tokenizer_class": "Qwen2Tokenizer", "unk_token": null, "eos_token": null}'},
        {"vocab.txt": "[UNK]", "tokenizer_config.json": '{"tokenizer_class": "BertTokenizer"}'},
        {"special_tokens_map.json": "{}"},
        {"added_tokens.json": "{}"},
        {_VERSIONED: "{}"},
        {"vocab.json": '{"a": 0}'},
    ],
    ids=[
        "stale-tokenizer-file-key",
        "listed-name-is-a-folder",
        "only-special-tokens",
        "fewer-declared-tokens-than-vocab-size",
        "config-only-with-added-tokens",
        "config-only-foreign-class",
        "config-only-null-special-tokens",
        "foreign-class-with-its-vocabulary",
        "special-tokens-map-only",
        "added-tokens-file-only",
        "versioned-file-without-config",
        "vocab-without-merges",
    ],
)
def test_tokenizer_files_without_a_vocabulary_are_replaced_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, files: dict[str, str | None]
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    for name, content in files.items():
        (tokenizer_dir / name).parent.mkdir(exist_ok=True)
        if content is not None:
            (tokenizer_dir / name).write_text(content)
        elif name == "tokenizer.json":
            _save_word_vocabulary(tokenizer_dir / name, a_id=2)
        else:
            _save_byte_ranks(tokenizer_dir / name)

    with caplog.at_level(logging.WARNING, logger=__name__):
        tokenizer = _load_tokenizer(tmp_path)

    assert tokenizer("a").input_ids == [_BUNDLED_A_ID]
    [warning] = [record.getMessage() for record in caplog.records if record.name == __name__]
    assert str(tokenizer_dir) in warning


@pytest.mark.parametrize("nested", [False, True], ids=["root", "nested"])
def test_a_folder_without_tokenizer_files_is_replaced_without_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, nested: bool
) -> None:
    _encoder_folder(tmp_path, nested=nested)

    with caplog.at_level(logging.WARNING, logger=__name__):
        assert _load_tokenizer(tmp_path)("a").input_ids == [_BUNDLED_A_ID]

    assert not [record for record in caplog.records if record.name == __name__]


@pytest.mark.parametrize("config", ["{}", '{"tokenizer_class": "T5Tokenizer"}', "{"])
def test_a_folder_with_only_a_tokenizer_config_is_not_parsed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: str
) -> None:
    (_encoder_folder(tmp_path, nested=False) / "tokenizer_config.json").write_text(config)

    parsed = []

    try:
        bundled = load_bundled_qwen3_tokenizer()
        # Recorded rather than raised: the loader handles a parser's exception.
        monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *args, **kwargs: parsed.append(args))
        loaded = _load_tokenizer(tmp_path)
    finally:
        load_bundled_qwen3_tokenizer.cache_clear()

    assert parsed == []
    assert loaded is bundled


@pytest.mark.parametrize("failure", ["null-special-tokens", "encoding-raises"])
def test_a_parsed_tokenizer_that_cannot_encode_is_replaced_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, failure: str
) -> None:
    """Both hold a token that is neither added nor special, so only encoding tells that they are of no use."""
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    # The folder is parsed for this file, which neither class reads by itself.
    nested_file = tokenizer_dir / "sub" / "tokenizer.json"
    nested_file.parent.mkdir()
    _save_word_vocabulary(nested_file, a_id=1)
    if failure == "null-special-tokens":
        # Without special tokens the class's own unknown token counts as a plain one.
        config = {"tokenizer_class": "Qwen2Tokenizer", "unk_token": None, "eos_token": None, "pad_token": None}
    else:
        # A JSON file read as a word list, which then lacks the unknown token.
        config = {"tokenizer_class": "BertTokenizer", "vocab_file": nested_file.as_posix()}
    (tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(config))
    parsed = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if failure == "null-special-tokens":
        assert parsed("a").input_ids == []
    else:
        with pytest.raises(Exception, match="UNK"):
            parsed("a")

    with caplog.at_level(logging.WARNING, logger=__name__):
        tokenizer = _load_tokenizer(tmp_path)

    assert tokenizer("a").input_ids == [_BUNDLED_A_ID]
    [warning] = [record.getMessage() for record in caplog.records if record.name == __name__]
    assert str(tokenizer_dir) in warning


@pytest.mark.parametrize(
    "owner, method",
    [(AutoTokenizer, "from_pretrained"), (PreTrainedTokenizerBase, "__call__")],
    ids=["parse", "encode"],
)
def test_an_allocation_failure_in_the_parser_is_not_replaced_by_the_bundled_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, owner: type, method: str
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    (tokenizer_dir / "tokenizer_config.json").write_text("{}")
    (tokenizer_dir / "sub").mkdir()
    (tokenizer_dir / "sub" / "tokenizer.json").write_text("{}")
    if method == "__call__":
        _save_word_vocabulary(tokenizer_dir / "tokenizer.json", a_id=1)
    error = OSError(errno.ENOMEM, "injected allocation failure")

    def failing(*args, **kwargs):
        raise error

    monkeypatch.setattr(owner, method, failing)

    with pytest.raises(MemoryError, match="injected allocation failure"):
        _load_tokenizer(tmp_path)


def test_a_differently_spelled_tokenizer_model_counts_where_the_parser_opens_it_by_name(tmp_path: Path) -> None:
    """In tokenizer/ without a tokenizer_class, unlike at the root."""
    tokenizer_dir = _encoder_folder(tmp_path, nested=True)
    if not (tokenizer_dir.parent / "TEXT_ENCODER").is_dir():
        pytest.skip("needs a file system that folds case")
    _save_byte_ranks(tokenizer_dir / "Tokenizer.Model")

    ids, size = _load_and_size(tmp_path)

    assert ids == [97]
    assert size > 0


@pytest.mark.parametrize(
    "files, listed, expected_id",
    [
        ({"Tokenizer.JSON": 2}, None, 2),
        ({"TOKENIZER.4.0.0.JSON": 2}, _VERSIONED, 2),
        ({f"NESTED/{_VERSIONED}": 2}, f"nested/{_VERSIONED}", 2),
        ({"Vocab.Json": None, "Merges.Txt": None}, None, 1),
        # The parser picks this file off the folder's listing by its exact name, and returns an empty tokenizer.
        ({"Tokenizer.Model": None}, None, _BUNDLED_A_ID),
        ({"TikToken.Model": None}, None, _BUNDLED_A_ID),
    ],
    ids=["tokenizer-json", "versioned", "versioned-in-a-folder", "vocab-and-merges", "tokenizer-model", "tiktoken"],
)
def test_a_vocabulary_spelled_differently_is_used_where_the_parser_reads_it(
    tmp_path: Path, files: dict[str, int | None], listed: str | None, expected_id: int
) -> None:
    tokenizer_dir = _encoder_folder(tmp_path, nested=False)
    if not (tokenizer_dir / "CONFIG.JSON").is_file():
        pytest.skip("needs a file system that folds case")
    for name, a_id in files.items():
        if a_id is not None:
            _save_large_word_vocabulary(tokenizer_dir / name, a_id)
        elif name.lower() == "vocab.json":
            (tokenizer_dir / name).write_text(json.dumps({"<|endoftext|>": 0, "a": 1}))
        elif name.lower() == "merges.txt":
            (tokenizer_dir / name).write_text("#version: 0.2\n")
        else:
            _save_byte_ranks(tokenizer_dir / name)
    if listed is not None:
        (tokenizer_dir / "tokenizer_config.json").write_text(_listing(listed))

    ids, size = _load_and_size(tmp_path)

    assert ids == [expected_id]
    if any(a_id is not None for a_id in files.values()):
        assert size >= _PADDING
    elif expected_id != _BUNDLED_A_ID:
        assert size > 0
