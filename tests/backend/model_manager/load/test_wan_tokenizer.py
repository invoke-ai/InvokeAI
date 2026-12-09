import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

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


@pytest.mark.platform_independent
def test_wan_tokenizer_can_be_imported_before_loader_registration() -> None:
    subprocess.run([sys.executable, "-c", "from invokeai.backend.wan.tokenizer import load_wan_tokenizer"], check=True)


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


@pytest.mark.parametrize("override_processor", [True, False], ids=["custom", "missing"])
@pytest.mark.parametrize("selection", ["override", "oversized-override", "versioned"])
def test_wan_eos_uses_selected_processor(tmp_path: Path, override_processor: bool, selection: str) -> None:
    from tokenizers.processors import TemplateProcessing

    _write_serialized_umt5_tokenizer(tmp_path)
    root = tmp_path / "tokenizer.json"
    override = tmp_path / ("override.json" if selection != "versioned" else "tokenizer.5.10.4.json")
    backend = Tokenizer.from_file(str(root))
    backend.save(str(override))
    backend.post_processor = TemplateProcessing(single=["<s>", "$A"], special_tokens=[("<s>", 2)])
    backend.save(str(override if override_processor else root))
    config = tmp_path / "tokenizer_config.json"
    file_config = (
        {"tokenizer_file": override.name} if selection != "versioned" else {"fast_tokenizer_files": [override.name]}
    )
    if selection == "oversized-override":
        file_config["padding"] = "x" * (2**20 + 1)
    config.write_text(json.dumps(json.loads(config.read_text(encoding="utf-8")) | file_config), encoding="utf-8")

    assert load_wan_tokenizer(tmp_path).encode("music") == ([2, 4] if override_processor else [4, 1])


def _symlink_or_skip(link: Path, target: Path, *, directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (NotImplementedError, OSError) as exc:
        if sys.platform == "win32" and (
            isinstance(exc, NotImplementedError) or getattr(exc, "winerror", None) in (5, 1314)
        ):
            pytest.skip(f"symlinks unavailable: {exc}")
        raise


@pytest.mark.parametrize(
    "kind", ["absolute", "absolute-in-model", "traversal", "escaping-link", "linked-directory", "other-repo"]
)
@pytest.mark.parametrize("layout", ["serialized", "sentencepiece", "fallback"])
def test_wan_rejects_unsafe_versioned_tokenizer_before_admission_or_parsing(
    tmp_path: Path, kind: str, layout: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_dir = tmp_path / "models--wan" / "snapshots" / "rev"
    model_dir.mkdir(parents=True)
    _write_serialized_umt5_tokenizer(model_dir)
    root = model_dir / "tokenizer.json"
    filename = "tokenizer.5.10.4.json"
    target_dir = tmp_path / "models--other" / "blobs"
    target_dir.mkdir(parents=True)
    target = target_dir / filename
    target.write_bytes(root.read_bytes())
    if layout != "serialized":
        root.unlink()
        if layout == "sentencepiece":
            _write_umt5_sentencepiece(model_dir)
    if kind == "absolute":
        selected = str(target)
    elif kind == "absolute-in-model":
        contained = model_dir / filename
        contained.write_bytes(target.read_bytes())
        selected = str(contained)
    elif kind == "traversal":
        selected = f"../../../models--other/blobs/{filename}"
    elif kind == "linked-directory":
        _symlink_or_skip(model_dir / "versions", target_dir, directory=True)
        selected = f"versions/{filename}"
    else:
        if kind == "escaping-link":
            target = tmp_path / filename
            target.write_bytes(b"{}")
        _symlink_or_skip(model_dir / filename, target)
        selected = filename
    config = model_dir / "tokenizer_config.json"
    config.write_text(json.dumps({"fast_tokenizer_files": [selected], "tokenizer_class": "T5Tokenizer"}))

    real_open = Path.open

    def check_open(path: Path, *args, **kwargs):
        if path.name == filename:
            pytest.fail("Opened a rejected fast tokenizer file during Wan EOS inspection")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", check_open)
    loader = object.__new__(WanT5EncoderLoader)
    model_config = SimpleNamespace(path=str(model_dir))
    with pytest.raises(ValueError, match="fast tokenizer"):
        loader.get_size_fs(model_config, model_dir, SubModelType.Tokenizer)
    with pytest.raises(ValueError, match="fast tokenizer"):
        loader._get_host_bytes_needed(model_config, model_dir, SubModelType.Tokenizer)
    with pytest.raises(ValueError, match="fast tokenizer"):
        load_wan_tokenizer(model_dir)


@pytest.mark.parametrize(
    "metadata", [b'{"broken":', b"[]", "{}".encode("utf-16")], ids=["invalid-json", "non-object", "invalid-utf8"]
)
@pytest.mark.parametrize("sentencepiece", [False, True], ids=["serialized", "sentencepiece"])
@pytest.mark.parametrize("operation", ["disk", "host", "construct", "construct-oversized"])
def test_wan_rejects_malformed_config_before_accessing_tokenizer_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, metadata: bytes, sentencepiece: bool, operation: str
) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    if sentencepiece:
        _write_umt5_sentencepiece(tmp_path)
    else:
        _write_serialized_umt5_tokenizer(tmp_path)
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    if operation == "construct-oversized":
        metadata = metadata.ljust(2**20 + 1)
    (tmp_path / "tokenizer_config.json").write_bytes(metadata)
    assets = {"tokenizer.json", "spiece.model", "chat_template.jinja"}

    def guard(method):
        def check(path, *args, **kwargs):
            if path.name in assets:
                pytest.fail(f"Accessed {path.name} before rejecting malformed tokenizer_config.json")
            return method(path, *args, **kwargs)

        return check

    monkeypatch.setattr(Path, "open", guard(Path.open))
    monkeypatch.setattr(Path, "stat", guard(Path.stat))
    loader = object.__new__(WanT5EncoderLoader)
    model_config = SimpleNamespace(path=str(tmp_path))
    with pytest.raises(ValueError, match="malformed tokenizer_config.json"):
        if operation.startswith("construct"):
            load_wan_tokenizer(tmp_path)
        elif operation == "disk":
            loader.get_size_fs(model_config, tmp_path, SubModelType.Tokenizer)
        else:
            loader._get_host_bytes_needed(model_config, tmp_path, SubModelType.Tokenizer)


@pytest.mark.parametrize(
    "fast_files",
    [{"../tokenizer.5.10.4.json": True}, "tokenizer.5.10.4.json", [None], None],
    ids=["object", "string", "non-string-entry", "null"],
)
def test_wan_rejects_malformed_fast_tokenizer_files_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast_files: object
) -> None:
    from transformers import PreTrainedTokenizerFast

    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    _write_serialized_umt5_tokenizer(model_dir)
    root = model_dir / "tokenizer.json"
    outside = tmp_path / "tokenizer.5.10.4.json"
    outside.write_bytes(root.read_bytes())
    config = model_dir / "tokenizer_config.json"
    metadata = json.loads(config.read_text())
    metadata["fast_tokenizer_files"] = fast_files
    config.write_text(json.dumps(metadata))

    original_open = Path.open

    def check_open(path: Path, *args, **kwargs):
        if path.resolve() in {root, outside}:
            pytest.fail("Read a tokenizer file before validating fast_tokenizer_files")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", check_open)
    parser = MagicMock(wraps=PreTrainedTokenizerFast.from_pretrained)
    monkeypatch.setattr(PreTrainedTokenizerFast, "from_pretrained", parser)
    loader = object.__new__(WanT5EncoderLoader)
    model_config = SimpleNamespace(path=str(model_dir))
    with pytest.raises(ValueError, match="fast_tokenizer_files.*list of strings"):
        loader.get_size_fs(model_config, model_dir, SubModelType.Tokenizer)
    with pytest.raises(ValueError, match="fast_tokenizer_files.*list of strings"):
        loader._get_host_bytes_needed(model_config, model_dir, SubModelType.Tokenizer)
    with pytest.raises(ValueError, match="fast_tokenizer_files.*list of strings"):
        load_wan_tokenizer(model_dir)
    parser.assert_not_called()


@pytest.mark.parametrize("snapshot_link", [False, True], ids=["nested", "snapshot-blob"])
def test_wan_versioned_tokenizer_path_is_shared_by_eos_and_admission(tmp_path: Path, snapshot_link: bool) -> None:
    from tokenizers.processors import TemplateProcessing

    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    repo = tmp_path / "models--wan"
    model_dir = repo / "snapshots" / "rev"
    versions = model_dir / "versions"
    versions.mkdir(parents=True)
    _write_serialized_umt5_tokenizer(model_dir)
    root = model_dir / "tokenizer.json"
    selected = versions / "tokenizer.5.10.4.json"
    if snapshot_link:
        blobs = repo / "blobs"
        blobs.mkdir()
        blob = blobs / "bd6535a"
        blob.write_bytes(root.read_bytes())
        _symlink_or_skip(selected, Path("../../../blobs") / blob.name)
    else:
        selected.write_bytes(root.read_bytes())
    backend = Tokenizer.from_file(str(root))
    backend.post_processor = TemplateProcessing(single=["<s>", "$A"], special_tokens=[("<s>", 2)])
    backend.save(str(root))
    config = model_dir / "tokenizer_config.json"
    metadata = json.loads(config.read_text())
    metadata["fast_tokenizer_files"] = [selected.relative_to(model_dir).as_posix()]
    config.write_text(json.dumps(metadata))

    assert load_wan_tokenizer(model_dir).encode("music") == [4, 1]
    loader = object.__new__(WanT5EncoderLoader)
    model_config = SimpleNamespace(path=str(model_dir))
    disk_bytes = selected.stat().st_size + config.stat().st_size
    assert loader.get_size_fs(model_config, model_dir, SubModelType.Tokenizer) == disk_bytes
    assert loader._get_host_bytes_needed(model_config, model_dir, SubModelType.Tokenizer) == (
        disk_bytes + WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES
    )


def test_wan_oversized_tokenizer_file_override_stays_within_model(tmp_path: Path) -> None:
    folder = tmp_path / "umt5"
    folder.mkdir()
    _write_serialized_umt5_tokenizer(folder)
    outside = tmp_path / "outside.json"
    outside.write_bytes((folder / "tokenizer.json").read_bytes())
    (folder / "tokenizer_config.json").write_text(json.dumps({"padding": "x" * 2**20, "tokenizer_file": str(outside)}))

    with pytest.raises(ValueError, match="Cannot inspect tokenizer_file override"):
        load_wan_tokenizer(folder)


@pytest.mark.parametrize("selection", ["override", "versioned"])
@pytest.mark.parametrize("legacy_added_tokens", [False, True])
def test_wan_malformed_root_only_matters_when_read_for_legacy_added_tokens(
    tmp_path: Path, selection: str, legacy_added_tokens: bool
) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    _write_serialized_umt5_tokenizer(tmp_path)
    root = tmp_path / "tokenizer.json"
    selected = tmp_path / "tokenizer.5.10.4.json"
    root.rename(selected)
    root.write_bytes(b'{"truncated":')
    config_file = tmp_path / "tokenizer_config.json"
    config = json.loads(config_file.read_text(encoding="utf-8"))
    if selection == "override":
        config["tokenizer_file"] = selected.name
    else:
        config["fast_tokenizer_files"] = [selected.name]
    if not legacy_added_tokens:
        config["added_tokens_decoder"] = {}
    config_file.write_text(json.dumps(config), encoding="utf-8")

    reads_root = selection == "override" and legacy_added_tokens
    if reads_root:
        with pytest.raises(json.JSONDecodeError):
            load_wan_tokenizer(tmp_path)
    else:
        assert load_wan_tokenizer(tmp_path).encode("music") == [4, 1]

    loader = object.__new__(WanT5EncoderLoader)
    model_config = SimpleNamespace(path=str(tmp_path))
    disk_bytes = selected.stat().st_size + config_file.stat().st_size
    if reads_root:
        disk_bytes += root.stat().st_size
    assert loader.get_size_fs(model_config, tmp_path, SubModelType.Tokenizer) == disk_bytes
    assert loader._get_host_bytes_needed(model_config, tmp_path, SubModelType.Tokenizer) == (
        disk_bytes + WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES
    )


def _write_umt5_sentencepiece(tokenizer_dir: Path) -> None:
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(["music melody video prompt", "hello world generation", "a b"]),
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


def test_load_wan_tokenizer_reconstructs_umt5_pipeline_without_tokenizer_json(tmp_path) -> None:
    tokenizer_dir = tmp_path / "tokenizer"
    tokenizer_dir.mkdir()
    _write_umt5_sentencepiece(tokenizer_dir)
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
        (tokenizer_path / "tokenizer_config.json").write_bytes(b"{}".ljust(metadata_bytes))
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
    (tokenizer_path / "tokenizer_config.json").write_bytes(b"{}".ljust(metadata_bytes))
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
        (model_path / "tokenizer_config.json").write_bytes(b"{}".ljust(metadata_bytes))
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
@pytest.mark.parametrize("sentencepiece", [False, True], ids=["serialized", "sentencepiece"])
@pytest.mark.parametrize("override", [False, True], ids=["versioned", "override"])
def test_wan_t5_tokenizer_admission_uses_selected_fast_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fits: bool, sentencepiece: bool, override: bool
) -> None:
    from invokeai.backend.model_manager.load.model_loaders.wan import (
        WanT5EncoderLoader,
    )
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "umt5"
    model_path.mkdir()
    _write_serialized_umt5_tokenizer(model_path)
    root = model_path / "tokenizer.json"
    selected = root.rename(model_path / "tokenizer.5.10.4.json")
    selected.write_bytes(selected.read_bytes().ljust(8423))
    spiece = model_path / "spiece.model"
    if sentencepiece:
        _write_umt5_sentencepiece(model_path)
    else:
        root.write_bytes(b"ignored")
    config_file = model_path / "tokenizer_config.json"
    tokenizer_config = json.loads(config_file.read_text(encoding="utf-8"))
    tokenizer_config["added_tokens_decoder"] = {}
    if override:
        tokenizer_config["tokenizer_file"] = selected.name
    else:
        tokenizer_config["fast_tokenizer_files"] = [selected.name]
    config_file.write_text(json.dumps(tokenizer_config), encoding="utf-8")
    if not sentencepiece:
        (model_path / "special_tokens_map.json").write_bytes(bytes(4096))
        (model_path / "added_tokens.json").write_bytes(bytes(4096))
    template = "{{ messages }}".ljust(4096)
    (model_path / "chat_template.jinja").write_text(template, encoding="utf-8")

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
    parser = MagicMock(wraps=loader._load_model)
    monkeypatch.setattr(loader, "_load_model", parser)
    expected_size = selected.stat().st_size + config_file.stat().st_size + len(template)
    if sentencepiece:
        expected_size += spiece.stat().st_size
    expected_host_bytes = expected_size + WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES
    host_headroom = expected_host_bytes if fits else expected_host_bytes - 1

    cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= host_headroom
            )
        ),
        put=MagicMock(return_value=SimpleNamespace(release=lambda: None)),
    )
    loader._ram_cache = cache

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_called_once()
        tokenizer = cache.put.call_args.kwargs["model"]
        assert tokenizer.get_vocab()["music"] == 4
        assert tokenizer.chat_template == template
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_not_called()
    cache.make_room.assert_called_once_with(expected_size, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("has_root", [True, False], ids=["canonical", "fallback"])
def test_wan_t5_tokenizer_override_is_admitted_and_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fits: bool, has_root: bool
) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    import invokeai.backend.wan.tokenizer as wan_tokenizer
    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType

    model_path = tmp_path / "umt5"
    model_path.mkdir()

    def write_tokenizer(path: Path, tokens: list[str]) -> None:
        backend = Tokenizer(
            WordLevel({"<unk>": 0, **{token: index + 1 for index, token in enumerate(tokens)}}, unk_token="<unk>")
        )
        backend.pre_tokenizer = Whitespace()
        backend.save(str(path))

    if has_root:
        write_tokenizer(model_path / "tokenizer.json", ["root_only"])
    override = model_path / "override.json"
    write_tokenizer(override, [f"override_{index}" for index in range(256)])
    tokenizer_config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "tokenizer_file": "override.json",
        "pad_token": "<unk>",
        "eos_token": "<unk>",
        "bos_token": "<unk>",
        "unk_token": "<unk>",
    }
    (model_path / "tokenizer_config.json").write_text(json.dumps(tokenizer_config), encoding="utf-8")
    expected_disk_bytes = override.stat().st_size + (model_path / "tokenizer_config.json").stat().st_size
    if has_root:
        expected_disk_bytes += (model_path / "tokenizer.json").stat().st_size
    expected_host_bytes = expected_disk_bytes + WAN_T5_TOKENIZER_RUNTIME_OVERHEAD_BYTES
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
    parser_calls: list[Path] = []
    real_load_wan_tokenizer = wan_tokenizer.load_wan_tokenizer

    def tracked_load_wan_tokenizer(path: Path):
        parser_calls.append(path)
        return real_load_wan_tokenizer(path)

    monkeypatch.setattr(wan_tokenizer, "load_wan_tokenizer", tracked_load_wan_tokenizer)
    headroom = expected_host_bytes if fits else expected_host_bytes - 1
    cache_record = object()
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(
            side_effect=[IndexError, IndexError, (cache_record, None)] if fits else [IndexError, IndexError]
        ),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(return_value=SimpleNamespace(release=lambda: None)),
    )

    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == expected_disk_bytes
    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer) == expected_host_bytes
    if fits:
        record, _ = loader._load_and_cache(config, SubModelType.Tokenizer)
        assert record is cache_record
        loaded_tokenizer = loader._ram_cache.put.call_args.kwargs["model"]
        assert "override_255" in loaded_tokenizer.get_vocab()
        assert parser_calls == [model_path]
        assert loader._ram_cache.make_room.call_args == call(expected_disk_bytes, host_bytes_needed=expected_host_bytes)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert parser_calls == []
        loader._ram_cache.put.assert_not_called()
        assert loader._ram_cache.make_room.call_args == call(expected_disk_bytes, host_bytes_needed=expected_host_bytes)


def test_wan_t5_oversized_config_refuses_host_admission_before_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from invokeai.backend.model_manager.load import model_util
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
    monkeypatch.setattr(model_util, "_TOKENIZER_CONFIG_MAX_BYTES", config_limit)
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

    monkeypatch.setattr(model_util.json, "loads", fail_json_loads)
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
