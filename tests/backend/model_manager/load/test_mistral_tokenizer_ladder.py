"""The local-directory rungs of the Mistral tokenizer ladder must try `AutoTokenizer`, not just
`AutoProcessor`.

With transformers 5.5.4, `AutoProcessor.from_pretrained` on a directory whose `config.json` says
`model_type: "mistral3"` — the BFL-style standalone-encoder layout these rungs exist for — resolves
to a *multimodal* processor and raises `OSError: Can't load image processor ...` for the missing
`preprocessor_config.json`, before it ever looks at the tokenizer files sitting right next to it.
`AutoTokenizer` loads the same directory fine. Without the second loader class the ladder falls
through to the HF fetch, which raises `RuntimeError` when offline.
"""

import base64
import errno
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import gguf
import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase, Qwen2Tokenizer

from invokeai.backend.model_manager.configs.mistral_encoder import (
    MistralEncoder_Checkpoint_Config,
    MistralEncoder_Diffusers_Config,
    MistralEncoder_GGUF_Config,
)
from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import (
    MistralEncoderCheckpointLoader,
    MistralEncoderDiffusersLoader,
    MistralEncoderGGUFLoader,
)
from invokeai.backend.model_manager.taxonomy import MistralVariantType, SubModelType
from tests.fixtures.safetensors_files import record_reads
from tests.fixtures.tokenizer_admission import AdmissionCache, make_loader

MIB = 2**20

# These rungs exist for the encoders that consume FLUX.2's template, so that is the variant they
# are exercised with. `Ministral3B` takes a different route through the same ladder — see the
# tests at the bottom of this module.
FLUX2_VARIANT = MistralVariantType.Cow


def test_ladder_contract() -> None:
    """The rest of this module monkeypatches the loader tuple, so pin what production actually uses."""
    assert mistral_encoder._TOKENIZER_LOADER_CLASSES == (AutoProcessor, AutoTokenizer)
    assert KeyError in mistral_encoder._TOKENIZER_LOAD_ERRORS


class _FakeLoader:
    """Stand-in for AutoProcessor / AutoTokenizer with a scripted `from_pretrained`."""

    def __init__(self, name: str, result: Any = None, raises: BaseException | None = None) -> None:
        self.__name__ = name
        self._result = result
        self._raises = raises
        self.calls: list[Path] = []

    def from_pretrained(self, path: Path, **kwargs: Any) -> Any:
        self.calls.append(Path(path))
        if self._raises is not None:
            raise self._raises
        return self._result


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    """A BFL-style standalone encoder folder: weights + tokenizer files at the root, no
    `preprocessor_config.json` and no sibling `tokenizer/`."""
    (tmp_path / "config.json").write_text('{"model_type": "mistral3"}', encoding="utf-8")
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    return tmp_path


def _no_hf_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(logger: Any, **_kwargs: Any) -> Any:
        raise AssertionError("ladder fell through to the HuggingFace fetch")

    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", _fail)


def test_root_directory_falls_back_to_autotokenizer(monkeypatch: pytest.MonkeyPatch, model_dir: Path) -> None:
    tokenizer = object()
    processor = _FakeLoader("AutoProcessor", raises=OSError("Can't load image processor"))
    auto_tokenizer = _FakeLoader("AutoTokenizer", result=tokenizer)
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (processor, auto_tokenizer))
    _no_hf_fallback(monkeypatch)

    assert mistral_encoder._mistral_tokenizer_estimates(model_dir, include_host=False)[0] == sum(
        file.stat().st_size for file in model_dir.iterdir()
    )
    assert mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT) is tokenizer
    # Order matters: AutoProcessor stays the preferred loader, AutoTokenizer is the fallback.
    assert processor.calls == [model_dir]
    assert auto_tokenizer.calls == [model_dir]


def test_sibling_tokenizer_dir_falls_back_to_autotokenizer(monkeypatch: pytest.MonkeyPatch, model_dir: Path) -> None:
    tokenizer_dir = model_dir / "tokenizer"
    tokenizer_dir.mkdir()
    tokenizer = object()
    processor = _FakeLoader("AutoProcessor", raises=OSError("Can't load image processor"))
    auto_tokenizer = _FakeLoader("AutoTokenizer", result=tokenizer)
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (processor, auto_tokenizer))
    _no_hf_fallback(monkeypatch)

    assert mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT) is tokenizer
    assert auto_tokenizer.calls == [tokenizer_dir]


def test_tekken_only_dir_keyerror_does_not_escape(monkeypatch: pytest.MonkeyPatch, model_dir: Path) -> None:
    """`AutoTokenizer` raises `KeyError: 'special_tokens'` on a directory carrying only
    `tekken.json`. That must fall through to the HF fetch, not crash the load."""
    processor = _FakeLoader("AutoProcessor", raises=OSError("Can't load image processor"))
    auto_tokenizer = _FakeLoader("AutoTokenizer", raises=KeyError("special_tokens"))
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (processor, auto_tokenizer))

    from_hf = object()
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", lambda logger, **_kwargs: from_hf)

    assert mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT) is from_hf


def test_hf_fallback_reports_every_attempt_instead_of_raising_keyerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The HF rung shares the loader/except tuples, so a `KeyError` there is recorded in the
    actionable `RuntimeError` rather than escaping raw."""
    processor = _FakeLoader("AutoProcessor", raises=OSError("offline"))
    auto_tokenizer = _FakeLoader("AutoTokenizer", raises=KeyError("special_tokens"))
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (processor, auto_tokenizer))

    with pytest.raises(RuntimeError, match="Could not load the Mistral tokenizer") as exc_info:
        mistral_encoder._load_tokenizer_from_hf(MagicMock(), policy=mistral_encoder._tokenizer_policy(FLUX2_VARIANT))

    assert "AutoTokenizer(local_only=True): KeyError" in str(exc_info.value)


# ---------------------------------------------------------------------------------------------
# A probe rung must never kill the load while a working fallback remains.
# ---------------------------------------------------------------------------------------------

# What transformers actually raises when `tokenizer_config.json` names a `tokenizer_class` the
# installed version does not know: `tokenizer_class_from_name` returns None and is dereferenced
# without a guard. Not an `OSError`/`ValueError`/`KeyError`, so it used to escape the ladder.
_UNKNOWN_TOKENIZER_CLASS_ERROR = AttributeError("'NoneType' object has no attribute 'from_pretrained'")


def test_unknown_tokenizer_class_attributeerror_does_not_escape(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    """A directory whose `tokenizer_config.json` declares `MistralCommonTokenizer` — exactly what
    transformers 4.5x's `save_pretrained` writes — makes `AutoTokenizer` raise `AttributeError`.
    That must fall through to the HF rung, not crash the whole load."""
    processor = _FakeLoader("AutoProcessor", raises=OSError("Can't load image processor"))
    auto_tokenizer = _FakeLoader("AutoTokenizer", raises=_UNKNOWN_TOKENIZER_CLASS_ERROR)
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (processor, auto_tokenizer))

    from_hf = object()
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", lambda logger, **_kwargs: from_hf)

    assert mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT) is from_hf
    assert auto_tokenizer.calls == [model_dir]


def test_hf_fallback_records_attributeerror_instead_of_escaping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Same exception on the HF rung: recorded in the actionable `RuntimeError`, not raised raw."""
    processor = _FakeLoader("AutoProcessor", raises=OSError("offline"))
    auto_tokenizer = _FakeLoader("AutoTokenizer", raises=_UNKNOWN_TOKENIZER_CLASS_ERROR)
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (processor, auto_tokenizer))

    with pytest.raises(RuntimeError, match="Could not load the Mistral tokenizer") as exc_info:
        mistral_encoder._load_tokenizer_from_hf(MagicMock(), policy=mistral_encoder._tokenizer_policy(FLUX2_VARIANT))

    assert "AutoTokenizer(local_only=True): AttributeError" in str(exc_info.value)


# ---------------------------------------------------------------------------------------------
# A real `tekken.json` must never be represented by a mistral-common tokenizer.
# ---------------------------------------------------------------------------------------------

# The FLUX.2 template's structural markers, plus the surrounding standard Mistral control tokens
# they are positioned among. Their *ranks* are what the adapter has to splice.
_TEKKEN_SPECIAL_TOKENS = (
    "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "[IMG]", "<pad>", "[IMG_BREAK]",
    "[IMG_END]", "[PREFIX]", "[MIDDLE]", "[SUFFIX]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
    "[TOOL_CONTENT]",
)  # fmt: skip

_TEKKEN_SPLIT_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _write_valid_tekken(path: Path) -> None:
    """Write a *structurally valid* Tekken vocab file that `mistral_common` really parses.

    This is the point of the fixture: a malformed `tekken.json` makes `AutoTokenizer` raise and the
    ladder falls through, which is the easy path to test. A well-formed one does not raise — it
    short-circuits into a mistral-common-backed tokenizer — so only a parseable file exercises the
    behaviour that matters. Byte-fallback vocab keeps it small while staying a real Tekkenizer.
    """
    vocab = [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": None} for i in range(256)]
    path.write_text(
        json.dumps(
            {
                "config": {
                    "pattern": _TEKKEN_SPLIT_PATTERN,
                    "num_vocab_tokens": 256 + len(_TEKKEN_SPECIAL_TOKENS),
                    "default_vocab_size": 256 + len(_TEKKEN_SPECIAL_TOKENS),
                    "default_num_special_tokens": len(_TEKKEN_SPECIAL_TOKENS),
                    "version": "v7",
                },
                "vocab": vocab,
                "special_tokens": [
                    {"rank": i, "token_str": token, "is_control": True}
                    for i, token in enumerate(_TEKKEN_SPECIAL_TOKENS)
                ],
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture
def tekken_model_dir(model_dir: Path) -> Path:
    """A standalone encoder folder carrying a parseable `tekken.json` next to `config.json` —
    the layout of an official mistralai download."""
    _write_valid_tekken(model_dir / "tekken.json")
    return model_dir


def test_valid_tekken_file_is_read_before_transformers_sees_the_dir(
    monkeypatch: pytest.MonkeyPatch, tekken_model_dir: Path
) -> None:
    """With `config.json` present, `AutoTokenizer` *succeeds* on this layout and returns a
    mistral-common-backed tokenizer that BPE-encodes the template markers as literal text. The
    vocab must therefore be read directly, ahead of the transformers probes."""
    probe_result = object()
    probe = _FakeLoader("AutoTokenizer", result=probe_result)
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (probe,))
    _no_hf_fallback(monkeypatch)

    tokenizer = mistral_encoder._load_tokenizer_for_model(tekken_model_dir, MagicMock(), FLUX2_VARIANT)

    assert isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)
    assert tokenizer is not probe_result
    assert probe.calls == [], "the directory must never be handed to transformers"


def test_tekken_markers_encode_as_single_special_ids(tekken_model_dir: Path) -> None:
    """The reason the rung exists: the markers must be spliced as single Tekken ids. A
    mistral-common tokenizer would emit the BPE of the literal characters instead, which "works"
    and silently degrades conditioning."""
    tokenizer = mistral_encoder._load_tokenizer_for_model(tekken_model_dir, MagicMock(), FLUX2_VARIANT)
    special_ids = tokenizer._special_ids

    assert set(special_ids) == {"[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]"}

    ids = tokenizer("[SYSTEM_PROMPT]x[/SYSTEM_PROMPT][INST]y[/INST]", padding=False)["input_ids"][0].tolist()
    assert ids[0] == mistral_encoder._TekkenRawTextAdapter._BOS_ID
    assert ids[1] == special_ids["[SYSTEM_PROMPT]"]
    assert ids[-1] == special_ids["[/INST]"]
    for marker, marker_id in special_ids.items():
        assert ids.count(marker_id) == 1, f"{marker} was not spliced as a single id"


class _FakeMistralCommonTokenizer:
    """Stand-in for transformers' mistral-common tokenizer.

    Detection is by module name rather than by class, because the class was renamed
    (`MistralCommonTokenizer` on 4.5x, `MistralCommonBackend` on 5.x), so mimic the module.
    """

    __module__ = "transformers.tokenization_mistral_common"

    def __init__(self, inner: Any) -> None:
        self.tokenizer = inner


def test_mistral_common_backed_result_is_rewrapped(monkeypatch: pytest.MonkeyPatch, model_dir: Path) -> None:
    """When a probe rung does hand back a mistral-common tokenizer, its underlying vocab is good —
    only its `__call__` is wrong. Re-wrap it rather than discarding a usable tokenizer."""
    inner = object()
    probe = _FakeLoader("AutoTokenizer", result=_FakeMistralCommonTokenizer(inner))
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (probe,))
    _no_hf_fallback(monkeypatch)

    tokenizer = mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT)

    assert isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)
    assert tokenizer._tok is inner


def test_mistral_common_backed_result_without_inner_tokenizer_keeps_falling(
    monkeypatch: pytest.MonkeyPatch, model_dir: Path
) -> None:
    """If the underlying tokenizer cannot be reached, keep falling: an actionable error from a
    later rung beats silently mis-encoded conditioning."""
    probe = _FakeLoader("AutoTokenizer", result=_FakeMistralCommonTokenizer(None))
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (probe,))

    from_hf = object()
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", lambda logger, **_kwargs: from_hf)

    assert mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT) is from_hf


def test_ordinary_tokenizers_are_not_rewrapped(monkeypatch: pytest.MonkeyPatch, model_dir: Path) -> None:
    """The re-wrap is narrow: an ordinary HF tokenizer must be returned untouched."""
    tokenizer = object()
    probe = _FakeLoader("AutoTokenizer", result=tokenizer)
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (probe,))
    _no_hf_fallback(monkeypatch)

    assert mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT) is tokenizer


# ---------------------------------------------------------------------------------------------
# Ministral 3B (ERNIE-Image) takes the same vocab through a different form.
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def embedded_tekken_file(tmp_path: Path) -> Path:
    """A single file the way Comfy-Org ships one: the Tekken vocab as a `tekken_model` U8 tensor."""
    vocab = tmp_path / "vocab.json"
    _write_valid_tekken(vocab)
    path = tmp_path / "ministral-3-3b.safetensors"
    save_file({"tekken_model": torch.frombuffer(bytearray(vocab.read_bytes()), dtype=torch.uint8)}, str(path))
    return path


@pytest.mark.parametrize("layout", ["sibling-tekken", "root-tekken", "sibling-tokenizer"])
def test_folder_with_local_tokenizer_does_not_size_encoder_shard_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    import safetensors

    from invokeai.backend.t5.t5_tokenizer import _TOKENIZER_DIR

    root = tmp_path / "encoder"
    tokenizer_dir = root if layout == "root-tekken" else root / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    if layout == "sibling-tokenizer":
        shutil.copyfile(_TOKENIZER_DIR / "tokenizer.json", tokenizer_dir / "tokenizer.json")
        shutil.copyfile(_TOKENIZER_DIR / "tokenizer_config.json", tokenizer_dir / "tokenizer_config.json")
    else:
        _write_valid_tekken(tokenizer_dir / "tekken.json")
    expected_bytes = sum(file.stat().st_size for file in tokenizer_dir.iterdir())
    weights_dir = root / "text_encoder"
    weights_dir.mkdir()
    for i in range(3):
        save_file({"weight": torch.ones(2)}, str(weights_dir / f"model-{i}.safetensors"))

    open_shard = MagicMock(wraps=safetensors.safe_open)
    monkeypatch.setattr(safetensors, "safe_open", open_shard)
    read_header = MagicMock(wraps=mistral_encoder.read_safetensors_header)
    monkeypatch.setattr(mistral_encoder, "read_safetensors_header", read_header)
    _no_hf_fallback(monkeypatch)

    assert mistral_encoder._mistral_tokenizer_estimates(root, include_host=False)[0] == expected_bytes
    read_header.assert_not_called()
    tokenizer = mistral_encoder._load_tokenizer_for_model(root, MagicMock(), FLUX2_VARIANT)
    assert tokenizer is not None
    read_header.assert_not_called()
    open_shard.assert_not_called()


@pytest.mark.parametrize("integrated", [True, False], ids=["integrated", "dedicated"])
def test_embedded_folder_fallback_keeps_dynamic_host_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, embedded_tekken_file: Path, integrated: bool
) -> None:
    root = tmp_path / "encoder"
    tokenizer_dir = root / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    local_vocab = tokenizer_dir / "tekken.json"
    local_vocab.write_text("not valid Tekken", encoding="utf-8")
    weights_dir = root / "text_encoder"
    weights_dir.mkdir()
    embedded = embedded_tekken_file.rename(weights_dir / "model.safetensors")
    assert mistral_encoder._embedded_tekken_size(embedded) > 0

    # Bound a larger serialized blob without allocating it in this fallback test.
    large_payload = 32 * MIB
    size_header = MagicMock(return_value=large_payload)
    monkeypatch.setattr(mistral_encoder, "_embedded_tekken_size", size_header)
    _no_hf_fallback(monkeypatch)
    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(root), name="Mistral", key="mistral", variant=FLUX2_VARIANT
    )
    cache = AdmissionCache(integrated=integrated, headroom=256 * MIB - 1)
    loader = make_loader(MistralEncoderDiffusersLoader, cache)
    decode = MagicMock(wraps=mistral_encoder._extract_tekken_bytes)
    monkeypatch.setattr(mistral_encoder, "_extract_tekken_bytes", decode)
    if integrated:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        size_header.assert_called_once_with(embedded)
        decode.assert_not_called()
        size_header.reset_mock()

    cache.headroom = 256 * MIB
    tokenizer, _ = loader._load_and_cache(config, SubModelType.Tokenizer)
    assert isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)
    disk_bytes = local_vocab.stat().st_size
    assert cache.requests[-1] == (disk_bytes, 256 * MIB if integrated else disk_bytes)
    assert size_header.call_count == (1 if integrated else 0)
    decode.assert_called_once_with(embedded)

    # Metadata alone is not a local vocab. Both estimates must share the same header probe.
    local_vocab.unlink()
    (tokenizer_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    size_header.reset_mock()
    cache = AdmissionCache(integrated=integrated, headroom=256 * MIB)
    loader = make_loader(MistralEncoderDiffusersLoader, cache)
    assert isinstance(loader._load_and_cache(config, SubModelType.Tokenizer)[0], mistral_encoder._TekkenRawTextAdapter)
    assert cache.requests == [(large_payload, 256 * MIB if integrated else large_payload)]
    size_header.assert_called_once_with(embedded)


def test_the_embedded_blob_rung_serves_each_family_its_own_form(
    monkeypatch: pytest.MonkeyPatch, embedded_tekken_file: Path
) -> None:
    """The rung every released single file actually takes, and the one whose failure is invisible:
    if it stops returning a tokenizer the ladder falls through to the HuggingFace fetch, which
    still succeeds wherever the cache is warm and fails only on an offline install."""
    _no_hf_fallback(monkeypatch)

    ministral = mistral_encoder._load_tokenizer_for_model(
        embedded_tekken_file, MagicMock(), MistralVariantType.Ministral3B
    )
    flux2 = mistral_encoder._load_tokenizer_for_model(embedded_tekken_file, MagicMock(), FLUX2_VARIANT)

    assert isinstance(ministral, PreTrainedTokenizerBase)
    assert isinstance(flux2, mistral_encoder._TekkenRawTextAdapter)


def test_ministral_gets_a_real_huggingface_tokenizer_not_the_adapter(
    monkeypatch: pytest.MonkeyPatch, tekken_model_dir: Path
) -> None:
    """The adapter exists to splice FLUX.2's template markers. Ministral 3B has no chat template,
    and the conditioning node type-checks for `PreTrainedTokenizerBase` and indexes plain id
    lists — the adapter is neither, so this route hands back transformers' own backend."""
    _no_hf_fallback(monkeypatch)

    tokenizer = mistral_encoder._load_tokenizer_for_model(tekken_model_dir, MagicMock(), MistralVariantType.Ministral3B)

    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    assert not isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)
    assert isinstance(tokenizer("hello", add_special_tokens=True, padding=False)["input_ids"], list)
    # The backend carries no length limit of its own; ERNIE-Image's released tokenizer config
    # truncates at 2048, and a dropped kwarg here would silently re-encode long prompts in full.
    assert tokenizer.model_max_length == mistral_encoder._MINISTRAL_3B_MAX_PROMPT_TOKENS


def test_ministral_keeps_a_mistral_common_probe_result_as_is(monkeypatch: pytest.MonkeyPatch, model_dir: Path) -> None:
    """The re-wrap into the adapter is FLUX.2-only. Applying it here would replace a usable HF
    tokenizer with one the ERNIE-Image conditioning node rejects."""
    probe_result = _FakeMistralCommonTokenizer(object())
    probe = _FakeLoader("AutoTokenizer", result=probe_result)
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (probe,))
    _no_hf_fallback(monkeypatch)

    tokenizer = mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), MistralVariantType.Ministral3B)

    assert tokenizer is probe_result


@pytest.mark.parametrize("integrated", [True, False], ids=["integrated", "dedicated"])
@pytest.mark.parametrize("layout", ["root-vocab", "tokenizer-subdirectory", "single-file"])
def test_tokenizer_load_sizes_embedded_headers_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, embedded_tekken_file: Path, layout: str, integrated: bool
) -> None:
    import safetensors

    _no_hf_fallback(monkeypatch)
    payload_bytes = len((tmp_path / "vocab.json").read_bytes())
    if layout == "single-file":
        loader_cls, config_cls = MistralEncoderCheckpointLoader, MistralEncoder_Checkpoint_Config
        model_path = embedded_tekken_file
        disk_bytes = payload_bytes
        # A header read for sizing, one before the payload read, and one open for the embedded payload.
        expected_header_reads, expected_opens = 2, 1
        host_bytes = 108 * MIB
    else:
        loader_cls, config_cls = MistralEncoderDiffusersLoader, MistralEncoder_Diffusers_Config
        model_path = tmp_path / "encoder"
        tokenizer_dir = model_path if layout == "root-vocab" else model_path / "tokenizer"
        tokenizer_dir.mkdir(parents=True)
        weights_dir = model_path / "text_encoder"
        weights_dir.mkdir()
        for i in range(3):
            save_file({"weight": torch.ones(2)}, str(weights_dir / f"model-{i}.safetensors"))
        if layout == "root-vocab":
            # A usable root vocabulary must not trigger any disk-sizing shard scans.
            Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}).save_pretrained(tokenizer_dir)
            # The root HF rung follows the embedded shard probes.
            expected_header_reads, expected_opens = 3 + (3 if integrated else 0), 0
        else:
            _write_valid_tekken(tokenizer_dir / "tekken.json")
            # A valid sibling Tekken vocab wins; only integrated host admission needs fallback estimates.
            expected_header_reads, expected_opens = 3 if integrated else 0, 0
        disk_bytes = sum(file.stat().st_size for file in tokenizer_dir.iterdir() if file.is_file())
        host_bytes = disk_bytes + 130 * MIB

    open_file = MagicMock(wraps=safetensors.safe_open)
    monkeypatch.setattr(safetensors, "safe_open", open_file)
    read_header = MagicMock(wraps=mistral_encoder.read_safetensors_header)
    monkeypatch.setattr(mistral_encoder, "read_safetensors_header", read_header)
    config = config_cls.model_construct(path=str(model_path), name="Mistral", key="mistral", variant=FLUX2_VARIANT)
    cache = AdmissionCache(integrated=integrated, headroom=160 * MIB)
    loader = make_loader(loader_cls, cache)

    tokenizer, _ = loader._load_and_cache(config, SubModelType.Tokenizer)
    if layout == "root-vocab":
        assert tokenizer.encode("a", add_special_tokens=False) == [1]
    else:
        assert isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)
    assert cache.requests == [(disk_bytes, host_bytes if integrated else disk_bytes)]
    assert (read_header.call_count, open_file.call_count) == (expected_header_reads, expected_opens)
    cache.headroom = 0
    assert loader._load_and_cache(config, SubModelType.Tokenizer)[0] is tokenizer
    assert len(cache.requests) == 1
    assert (read_header.call_count, open_file.call_count) == (expected_header_reads, expected_opens)


@pytest.mark.parametrize("payload_mib", [20, 21])
def test_gguf_f16_tekken_decode_requires_scratch_before_payload_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload_mib: int
) -> None:
    # A real F16 blob. Whitespace padding keeps the valid Tekken
    # vocabulary small while exercising the same full-size NumPy decode and temporary buffers.
    vocab = tmp_path / "tekken.json"
    _write_valid_tekken(vocab)
    path = tmp_path / "encoder.gguf"
    blob = vocab.read_bytes().ljust(payload_mib * MIB, b" ")
    writer = gguf.GGUFWriter(str(path), "cow")
    writer.add_tensor("tekken_model", np.frombuffer(blob, dtype=np.uint8).astype(np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    del blob, writer
    _no_hf_fallback(monkeypatch)

    config = MistralEncoder_GGUF_Config.model_construct(
        path=str(path), name="Mistral", key="mistral", variant=FLUX2_VARIANT
    )
    cache = AdmissionCache(integrated=True, headroom=108 * MIB)
    loader = make_loader(MistralEncoderGGUFLoader, cache)
    decode = MagicMock(wraps=mistral_encoder._extract_tekken_bytes)
    monkeypatch.setattr(mistral_encoder, "_extract_tekken_bytes", decode)
    with pytest.raises(torch.OutOfMemoryError, match="host memory"):
        loader._load_and_cache(config, SubModelType.Tokenizer)
    decode.assert_not_called()
    assert cache.model is None

    needed = 8 * payload_mib * MIB
    cache.headroom = needed - 1
    with pytest.raises(torch.OutOfMemoryError, match="host memory"):
        loader._load_and_cache(config, SubModelType.Tokenizer)
    decode.assert_not_called()

    cache.headroom = needed
    tokenizer, _ = loader._load_and_cache(config, SubModelType.Tokenizer)
    assert isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)
    assert tokenizer("hello", padding=False)["input_ids"].numel() > 0
    decode.assert_called_once_with(path)
    assert cache.requests == [(108 * MIB, needed)] * 3


@pytest.mark.parametrize("error_type", [MemoryError, torch.OutOfMemoryError, OSError], ids=["host", "torch", "enomem"])
def test_gguf_sizing_memory_error_aborts_before_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error_type: type[Exception]
) -> None:
    path = tmp_path / "encoder.gguf"
    path.touch()
    config = MistralEncoder_GGUF_Config.model_construct(
        path=str(path), name="Mistral", key="mistral", variant=FLUX2_VARIANT
    )
    cache = AdmissionCache(integrated=True, headroom=256 * MIB)
    loader = make_loader(MistralEncoderGGUFLoader, cache)
    error = _allocation_error(error_type, "header allocation failed")
    # A one-shot failure: another open would succeed, so retrying with the default
    # estimate would hide the allocation failure instead of aborting the load.
    reader = MagicMock(side_effect=[error, SimpleNamespace(tensors=[])])
    monkeypatch.setattr(gguf, "GGUFReader", reader)
    decode = MagicMock(wraps=mistral_encoder._extract_tekken_bytes)
    monkeypatch.setattr(mistral_encoder, "_extract_tekken_bytes", decode)
    fallback = MagicMock(return_value=object())
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", fallback)

    with pytest.raises(torch.OutOfMemoryError, match="header allocation failed") as exc_info:
        loader._load_and_cache(config, SubModelType.Tokenizer)
    _assert_allocation_error(exc_info.value, error)
    reader.assert_called_once_with(str(path))
    decode.assert_not_called()
    fallback.assert_not_called()
    assert cache.requests == []
    assert cache.model is None


def _allocation_error(error_type: type[Exception], message: str) -> Exception:
    return OSError(errno.ENOMEM, message) if error_type is OSError else error_type(message)


def _assert_allocation_error(actual: torch.OutOfMemoryError, error: Exception) -> None:
    assert type(actual) is torch.OutOfMemoryError
    if isinstance(error, torch.OutOfMemoryError):
        assert actual is error
    else:
        assert "Loading model 'Mistral (tokenizer)' failed" in str(actual)
        if isinstance(error, OSError):
            assert type(actual.__cause__) is MemoryError
            assert actual.__cause__.__cause__ is error
        else:
            assert actual.__cause__ is error


def test_non_u8_embedded_safetensors_falls_back_without_reading_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "encoder.safetensors"
    save_file({"tekken_model": torch.zeros(1024, dtype=torch.float32)}, str(path))
    reads = record_reads(monkeypatch)
    fallback = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1})
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", lambda *_args, **_kwargs: fallback)
    config = MistralEncoder_Checkpoint_Config.model_construct(
        path=str(path), name="Mistral", key="mistral", variant=FLUX2_VARIANT
    )
    cache = AdmissionCache(integrated=True, headroom=108 * MIB)
    loader = make_loader(MistralEncoderCheckpointLoader, cache)

    loaded, _ = loader._load_and_cache(config, SubModelType.Tokenizer)
    assert loaded is fallback
    assert loaded.encode("a", add_special_tokens=False) == [1]
    assert cache.requests == [(0, 108 * MIB)]
    assert reads.tensors == {}


@pytest.mark.parametrize(
    ("directory", "fail_at"),
    [("additional_chat_templates", 1), ("text_encoder", 1), ("text_encoder", 2)],
    ids=["template-sizing", "shard-sizing", "shard-loading"],
)
def test_mistral_scandir_enomem_aborts_before_decode_or_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory: str, fail_at: int
) -> None:
    vocab_path = tmp_path / "vocab.json"
    _write_valid_tekken(vocab_path)
    vocab_bytes = vocab_path.read_bytes()
    if directory == "text_encoder" and fail_at == 1:
        # Losing this header would admit a 144 MiB decode with only 132 MiB available.
        vocab_bytes = vocab_bytes.ljust(18 * MIB, b" ")
    model_path = tmp_path / "encoder"
    templates = model_path / "additional_chat_templates"
    templates.mkdir(parents=True)
    (templates / "x.jinja").write_text("template", encoding="utf-8")
    text_encoder_dir = model_path / "text_encoder"
    text_encoder_dir.mkdir()
    embedded = text_encoder_dir / "model.safetensors"
    save_file({"tekken_model": torch.frombuffer(bytearray(vocab_bytes), dtype=torch.int8)}, str(embedded))
    fallback = _FakeLoader("AutoTokenizer", result=object())
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (fallback,))
    _no_hf_fallback(monkeypatch)

    original_scandir = os.scandir
    scandir_calls = 0
    error = OSError(errno.ENOMEM, "injected scandir allocation failure")

    def fail_once(path):
        nonlocal scandir_calls
        if isinstance(path, (str, os.PathLike)) and Path(path) == model_path / directory:
            scandir_calls += 1
            if scandir_calls == fail_at:
                raise error
        return original_scandir(path)

    monkeypatch.setattr(os, "scandir", fail_once)
    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(model_path), name="Mistral", key="mistral", variant=FLUX2_VARIANT
    )
    cache = AdmissionCache(integrated=True, headroom=132 * MIB)
    loader = make_loader(MistralEncoderDiffusersLoader, cache)
    decode = MagicMock(wraps=mistral_encoder._extract_tekken_bytes)
    monkeypatch.setattr(mistral_encoder, "_extract_tekken_bytes", decode)

    with pytest.raises(torch.OutOfMemoryError, match="injected scandir allocation failure") as exc_info:
        loader._load_and_cache(config, SubModelType.Tokenizer)

    _assert_allocation_error(exc_info.value, error)
    assert scandir_calls == fail_at
    decode.assert_not_called()
    assert fallback.calls == []
    assert len(cache.requests) == fail_at - 1
    assert cache.model is None


def test_an_encoder_file_is_not_mapped_to_learn_that_it_embeds_no_tekken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "encoder.safetensors"
    save_file({"model.layers.0.weight": torch.zeros(4)}, str(path))
    reads = record_reads(monkeypatch)

    assert mistral_encoder._embedded_tekken_size(path) == 0
    assert mistral_encoder._extract_tekken_bytes(path) is None

    # Opening a safetensors file maps all of it, which the Windows commit check does not cover here.
    assert reads.backends == []


def test_i8_embedded_safetensors_loads_original_tekken_bytes_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab_path = tmp_path / "vocab.json"
    _write_valid_tekken(vocab_path)
    expected_bytes = vocab_path.read_bytes()
    path = tmp_path / "encoder.safetensors"
    save_file({"tekken_model": torch.frombuffer(bytearray(expected_bytes), dtype=torch.int8)}, str(path))
    _no_hf_fallback(monkeypatch)

    reads = record_reads(monkeypatch)
    assert mistral_encoder._embedded_tekken_size(path) == len(expected_bytes)
    # The size is in the header: no mapping of the encoder file.
    assert reads.backends == []
    assert mistral_encoder._extract_tekken_bytes(path) == expected_bytes

    config = MistralEncoder_Checkpoint_Config.model_construct(
        path=str(path), name="Mistral", key="mistral", variant=FLUX2_VARIANT
    )
    cache = AdmissionCache(integrated=True, headroom=108 * MIB)
    loader = make_loader(MistralEncoderCheckpointLoader, cache)
    tokenizer, _ = loader._load_and_cache(config, SubModelType.Tokenizer)

    assert isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)
    unsigned_path = tmp_path / "encoder-u8.safetensors"
    save_file({"tekken_model": torch.frombuffer(bytearray(expected_bytes), dtype=torch.uint8)}, str(unsigned_path))
    unsigned_tokenizer = mistral_encoder._load_tokenizer_for_model(unsigned_path, MagicMock(), FLUX2_VARIANT)
    assert isinstance(unsigned_tokenizer, mistral_encoder._TekkenRawTextAdapter)
    assert tokenizer._encode("a") == unsigned_tokenizer._encode("a")
    # Loading a tokenizer never maps the encoder file, which no commit check would cover.
    assert reads.backends and set(reads.backends) == {"pread"}
    assert cache.requests == [
        (len(expected_bytes), max(len(expected_bytes) * 8, mistral_encoder._TEKKEN_RUNTIME_MEMORY_BYTES))
    ]


@pytest.mark.parametrize("error_type", [MemoryError, torch.OutOfMemoryError, OSError], ids=["host", "torch", "enomem"])
@pytest.mark.parametrize(
    "rung", ["embedded-read", "embedded-parser", "local-tekken", "local-backend", "local-auto", "hf"]
)
def test_tokenizer_allocation_failure_aborts_fallback_ladder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    embedded_tekken_file: Path,
    error_type: type[Exception],
    rung: str,
) -> None:
    import safetensors
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    error = _allocation_error(error_type, "tokenizer allocation failed")
    fail = MagicMock(side_effect=error)
    fallback_tokenizer = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1})
    fallback = _FakeLoader("AutoTokenizer", result=fallback_tokenizer)
    failed_loader = SimpleNamespace(__name__="AutoProcessor", from_pretrained=fail)
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (fallback,))
    variant = FLUX2_VARIANT
    if rung in ("embedded-read", "embedded-parser", "hf"):
        model_path = embedded_tekken_file
        config_cls, loader_cls = MistralEncoder_Checkpoint_Config, MistralEncoderCheckpointLoader
        if rung == "embedded-read":
            # Sizing reads the header alone and succeeds; the open at decode fails.
            monkeypatch.setattr(safetensors, "safe_open", fail)
        elif rung == "embedded-parser":
            monkeypatch.setattr(MistralTokenizer, "from_file", fail)
        else:
            # No embedded blob: first HF probe fails; a second would succeed.
            save_file({"weight": torch.ones(1)}, str(model_path))
            monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (failed_loader, fallback))
    else:
        model_path = tmp_path / "encoder"
        model_path.mkdir()
        config_cls, loader_cls = MistralEncoder_Diffusers_Config, MistralEncoderDiffusersLoader
        if rung == "local-auto":
            (model_path / "tokenizer.json").write_text("{}", encoding="utf-8")
            monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (failed_loader, fallback))
        else:
            _write_valid_tekken(model_path / "tekken.json")
            if rung == "local-tekken":
                monkeypatch.setattr(MistralTokenizer, "from_file", fail)
            else:
                variant = MistralVariantType.Ministral3B
                monkeypatch.setattr(mistral_encoder.MistralCommonBackend, "from_pretrained", fail)

    cache = AdmissionCache(integrated=True, headroom=512 * MIB)
    loader = make_loader(loader_cls, cache)
    config = config_cls.model_construct(path=str(model_path), name="Mistral", key="mistral", variant=variant)
    with pytest.raises(torch.OutOfMemoryError, match="tokenizer allocation failed") as exc_info:
        loader._load_and_cache(config, SubModelType.Tokenizer)
    _assert_allocation_error(exc_info.value, error)
    fail.assert_called_once()
    assert fallback.calls == []
    assert len(cache.requests) == 1
    assert cache.model is None
