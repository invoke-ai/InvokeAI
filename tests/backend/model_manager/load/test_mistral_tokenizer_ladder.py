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
import json
import shutil
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file
from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerBase

from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
from invokeai.backend.model_manager.load.model_util import calc_tokenizer_host_bytes_needed_by_fs
from invokeai.backend.model_manager.taxonomy import MistralVariantType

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


def test_sibling_wordpiece_tokenizer_is_admitted_at_its_native_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers import BertTokenizer

    sibling = tmp_path / "tokenizer"
    sibling.mkdir()
    (sibling / "config.json").write_text('{"model_type":"electra"}')
    vocab = sibling / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nbright\n##er\n", encoding="utf-8")
    _no_hf_fallback(monkeypatch)
    tokenizer = mistral_encoder._load_tokenizer_for_model(tmp_path, MagicMock(), FLUX2_VARIANT)
    assert isinstance(tokenizer, BertTokenizer)
    assert tokenizer.tokenize("brighter") == ["bright", "##er"]
    assert mistral_encoder._mistral_tokenizer_host_bytes_needed(tmp_path) == (
        130 * 2**20 + vocab.stat().st_size + (sibling / "config.json").stat().st_size
    )
    assert (
        mistral_encoder._mistral_tokenizer_size(tmp_path)
        == vocab.stat().st_size + (sibling / "config.json").stat().st_size
    )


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
    expected_later_probe = calc_tokenizer_host_bytes_needed_by_fs(
        tekken_model_dir, runtime_overhead_bytes=130 * 2**20, include_model_config=True
    )
    assert mistral_encoder._mistral_tokenizer_host_bytes_needed(tekken_model_dir) == max(
        108 * 2**20, expected_later_probe
    )


def test_valid_tekken_does_not_inspect_unused_oversized_hf_config(tekken_model_dir: Path) -> None:
    (tekken_model_dir / "tokenizer_config.json").write_bytes(b"x" * (2**20 + 1))

    assert mistral_encoder._mistral_tokenizer_host_bytes_needed(tekken_model_dir) == 108 * 2**20


def test_sibling_tekken_does_not_inspect_unused_oversized_root_config(tmp_path: Path) -> None:
    model_dir = tmp_path / "mistral"
    tokenizer_dir = model_dir / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    _write_valid_tekken(tokenizer_dir / "tekken.json")
    (model_dir / "tokenizer_config.json").write_bytes(b"x" * (2**20 + 1))

    assert mistral_encoder._mistral_tokenizer_host_bytes_needed(model_dir) == 108 * 2**20
    tokenizer = mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT)
    assert isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)


def test_invalid_root_tekken_keeps_sibling_hf_host_estimate_before_oversized_root_config(tmp_path: Path) -> None:
    from transformers import T5Tokenizer

    from invokeai.backend.model_manager.load.model_loaders.flux import _T5_TOKENIZER_DIR

    model_dir = tmp_path / "mistral"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"mistral3"}', encoding="utf-8")
    (model_dir / "tekken.json").write_text("not-json", encoding="utf-8")
    (model_dir / "tokenizer_config.json").write_bytes(b"x" * (2**20 + 1))
    tokenizer_dir = model_dir / "tokenizer"
    tokenizer_dir.mkdir()
    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(_T5_TOKENIZER_DIR / name, tokenizer_dir / name)

    host_bytes_needed = mistral_encoder._mistral_tokenizer_host_bytes_needed(model_dir)
    tokenizer = mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), FLUX2_VARIANT)

    assert isinstance(tokenizer, T5Tokenizer)
    assert host_bytes_needed > mistral_encoder._TEKKEN_RUNTIME_MEMORY_BYTES


@pytest.fixture
def root_t5_with_oversized_sibling(tmp_path: Path) -> Path:
    from invokeai.backend.model_manager.load.model_loaders.flux import _T5_TOKENIZER_DIR

    for name in ("tokenizer.json", "tokenizer_config.json"):
        shutil.copyfile(_T5_TOKENIZER_DIR / name, tmp_path / name)
    sibling = tmp_path / "tokenizer"
    sibling.mkdir()
    (sibling / "tekken.json").write_text("not-json", encoding="utf-8")
    (sibling / "tokenizer_config.json").write_bytes(b"{}".ljust(2**20 + 1))
    return tmp_path


def test_oversized_sibling_hf_probe_falls_back_to_real_root_tokenizer(
    root_t5_with_oversized_sibling: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from transformers import T5Tokenizer

    _no_hf_fallback(monkeypatch)
    tokenizer = mistral_encoder._load_tokenizer_for_model(root_t5_with_oversized_sibling, MagicMock(), FLUX2_VARIANT)
    assert isinstance(tokenizer, T5Tokenizer)
    assert Path(tokenizer.name_or_path) == root_t5_with_oversized_sibling
    assert len(tokenizer) == 32100


def test_oversized_sibling_hf_probe_admits_the_root_tokenizer(root_t5_with_oversized_sibling: Path) -> None:
    root = root_t5_with_oversized_sibling
    expected = 130 * 2**20 + (root / "tokenizer.json").stat().st_size + (root / "tokenizer_config.json").stat().st_size
    assert mistral_encoder._mistral_tokenizer_host_bytes_needed(root) == expected


def test_oversized_sibling_hf_probe_admits_a_larger_embedded_fallback(
    root_t5_with_oversized_sibling: Path, embedded_tekken_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = root_t5_with_oversized_sibling
    encoder_dir = root / "text_encoder"
    encoder_dir.mkdir()
    checkpoint = embedded_tekken_file.rename(encoder_dir / "encoder.safetensors")
    _no_hf_fallback(monkeypatch)
    tokenizer = mistral_encoder._load_tokenizer_for_model(root, MagicMock(), FLUX2_VARIANT)
    assert isinstance(tokenizer, mistral_encoder._TekkenRawTextAdapter)

    # Use a release-sized metadata result so the embedded peak dominates without writing a large test checkpoint.
    monkeypatch.setattr(mistral_encoder, "_embedded_tekken_size", lambda path: 32 * 2**20 if path == checkpoint else 0)
    assert mistral_encoder._mistral_tokenizer_host_bytes_needed(root) == (
        32 * 2**20 * mistral_encoder.TOKENIZER_EMBEDDED_RUNTIME_MULTIPLIER
    )


def test_tekken_host_estimate_does_not_parse_the_payload(
    monkeypatch: pytest.MonkeyPatch, tekken_model_dir: Path
) -> None:
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    (tekken_model_dir / "tokenizer_config.json").write_bytes(b"x" * (2**20 + 1))
    parse = MagicMock(wraps=MistralTokenizer.from_file)
    monkeypatch.setattr(MistralTokenizer, "from_file", parse)

    assert mistral_encoder._mistral_tokenizer_host_bytes_needed(tekken_model_dir) == 108 * 2**20
    parse.assert_not_called()


def test_malformed_tekken_rejects_uninspectable_hf_fallback_before_transformers(
    monkeypatch: pytest.MonkeyPatch, tekken_model_dir: Path
) -> None:
    (tekken_model_dir / "tekken.json").write_bytes(b"not-json")
    (tekken_model_dir / "tokenizer_config.json").write_bytes(b"x" * (2**20 + 1))
    probe = _FakeLoader("AutoTokenizer")
    monkeypatch.setattr(mistral_encoder, "_TOKENIZER_LOADER_CLASSES", (probe,))
    from_hf = MagicMock()
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", from_hf)

    with pytest.raises(ValueError, match=r"tokenizer_config\.json.*inspection limit"):
        mistral_encoder._load_tokenizer_for_model(tekken_model_dir, MagicMock(), FLUX2_VARIANT)
    assert probe.calls == []
    from_hf.assert_not_called()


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
