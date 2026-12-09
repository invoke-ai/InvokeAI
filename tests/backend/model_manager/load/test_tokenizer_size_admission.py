import base64
import functools
import gzip
import json
import logging
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import gguf
import numpy as np
import pytest
import torch

from invokeai.backend.model_manager.configs.t5_encoder import (
    T5Encoder_BnBLLMint8_Config,
    T5Encoder_SDNQ_Config,
    T5Encoder_T5Encoder_Config,
)
from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.model_manager.load.model_loaders.flux import (
    BnbQuantizedLlmInt8bCheckpointModel,
    FluxSDNQDiffusersModel,
    T5EncoderCheckpointModel,
    T5EncoderGGUFModel,
    T5EncoderSDNQLoader,
    T5EncoderSingleFileLoader,
)
from invokeai.backend.model_manager.load.model_loaders.gemma2_encoder import (
    Gemma2EncoderGGUFLoader,
    Gemma2EncoderLoader,
)
from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import (
    _TEKKEN_RUNTIME_MEMORY_BYTES,
    MistralEncoderCheckpointLoader,
    MistralEncoderGGUFLoader,
)
from invokeai.backend.model_manager.load.model_loaders.z_image import (
    Qwen3EncoderCheckpointLoader,
    Qwen3EncoderGGUFLoader,
    Qwen3EncoderSDNQLoader,
)
from invokeai.backend.model_manager.load.model_util import (
    HF_TOKENIZER_VOCABULARY_FILES,
    QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    calc_tokenizer_host_bytes_needed_by_fs,
    calc_tokenizer_size_by_fs,
)
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.qwen3.qwen3_tokenizer import _TOKENIZER_DIR
from invokeai.backend.t5.t5_tokenizer import _TOKENIZER_DIR as _T5_TOKENIZER_DIR

_T5_SENTENCEPIECE_FIXTURE = (
    Path(__file__).parents[3]
    / "model_identification/stripped_models/dad77dcb-9e55-4bb1-9739-9dd01f9eb232/tokenizer_2/spiece.model"
)


def _file_of_size(path: Path, size: int) -> Path:
    path.write_bytes(b"\x00" * size)
    return path


def _symlink_or_skip(link: Path, target: Path, *, target_is_directory: bool = False) -> None:
    try:
        link.symlink_to(target, target_is_directory=target_is_directory)
    except (NotImplementedError, OSError) as exc:
        winerror = getattr(exc, "winerror", None)
        if sys.platform == "win32" and (isinstance(exc, NotImplementedError) or winerror in (5, 1314)):
            pytest.skip(f"symlinks unavailable: {exc}")
        raise


def _loader(cls: type):
    loader = object.__new__(cls)
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    return loader


def _fake_t5_tokenizer_cache(monkeypatch: pytest.MonkeyPatch, *, warm: bool) -> None:
    from invokeai.backend.t5 import t5_tokenizer

    @functools.lru_cache(maxsize=1)
    def fake_load_bundled_t5_tokenizer() -> object:
        return object()

    if warm:
        fake_load_bundled_t5_tokenizer()
    monkeypatch.setattr(t5_tokenizer, "load_bundled_t5_tokenizer", fake_load_bundled_t5_tokenizer)


@pytest.mark.parametrize(
    ("loader_cls", "checkpoint_name", "expected_tokenizer_size"),
    [
        (MistralEncoderCheckpointLoader, "mistral.safetensors", 0),
        (MistralEncoderGGUFLoader, "mistral.gguf", _TEKKEN_RUNTIME_MEMORY_BYTES),
        (Gemma2EncoderGGUFLoader, "gemma2.gguf", 0),
    ],
)
def test_tokenizer_only_single_file_does_not_size_checkpoint(
    loader_cls: type, checkpoint_name: str, expected_tokenizer_size: int, tmp_path: Path
):
    checkpoint = _file_of_size(tmp_path / checkpoint_name, 4096)
    loader = _loader(loader_cls)

    assert loader.get_size_fs(SimpleNamespace(), checkpoint, SubModelType.Tokenizer) == expected_tokenizer_size
    assert loader.get_size_fs(SimpleNamespace(), checkpoint, SubModelType.TextEncoder) == checkpoint.stat().st_size


def test_gemma2_gguf_tokenizer_refuses_low_headroom_before_parsing(monkeypatch, tmp_path):
    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_GGUF_Config
    from invokeai.backend.model_manager.load.model_loaders.gemma2_encoder import AutoTokenizer

    checkpoint = _file_of_size(tmp_path / "gemma2.gguf", 4096)
    config = Gemma2Encoder_GGUF_Config.model_construct(path=str(checkpoint), name="gemma2", key="gemma2")
    loader = _loader(Gemma2EncoderGGUFLoader)
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._logger = MagicMock()
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader.config_check = None
    # A GGUF header and token strings fit in this budget, but cold construction of the full vocabulary does not.
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=IndexError),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=lambda _size, *, host_bytes_needed: SimpleNamespace(
            ram_headroom_satisfied=host_bytes_needed <= 64 * 2**20
        ),
    )
    parser = MagicMock()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", parser)

    with pytest.raises(
        torch.OutOfMemoryError, match=r"Loading model 'gemma2 \(tokenizer\)' failed: Insufficient host memory"
    ):
        loader._load_and_cache(config, SubModelType.Tokenizer)

    parser.assert_not_called()


@pytest.mark.parametrize("loader_cls", [Qwen3EncoderCheckpointLoader, Qwen3EncoderGGUFLoader, Qwen3EncoderSDNQLoader])
def test_qwen3_tokenizer_sizes_bundled_compressed_assets(
    loader_cls: type, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.qwen3.qwen3_tokenizer import load_bundled_qwen3_tokenizer

    monkeypatch.setattr(load_bundled_qwen3_tokenizer, "cache_info", lambda: SimpleNamespace(currsize=0))
    tokenizer_bytes = calc_tokenizer_size_by_fs(_TOKENIZER_DIR)
    checkpoint = _file_of_size(tmp_path / "qwen3.safetensors", 4096)
    loader = _loader(loader_cls)

    assert tokenizer_bytes > 0
    assert tokenizer_bytes > checkpoint.stat().st_size
    assert loader.get_size_fs(SimpleNamespace(), checkpoint, SubModelType.Tokenizer) == tokenizer_bytes
    assert loader._get_host_bytes_needed(
        SimpleNamespace(), checkpoint, SubModelType.Tokenizer
    ) == calc_tokenizer_size_by_fs(_TOKENIZER_DIR, include_runtime_overhead=True, include_compressed_json=True)


def test_qwen3_memoized_tokenizer_is_not_admitted_twice(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from invokeai.backend.qwen3.qwen3_tokenizer import load_bundled_qwen3_tokenizer

    monkeypatch.setattr(load_bundled_qwen3_tokenizer, "cache_info", lambda: SimpleNamespace(currsize=1))
    checkpoint = _file_of_size(tmp_path / "qwen3.safetensors", 4096)
    loader = _loader(Qwen3EncoderCheckpointLoader)

    assert loader.get_size_fs(SimpleNamespace(), checkpoint, SubModelType.Tokenizer) == 0
    assert loader._get_host_bytes_needed(SimpleNamespace(), checkpoint, SubModelType.Tokenizer) == 0


def test_qwen3_vl_processor_sizes_its_cold_tokenizer_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from invokeai.backend.model_manager.configs.qwen3_vl_encoder import Qwen3VLEncoder_GGUF_Config
    from invokeai.backend.model_manager.load.model_loaders.krea2 import Qwen3VLEncoderGGUFLoader
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import (
        _TOKENIZER_DIR as qwen3vl_tokenizer_dir,
    )
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import (
        load_bundled_qwen3_vl_tokenizer,
    )

    monkeypatch.setattr(load_bundled_qwen3_vl_tokenizer, "cache_info", lambda: SimpleNamespace(currsize=0))

    checkpoint = _file_of_size(tmp_path / "qwen3vl.gguf", 4096)
    loader = _loader(Qwen3VLEncoderGGUFLoader)
    config = Qwen3VLEncoder_GGUF_Config.model_construct(path=str(checkpoint), name="qwen3vl")

    assert loader.get_size_fs(config, checkpoint, SubModelType.Processor) == calc_tokenizer_size_by_fs(
        qwen3vl_tokenizer_dir
    )
    assert loader._get_host_bytes_needed(config, checkpoint, SubModelType.Processor) == calc_tokenizer_size_by_fs(
        qwen3vl_tokenizer_dir, include_runtime_overhead=True, include_compressed_json=True
    )


def test_qwen3_vl_memoized_processor_does_not_recharge_tokenizer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.krea2 import Qwen3VLEncoderGGUFLoader
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer

    monkeypatch.setattr(load_bundled_qwen3_vl_tokenizer, "cache_info", lambda: SimpleNamespace(currsize=1))
    checkpoint = _file_of_size(tmp_path / "qwen3vl.gguf", 4096)
    loader = _loader(Qwen3VLEncoderGGUFLoader)

    assert loader.get_size_fs(SimpleNamespace(), checkpoint, SubModelType.Processor) == 0
    assert loader._get_host_bytes_needed(SimpleNamespace(), checkpoint, SubModelType.Processor) == 0


def test_qwen3_vl_flat_processor_sizes_tokenizer_not_encoder(tmp_path: Path):
    from invokeai.backend.model_manager.configs.qwen3_vl_encoder import Qwen3VLEncoder_Qwen3VLEncoder_Config
    from invokeai.backend.model_manager.load.model_loaders.krea2 import Qwen3VLEncoderLoader

    (tmp_path / "config.json").write_text("{}")
    _file_of_size(tmp_path / "model.safetensors", 4096)
    (tmp_path / "tokenizer.json").write_bytes(b"selected tokenizer")
    loader = _loader(Qwen3VLEncoderLoader)
    config = Qwen3VLEncoder_Qwen3VLEncoder_Config.model_construct(path=str(tmp_path), name="qwen3vl")

    assert loader.get_size_fs(config, tmp_path, SubModelType.Processor) == len(b"selected tokenizer")


def test_qwen3_5_checkpoint_sizes_tokenizer_and_processor_assets(tmp_path: Path):
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Checkpoint_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMCheckpointLoader
    from invokeai.backend.qwen3_5.qwen3_5_encoder import _TOKENIZER_DIR as qwen35_tokenizer_dir

    checkpoint = _file_of_size(tmp_path / "qwen35.safetensors", 4096)
    loader = _loader(TextLLMCheckpointLoader)
    config = TextLLM_Checkpoint_Config.model_construct(path=str(checkpoint), name="qwen35")
    expected = calc_tokenizer_size_by_fs(qwen35_tokenizer_dir)

    assert loader.get_size_fs(config, checkpoint, SubModelType.Tokenizer) == expected
    assert loader.get_size_fs(config, checkpoint, SubModelType.Processor) == expected
    assert loader._get_host_bytes_needed(config, checkpoint, SubModelType.Processor) == calc_tokenizer_size_by_fs(
        qwen35_tokenizer_dir,
        include_runtime_overhead=True,
        runtime_overhead_bytes=QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES,
        include_compressed_json=True,
    )


@pytest.mark.parametrize("model_type", ["qwen3_5_moe", "qwen3_5_moe_text"])
def test_qwen3_5_moe_tokenizer_uses_large_runtime_allowance(tmp_path: Path, model_type: str):
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    (tmp_path / "tokenizer.json").write_bytes(b"tokenizer asset")
    (tmp_path / "tekken.json").write_bytes(b"unrelated tokenizer asset")
    loader = _loader(TextLLMModelLoader)
    expected = (
        len(b"tokenizer asset") + (tmp_path / "config.json").stat().st_size + QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES
    )

    host_bytes_needed = loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer)

    assert host_bytes_needed == expected
    assert host_bytes_needed > 213 * 2**20


def test_qwen3_5_tokenizer_construction_allowance_covers_compressed_and_uncompressed_assets(tmp_path: Path):
    from transformers import AutoTokenizer

    from invokeai.backend.qwen3_5.qwen3_5_encoder import _TOKENIZER_DIR, load_qwen3_5_tokenizer

    tokenizer = load_qwen3_5_tokenizer()
    assert tokenizer("a real tokenizer parse", add_special_tokens=False)["input_ids"]

    compressed = calc_tokenizer_size_by_fs(
        _TOKENIZER_DIR,
        include_runtime_overhead=True,
        runtime_overhead_bytes=QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES,
        include_compressed_json=True,
    )
    assert compressed > 213 * 2**20

    uncompressed_dir = tmp_path / "tokenizer"
    uncompressed_dir.mkdir()
    with gzip.open(_TOKENIZER_DIR / "tokenizer.json.gz", "rb") as src:
        (uncompressed_dir / "tokenizer.json").write_bytes(src.read())
    (uncompressed_dir / "tokenizer_config.json").write_bytes((_TOKENIZER_DIR / "tokenizer_config.json").read_bytes())

    uncompressed = calc_tokenizer_size_by_fs(
        uncompressed_dir,
        include_runtime_overhead=True,
        runtime_overhead_bytes=QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES,
    )
    tokenizer = AutoTokenizer.from_pretrained(uncompressed_dir, local_files_only=True)
    assert tokenizer("a real tokenizer parse", add_special_tokens=False)["input_ids"]
    assert uncompressed - (uncompressed_dir / "tokenizer.json").stat().st_size - (
        uncompressed_dir / "tokenizer_config.json"
    ).stat().st_size == compressed - sum(file.stat().st_size for file in _TOKENIZER_DIR.iterdir())
    assert uncompressed > 213 * 2**20


@pytest.mark.parametrize("location", ["tokenizer/tekken.json", "tekken.json"])
def test_mistral_local_tekken_admission_covers_parser_peak(tmp_path: Path, location: str):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    tekken = tmp_path / location
    tekken.parent.mkdir(parents=True, exist_ok=True)
    special_tokens = ("<unk>", "<s>", "</s>", "[INST]", "[/INST]")
    vocab = [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode(), "token_str": None} for i in range(256)]
    tekken.write_text(
        json.dumps(
            {
                "config": {
                    "pattern": r"\s+",
                    "num_vocab_tokens": 256 + len(special_tokens),
                    "default_vocab_size": 256 + len(special_tokens),
                    "default_num_special_tokens": len(special_tokens),
                    "version": "v7",
                },
                "vocab": vocab,
                "special_tokens": [
                    {"rank": i, "token_str": token, "is_control": True} for i, token in enumerate(special_tokens)
                ],
            }
        ),
        encoding="utf-8",
    )
    loader = _loader(MistralEncoderDiffusersLoader)

    tokenizer = mistral_encoder._load_tokenizer_for_model(tmp_path, MagicMock(), MistralVariantType.Cow)
    assert tokenizer is not None
    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == tekken.stat().st_size
    assert loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) >= 108 * 2**20


@pytest.mark.parametrize("versioned", [False, True], ids=["no-list", "versioned-decoy"])
@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_text_llm_tekken_tokenizer_admission_precedes_real_parser(
    fits: bool, versioned: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tokenizers import Tokenizer, models

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders import text_llm as loader_module
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from tests.backend.model_manager.load.test_mistral_tokenizer_ladder import _write_valid_tekken

    model_path = tmp_path / "mistral"
    model_path.mkdir()
    model_config = model_path / "config.json"
    model_config.write_text('{"model_type": "mistral3"}', encoding="utf-8")
    tekken = model_path / "tekken.json"
    _write_valid_tekken(tekken)
    tokenizer_json = model_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0, "decoy": 1}, unk_token="[UNK]")).save(str(tokenizer_json))
    if versioned:
        decoy = model_path / "versions" / "tokenizer.5.10.4.json"
        decoy.parent.mkdir()
        decoy.write_bytes(tokenizer_json.read_bytes() + b" " * 32768)
        metadata = model_path / "tokenizer_config.json"
        metadata.write_text(json.dumps({"fast_tokenizer_files": [decoy.relative_to(model_path).as_posix()]}))
        disk_bytes = tekken.stat().st_size + metadata.stat().st_size + model_config.stat().st_size
        expected_host_bytes = disk_bytes + 130 * 2**20
    else:
        disk_bytes = tekken.stat().st_size + tokenizer_json.stat().st_size + model_config.stat().st_size
        expected_host_bytes = tekken.stat().st_size + model_config.stat().st_size + 130 * 2**20
    headroom = expected_host_bytes if fits else expected_host_bytes - 1
    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="mistral", key="mistral")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_from_pretrained = loader_module.AutoTokenizer.from_pretrained
    parser_results: list[object] = []

    def tracking_from_pretrained(path: str | Path, **kwargs: object) -> object:
        tokenizer = real_from_pretrained(path, **kwargs)
        parser_results.append(tokenizer)
        return tokenizer

    monkeypatch.setattr(loader_module.AutoTokenizer, "from_pretrained", tracking_from_pretrained)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        assert len(parser_results) == 1
        assert type(parser_results[0]).__name__ == "MistralCommonBackend"
        assert len(parser_results[0]) == json.loads(tekken.read_text())["config"]["num_vocab_tokens"]
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert parser_results == []
        loader._ram_cache.put.assert_not_called()

    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer) == expected_host_bytes
    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == disk_bytes
    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize(
    ("submodel_type", "versioned", "processor_class", "oversized", "model_type", "class_in_model_config"),
    [
        (SubModelType.Tokenizer, False, None, False, "mistral3", False),
        (SubModelType.Tokenizer, True, None, False, "mistral3", False),
        (SubModelType.Tokenizer, False, None, False, "llama", False),
        (SubModelType.Tokenizer, True, None, False, "llama", False),
        (SubModelType.Tokenizer, False, None, False, "llama", True),
        (SubModelType.Tokenizer, True, None, False, "llama", True),
        (SubModelType.Processor, False, None, False, "mistral", False),
        (SubModelType.Processor, False, None, False, "llama", False),
        (SubModelType.Processor, False, None, False, "llama", True),
        (SubModelType.Processor, False, "MistralCommonBackend", False, "mistral3", False),
        (SubModelType.Processor, False, "MistralCommonBackend", True, "mistral3", False),
        (SubModelType.Processor, False, "UnregisteredProcessor", False, "mistral3", False),
    ],
)
def test_text_llm_tekken_ignores_unsupported_tokenizer_file_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fits: bool,
    submodel_type: SubModelType,
    versioned: bool,
    processor_class: str | None,
    oversized: bool,
    model_type: str,
    class_in_model_config: bool,
):
    from tokenizers import Tokenizer, models
    from transformers import AutoProcessor, AutoTokenizer

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from tests.backend.model_manager.load.test_mistral_tokenizer_ladder import _write_valid_tekken

    model_config = tmp_path / "config.json"
    model_metadata = {"model_type": model_type}
    if class_in_model_config:
        model_metadata["tokenizer_class"] = "MistralCommonBackend"
    model_config.write_text(json.dumps(model_metadata))
    tekken = tmp_path / "tekken.json"
    _write_valid_tekken(tekken)
    decoy = tmp_path / ("tokenizer.json" if processor_class == "MistralCommonBackend" else "decoy.json")
    Tokenizer(models.WordLevel({"[UNK]": 0, "decoy": 1}, unk_token="[UNK]")).save(str(decoy))
    if oversized:
        # Keep the fast candidate larger than Tekken; admission must still reserve it before resolving the class.
        with decoy.open("ab") as stream:
            stream.write(b" " * tekken.stat().st_size)
    config_data: dict[str, object] = {"tokenizer_file": decoy.name}
    if not class_in_model_config:
        config_data["tokenizer_class"] = "MistralCommonBackend"
    if versioned:
        selected = tmp_path / "tokenizer.5.10.4.json"
        shutil.copyfile(decoy, selected)
        config_data["fast_tokenizer_files"] = [selected.name]
    tokenizer_config = tmp_path / "tokenizer_config.json"
    tokenizer_config.write_text(json.dumps(config_data))
    expected_disk = (
        (max(tekken.stat().st_size, decoy.stat().st_size) if oversized else tekken.stat().st_size)
        + tokenizer_config.stat().st_size
        + model_config.stat().st_size
    )
    processor_overlap = 0
    if processor_class is not None:
        processor_config = tmp_path / "processor_config.json"
        processor_config.write_text(json.dumps({"processor_class": processor_class}))
        if oversized:
            with processor_config.open("ab") as stream:
                stream.write(b" " * 2**20)
        expected_disk += processor_config.stat().st_size
        processor_overlap = 15 * processor_config.stat().st_size
    expected_host = expected_disk + 130 * 2**20 + processor_overlap
    headroom = expected_host if fits else expected_host - 1
    config = TextLLM_Diffusers_Config.model_construct(path=str(tmp_path), name="mistral", key="mistral")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(),
    )
    parser = AutoProcessor if submodel_type == SubModelType.Processor else AutoTokenizer
    real_from_pretrained = parser.from_pretrained
    baseline = real_from_pretrained(tmp_path, local_files_only=True)
    assert type(baseline).__name__ == "MistralCommonBackend"
    baseline_vocab_size = len(baseline)
    parsed: list[object] = []

    def parse(path: str | Path, **kwargs: object) -> object:
        assert "tokenizer_file" not in kwargs
        result = real_from_pretrained(path, **kwargs)
        parsed.append(result)
        return result

    monkeypatch.setattr(parser, "from_pretrained", parse)
    if fits:
        loader._load_and_cache(config, submodel_type)
        assert len(parsed) == 1
        assert type(parsed[0]).__name__ == "MistralCommonBackend"
        assert len(parsed[0]) == baseline_vocab_size
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel_type)
        assert parsed == []
        loader._ram_cache.put.assert_not_called()
    assert loader.get_size_fs(config, tmp_path, submodel_type) == expected_disk
    assert loader._get_host_bytes_needed(config, tmp_path, submodel_type) == expected_host
    loader._ram_cache.make_room.assert_called_once_with(expected_disk, host_bytes_needed=expected_host)


@pytest.mark.parametrize("host_admission", [True, False], ids=["integrated-host-admission", "ordinary-load"])
@pytest.mark.parametrize("oversized_file", ["tokenizer_config.json", "config.json"])
def test_text_llm_explicit_tekken_oversized_config_obeys_host_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host_admission: bool, oversized_file: str
):
    from tokenizers import Tokenizer, models
    from transformers import AutoTokenizer

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from tests.backend.model_manager.load.test_mistral_tokenizer_ladder import _write_valid_tekken

    _write_valid_tekken(tmp_path / "tekken.json")
    decoy = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0, "decoy": 1}, unk_token="[UNK]")).save(str(decoy))
    metadata = {
        "config.json": {"model_type": "llama"},
        "tokenizer_config.json": {"tokenizer_file": decoy.name},
    }
    metadata[oversized_file].update(
        {"tokenizer_class": "MistralCommonBackend", "oversized_metadata": "x" * (2**20 + 1)}
    )
    for filename, settings in metadata.items():
        (tmp_path / filename).write_text(json.dumps(settings))
    config = TextLLM_Diffusers_Config.model_construct(path=str(tmp_path), name="mistral", key="mistral")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: host_admission,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(),
    )
    real_from_pretrained = AutoTokenizer.from_pretrained
    assert type(real_from_pretrained(tmp_path, local_files_only=True)).__name__ == "MistralCommonBackend"
    parsed: list[object] = []

    def parse(path: str | Path, **kwargs: object) -> object:
        assert "tokenizer_file" not in kwargs
        result = real_from_pretrained(path, **kwargs)
        parsed.append(result)
        return result

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", parse)
    if host_admission:
        with pytest.raises(ValueError, match=rf"Cannot estimate.*{oversized_file.replace('.', '[.]')}.*1,048,576"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        loader._ram_cache.make_room.assert_not_called()
        loader._ram_cache.put.assert_not_called()
        assert parsed == []
    else:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        assert len(parsed) == 1
        assert type(parsed[0]).__name__ == "MistralCommonBackend"
        disk_bytes = sum(file.stat().st_size for file in tmp_path.iterdir())
        loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=disk_bytes)


@pytest.mark.parametrize(
    ("model_type", "tokenizer_class", "model_config_class", "expected_class"),
    [
        ("llama", "TokenizersBackend", None, "TokenizersBackend"),
        ("llama", "TokenizersBackend", "MistralCommonBackend", "TokenizersBackend"),
        ("qwen2", "MistralCommonBackend", None, "Qwen2Tokenizer"),
    ],
)
def test_text_llm_fast_tokenizer_ignores_unselected_tekken(
    tmp_path: Path, model_type: str, tokenizer_class: str, model_config_class: str | None, expected_class: str
):
    from tokenizers import Tokenizer, models

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from tests.backend.model_manager.load.test_mistral_tokenizer_ladder import _write_valid_tekken

    model_config = tmp_path / "config.json"
    model_metadata = {"model_type": model_type}
    if model_config_class is not None:
        model_metadata["tokenizer_class"] = model_config_class
    model_config.write_text(json.dumps(model_metadata))
    _write_valid_tekken(tmp_path / "tekken.json")
    fast = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0, "fast-token": 1}, unk_token="[UNK]")).save(str(fast))
    tokenizer_config = tmp_path / "tokenizer_config.json"
    tokenizer_metadata: dict[str, object] = {"tokenizer_class": tokenizer_class, "fast_tokenizer_files": [fast.name]}
    if model_config_class is not None:
        tokenizer_metadata["tokenizer_file"] = fast.name
    tokenizer_config.write_text(json.dumps(tokenizer_metadata))
    config = TextLLM_Diffusers_Config.model_construct(path=str(tmp_path), name=model_type, key=model_type)
    loader = _loader(TextLLMModelLoader)
    expected_disk = sum(file.stat().st_size for file in (model_config, tokenizer_config, fast))
    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer) == expected_disk
    assert loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer) == expected_disk + 130 * 2**20
    result = loader._load_model(config, SubModelType.Tokenizer)
    assert type(result).__name__ == expected_class
    assert result.convert_tokens_to_ids("fast-token") == 1


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("auto_map_kind", ["none", "tokenizer", "legacy", "unrelated", "tokenizer-no-class"])
def test_text_llm_mistral_auto_map_selects_local_fast_tokenizer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fits: bool, auto_map_kind: str
):
    from tokenizers import Tokenizer, models
    from transformers import AutoTokenizer

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from tests.backend.model_manager.load.test_mistral_tokenizer_ladder import _write_valid_tekken

    model_config = tmp_path / "config.json"
    model_config.write_text(json.dumps({"model_type": "mistral3"}))
    tekken = tmp_path / "tekken.json"
    _write_valid_tekken(tekken)

    decoy = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0, "decoy": 1}, unk_token="[UNK]")).save(str(decoy))
    override = tmp_path / "large-fast-tokenizer.json"
    vocab = {"[UNK]": 0, **{f"token-{i}": i + 1 for i in range(4096)}}
    Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")).save(str(override))
    assert override.stat().st_size > tekken.stat().st_size
    tokenizer_metadata: dict[str, object] = {
        "tokenizer_class": "TokenizersBackend",
        "tokenizer_file": override.name,
        "fast_tokenizer_files": [decoy.name],
        "added_tokens_decoder": {},
    }
    if auto_map_kind in {"tokenizer", "tokenizer-no-class"}:
        tokenizer_metadata["auto_map"] = {"AutoTokenizer": [None, "unused_module.UnusedTokenizer"]}
        if auto_map_kind == "tokenizer-no-class":
            tokenizer_metadata.pop("tokenizer_class")
    elif auto_map_kind == "legacy":
        tokenizer_metadata["auto_map"] = [None, "unused_module.UnusedTokenizer"]
    elif auto_map_kind == "unrelated":
        tokenizer_metadata["auto_map"] = {"AutoConfig": "unused_module.UnusedConfig"}
    tokenizer_config = tmp_path / "tokenizer_config.json"
    tokenizer_config.write_text(json.dumps(tokenizer_metadata))
    uses_fast = auto_map_kind in {"tokenizer", "legacy"}
    selected = override if uses_fast else tekken
    expected_disk = sum(file.stat().st_size for file in (model_config, tokenizer_config, selected))
    expected_host = expected_disk + 130 * 2**20
    headroom = expected_host if fits else expected_host - 1
    config = TextLLM_Diffusers_Config.model_construct(path=str(tmp_path), name="mistral", key="mistral")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(),
    )
    expected_kwargs = {"tokenizer_file": str(override)} if uses_fast else {}
    expected_class = "TokenizersBackend" if uses_fast else "MistralCommonBackend"
    real_from_pretrained = AutoTokenizer.from_pretrained
    baseline = real_from_pretrained(tmp_path, local_files_only=True, **expected_kwargs)
    assert type(baseline).__name__ == expected_class
    parsed: list[object] = []

    def parse(path: str | Path, **kwargs: object) -> object:
        assert kwargs == {"local_files_only": True, **expected_kwargs}
        result = real_from_pretrained(path, **kwargs)
        parsed.append(result)
        return result

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", parse)
    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        assert len(parsed) == 1
        assert type(parsed[0]).__name__ == expected_class
        if uses_fast:
            assert parsed[0].convert_tokens_to_ids("token-4095") == 4096
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert parsed == []
        loader._ram_cache.put.assert_not_called()
    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer) == expected_disk
    assert loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer) == expected_host
    loader._ram_cache.make_room.assert_called_once_with(expected_disk, host_bytes_needed=expected_host)


@pytest.mark.parametrize("dispatch", ["tokenizer", "processor-fallback", "pixtral-processor"])
def test_text_llm_tekken_admission_excludes_unread_sidecars(
    dispatch: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import builtins

    from tokenizers import Tokenizer, models

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from tests.backend.model_manager.load.test_mistral_tokenizer_ladder import _write_valid_tekken

    submodel = SubModelType.Tokenizer if dispatch == "tokenizer" else SubModelType.Processor
    has_processor = dispatch == "pixtral-processor"
    model_config = tmp_path / "config.json"
    model_config.write_text(json.dumps({"model_type": "mistral" if dispatch == "processor-fallback" else "mistral3"}))
    tekken = tmp_path / "tekken.json"
    _write_valid_tekken(tekken)
    config_file = tmp_path / "tokenizer_config.json"
    config_file.write_text('{"tokenizer_class":"MistralCommonBackend","fast_tokenizer_files":["tokenizer.json"]}')
    special = _file_of_size(tmp_path / "special_tokens_map.json", 2**20)
    added = _file_of_size(tmp_path / "added_tokens.json", 2**20)
    template = tmp_path / "chat_template.jinja"
    template.write_text("{{ messages }}" + " " * (2**16))
    if has_processor:
        generic_vocab = tmp_path / "tokenizer.json"
        Tokenizer(models.WordLevel({"[UNK]": 0, "[IMG]": 1, "[IMG_BREAK]": 2, "[IMG_END]": 3}, unk_token="[UNK]")).save(
            str(generic_vocab)
        )
        for sidecar in (special, added):
            sidecar.write_text("{}" + " " * (2**16))
    processor_file = tmp_path / "processor_config.json"
    if dispatch != "processor-fallback":
        processor_file.write_text(
            json.dumps(
                {
                    "processor_class": "PixtralProcessor",
                    "image_processor": {"image_processor_type": "PixtralImageProcessor"},
                }
            )
        )

    read_files = set()
    real_open = builtins.open

    def record_reads(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file).parent == tmp_path:
            read_files.add(Path(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", record_reads)
    config = TextLLM_Diffusers_Config.model_construct(path=str(tmp_path), name="mistral", key="mistral")
    loader = _loader(TextLLMModelLoader)
    result = loader._load_model(config, submodel)
    tokenizer = result.tokenizer if has_processor else result
    assert type(tokenizer).__name__ == ("TokenizersBackend" if has_processor else "MistralCommonBackend")
    assert config_file in read_files
    assert read_files & {special, added} == ({special, added} if has_processor else set())
    assert (template in read_files) is has_processor
    assert (processor_file in read_files) is has_processor
    assert model_config in read_files
    if has_processor:
        assert result.chat_template == template.read_text()

    expected_disk = config_file.stat().st_size + model_config.stat().st_size
    if has_processor:
        expected_disk += sum(file.stat().st_size for file in (generic_vocab, special, added, processor_file, template))
    else:
        expected_disk += tekken.stat().st_size
    expected_host = expected_disk + 130 * 2**20 + (2 * processor_file.stat().st_size if has_processor else 0)
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= expected_host
            )
        ),
        put=MagicMock(),
    )
    assert loader.get_size_fs(config, tmp_path, submodel) == expected_disk
    assert loader._get_host_bytes_needed(config, tmp_path, submodel) == expected_host
    loader._load_and_cache(config, submodel)
    loader._ram_cache.make_room.assert_called_once_with(expected_disk, host_bytes_needed=expected_host)


@pytest.mark.parametrize(
    ("dispatch", "larger_tekken", "template_alias"),
    [
        ("oversized-pixtral", False, False),
        ("oversized-pixtral", True, False),
        ("oversized-pixtral", True, True),
        ("oversized-pixtral", False, True),
        ("pixtral", True, False),
        ("pixtral-override", True, False),
        ("oversized-pixtral-override", True, False),
        ("unknown-primary", False, False),
        ("unknown-primary", True, False),
        ("unknown-model", False, False),
        ("unknown-model", True, False),
        ("unknown-model-override", True, False),
        ("known-tekken", False, False),
        ("tekken", False, False),
    ],
)
def test_text_llm_processor_sizing_when_tekken_and_fast_vocab_coexist(
    tmp_path: Path, dispatch: str, larger_tekken: bool, template_alias: bool
):
    from tokenizers import Tokenizer, models

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from tests.backend.model_manager.load.test_mistral_tokenizer_ladder import _write_valid_tekken

    ambiguous_dispatch = dispatch.startswith("oversized-") or dispatch.startswith("unknown-")
    uses_override = dispatch.endswith("-override")
    model_config = tmp_path / "config.json"
    model_metadata = {"model_type": "mistral" if dispatch == "tekken" else "mistral3"}
    if dispatch in {"unknown-model", "unknown-model-override"}:
        model_metadata["processor_class"] = "UnregisteredProcessor"
    model_config.write_text(json.dumps(model_metadata))
    tekken = tmp_path / "tekken.json"
    _write_valid_tekken(tekken)
    fast = tmp_path / "tokenizer.5.10.4.json"
    Tokenizer(models.WordLevel({"[UNK]": 0, "[IMG]": 1, "[IMG_BREAK]": 2, "[IMG_END]": 3}, unk_token="[UNK]")).save(
        str(fast)
    )
    larger, smaller = (tekken, fast) if larger_tekken else (fast, tekken)
    with larger.open("ab") as stream:
        stream.write(b" " * (smaller.stat().st_size + 1))
    tokenizer_config = tmp_path / "tokenizer_config.json"
    tokenizer_metadata: dict[str, object] = {
        "tokenizer_class": "MistralCommonBackend",
        "fast_tokenizer_files": [fast.name],
    }
    override = tmp_path / "override.json"
    if uses_override:
        Tokenizer(
            models.WordLevel(
                {"[UNK]": 0, "[IMG]": 1, "[IMG_BREAK]": 2, "[IMG_END]": 3, "override-token": 4}, unk_token="[UNK]"
            )
        ).save(str(override))
        tokenizer_metadata.update({"tokenizer_file": override.name, "added_tokens_decoder": {}})
    tokenizer_config.write_text(json.dumps(tokenizer_metadata))
    processor_config = tmp_path / "processor_config.json"
    expected_disk = model_config.stat().st_size + tokenizer_config.stat().st_size
    processor_overlap = 0
    if dispatch != "tekken":
        processor_metadata: dict[str, object] = {"image_processor": {"image_processor_type": "PixtralImageProcessor"}}
        if dispatch not in {"unknown-model", "unknown-model-override"}:
            processor_metadata["processor_class"] = {
                "unknown-primary": "UnregisteredProcessor",
                "known-tekken": "MistralCommonBackend",
            }.get(dispatch, "PixtralProcessor")
        processor_config.write_text(json.dumps(processor_metadata))
        if dispatch.startswith("oversized-"):
            with processor_config.open("ab") as stream:
                stream.write(b" " * 2**20)
        expected_disk += processor_config.stat().st_size
        processor_overlap = (
            15 if ambiguous_dispatch or dispatch == "known-tekken" else 2
        ) * processor_config.stat().st_size

    if dispatch in {"unknown-primary", "unknown-model"}:
        for name, contents in (("special_tokens_map.json", "{}"), ("added_tokens.json", "{}")):
            sidecar = tmp_path / name
            sidecar.write_text(contents)
            expected_disk += sidecar.stat().st_size

    if template_alias:
        _symlink_or_skip(tmp_path / "chat_template.jinja", Path(larger.name))
        # Both dispatches can read the template. Only the branch using the other vocabulary reads distinct bytes.
        tekken_candidate = expected_disk + tekken.stat().st_size + (fast.stat().st_size if not larger_tekken else 0)
        fast_candidate = expected_disk + fast.stat().st_size + (tekken.stat().st_size if larger_tekken else 0)
        expected_disk = max(tekken_candidate, fast_candidate)
    elif ambiguous_dispatch:
        expected_disk += max(tekken.stat().st_size, (override if uses_override else fast).stat().st_size)
    elif uses_override:
        expected_disk += override.stat().st_size
    else:
        expected_disk += (tekken if dispatch in {"tekken", "known-tekken"} else fast).stat().st_size

    config = TextLLM_Diffusers_Config.model_construct(path=str(tmp_path), name="mistral", key="mistral")
    loader = _loader(TextLLMModelLoader)
    result = loader._load_model(config, SubModelType.Processor)
    if dispatch in {"tekken", "known-tekken", "unknown-primary"}:
        assert type(result).__name__ == "MistralCommonBackend"
    else:
        assert type(result).__name__ == "PixtralProcessor"
        assert type(result.tokenizer).__name__ == "TokenizersBackend"
        if uses_override:
            assert result.tokenizer.convert_tokens_to_ids("override-token") == 4
    if template_alias:
        assert result.chat_template == larger.read_text()
    assert loader.get_size_fs(config, tmp_path, SubModelType.Processor) == expected_disk
    assert (
        loader._get_host_bytes_needed(config, tmp_path, SubModelType.Processor)
        == expected_disk + 130 * 2**20 + processor_overlap
    )


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer, SubModelType.Processor])
def test_text_llm_tokenizer_file_override_is_admitted_and_loaded(
    fits: bool, submodel_type: SubModelType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "text-llm"
    model_path.mkdir()
    override = model_path / "bundled-tokenizer.json"
    override_data = json.loads((_T5_TOKENIZER_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    override_data["model"]["vocab"].append(["<model_override>", 0.0])
    override.write_text(json.dumps(override_data))
    tokenizer_config = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer_config["tokenizer_file"] = override.name
    tokenizer_config["added_tokens_decoder"] = {}
    config_path = model_path / "tokenizer_config.json"
    config_path.write_text(json.dumps(tokenizer_config))
    cwd_decoy = json.loads((_T5_TOKENIZER_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    cwd_decoy["model"]["vocab"].append(["<cwd_decoy>", 0.0])
    (tmp_path / override.name).write_text(json.dumps(cwd_decoy))
    expected_disk_bytes = override.stat().st_size + config_path.stat().st_size
    expected_host_bytes = expected_disk_bytes + 130 * 2**20
    headroom = expected_host_bytes if fits else expected_host_bytes - 1
    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="text-llm", key="text-llm")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parser_cls = AutoTokenizer if submodel_type is SubModelType.Tokenizer else AutoProcessor
    real_from_pretrained = parser_cls.from_pretrained
    parsed: list[object] = []

    def parse(path: str | Path, **kwargs: object) -> object:
        tokenizer = real_from_pretrained(path, **kwargs)
        parsed.append(tokenizer)
        return tokenizer

    monkeypatch.setattr(parser_cls, "from_pretrained", parse)
    monkeypatch.chdir(tmp_path)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(return_value=None),
    )

    assert loader.get_size_fs(config, model_path, submodel_type) == expected_disk_bytes
    assert loader._get_host_bytes_needed(config, model_path, submodel_type) == expected_host_bytes
    if fits:
        loader._load_and_cache(config, submodel_type)
        assert len(parsed) == 1
        assert len(parsed[0]) == 32101
        assert parsed[0].convert_tokens_to_ids("<model_override>") != parsed[0].unk_token_id
        assert parsed[0].convert_tokens_to_ids("<cwd_decoy>") == parsed[0].unk_token_id
        assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": expected_host_bytes}
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel_type)
        assert parsed == []
        loader._ram_cache.put.assert_not_called()


def _write_nested_t5_tokenizer(
    model_path: Path, *, config_target: Path | None = None, oversized: bool = False
) -> tuple[Path, Path]:
    tokenizer_config = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer_config["fast_tokenizer_files"] = ["versions/tokenizer.5.10.4.json"]
    if oversized:
        tokenizer_config["oversized_metadata"] = "x" * (2**20 + 1)
    versions = model_path / "versions"
    versions.mkdir(parents=True)
    selected = versions / "tokenizer.5.10.4.json"
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", selected)
    shutil.copyfile(_T5_TOKENIZER_DIR / "special_tokens_map.json", model_path / "special_tokens_map.json")
    config_path = model_path / "tokenizer_config.json"
    target = config_target if config_target is not None else config_path
    target.write_text(json.dumps(tokenizer_config))
    if config_target is not None:
        _symlink_or_skip(config_path, config_target)
    return selected, target


@pytest.mark.parametrize("linked", [False, True], ids=["direct-config", "linked-config"])
@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer, SubModelType.Processor])
def test_text_llm_oversized_tokenizer_config_refuses_before_admission_or_parser(
    linked: bool, submodel_type: SubModelType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders import text_llm as loader_module
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "text-llm"
    model_path.mkdir()
    _write_nested_t5_tokenizer(
        model_path, config_target=tmp_path / "shared_config.json" if linked else None, oversized=True
    )
    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="text", key="text")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    tokenizer_parser = MagicMock()
    processor_parser = MagicMock()
    monkeypatch.setattr(loader_module.AutoTokenizer, "from_pretrained", tokenizer_parser)
    monkeypatch.setattr(loader_module.AutoProcessor, "from_pretrained", processor_parser)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(),
    )

    with pytest.raises(ValueError, match=r"Cannot estimate.*tokenizer_config\.json.*1,048,576"):
        loader._load_and_cache(config, submodel_type)

    loader._ram_cache.make_room.assert_not_called()
    loader._ram_cache.put.assert_not_called()
    tokenizer_parser.assert_not_called()
    processor_parser.assert_not_called()


@pytest.mark.parametrize("host_admission", [False, True], ids=["ordinary-load", "integrated-host-admission"])
@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer, SubModelType.Processor])
def test_text_llm_oversized_model_config_is_bounded_only_for_host_admission(
    host_admission: bool, submodel_type: SubModelType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders import text_llm as loader_module
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "text-llm"
    shutil.copytree(_T5_TOKENIZER_DIR, model_path)
    model_type_config = json.dumps({"model_type": "qwen3_5"}).encode()
    (model_path / "config.json").write_bytes(model_type_config + b" " * (2**20 + 1 - len(model_type_config)))
    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="text", key="text")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    tokenizer_parser = MagicMock(return_value=object())
    processor_parser = MagicMock(return_value=object())
    monkeypatch.setattr(loader_module.AutoTokenizer, "from_pretrained", tokenizer_parser)
    monkeypatch.setattr(loader_module.AutoProcessor, "from_pretrained", processor_parser)
    parser = processor_parser if submodel_type is SubModelType.Processor else tokenizer_parser
    other_parser = tokenizer_parser if submodel_type is SubModelType.Processor else processor_parser
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: host_admission,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(return_value=None),
    )

    # Disk size includes the full model config without unbounded parsing, even with admission disabled.
    expected_disk = sum(file.stat().st_size for file in model_path.iterdir())
    assert loader.get_size_fs(config, model_path, submodel_type) == expected_disk

    if host_admission:
        with pytest.raises(ValueError, match=r"Cannot estimate.*config\.json.*1,048,576-byte inspection limit"):
            loader._load_and_cache(config, submodel_type)
        loader._ram_cache.make_room.assert_not_called()
        parser.assert_not_called()
        other_parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()
    else:
        loader._load_and_cache(config, submodel_type)
        loader._ram_cache.make_room.assert_called_once_with(expected_disk, host_bytes_needed=expected_disk)
        parser.assert_called_once_with(model_path, local_files_only=True)
        other_parser.assert_not_called()


def test_text_llm_processor_disk_sizing_falls_back_for_deep_valid_config(tmp_path: Path):
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "text-llm"
    shutil.copytree(_T5_TOKENIZER_DIR, model_path)
    nested_json = b'{"model_type":"qwen3_5","nested":' + b"[" * 1500 + b"0" + b"]" * 1500 + b"}"
    (model_path / "config.json").write_bytes(nested_json)
    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="text", key="text")
    loader = _loader(TextLLMModelLoader)

    assert (
        loader.get_size_fs(config, model_path, SubModelType.Processor)
        == calc_tokenizer_size_by_fs(model_path, include_processor_config=True)
        + (model_path / "config.json").stat().st_size
    )


@pytest.mark.parametrize("linked", [False, True], ids=["direct-config", "linked-config"])
@pytest.mark.parametrize("unsafe_field", [None, "vocab_file", "merges_file"])
def test_text_llm_oversized_tokenizer_config_loads_without_host_admission(
    linked: bool, unsafe_field: str | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "text-llm"
    model_path.mkdir()
    _, config_path = _write_nested_t5_tokenizer(
        model_path, config_target=tmp_path / "shared_config.json" if linked else None, oversized=True
    )
    if unsafe_field:
        # Exercise the native BPE path: both files are valid, but the configured one lives outside the model.
        vocab = (tmp_path if unsafe_field == "vocab_file" else model_path) / "vocab.json"
        merges = (tmp_path if unsafe_field == "merges_file" else model_path) / "merges.txt"
        vocab.write_text(json.dumps({"<|endoftext|>": 0, "a": 1, "b": 2, "ab": 3}))
        merges.write_text("#version: 0.2\na b\n")
        config_path.write_text(
            json.dumps(
                {
                    "tokenizer_class": "GPT2Tokenizer",
                    "oversized_metadata": "x" * (2**20 + 1),
                    unsafe_field: str(vocab if unsafe_field == "vocab_file" else merges),
                }
            )
        )
    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="text", key="text")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: False,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(),
    )

    if unsafe_field:
        from transformers import AutoTokenizer

        parser = MagicMock(wraps=AutoTokenizer.from_pretrained)
        monkeypatch.setattr(AutoTokenizer, "from_pretrained", parser)
        with pytest.raises(ValueError, match=rf"{unsafe_field} override"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()
        return

    loader._load_and_cache(config, SubModelType.Tokenizer)

    loaded_tokenizer = loader._ram_cache.put.call_args.kwargs["model"]
    assert type(loaded_tokenizer).__name__ == "T5Tokenizer"
    assert len(loaded_tokenizer) == 32100
    assert loader._ram_cache.make_room.call_count == 1


def test_mistral_tokenizer_size_falls_back_for_native_integer_parse_error(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader

    model_path = tmp_path / "mistral"
    tokenizer_path = model_path / "tokenizer"
    shutil.copytree(_T5_TOKENIZER_DIR, tokenizer_path)
    processor_config = tokenizer_path / "processor_config.json"
    processor_config.write_text('{"processor_class":"AutoProcessor","oversized_integer":' + "9" * 5000 + "}")

    loader = _loader(MistralEncoderDiffusersLoader)
    disk_size = loader.get_size_fs(SimpleNamespace(path=str(model_path)), model_path, SubModelType.Tokenizer)

    assert disk_size == sum(
        (tokenizer_path / name).stat().st_size
        for name in ("tokenizer.json", "tokenizer_config.json", "processor_config.json")
    )


@pytest.mark.parametrize(
    "asset",
    [
        "text-llm-vocab",
        "text-llm-config",
        "t5-config",
        "text-llm-bpe",
        "text-llm-bpe-override",
        "text-llm-bpe-renamed-both",
        "text-llm-bpe-renamed-merges",
        "text-llm-llama",
        "text-llm-wordpiece",
        "text-llm-wordpiece-absolute",
        "text-llm-wordpiece-relative",
    ],
)
@pytest.mark.parametrize("admission", ["exact-fit", "one-byte-short", "disabled"])
def test_local_tokenizer_assets_are_admitted_and_parsed(
    asset: str, admission: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders import flux, text_llm

    model_path = tmp_path / "model"
    if asset == "t5-config":
        tokenizer_path = model_path / "tokenizer_2"
        config_cls = T5Encoder_T5Encoder_Config
        loader = _loader(T5EncoderCheckpointModel)
        submodel_type = SubModelType.Tokenizer2
        parser_cls = flux.T5Tokenizer
    else:
        tokenizer_path = model_path
        config_cls = TextLLM_Diffusers_Config
        loader = _loader(text_llm.TextLLMModelLoader)
        submodel_type = SubModelType.Tokenizer
        parser_cls = text_llm.AutoTokenizer
    tokenizer_path.mkdir(parents=True)

    expected_class, expected_length = "T5Tokenizer", 32100
    if asset.startswith("text-llm-bpe") or asset == "text-llm-llama":
        shared = tmp_path / "shared"
        shared.mkdir()
        if asset.startswith("text-llm-bpe"):
            expected_class, expected_length = "GPT2Tokenizer", 4
            vocab = shared / "vocab.json"
            merges = shared / "merges.txt"
            vocab.write_text(json.dumps({"<|endoftext|>": 0, "a": 1, "b": 2, "ab": 3}))
            merges.write_text("#version: 0.2\na b\n")
            vocab_files = (vocab, merges)
        else:
            expected_class, expected_length = "LlamaTokenizer", 32001
            vocab = shared / "tokenizer.model"
            shutil.copyfile(_T5_SENTENCEPIECE_FIXTURE, vocab)
            vocab_files = (vocab,)
        metadata = {"tokenizer_class": expected_class, "fast_tokenizer_files": ["tokenizer.json"]}
        for vocab_file in vocab_files:
            if asset in {"text-llm-bpe-override", "text-llm-bpe-renamed-both"} and vocab_file == vocab:
                metadata["vocab_file"] = "tokens.json"
                shutil.copyfile(vocab, tokenizer_path / "tokens.json")
            elif asset.startswith("text-llm-bpe-renamed") and vocab_file == merges:
                metadata["merges_file"] = "pairs.txt"
                shutil.copyfile(merges, tokenizer_path / "pairs.txt")
                (tmp_path / "pairs.txt").write_text("#version: 0.2\n")
                monkeypatch.chdir(tmp_path)
            else:
                _symlink_or_skip(tokenizer_path / vocab_file.name, vocab_file)
        tokenizer_config = tokenizer_path / "tokenizer_config.json"
        tokenizer_config.write_text(json.dumps(metadata))
        disk_bytes = sum(file.stat().st_size for file in (*vocab_files, tokenizer_config))
    elif asset.startswith("text-llm-wordpiece"):
        (tokenizer_path / "config.json").write_text('{"model_type": "electra"}')
        renamed = asset != "text-llm-wordpiece"
        vocab = tokenizer_path / ("tokens.txt" if renamed else "vocab.txt")
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nbright\n##er\n", encoding="utf-8")
        expected_class, expected_length = "BertTokenizer", 7
        vocab_files = (vocab,)
        tokenizer_config = None
        disk_bytes = vocab.stat().st_size
        if renamed:
            tokenizer_config = tokenizer_path / "tokenizer_config.json"
            relative = asset.endswith("relative")
            native_config = {"vocab_file": vocab.name if relative else str(vocab)}
            if relative:
                native_config["merges_file"] = "merges.txt"  # WordPiece does not read BPE merges.
            tokenizer_config.write_text(json.dumps(native_config))
            disk_bytes += tokenizer_config.stat().st_size
            if relative:
                (tokenizer_path / "vocab.txt").write_bytes(bytes(8192))
                (tokenizer_path / "merges.txt").write_bytes(bytes(4096))
                (tmp_path / vocab.name).write_text("[UNK]\ncwd-decoy\n")
                monkeypatch.chdir(tmp_path)
    elif asset == "text-llm-vocab":
        vocab = tmp_path / "shared_vocab.json"
        shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", vocab)
        _symlink_or_skip(tokenizer_path / "tokenizer.json", vocab)
        tokenizer_config = tokenizer_path / "tokenizer_config.json"
        shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer_config.json", tokenizer_config)
        disk_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size
        vocab_files = (vocab,)
    else:
        vocab, tokenizer_config = _write_nested_t5_tokenizer(
            tokenizer_path, config_target=tmp_path / "shared_config.json"
        )
        disk_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size
        vocab_files = (vocab,)
    host_bytes = sum(file.stat().st_size for file in (*vocab_files, tokenizer_config) if file is not None) + 130 * 2**20
    if asset.startswith("text-llm-wordpiece"):
        config_bytes = (tokenizer_path / "config.json").stat().st_size
        disk_bytes += config_bytes
        host_bytes += config_bytes
    headroom = host_bytes - 1 if admission == "one-byte-short" else host_bytes
    config = config_cls.model_construct(path=str(model_path), name="tokenizer", key="tokenizer")
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parser = MagicMock(wraps=parser_cls.from_pretrained)
    monkeypatch.setattr(parser_cls, "from_pretrained", parser)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: admission != "disabled",
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(return_value=None),
    )

    if admission == "one-byte-short":
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel_type)
        parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()
    else:
        loader._load_and_cache(config, submodel_type)
        parser.assert_called_once()
        tokenizer = loader._ram_cache.put.call_args.kwargs["model"]
        assert type(tokenizer).__name__ == expected_class
        assert len(tokenizer) == expected_length
        if asset.startswith("text-llm-bpe-renamed"):
            assert tokenizer.tokenize("ab") == ["ab"]
        if asset.startswith("text-llm-wordpiece"):
            assert tokenizer.tokenize("brighter") == ["bright", "##er"]
    loader._ram_cache.make_room.assert_called_once_with(
        disk_bytes, host_bytes_needed=disk_bytes if admission == "disabled" else host_bytes
    )


@pytest.mark.parametrize(
    "family",
    [
        "t5",
        "t5-merges-only",
        "t5-merges-declared-bpe",
        "sdnq-t5",
        "wan-t5",
        "wan-main",
        "wan-spiece-native",
        "mistral-sp",
        "mistral-bpe",
        "qwen21-tokenizer",
        "qwen21-processor",
    ],
)
@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_native_tokenizer_overrides_are_admitted_and_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, fits: bool
):
    from transformers import AutoProcessor, AutoTokenizer, PreTrainedTokenizerFast

    from invokeai.backend.model_manager.configs.main import Main_Diffusers_QwenImage21_Config, Main_Diffusers_Wan_Config
    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.configs.wan_t5_encoder import WanT5Encoder_WanT5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel
    from invokeai.backend.model_manager.load.model_loaders.wan import WanDiffusersModel, WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "model"
    submodel = SubModelType.Tokenizer
    runtime_overhead = 130 * 2**20
    if family.startswith("t5") or family == "sdnq-t5":
        loader_cls, config_cls = (
            (T5EncoderCheckpointModel, T5Encoder_T5Encoder_Config)
            if family.startswith("t5")
            else (T5EncoderSDNQLoader, T5Encoder_SDNQ_Config)
        )
        submodel = SubModelType.Tokenizer2
        tokenizer_path = model_path / "tokenizer_2"
        if family == "sdnq-t5":
            (model_path / "text_encoder_2").mkdir(parents=True)
            (model_path / "text_encoder_2" / "config.json").write_text("{}")
    elif family.startswith("wan"):
        loader_cls, config_cls = (
            (WanDiffusersModel, Main_Diffusers_Wan_Config)
            if family == "wan-main"
            else (WanT5EncoderLoader, WanT5Encoder_WanT5Encoder_Config)
        )
        tokenizer_path = model_path / "tokenizer"
        runtime_overhead = 896 * 2**20
    elif family.startswith("mistral"):
        from invokeai.backend.model_manager.load.model_loaders import mistral_encoder

        loader_cls, config_cls = MistralEncoderDiffusersLoader, MistralEncoder_Diffusers_Config
        tokenizer_path = model_path
        monkeypatch.setattr(
            mistral_encoder,
            "_load_tokenizer_from_hf",
            MagicMock(side_effect=AssertionError("Unexpected remote tokenizer fallback")),
        )
    else:
        loader_cls, config_cls = QwenImage21DiffusersModel, Main_Diffusers_QwenImage21_Config
        tokenizer_path = model_path / "processor"
        if family.endswith("processor"):
            submodel = SubModelType.Processor
    tokenizer_path.mkdir(parents=True, exist_ok=True)

    bpe = family in {"mistral-bpe", "qwen21-tokenizer", "qwen21-processor"}
    if bpe:
        words = tokenizer_path / "words.json"
        merges = tokenizer_path / "rules.txt"
        words.write_text(json.dumps({"<|endoftext|>": 0, "a": 1, "b": 2, "ab": 3}))
        merges.write_text("#version: 0.2\na b\n")
        metadata = {"tokenizer_class": "GPT2Tokenizer", "vocab_file": words.name, "merges_file": merges.name}
        expected_class, expected_length = "GPT2Tokenizer", 4
        vocab_files = (words, merges)
        (tmp_path / "words.json").write_text(json.dumps({"<|endoftext|>": 0, "a": 1, "b": 2}))
        (tmp_path / "rules.txt").write_text("#version: 0.2\n")
    elif family.startswith("t5-merges-"):
        vocab = tokenizer_path / "spiece.model"
        shutil.copyfile(_T5_SENTENCEPIECE_FIXTURE, vocab)
        merges = tokenizer_path / "rules.txt"
        merges.write_text("#version: 0.2\na b\n")
        metadata = {"merges_file": merges.name}
        if family == "t5-merges-declared-bpe":
            metadata["tokenizer_class"] = "GPT2Tokenizer"
        expected_class, expected_length = "T5Tokenizer", 32100
        vocab_files = (vocab,)
    else:
        vocab = tokenizer_path / "custom.model"
        shutil.copyfile(_T5_SENTENCEPIECE_FIXTURE, vocab)
        metadata = {
            "tokenizer_class": "T5Tokenizer",
            "vocab_file": str(vocab) if family in {"t5", "wan-t5"} else vocab.name,
        }
        expected_class, expected_length = "T5Tokenizer", 32100
        vocab_files = (vocab,)
        if family == "wan-spiece-native":
            canonical = tokenizer_path / "spiece.model"
            shutil.copyfile(vocab, canonical)
            vocab_files = (vocab, canonical)
            expected_class, expected_length = "TokenizersBackend", 32000
        (tmp_path / "custom.model").write_bytes(b"cwd-decoy")
    tokenizer_config = tokenizer_path / "tokenizer_config.json"
    tokenizer_config.write_text(json.dumps(metadata))
    selected_files = (*vocab_files, tokenizer_config)
    if family.startswith(("mistral", "qwen21", "wan")):
        # AutoProcessor/AutoTokenizer read this model config before loading the native vocab.
        model_config = tokenizer_path / "config.json"
        model_config.write_text(json.dumps({"model_type": "gpt2" if bpe else "t5"}) + " " * 2**20)
        if family != "wan-spiece-native":
            selected_files = (*selected_files, model_config)

    disk_bytes = sum(file.stat().st_size for file in selected_files)
    host_bytes = disk_bytes + runtime_overhead
    loader = _loader(loader_cls)
    config_options = {"variant": MistralVariantType.Cow} if family.startswith("mistral") else {}
    config = config_cls.model_construct(path=str(model_path), name=family, key=family, **config_options)
    loader._app_config = SimpleNamespace(models_path=tmp_path, log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._get_execution_device = lambda *_args: torch.device("cpu")
    if family.startswith("t5") or family == "sdnq-t5":
        parser_classes = (flux.T5Tokenizer,)
    elif family == "wan-spiece-native":
        parser_classes = (PreTrainedTokenizerFast,)
    else:
        parser_classes = (AutoProcessor, AutoTokenizer)
    parsers = [MagicMock(wraps=parser_class.from_pretrained) for parser_class in parser_classes]
    for parser_class, parser in zip(parser_classes, parsers, strict=True):
        monkeypatch.setattr(parser_class, "from_pretrained", parser)
    monkeypatch.chdir(tmp_path)
    available = host_bytes if fits else host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, submodel)
        assert any(parser.called for parser in parsers)
        tokenizer = loader._ram_cache.put.call_args.kwargs["model"]
        assert type(tokenizer).__name__ == expected_class
        assert len(tokenizer) == expected_length
        if bpe:
            assert tokenizer.tokenize("ab") == ["ab"]
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel)
        for parser in parsers:
            parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()

    assert loader.get_size_fs(config, model_path, submodel) == disk_bytes
    assert loader._get_host_bytes_needed(config, model_path, submodel) == host_bytes
    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=host_bytes)


@pytest.mark.parametrize(
    ("family", "field"),
    [
        ("t5", "vocab_file"),
        ("t5", "merges_file"),
        ("wan", "vocab_file"),
        ("mistral", "vocab_file"),
        ("mistral", "merges_file"),
        ("qwen21", "vocab_file"),
        ("qwen21", "merges_file"),
    ],
)
def test_native_override_callers_refuse_traversal_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: str, field: str
):
    from transformers import AutoProcessor, AutoTokenizer

    from invokeai.backend.model_manager.configs.main import Main_Diffusers_QwenImage21_Config
    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.configs.wan_t5_encoder import WanT5Encoder_WanT5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel
    from invokeai.backend.model_manager.load.model_loaders.wan import WanT5EncoderLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "model"
    submodel = SubModelType.Tokenizer
    if family == "t5":
        tokenizer_path = model_path / "tokenizer_2"
        loader_cls, config_cls = T5EncoderCheckpointModel, T5Encoder_T5Encoder_Config
        submodel = SubModelType.Tokenizer2
    elif family == "wan":
        tokenizer_path = model_path / "tokenizer"
        loader_cls, config_cls = WanT5EncoderLoader, WanT5Encoder_WanT5Encoder_Config
    elif family == "mistral":
        tokenizer_path = model_path
        loader_cls, config_cls = MistralEncoderDiffusersLoader, MistralEncoder_Diffusers_Config
    else:
        tokenizer_path = model_path / "processor"
        loader_cls, config_cls = QwenImage21DiffusersModel, Main_Diffusers_QwenImage21_Config
    tokenizer_path.mkdir(parents=True)
    outside = tokenizer_path.parent / "outside.model"
    shutil.copyfile(_T5_SENTENCEPIECE_FIXTURE, outside)
    (tokenizer_path / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "T5Tokenizer", field: "../outside.model"})
    )
    config_options = {"variant": MistralVariantType.Cow} if family == "mistral" else {}
    config = config_cls.model_construct(path=str(model_path), name=family, key=family, **config_options)
    loader = _loader(loader_cls)
    parser_classes = (flux.T5Tokenizer, AutoTokenizer, AutoProcessor)
    parsers = [MagicMock() for _ in parser_classes]
    for parser_cls, parser in zip(parser_classes, parsers, strict=True):
        monkeypatch.setattr(parser_cls, "from_pretrained", parser)
    with pytest.raises(ValueError, match=f"{field} override"):
        loader._get_host_bytes_needed(config, model_path, submodel)
    with pytest.raises(ValueError, match=f"{field} override"):
        loader._load_model(config, submodel)
    for parser in parsers:
        parser.assert_not_called()


@pytest.mark.parametrize(
    ("family", "field"), [("text-llm", "vocab_file"), ("text-llm", "merges_file"), ("gemma2", "vocab_file")]
)
@pytest.mark.parametrize("invalid_file", ["absolute", "traversal", "link", "malformed"])
def test_loader_refuses_unsafe_native_vocab_file_before_parsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, invalid_file: str, family: str, field: str
) -> None:
    from transformers import AutoTokenizer

    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_Gemma2Encoder_Config
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    path = tmp_path / "model"
    path.mkdir()
    outside = tmp_path / "tokens.txt"
    outside.write_text("[UNK]\n")
    name = {"absolute": str(outside), "traversal": "../tokens.txt", "link": "link.txt", "malformed": [1]}[invalid_file]
    if invalid_file == "link":
        _symlink_or_skip(path / "link.txt", outside)
    (path / "tokenizer_config.json").write_text(json.dumps({field: name}))
    (path / "vocab.txt").write_text("[UNK]\n")
    config_cls, loader_cls = (
        (Gemma2Encoder_Gemma2Encoder_Config, Gemma2EncoderLoader)
        if family == "gemma2"
        else (TextLLM_Diffusers_Config, TextLLMModelLoader)
    )
    config = config_cls.model_construct(path=str(path))
    loader = _loader(loader_cls)
    parser = MagicMock()
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", parser)
    with pytest.raises(ValueError, match=f"{field} override"):
        loader._get_host_bytes_needed(config, path, SubModelType.Tokenizer)
    with pytest.raises(ValueError, match=f"{field} override"):
        loader._load_model(config, SubModelType.Tokenizer)
    parser.assert_not_called()


@pytest.mark.parametrize(
    "loader_kind",
    [
        "text-llm",
        "gemma2",
        "gemma2-inline",
        "gemma2-override",
        "gemma2-override-legacy",
        "gemma2-native-absolute",
        "gemma2-native-relative",
    ],
)
@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_transformers_native_tokenizer_admission_ignores_gzip_decoy(
    loader_kind: str, fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from transformers import AutoTokenizer, GemmaTokenizer

    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_Gemma2Encoder_Config
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    config_cls, loader_cls = (
        (TextLLM_Diffusers_Config, TextLLMModelLoader)
        if loader_kind == "text-llm"
        else (Gemma2Encoder_Gemma2Encoder_Config, Gemma2EncoderLoader)
    )
    tokenizer_config = tmp_path / "tokenizer_config.json"
    gzip_decoy = tmp_path / "tokenizer.json.gz"
    gzip_decoy.write_bytes(gzip.compress(b"{}"))
    if loader_kind.startswith("gemma2-override"):
        canonical = tmp_path / "tokenizer.json"
        base_tokenizer = GemmaTokenizer()
        base_tokenizer.backend_tokenizer.save(str(canonical))
        vocab = tmp_path / "selected-tokenizer.json"
        selected_vocab = base_tokenizer.get_vocab() | {f"<selected-{i}>": len(base_tokenizer) + i for i in range(256)}
        GemmaTokenizer(vocab=selected_vocab).backend_tokenizer.save(str(vocab))
        metadata = {"tokenizer_class": "GemmaTokenizer", "tokenizer_file": vocab.name}
        if loader_kind != "gemma2-override-legacy":
            metadata["added_tokens_decoder"] = {}
        tokenizer_config.write_text(json.dumps(metadata))
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        shutil.copyfile(canonical, cwd / vocab.name)
        monkeypatch.chdir(cwd)
        legacy_bytes = canonical.stat().st_size if "added_tokens_decoder" not in metadata else 0
        host_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size + legacy_bytes + 130 * 2**20
        disk_bytes = sum(file.stat().st_size for file in (vocab, canonical, tokenizer_config, gzip_decoy))
    elif loader_kind.startswith("gemma2-native"):
        vocab = tmp_path / "source.model"
        shutil.copyfile(_T5_SENTENCEPIECE_FIXTURE, vocab)
        name = str(vocab) if loader_kind.endswith("absolute") else vocab.name
        tokenizer_config.write_text(json.dumps({"tokenizer_class": "GemmaTokenizer", "vocab_file": name}))
        disk_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size
        host_bytes = disk_bytes + 130 * 2**20
    elif loader_kind == "gemma2-inline":
        metadata = {
            "tokenizer_class": "GemmaTokenizer",
            "vocab": GemmaTokenizer().get_vocab() | {"inline": 5},
            "merges": [],
        }
        tokenizer_config.write_text(json.dumps(metadata))
        host_bytes = tokenizer_config.stat().st_size + 130 * 2**20
        disk_bytes = tokenizer_config.stat().st_size + gzip_decoy.stat().st_size
    else:
        vocab = tmp_path / "tokenizer.model"
        shutil.copyfile(_T5_SENTENCEPIECE_FIXTURE, vocab)
        tokenizer_config.write_text('{"tokenizer_class": "LlamaTokenizer", "fast_tokenizer_files": ["tokenizer.json"]}')
        host_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size + 130 * 2**20
        disk_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size
    headroom = host_bytes if fits else host_bytes - 1
    config = config_cls.model_construct(path=str(tmp_path), name="tokenizer", key="tokenizer")
    loader = _loader(loader_cls)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parser = MagicMock(wraps=AutoTokenizer.from_pretrained)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", parser)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_called_once()
        tokenizer = loader._ram_cache.put.call_args.kwargs["model"]
        if loader_kind.startswith("gemma2-override"):
            assert isinstance(tokenizer, GemmaTokenizer)
            assert tokenizer.convert_tokens_to_ids("<selected-255>") != tokenizer.unk_token_id
        elif loader_kind.startswith("gemma2-native"):
            assert isinstance(tokenizer, GemmaTokenizer)
            assert tokenizer.convert_tokens_to_ids("▁hello") == 21820
        elif loader_kind == "gemma2-inline":
            assert isinstance(tokenizer, GemmaTokenizer)
            assert len(tokenizer) == 6
            assert tokenizer.convert_tokens_to_ids("inline") == 5
        else:
            assert len(tokenizer) == 32001
            assert tokenizer.convert_tokens_to_ids("▁hello") == 21820
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()
    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=host_bytes)


def test_qwen3_5_encoder_cached_tokenizer_has_no_second_cold_charge(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
    from invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder import Qwen35EncoderCheckpointLoader
    from invokeai.backend.qwen3_5.qwen3_5_encoder import load_bundled_qwen3_5_tokenizer

    monkeypatch.setattr(load_bundled_qwen3_5_tokenizer, "cache_info", lambda: SimpleNamespace(currsize=1))
    checkpoint = _file_of_size(tmp_path / "qwen35.safetensors", 4096)
    config = Qwen35Encoder_Checkpoint_Config.model_construct(path=str(checkpoint), name="qwen35")
    loader = _loader(Qwen35EncoderCheckpointLoader)

    assert loader.get_size_fs(config, checkpoint, SubModelType.Tokenizer) == 0
    assert loader._get_host_bytes_needed(config, checkpoint, SubModelType.Tokenizer) == 0


def test_bundled_qwen3_tokenizer_fits_bounded_host_admission(monkeypatch: pytest.MonkeyPatch):
    tokenizer_bytes = calc_tokenizer_size_by_fs(
        _TOKENIZER_DIR, include_runtime_overhead=True, include_compressed_json=True
    )
    monkeypatch.setattr(model_cache_module, "_host_memory_available", lambda: tokenizer_bytes)
    monkeypatch.setattr(model_cache_module, "device_is_integrated_cuda", lambda _device: True)
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=logging.getLogger("test-tokenizer-size-admission"),
        shared_cpu_weights=SharedCpuWeightsStore(),
    )
    cache._execution_device = torch.device("cuda")
    monkeypatch.setattr(cache, "_release_allocator_blocks_for_reserve", lambda *_args, **_kwargs: False)
    try:
        result = cache.make_room(tokenizer_bytes)
        assert result.ram_headroom_satisfied
        assert not cache.make_room(tokenizer_bytes + 1).ram_headroom_satisfied
    finally:
        cache.shutdown()


def test_cold_tokenizer_estimate_only_uses_gzip_when_enabled(tmp_path: Path):
    _file_of_size(tmp_path / "tokenizer.json.gz", 128)
    _file_of_size(tmp_path / "tokenizer_config.json", 16)

    on_disk = calc_tokenizer_size_by_fs(tmp_path)
    cold = calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True, include_compressed_json=True)

    assert on_disk == 144
    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == 0
    assert cold == on_disk + 130 * 2**20


def test_tokenizer_cold_size_uses_selected_versioned_json_and_skips_decoys(tmp_path: Path):
    selected = _file_of_size(tmp_path / "tokenizer.5.10.4.json", 23)
    root_decoy = _file_of_size(tmp_path / "tokenizer.json", 101)
    _file_of_size(tmp_path / "tokenizer.5.9.0.json", 211)
    _file_of_size(tmp_path / "spiece.model", 307)
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"fast_tokenizer_files": [root_decoy.name, selected.name]}))
    special_tokens = _file_of_size(tmp_path / "special_tokens_map.json", 5)

    assert calc_tokenizer_size_by_fs(tmp_path) == sum(
        file.stat().st_size for file in (root_decoy, config, special_tokens, tmp_path / "spiece.model")
    )
    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        selected.stat().st_size + config.stat().st_size + special_tokens.stat().st_size + 130 * 2**20
    )


def test_tokenizer_cold_size_ignores_malformed_version_metadata(tmp_path: Path):
    tokenizer = _file_of_size(tmp_path / "tokenizer.json", 23)
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.bad.json"]}))

    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        tokenizer.stat().st_size + config.stat().st_size + 130 * 2**20
    )


def test_tokenizer_cold_size_malformed_version_metadata_falls_back_to_native_vocab(tmp_path: Path):
    native = _file_of_size(tmp_path / "spiece.model", 29)
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.bad.json"]}))

    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        native.stat().st_size + config.stat().st_size + 130 * 2**20
    )


def test_tokenizer_cold_size_oversized_config_uses_largest_versioned_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.load import model_util

    monkeypatch.setattr(model_util, "_TOKENIZER_CONFIG_MAX_BYTES", 8)
    config = _file_of_size(tmp_path / "tokenizer_config.json", 9)
    smaller = _file_of_size(tmp_path / "tokenizer.5.9.0.json", 17)
    largest = _file_of_size(tmp_path / "tokenizer.5.10.4.json", 31)

    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        config.stat().st_size + largest.stat().st_size + 130 * 2**20
    )
    assert smaller.stat().st_size < largest.stat().st_size


def test_tokenizer_cold_size_counts_templates_and_skips_redundant_legacy_sidecars(tmp_path: Path):
    tokenizer = _file_of_size(tmp_path / "tokenizer.json", 13)
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"added_tokens_decoder": {"0": {"content": "<x>"}}}))
    _file_of_size(tmp_path / "special_tokens_map.json", 17)
    _file_of_size(tmp_path / "added_tokens.json", 19)
    template = _file_of_size(tmp_path / "chat_template.jinja", 23)
    extra_templates = tmp_path / "additional_chat_templates"
    extra_templates.mkdir()
    extra = _file_of_size(extra_templates / "foo.jinja", 29)

    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        tokenizer.stat().st_size + config.stat().st_size + template.stat().st_size + extra.stat().st_size + 130 * 2**20
    )


@pytest.mark.parametrize(
    ("files", "expected_vocab_bytes"),
    [
        ({"spiece.model": 13}, 13),
        ({"tokenizer.model": 17}, 17),
        ({"vocab.json": 19, "merges.txt": 29}, 48),
        ({"spiece.model": 13, "tokenizer.model": 17, "vocab.json": 19, "merges.txt": 29}, 48),
        ({"vocab.json": 19}, 0),
    ],
)
def test_tokenizer_cold_size_uses_complete_native_vocab_only(
    files: dict[str, int], expected_vocab_bytes: int, tmp_path: Path
):
    for name, size in files.items():
        _file_of_size(tmp_path / name, size)
    config = _file_of_size(tmp_path / "tokenizer_config.json", 7)

    expected = config.stat().st_size + expected_vocab_bytes if expected_vocab_bytes else 0
    if expected_vocab_bytes:
        expected += 130 * 2**20
    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == expected


@pytest.mark.parametrize("linked", [False, True], ids=["direct", "linked"])
def test_gemma2_local_tokenizer_cold_estimate_includes_runtime_overhead(linked: bool, tmp_path: Path):
    model_path = tmp_path / "model"
    model_path.mkdir()
    config = model_path / "tokenizer_config.json"
    config.write_text('{"tokenizer_class":"GemmaTokenizer"}')
    tokenizer = _file_of_size((tmp_path if linked else model_path) / "tokenizer.json", 31)
    if linked:
        _symlink_or_skip(model_path / tokenizer.name, tokenizer)
    decoy_vocab = _file_of_size(model_path / "vocab.json", 101)
    loader = _loader(Gemma2EncoderLoader)

    assert loader.get_size_fs(SimpleNamespace(), model_path, SubModelType.Tokenizer) == (
        config.stat().st_size + tokenizer.stat().st_size + decoy_vocab.stat().st_size
    )
    assert loader._get_host_bytes_needed(SimpleNamespace(), model_path, SubModelType.Tokenizer) == (
        config.stat().st_size + tokenizer.stat().st_size + 130 * 2**20
    )


def test_mistral_tokenizer_sizes_local_assets_not_model_file(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader

    (tmp_path / "text_encoder").mkdir()
    checkpoint = _file_of_size(tmp_path / "text_encoder" / "model.safetensors", 4096)
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tekken.json").write_bytes(b"tekken")
    (tmp_path / "tokenizer" / "README.md").write_bytes(b"not loaded")
    loader = _loader(MistralEncoderDiffusersLoader)

    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == len(b"tekken")
    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.TextEncoder) == checkpoint.stat().st_size


@pytest.mark.parametrize("payload_size", [17, 14 * 2**20], ids=["below-fallback-floor", "above-fallback-floor"])
def test_mistral_embedded_safetensors_tokenizer_size_uses_tensor_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, payload_size: int
):
    import torch
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder

    checkpoint = tmp_path / "mistral.safetensors"
    save_file({"tekken_model": torch.zeros(payload_size, dtype=torch.uint8)}, str(checkpoint))

    monkeypatch.setattr(mistral_encoder, "_extract_tekken_bytes", lambda _path: (_ for _ in ()).throw(AssertionError()))
    loader = _loader(MistralEncoderCheckpointLoader)

    assert loader.get_size_fs(SimpleNamespace(), checkpoint, SubModelType.Tokenizer) == payload_size
    assert loader._get_host_bytes_needed(SimpleNamespace(), checkpoint, SubModelType.Tokenizer) == max(
        payload_size * 8, 108 * 2**20
    )


@pytest.mark.parametrize("with_tekken", [True, False])
@pytest.mark.parametrize("headroom", [160 * 2**20, 160 * 2**20 - 1])
def test_mistral_gguf_tokenizer_admission_precedes_metadata_parse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_tekken: bool, headroom: int
):
    """Admit a conservative GGUF cold bound before tokenizer construction can parse metadata."""
    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_GGUF_Config
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    checkpoint = tmp_path / "mistral.gguf"
    writer = gguf.GGUFWriter(str(checkpoint), "llama")
    if with_tekken:
        writer.add_tensor("tekken_model", np.arange(17, dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    real_reader = gguf.GGUFReader
    reads: list[str] = []

    def counting_reader(path: str, *args, **kwargs):
        reads.append(str(path))
        return real_reader(path, *args, **kwargs)

    monkeypatch.setattr(gguf, "GGUFReader", counting_reader)
    tokenizer_constructor = MagicMock(return_value=object())
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_for_model", tokenizer_constructor)
    config = MistralEncoder_GGUF_Config.model_construct(
        path=str(checkpoint), variant=MistralVariantType.Cow, name="mistral", key="mistral"
    )
    loader = _loader(MistralEncoderGGUFLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(return_value=None),
    )

    # These expected values are independent of the loader's constants: disk/cache accounting stays
    # at 108 MiB while a cold GGUF F16 decode is bounded at 8 * 20 MiB.
    assert loader.get_size_fs(config, checkpoint, SubModelType.Tokenizer) == 108 * 2**20
    assert loader._get_host_bytes_needed(config, checkpoint, SubModelType.Tokenizer) == max(108 * 2**20, 8 * 20 * 2**20)
    if headroom == 160 * 2**20:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        tokenizer_constructor.assert_called_once()
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        tokenizer_constructor.assert_not_called()

    assert loader._ram_cache.make_room.call_args.args == (108 * 2**20,)
    assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": 160 * 2**20}
    assert reads == []


def test_mistral_tokenizer_size_follows_root_tekken_fallback_with_empty_sibling(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader

    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tokenizer.json").write_bytes(b"sibling-hf-tokenizer")
    (tmp_path / "tekken.json").write_bytes(b"root-tekken")
    loader = _loader(MistralEncoderDiffusersLoader)

    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == len(b"root-tekken")


def test_mistral_tokenizer_size_skips_metadata_only_sibling_for_root_fallback(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader

    sibling = tmp_path / "tokenizer"
    sibling.mkdir()
    (sibling / "chat_template.json").write_bytes(b"{}")
    # Model metadata is parsed on a failed probe but cannot make a vocabulary-less sibling eligible.
    (sibling / "config.json").write_text('{"model_type":"t5"}' + " " * 4096)
    (tmp_path / "tokenizer.json").write_bytes(b"root-tokenizer" * 62)
    (tmp_path / "chat_template.json").write_bytes(b"root-template")
    loader = _loader(MistralEncoderDiffusersLoader)

    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == (
        len(b"root-tokenizer") * 62 + (tmp_path / "chat_template.json").stat().st_size
    )
    assert loader._get_host_bytes_needed(
        SimpleNamespace(), tmp_path, SubModelType.Tokenizer
    ) == calc_tokenizer_host_bytes_needed_by_fs(
        tmp_path, include_chat_template_json=True, chat_template_json_parse_overlap_copies=15
    )


def test_mistral_tokenizer_host_estimate_follows_sibling_hf_selection(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader

    sibling = tmp_path / "tokenizer"
    sibling.mkdir()
    tokenizer = sibling / "tokenizer.json"
    tokenizer.write_bytes(b"selected-sibling-vocabulary" * 20)
    template = sibling / "chat_template.json"
    template.write_bytes(b"sibling-template")
    loader = _loader(MistralEncoderDiffusersLoader)
    expected = tokenizer.stat().st_size + template.stat().st_size

    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == expected
    assert (
        loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer)
        == expected + 130 * 2**20 + 15 * template.stat().st_size
    )


def test_mistral_versioned_only_sibling_is_selected_before_root_fallback(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader

    sibling = tmp_path / "tokenizer"
    sibling.mkdir()
    selected = _file_of_size(sibling / "tokenizer.5.10.4.json", 23)
    (sibling / "tokenizer_config.json").write_text(
        json.dumps({"fast_tokenizer_files": ["tokenizer.json", selected.name]})
    )
    loader = _loader(MistralEncoderDiffusersLoader)

    expected = selected.stat().st_size + (sibling / "tokenizer_config.json").stat().st_size
    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == expected
    assert loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == expected + 130 * 2**20


def test_mistral_sparse_valid_sibling_config_selects_real_t5_tokenizer(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_dir = tmp_path / "mistral"
    tokenizer_dir = model_dir / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    (tokenizer_dir / "config.json").write_text('{"model_type": "t5"}')
    for source in _T5_TOKENIZER_DIR.iterdir():
        if source.is_file():
            shutil.copyfile(source, tokenizer_dir / source.name)
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    tokenizer_config.write_text('{"model_max_length": 512}')

    tokenizer = mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), MistralVariantType.Cow)
    assert len(tokenizer) == 32100
    assert Path(tokenizer.name_or_path).resolve() == tokenizer_dir.resolve()

    loader = _loader(MistralEncoderDiffusersLoader)
    expected = sum(
        file.stat().st_size
        for file in (
            tokenizer_dir / "tokenizer.json",
            tokenizer_config,
            tokenizer_dir / "special_tokens_map.json",
            tokenizer_dir / "config.json",
        )
    )
    assert loader.get_size_fs(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == expected
    assert loader._get_host_bytes_needed(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == expected + 130 * 2**20


def test_mistral_sparse_sibling_without_model_config_is_loaded_and_sized(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_dir = tmp_path / "mistral"
    model_dir.mkdir()
    for source in _T5_TOKENIZER_DIR.iterdir():
        if source.is_file():
            shutil.copyfile(source, model_dir / source.name)
    (model_dir / "tokenizer.json").write_bytes((model_dir / "tokenizer.json").read_bytes() + b" ")

    sibling = model_dir / "tokenizer"
    sibling.mkdir()
    for source in _T5_TOKENIZER_DIR.iterdir():
        if source.is_file():
            shutil.copyfile(source, sibling / source.name)
    (sibling / "tokenizer_config.json").write_text('{"model_max_length": 512}')

    tokenizer = mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), MistralVariantType.Cow)
    assert len(tokenizer) == 32100
    assert Path(tokenizer.name_or_path).resolve() == sibling.resolve()

    loader = _loader(MistralEncoderDiffusersLoader)
    expected = sum(
        file.stat().st_size
        for file in (sibling / "tokenizer.json", sibling / "tokenizer_config.json", sibling / "special_tokens_map.json")
    )
    assert loader.get_size_fs(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == expected
    expected_host = max(
        expected + 130 * 2**20,
        calc_tokenizer_host_bytes_needed_by_fs(model_dir, runtime_overhead_bytes=130 * 2**20),
    )
    assert loader._get_host_bytes_needed(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == expected_host


@pytest.mark.parametrize(
    "sibling_config",
    [
        pytest.param(
            '{"fast_tokenizer_files": ["tokenizer.json", "tokenizer.5.10.4/tokenizer.json"]}',
            id="malformed-fast-file",
        ),
        pytest.param('{"fast_tokenizer_files":{"versions/tokenizer.5.10.4.json":true}}', id="object-fast-files"),
        pytest.param('{"tokenizer_file":"missing.json"}', id="missing-tokenizer-file"),
        pytest.param('{"metadata": ' + "9" * 5000 + "}", id="oversized-integer"),
        pytest.param('{"metadata": ' + "[" * 16000 + "0" + "]" * 16000 + "}", id="deeply-nested-json"),
    ],
)
def test_mistral_invalid_sibling_config_does_not_mask_valid_root_tokenizer(
    sibling_config: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tokenizers import Tokenizer, models

    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_dir = tmp_path / "mistral"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type": "t5"}')
    for source in _T5_TOKENIZER_DIR.iterdir():
        if source.is_file():
            shutil.copyfile(source, model_dir / source.name)
    sibling = model_dir / "tokenizer"
    nested = sibling / "tokenizer.5.10.4"
    nested.mkdir(parents=True)
    _file_of_size(nested / "tokenizer.json", 23)
    sibling_tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "sibling": 1}, unk_token="[UNK]"))
    sibling_tokenizer.save(str(sibling / "tokenizer.json"))
    (sibling / "tokenizer_config.json").write_text(sibling_config)
    monkeypatch.setattr(
        mistral_encoder, "_load_tokenizer_from_hf", MagicMock(side_effect=AssertionError("expected root tokenizer"))
    )

    tokenizer = mistral_encoder._load_tokenizer_for_model(model_dir, MagicMock(), MistralVariantType.Cow)
    assert len(tokenizer) == 32100
    assert Path(tokenizer.name_or_path).resolve() == model_dir.resolve()
    loader = _loader(MistralEncoderDiffusersLoader)
    expected_disk = sum(
        (model_dir / name).stat().st_size for name in ("tokenizer.json", "tokenizer_config.json", "config.json")
    )
    assert loader.get_size_fs(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == expected_disk
    assert loader._get_host_bytes_needed(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == (
        expected_disk + 130 * 2**20
    )


def test_mistral_refuses_required_root_with_malformed_fast_tokenizer_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", tmp_path / "tokenizer.json")
    (tmp_path / "tokenizer_config.json").write_text('{"fast_tokenizer_files":{"versions/tokenizer.5.10.4.json":true}}')
    parser = MagicMock(side_effect=AssertionError("Started a root tokenizer probe with malformed fast_tokenizer_files"))
    monkeypatch.setattr(mistral_encoder.AutoProcessor, "from_pretrained", parser)
    monkeypatch.setattr(mistral_encoder.AutoTokenizer, "from_pretrained", parser)
    with pytest.raises(ValueError, match="fast_tokenizer_files.*list of strings"):
        mistral_encoder._mistral_tokenizer_host_bytes_needed(tmp_path)
    with pytest.raises(ValueError, match="fast_tokenizer_files.*list of strings"):
        mistral_encoder._load_tokenizer_for_model(tmp_path, MagicMock(), MistralVariantType.Cow)
    parser.assert_not_called()


def test_mistral_missing_root_tokenizer_file_override_raises(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    shutil.copytree(_T5_TOKENIZER_DIR, tmp_path, dirs_exist_ok=True)
    (tmp_path / "tokenizer_config.json").write_text('{"tokenizer_file":"missing.json"}')
    with pytest.raises(ValueError, match="Cannot inspect tokenizer_file override 'missing.json'"):
        mistral_encoder._load_tokenizer_for_model(tmp_path, MagicMock(), MistralVariantType.Cow)


@pytest.mark.parametrize("corrupt_embedded", [False, True], ids=["no-tekken", "corrupt-tekken"])
@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_mistral_checkpoint_admits_hf_fallback_before_parser(
    corrupt_embedded: bool, fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Checkpoint_Config
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    checkpoint = tmp_path / "mistral.safetensors"
    payload = b"{ not valid Tekken JSON" if corrupt_embedded else b""
    state_dict = {"model.embed_tokens.weight": torch.ones(1)}
    if payload:
        state_dict["tekken_model"] = torch.tensor(list(payload), dtype=torch.uint8)
    save_file(state_dict, checkpoint)
    config = MistralEncoder_Checkpoint_Config.model_construct(
        path=str(checkpoint), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderCheckpointLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    # Keep the actual embedded parser and HF dispatch ladder, but use a real local tokenizer instead of the network.
    extract = MagicMock(wraps=mistral_encoder._extract_tekken_bytes)
    monkeypatch.setattr(mistral_encoder, "_extract_tekken_bytes", extract)
    local_parser = mistral_encoder.AutoTokenizer.from_pretrained
    hf_fallback_parser = MagicMock(
        side_effect=lambda *_args, **_kwargs: local_parser(_T5_TOKENIZER_DIR, local_files_only=True)
    )
    monkeypatch.setattr(mistral_encoder.AutoProcessor, "from_pretrained", hf_fallback_parser)

    expected_host_bytes = 108 * 2**20
    available = expected_host_bytes if fits else expected_host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    disk_bytes = len(payload)
    assert loader.get_size_fs(config, checkpoint, SubModelType.Tokenizer) == disk_bytes
    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        assert len(loader._ram_cache.put.call_args.kwargs["model"]) == 32100
        extract.assert_called_once_with(checkpoint)
        hf_fallback_parser.assert_called_once()
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        extract.assert_not_called()
        hf_fallback_parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("gzip_decoy", [False, True], ids=["metadata-only", "gzip-only-vocab"])
def test_mistral_diffusers_without_local_vocabulary_admits_hf_fallback_before_parser(
    gzip_decoy: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_dir = tmp_path / "mistral"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"architectures": ["MistralModel"], "model_type": "mistral"}')
    (model_dir / "chat_template.json").write_bytes(b"metadata-only")
    if gzip_decoy:
        (model_dir / "tokenizer.json.gz").write_bytes(gzip.compress(b"{}"))
    save_file({"model.embed_tokens.weight": torch.ones(1)}, model_dir / "model.safetensors")
    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(model_dir), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderDiffusersLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    hf_fallback_parser = MagicMock(return_value=object())
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", hf_fallback_parser)

    # The actual wrapper has no embedded or local tokenizer asset to select, so it falls through to
    # the HF parser. The parser is stubbed because this test covers admission, not network loading.
    fallback_tokenizer = mistral_encoder._load_tokenizer_for_model(model_dir, loader._logger, MistralVariantType.Cow)
    assert fallback_tokenizer is hf_fallback_parser.return_value
    hf_fallback_parser.assert_called_once()
    hf_fallback_parser.reset_mock()

    assert loader._get_host_bytes_needed(config, model_dir, SubModelType.Tokenizer) == 108 * 2**20

    def make_room(_size: int, *, host_bytes_needed: int = 0):
        return SimpleNamespace(ram_headroom_satisfied=host_bytes_needed == 0)

    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(side_effect=make_room),
        put=MagicMock(return_value=None),
    )

    with pytest.raises(torch.OutOfMemoryError, match="host memory"):
        loader._load_and_cache(config, SubModelType.Tokenizer)

    assert loader._ram_cache.make_room.call_args.kwargs["host_bytes_needed"] > 0
    hf_fallback_parser.assert_not_called()


def test_gemma_tokenizer_sizes_local_assets_not_model_file(tmp_path: Path):
    checkpoint = _file_of_size(tmp_path / "model.safetensors", 4096)
    (tmp_path / "config.json").write_text('{"architectures": ["Gemma2ForCausalLM"]}')
    (tmp_path / "tokenizer.json").write_bytes(b"tokenizer")
    (tmp_path / "tokenizer_config.json").write_bytes(b"config")
    loader = _loader(Gemma2EncoderLoader)

    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == (
        len(b"tokenizer") + len(b"config") + (tmp_path / "config.json").stat().st_size
    )
    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.TextEncoder) == checkpoint.stat().st_size


@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer2, SubModelType.Tokenizer3])
def test_t5_folder_tokenizer_sizes_its_local_assets(tmp_path: Path, submodel_type: SubModelType):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_bytes(b"tokenizer")
    (tokenizer_dir / "tokenizer_config.json").write_bytes(b"config")
    loader = _loader(T5EncoderCheckpointModel)
    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5")

    assert loader.get_size_fs(config, tmp_path, submodel_type) == len(b"tokenizer") + len(b"config")


@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer2, SubModelType.Tokenizer3])
def test_t5_folder_tokenizer_sizes_sentencepiece_vocab(tmp_path: Path, submodel_type: SubModelType):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "spiece.model").write_bytes(b"sentencepiece-vocab")
    loader = _loader(T5EncoderCheckpointModel)
    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5")

    assert loader.get_size_fs(config, tmp_path, submodel_type) == len(b"sentencepiece-vocab")


@pytest.mark.parametrize("loader_cls", [BnbQuantizedLlmInt8bCheckpointModel, T5EncoderCheckpointModel])
@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer2, SubModelType.Tokenizer3])
@pytest.mark.parametrize(
    ("vocab_filename", "vocab_payload"),
    [
        ("spiece.model", b"sentencepiece-vocab"),
        ("tokenizer.json", b"{}"),
        ("tokenizer.json.gz", b"compressed-tokenizer"),
    ],
)
def test_local_t5_vocab_host_estimate_adds_runtime_overhead(
    loader_cls: type, submodel_type: SubModelType, vocab_filename: str, vocab_payload: bytes, tmp_path: Path
):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    vocab_bytes = len(vocab_payload)
    (tokenizer_dir / vocab_filename).write_bytes(vocab_payload)
    loader = _loader(loader_cls)
    config = SimpleNamespace(path=str(tmp_path))

    assert loader.get_size_fs(config, tmp_path, submodel_type) == vocab_bytes
    expected_host_bytes = vocab_bytes + 130 * 2**20 if vocab_filename != "tokenizer.json.gz" else 0
    assert loader._get_host_bytes_needed(config, tmp_path, submodel_type) == expected_host_bytes


@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer2, SubModelType.Tokenizer3])
@pytest.mark.parametrize("inline", [False, True], ids=["standalone", "inline"])
def test_sdnq_t5_sentencepiece_host_estimate_resolves_both_layouts(
    tmp_path: Path, submodel_type: SubModelType, inline: bool
):
    text_encoder_dir = tmp_path / "text_encoder_2"
    text_encoder_dir.mkdir()
    (text_encoder_dir / "config.json").write_text("{}")
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    vocab_bytes = len(b"sentencepiece-vocab")
    (tokenizer_dir / "spiece.model").write_bytes(b"sentencepiece-vocab")
    model_path = text_encoder_dir if inline else tmp_path
    config = T5Encoder_SDNQ_Config.model_construct(path=str(model_path), name="t5")
    loader = _loader(T5EncoderSDNQLoader)

    assert loader.get_size_fs(config, model_path, submodel_type) == vocab_bytes
    assert loader._get_host_bytes_needed(config, model_path, submodel_type) == vocab_bytes + 130 * 2**20


@pytest.mark.parametrize("native_override", [False, True], ids=["canonical", "native-override"])
def test_flux_sdnq_t5_sentencepiece_estimates_use_resolved_submodel_path(tmp_path: Path, native_override: bool):
    from invokeai.backend.model_manager.load.model_loaders.flux import FluxSDNQDiffusersModel

    selected = tmp_path / "custom_t5_tokenizer"
    selected.mkdir()
    vocab = selected / ("custom.model" if native_override else "spiece.model")
    vocab.write_bytes(b"selected-vocab")
    expected_disk = vocab.stat().st_size
    if native_override:
        metadata = selected / "tokenizer_config.json"
        metadata.write_text(json.dumps({"tokenizer_class": "T5Tokenizer", "vocab_file": vocab.name}))
        expected_disk += metadata.stat().st_size
    decoy = tmp_path / SubModelType.Tokenizer2.value
    decoy.mkdir()
    (decoy / "spiece.model").write_bytes(b"wrong tokenizer" * 100)
    config = SimpleNamespace(
        path=str(tmp_path),
        submodels={SubModelType.Tokenizer2: SimpleNamespace(path_or_prefix=selected.name)},
        repo_variant=None,
    )
    loader = _loader(FluxSDNQDiffusersModel)

    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer2) == expected_disk
    assert loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer2) == expected_disk + 130 * 2**20


@pytest.mark.parametrize(
    "loader_cls",
    [
        BnbQuantizedLlmInt8bCheckpointModel,
        T5EncoderCheckpointModel,
        T5EncoderSDNQLoader,
        FluxSDNQDiffusersModel,
    ],
)
def test_local_t5_host_estimate_is_zero_without_vocabulary(loader_cls: type, tmp_path: Path):
    model_path = tmp_path
    if loader_cls is T5EncoderSDNQLoader:
        (tmp_path / "text_encoder_2").mkdir()
        (tmp_path / "text_encoder_2" / "config.json").write_text("{}")
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer_config.json").write_text("{}")
    loader = _loader(loader_cls)
    config = SimpleNamespace(path=str(model_path))

    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer2) == 0
    (tokenizer_dir / "tokenizer_config.json").unlink()
    tokenizer_dir.rmdir()
    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer2) == 0


@pytest.mark.parametrize("available_bytes", [130 * 2**20 + len(b"vocab"), 130 * 2**20 + len(b"vocab") - 1])
def test_local_t5_tokenizer_host_admission_refuses_before_parser_below_exact_fit(
    available_bytes: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_T5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux as flux_loaders

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "spiece.model").write_bytes(b"vocab")
    expected_host_bytes = 130 * 2**20 + len(b"vocab")
    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parser = MagicMock(return_value=object())
    monkeypatch.setattr(flux_loaders.T5Tokenizer, "from_pretrained", parser)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available_bytes
            )
        ),
        put=MagicMock(return_value=None),
    )

    if available_bytes == expected_host_bytes:
        loader._load_and_cache(config, SubModelType.Tokenizer2)
        parser.assert_called_once()
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer2)
        parser.assert_not_called()

    assert loader._ram_cache.make_room.call_args.args == (len(b"vocab"),)
    assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": expected_host_bytes}


@pytest.mark.parametrize(
    "versioned_filename",
    ["tokenizer.5.10.4.json", "custom-tokenizer.5.10.4.json"],
    ids=["tokenizer-prefix", "custom-prefix"],
)
@pytest.mark.parametrize("include_canonical", [False, True], ids=["versioned-only", "canonical-decoy"])
@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_local_t5_versioned_tokenizer_host_admission_uses_selected_file(
    versioned_filename: str, include_canonical: bool, fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_T5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux as flux_loaders

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    canonical_tokenizer = tokenizer_dir / "tokenizer.json"
    selected_tokenizer = tokenizer_dir / versioned_filename
    if include_canonical:
        canonical_tokenizer.write_bytes((_T5_TOKENIZER_DIR / "tokenizer.json").read_bytes())
    selected_tokenizer.write_bytes((_T5_TOKENIZER_DIR / "tokenizer.json").read_bytes() + b"\n")
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    tokenizer_config.write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.json", versioned_filename]}))
    expected_disk_bytes = selected_tokenizer.stat().st_size + tokenizer_config.stat().st_size
    expected_host_bytes = selected_tokenizer.stat().st_size + tokenizer_config.stat().st_size + 130 * 2**20
    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_from_pretrained = flux_loaders.T5Tokenizer.from_pretrained
    parser_calls: list[Path] = []
    parsed_tokenizers: list[object] = []

    def tracking_from_pretrained(path: str | Path, **kwargs: object) -> object:
        parser_calls.append(Path(path))
        tokenizer = real_from_pretrained(path, **kwargs)
        parsed_tokenizers.append(tokenizer)
        return tokenizer

    monkeypatch.setattr(flux_loaders.T5Tokenizer, "from_pretrained", tracking_from_pretrained)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (expected_host_bytes if fits else expected_host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer2) == expected_disk_bytes
    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer2)
        assert parser_calls == [tokenizer_dir]
        assert len(parsed_tokenizers) == 1
        assert len(parsed_tokenizers[0]) == 32100
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer2)
        assert parser_calls == []

    assert loader._ram_cache.make_room.call_args.args == (expected_disk_bytes,)
    assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": expected_host_bytes}


@pytest.mark.parametrize("shape", ["object", "string", "mixed-list", "null"])
@pytest.mark.parametrize("operation", ["disk", "host", "construction"])
def test_local_t5_refuses_malformed_fast_tokenizer_files_before_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str, operation: str
):
    from transformers import T5Tokenizer

    folder = tmp_path / "tokenizer_2"
    versions = folder / "versions"
    versions.mkdir(parents=True)
    selected = versions / "tokenizer.5.10.4.json"
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", selected)
    filename = selected.relative_to(folder).as_posix()
    value = {"object": {filename: True}, "string": filename, "mixed-list": [filename, None], "null": None}[shape]
    (folder / "tokenizer_config.json").write_text(json.dumps({"fast_tokenizer_files": value}))

    real_stat = Path.stat

    def checked_stat(path, *args, **kwargs):
        if path == selected:
            pytest.fail("Inspected a versioned asset before validating fast_tokenizer_files")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", checked_stat)
    parser = MagicMock(side_effect=AssertionError("Started T5 parsing with malformed fast_tokenizer_files"))
    monkeypatch.setattr(T5Tokenizer, "from_pretrained", parser)
    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    with pytest.raises(ValueError, match="fast_tokenizer_files.*list of strings"):
        if operation == "disk":
            loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer2)
        elif operation == "host":
            loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer2)
        else:
            loader._load_model(config, SubModelType.Tokenizer2)
    parser.assert_not_called()


@pytest.mark.parametrize("family", ["text-llm", "gemma2"])
@pytest.mark.parametrize("explicit_override", [False, True], ids=["versioned", "explicit-override"])
@pytest.mark.parametrize("legacy_tokens", [False, True], ids=["decoder", "legacy"])
def test_versioned_tokenizer_disk_size_matches_loaded_vocabulary(
    family: str, explicit_override: bool, legacy_tokens: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import builtins

    from transformers import GemmaTokenizer

    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_Gemma2Encoder_Config
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_config = tmp_path / "config.json"
    model_config.write_text('{"model_type": "gemma2"}')
    canonical = tmp_path / "tokenizer.json"
    base = GemmaTokenizer()
    base.backend_tokenizer.save(str(canonical))
    nested = tmp_path / "versions" / "tokenizer.5.10.4.json"
    nested.parent.mkdir()
    tokens = base.get_vocab() | {"<from-versioned>": len(base)}
    GemmaTokenizer(vocab=tokens).backend_tokenizer.save(str(nested))
    relative = nested.relative_to(tmp_path).as_posix()
    metadata = {"tokenizer_class": "GemmaTokenizer", "fast_tokenizer_files": [canonical.name]}
    if explicit_override:
        metadata["tokenizer_file"] = relative
    else:
        metadata["fast_tokenizer_files"].append(relative)
    if not legacy_tokens:
        metadata["added_tokens_decoder"] = {}
    config_file = tmp_path / "tokenizer_config.json"
    config_file.write_text(json.dumps(metadata))

    config_cls, loader_cls = (
        (TextLLM_Diffusers_Config, TextLLMModelLoader)
        if family == "text-llm"
        else (Gemma2Encoder_Gemma2Encoder_Config, Gemma2EncoderLoader)
    )
    config = config_cls.model_construct(path=str(tmp_path), name=family, key=family)
    loader = _loader(loader_cls)
    opened = []
    real_open = builtins.open

    def record_vocab_reads(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file) in {canonical, nested}:
            opened.append(Path(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", record_vocab_reads)
    tokenizer = loader._load_model(config, SubModelType.Tokenizer)
    assert tokenizer.convert_tokens_to_ids("<from-versioned>") == len(base)
    reads_canonical = explicit_override and legacy_tokens
    assert (canonical in opened) is reads_canonical
    expected = config_file.stat().st_size + nested.stat().st_size + model_config.stat().st_size
    if reads_canonical:
        expected += canonical.stat().st_size
    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer) == expected
    assert loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer) == expected + 130 * 2**20


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("shared_metadata", [True, False], ids=["shared-config", "oversized-model-config"])
def test_gemma2_model_config_is_admitted_once(
    fits: bool, shared_metadata: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoTokenizer, GemmaTokenizer

    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_Gemma2Encoder_Config

    model_config = tmp_path / "config.json"
    tokenizer_config = tmp_path / "tokenizer_config.json"
    selected = tmp_path / "tokenizer.5.10.4.json"
    GemmaTokenizer().backend_tokenizer.save(str(selected))
    metadata = {"tokenizer_class": "GemmaTokenizer", "fast_tokenizer_files": [selected.name]}
    if shared_metadata:
        model_config.write_text(json.dumps({"model_type": "gemma2", **metadata}))
        _symlink_or_skip(tokenizer_config, model_config)
        disk_bytes = selected.stat().st_size + model_config.stat().st_size
    else:
        model_config.write_text('{"model_type": "gemma2"}' + " " * 2**20)
        tokenizer_config.write_text(json.dumps(metadata))
        disk_bytes = selected.stat().st_size + model_config.stat().st_size + tokenizer_config.stat().st_size
    host_bytes = disk_bytes + 130 * 2**20
    config = Gemma2Encoder_Gemma2Encoder_Config.model_construct(path=str(tmp_path), name="gemma2", key="gemma2")
    loader = _loader(Gemma2EncoderLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parser = MagicMock(wraps=AutoTokenizer.from_pretrained)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", parser)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (host_bytes if fits else host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )
    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer) == disk_bytes
    assert loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer) == host_bytes
    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_called_once()
        assert isinstance(loader._ram_cache.put.call_args.kwargs["model"], GemmaTokenizer)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()
    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=host_bytes)


@pytest.mark.parametrize("family", ["text-llm", "gemma2", "t5"])
@pytest.mark.parametrize("legacy_tokens", [False, True], ids=["decoder", "legacy-sidecars"])
def test_versioned_tokenizer_disk_size_counts_parsed_metadata(
    family: str, legacy_tokens: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    import builtins

    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_Gemma2Encoder_Config
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    config_cls, loader_cls, submodel = {
        "text-llm": (TextLLM_Diffusers_Config, TextLLMModelLoader, SubModelType.Tokenizer),
        "gemma2": (Gemma2Encoder_Gemma2Encoder_Config, Gemma2EncoderLoader, SubModelType.Tokenizer),
        "t5": (T5Encoder_T5Encoder_Config, T5EncoderCheckpointModel, SubModelType.Tokenizer2),
    }[family]
    folder = tmp_path / "tokenizer_2" if family == "t5" else tmp_path
    selected, config_path = _write_nested_t5_tokenizer(folder)
    metadata = json.loads(config_path.read_text())
    if legacy_tokens:
        metadata.pop("added_tokens_decoder", None)
    else:
        metadata["added_tokens_decoder"] = {}
    config_path.write_text(json.dumps(metadata))
    # The versioned vocabulary supplies legacy added tokens, too.
    (folder / "tokenizer.json").write_text("canonical decoy")
    (folder / "chat_template.json").write_text('{"chat_template":"processor-only"}')
    default = folder / "chat_template.jinja"
    default.write_text("{{ messages }}")
    named = folder / "additional_chat_templates" / "named.jinja"
    named.parent.mkdir()
    named.write_text("{{ messages | length }}")
    sidecars = {folder / "special_tokens_map.json", folder / "added_tokens.json"}
    (folder / "added_tokens.json").write_text("{}")
    observed: set[Path] = set()
    real_open = builtins.open

    def observe_sidecars(file, *args, **kwargs):
        if isinstance(file, (str, Path)) and Path(file) in sidecars:
            observed.add(Path(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", observe_sidecars)
    loader = _loader(loader_cls)
    config = config_cls.model_construct(path=str(tmp_path), name=family, key=family)
    tokenizer = loader._load_model(config, submodel)
    assert len(tokenizer) == 32100
    assert tokenizer.chat_template == {"default": default.read_text(), "named": named.read_text()}
    assert observed == (sidecars if legacy_tokens else set())
    expected = sum(file.stat().st_size for file in (selected, config_path, default, named, *observed))
    assert loader._get_host_bytes_needed(config, tmp_path, submodel) == expected + 130 * 2**20
    assert loader.get_size_fs(config, tmp_path, submodel) == expected


@pytest.mark.parametrize(
    ("loader_family", "layout", "oversized"),
    [
        ("text-llm", "traversal", False),
        ("gemma2", "absolute", False),
        ("text-llm", "escaping-link", True),
        ("gemma2", "traversal", True),
        ("text-llm", "nested", False),
        ("gemma2", "snapshot", True),
    ],
)
def test_fast_tokenizer_selection_without_host_admission(
    loader_family: str, layout: str, oversized: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from transformers import AutoTokenizer

    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_Gemma2Encoder_Config
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    repo = tmp_path / "repo"
    model_path = repo / "snapshots" / "revision"
    selected, config_path = _write_nested_t5_tokenizer(model_path, oversized=oversized)
    filename = selected.relative_to(model_path).as_posix()
    if layout != "nested":
        target = (repo / "blobs" if layout == "snapshot" else model_path.parent) / selected.name
        target.parent.mkdir(exist_ok=True)
        selected.rename(target)
        if layout in {"snapshot", "escaping-link"}:
            _symlink_or_skip(selected, target)
        else:
            filename = str(target) if layout == "absolute" else f"../{target.name}"
    metadata = json.loads(config_path.read_text())
    metadata["fast_tokenizer_files"] = [filename]
    config_path.write_text(json.dumps(metadata))

    config_cls, loader_cls = (
        (TextLLM_Diffusers_Config, TextLLMModelLoader)
        if loader_family == "text-llm"
        else (Gemma2Encoder_Gemma2Encoder_Config, Gemma2EncoderLoader)
    )
    model_config = config_cls.model_construct(path=str(model_path), name=loader_family, key=loader_family)
    loader = _loader(loader_cls)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: False,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(),
    )

    if layout in {"nested", "snapshot"}:
        loader._load_and_cache(model_config, SubModelType.Tokenizer)
        assert len(loader._ram_cache.put.call_args.kwargs["model"]) == 32100
    else:
        real_open = Path.open

        def checked_open(path, *args, **kwargs):
            if path.resolve() == target:
                pytest.fail("Opened the external fast tokenizer file")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", checked_open)
        parser = MagicMock(side_effect=AssertionError("Parser reached with an unsafe fast tokenizer file"))
        monkeypatch.setattr(AutoTokenizer, "from_pretrained", parser)
        with pytest.raises(ValueError, match=r"tokenizer\.5\.10\.4\.json"):
            loader._load_and_cache(model_config, SubModelType.Tokenizer)
        with pytest.raises(ValueError, match="fast tokenizer file"):
            loader._load_model(model_config, SubModelType.Tokenizer)
        parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()


@pytest.mark.parametrize("oversized", [False, True], ids=["bounded", "oversized"])
def test_text_llm_rejects_malformed_fast_file_list_during_construction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, oversized: bool
):
    from transformers import AutoTokenizer

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    versions = tmp_path / "versions"
    versions.mkdir()
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", versions / "tokenizer.5.10.4.json")
    metadata = json.dumps(
        {"tokenizer_class": "T5Tokenizer", "fast_tokenizer_files": {"versions/tokenizer.5.10.4.json": True}}
    )
    (tmp_path / "tokenizer_config.json").write_text(metadata.ljust(2**20 + 1) if oversized else metadata)
    parser = MagicMock(side_effect=AssertionError("Started parser with malformed fast_tokenizer_files"))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", parser)

    config = TextLLM_Diffusers_Config.model_construct(path=str(tmp_path), name="text-llm", key="text-llm")
    with pytest.raises(ValueError, match="fast_tokenizer_files.*list of strings"):
        _loader(TextLLMModelLoader)._load_model(config, SubModelType.Tokenizer)
    parser.assert_not_called()


def test_local_t5_future_versioned_tokenizer_without_canonical_vocab_is_zero(tmp_path: Path):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.5.10.5.json").write_bytes(b"future tokenizer")
    (tokenizer_dir / "tokenizer_config.json").write_text(
        json.dumps({"fast_tokenizer_files": ["tokenizer.5.10.5.json"]})
    )
    loader = _loader(T5EncoderCheckpointModel)

    assert loader._get_host_bytes_needed(SimpleNamespace(path=str(tmp_path)), tmp_path, SubModelType.Tokenizer2) == 0


def test_local_t5_malformed_tokenizer_config_refuses_before_parser(tmp_path: Path):
    from transformers import T5Tokenizer

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", tokenizer_dir / "tokenizer.json")
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    tokenizer_config.write_bytes(b"{")
    # The actual parser also rejects malformed metadata; do not admit unknown native paths.
    with pytest.raises(json.JSONDecodeError):
        T5Tokenizer.from_pretrained(tokenizer_dir, local_files_only=True)

    loader = _loader(T5EncoderCheckpointModel)
    with pytest.raises(ValueError, match="malformed tokenizer_config.json"):
        loader._get_host_bytes_needed(SimpleNamespace(path=str(tmp_path)), tmp_path, SubModelType.Tokenizer2)


def test_local_t5_missing_selected_versioned_file_keeps_direct_estimate(tmp_path: Path):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    root_tokenizer = tokenizer_dir / "tokenizer.json"
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    root_tokenizer.write_bytes(b"canonical")
    (tokenizer_dir / "tokenizer.5.9.0.json").write_bytes(b"unrelated" * 100)
    tokenizer_config.write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.5.10.4.json"]}))
    expected = root_tokenizer.stat().st_size + tokenizer_config.stat().st_size + 130 * 2**20
    loader = _loader(T5EncoderCheckpointModel)

    assert (
        loader._get_host_bytes_needed(SimpleNamespace(path=str(tmp_path)), tmp_path, SubModelType.Tokenizer2)
        == expected
    )


def test_local_t5_dangling_selected_versioned_file_keeps_direct_estimate(tmp_path: Path):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    root_tokenizer = _file_of_size(tokenizer_dir / "tokenizer.json", 9)
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    tokenizer_config.write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.json", "tokenizer.5.10.4.json"]}))
    _symlink_or_skip(tokenizer_dir / "tokenizer.5.10.4.json", Path("missing.json"))
    expected = root_tokenizer.stat().st_size + tokenizer_config.stat().st_size + 130 * 2**20

    assert (
        _loader(T5EncoderCheckpointModel)._get_host_bytes_needed(
            SimpleNamespace(path=str(tmp_path)), tmp_path, SubModelType.Tokenizer2
        )
        == expected
    )


@pytest.mark.parametrize(
    "rejected_filename", ["tokenizer.5.10.4.json", "custom-tokenizer.5.10.4.json", "tokenizer_config.json"]
)
@pytest.mark.parametrize(
    ("t5", "host_admission"),
    [(True, True), (True, False), (False, True)],
    ids=["t5-host-admission", "t5-no-host-admission", "text-llm-host-admission"],
)
def test_linked_tokenizer_files_outside_selection_policy_refuse_before_cache_or_parser(
    t5: bool, host_admission: bool, rejected_filename: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders import flux, text_llm

    model_path = tmp_path / "model"
    if t5:
        tokenizer_dir = model_path / "tokenizer_2"
        config_cls = T5Encoder_T5Encoder_Config
        loader = _loader(T5EncoderCheckpointModel)
        submodel_type = SubModelType.Tokenizer2
        parser_cls = flux.T5Tokenizer
    else:
        tokenizer_dir = model_path
        config_cls = TextLLM_Diffusers_Config
        loader = _loader(text_llm.TextLLMModelLoader)
        submodel_type = SubModelType.Tokenizer
        parser_cls = text_llm.AutoTokenizer
    tokenizer_dir.mkdir(parents=True)
    (tokenizer_dir / "tokenizer.json").write_bytes((_T5_TOKENIZER_DIR / "tokenizer.json").read_bytes())
    shared = tmp_path / "shared"
    shared.mkdir()
    if rejected_filename == "tokenizer_config.json":
        _symlink_or_skip(tokenizer_dir / rejected_filename, shared, target_is_directory=True)
    else:
        external_vocab = shared / "tokenizer.json"
        shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", external_vocab)
        _symlink_or_skip(tokenizer_dir / rejected_filename, external_vocab)
        (tokenizer_dir / "tokenizer_config.json").write_text(
            json.dumps({"fast_tokenizer_files": ["tokenizer.json", rejected_filename]})
        )

    config = config_cls.model_construct(path=str(model_path), name="tokenizer", key="tokenizer")
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parser = MagicMock()
    monkeypatch.setattr(parser_cls, "from_pretrained", parser)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: host_admission,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(),
    )

    with pytest.raises(ValueError) as exc_info:
        loader._load_and_cache(config, submodel_type)

    assert rejected_filename in str(exc_info.value)
    if not host_admission and rejected_filename == "tokenizer_config.json":
        loader._ram_cache.make_room.assert_called_once()
    else:
        loader._ram_cache.make_room.assert_not_called()
    parser.assert_not_called()
    loader._ram_cache.put.assert_not_called()


@pytest.mark.parametrize("linked", [False, True], ids=["direct-config", "linked-config"])
@pytest.mark.parametrize("host_admission", [True, False], ids=["host-admission", "no-host-admission"])
def test_local_t5_oversized_tokenizer_config_refuses_before_load(
    linked: bool, host_admission: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_T5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux as flux_loaders

    tokenizer_dir = tmp_path / "tokenizer_2"
    _write_nested_t5_tokenizer(
        tokenizer_dir, config_target=tmp_path / "shared_config.json" if linked else None, oversized=True
    )
    monkeypatch.setattr(flux_loaders.json, "loads", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()))
    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parser = MagicMock()
    monkeypatch.setattr(flux_loaders.T5Tokenizer, "from_pretrained", parser)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: host_admission,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(),
    )

    with pytest.raises(ValueError, match=r"tokenizer_config\.json.*inspection limit"):
        loader._load_and_cache(config, SubModelType.Tokenizer2)

    assert loader._ram_cache.make_room.call_count == (0 if host_admission else 1)
    parser.assert_not_called()
    loader._ram_cache.put.assert_not_called()


def test_local_t5_tokenizer_file_override_is_admitted_and_loaded(tmp_path: Path):
    from transformers import T5Tokenizer

    from invokeai.backend.model_manager.load.model_util import (
        calc_tokenizer_host_bytes_needed_by_fs,
        validate_local_t5_tokenizer_vocabulary,
    )

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    override = tokenizer_dir / "bundled-tokenizer.json"
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", override)
    config = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    config["tokenizer_file"] = str(override)
    config["added_tokens_decoder"] = {}
    (tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(config))

    expected = override.stat().st_size + (tokenizer_dir / "tokenizer_config.json").stat().st_size
    loader = _loader(T5EncoderCheckpointModel)
    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer2) == expected
    assert (
        calc_tokenizer_host_bytes_needed_by_fs(
            tokenizer_dir,
            runtime_overhead_bytes=0,
            vocabulary_names=("tokenizer.json", "spiece.model"),
            require_inspectable_files=True,
            allow_tokenizer_file_override=True,
        )
        == expected
    )
    validate_local_t5_tokenizer_vocabulary(tokenizer_dir, allow_tokenizer_file_override=True)
    tokenizer = T5Tokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    assert len(tokenizer) == 32100


def test_local_t5_tokenizer_file_override_rejects_traversal_before_load(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_util import validate_local_t5_tokenizer_vocabulary

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    config = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    config["tokenizer_file"] = "../outside-tokenizer.json"
    (tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(config))

    with pytest.raises(ValueError, match="tokenizer_file override"):
        validate_local_t5_tokenizer_vocabulary(tokenizer_dir, allow_tokenizer_file_override=True)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_local_t5_tokenizer_override_loads_and_admits_the_selected_files(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_T5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux as flux_loaders

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    config = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    config["tokenizer_file"] = "override.json"
    config.pop("added_tokens_decoder", None)
    config_path = tokenizer_dir / "tokenizer_config.json"
    config_path.write_text(json.dumps(config))

    canonical = json.loads((_T5_TOKENIZER_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    (tokenizer_dir / "tokenizer.json").write_text(json.dumps(canonical))
    override = json.loads((_T5_TOKENIZER_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    override["model"]["vocab"].append(["<model_override>", 0.0])
    override_path = tokenizer_dir / "override.json"
    override_path.write_text(json.dumps(override))
    cwd_decoy = json.loads((_T5_TOKENIZER_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    cwd_decoy["model"]["vocab"].extend([["<cwd_decoy>", 0.0], ["<cwd_decoy_2>", 0.0]])
    (tmp_path / "override.json").write_text(json.dumps(cwd_decoy))

    expected_disk_bytes = sum(
        path.stat().st_size for path in (config_path, tokenizer_dir / "tokenizer.json", override_path)
    )
    expected_host_bytes = expected_disk_bytes + 130 * 2**20
    available_bytes = expected_host_bytes if fits else expected_host_bytes - 1
    monkeypatch.chdir(tmp_path)

    config_model = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parsed: list[object] = []
    from_pretrained = flux_loaders.T5Tokenizer.from_pretrained

    def parse(path: str | Path, **kwargs: object):
        tokenizer = from_pretrained(path, **kwargs)
        parsed.append(tokenizer)
        return tokenizer

    monkeypatch.setattr(flux_loaders.T5Tokenizer, "from_pretrained", parse)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available_bytes
            )
        ),
        put=MagicMock(return_value=None),
    )

    assert loader.get_size_fs(config_model, tmp_path, SubModelType.Tokenizer2) == expected_disk_bytes
    if fits:
        loader._load_and_cache(config_model, SubModelType.Tokenizer2)
        assert len(parsed) == 1
        tokenizer = parsed[0]
        assert tokenizer.convert_tokens_to_ids("<model_override>") != tokenizer.unk_token_id
        assert tokenizer.convert_tokens_to_ids("<cwd_decoy>") == tokenizer.unk_token_id
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config_model, SubModelType.Tokenizer2)
        assert parsed == []

    assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": expected_host_bytes}


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_local_t5_override_admission_counts_extensionless_snapshot_blob(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_T5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux as flux_loaders

    repo = tmp_path / "hf-repo"
    tokenizer_dir = repo / "snapshots" / "revision" / "tokenizer_2"
    blobs = repo / "blobs"
    blobs.mkdir(parents=True)
    tokenizer_dir.mkdir(parents=True)
    config = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    config["tokenizer_file"] = "override.json"
    config["fast_tokenizer_files"] = ["tokenizer.json"]
    config.pop("added_tokens_decoder", None)
    config_path = tokenizer_dir / "tokenizer_config.json"
    config_path.write_text(json.dumps(config))
    canonical_blob = blobs / "8e2b9d7f"
    canonical_blob.write_text('{"added_tokens": []}', encoding="utf-8")
    _symlink_or_skip(tokenizer_dir / "tokenizer.json", Path("../../../blobs/8e2b9d7f"))
    override = tokenizer_dir / "override.json"
    override_blob = blobs / "ab51b216"
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", override_blob)
    _symlink_or_skip(override, Path("../../../blobs") / override_blob.name)
    expected_disk_bytes = config_path.stat().st_size + canonical_blob.stat().st_size + override.stat().st_size
    expected_host_bytes = expected_disk_bytes + 130 * 2**20
    headroom = expected_host_bytes if fits else expected_host_bytes - 1
    model_path = tokenizer_dir.parent
    model_config = T5Encoder_T5Encoder_Config.model_construct(path=str(model_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda config: Path(config.path)
    real_from_pretrained = flux_loaders.T5Tokenizer.from_pretrained
    parsed: list[object] = []

    def parse(path: str | Path, **kwargs: object) -> object:
        tokenizer = real_from_pretrained(path, **kwargs)
        parsed.append(tokenizer)
        return tokenizer

    monkeypatch.setattr(flux_loaders.T5Tokenizer, "from_pretrained", parse)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= headroom
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(model_config, SubModelType.Tokenizer2)
        assert len(parsed) == 1
        assert len(parsed[0]) == 32100
        assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": expected_host_bytes}
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(model_config, SubModelType.Tokenizer2)
        assert parsed == []
        loader._ram_cache.put.assert_not_called()
    assert loader.get_size_fs(model_config, model_path, SubModelType.Tokenizer2) == expected_disk_bytes


def test_disk_estimate_counts_override_of_canonical_snapshot_link_once(tmp_path: Path):
    snapshot = tmp_path / "snapshots" / "revision"
    snapshot.mkdir(parents=True)
    blobs = tmp_path / "blobs"
    blobs.mkdir()
    blob = _file_of_size(blobs / "abc123", 19)
    _symlink_or_skip(snapshot / "tokenizer.json", Path("../../blobs") / blob.name)
    config = snapshot / "tokenizer_config.json"
    config.write_text('{"tokenizer_file":"tokenizer.json"}')
    assert calc_tokenizer_size_by_fs(snapshot, allow_tokenizer_file_override=True) == (
        config.stat().st_size + blob.stat().st_size
    )


def test_local_t5_override_counts_transformers_selected_json_with_trailing_suffix(tmp_path: Path):
    from transformers.tokenization_utils_base import get_fast_tokenizer_file

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    selected = tokenizer_dir / "tokenizer.5.10.4.json.data"
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", selected)
    override = tokenizer_dir / "override.json"
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", override)
    config = tokenizer_dir / "tokenizer_config.json"
    config.write_text(json.dumps({"fast_tokenizer_files": [selected.name], "tokenizer_file": override.name}))
    assert get_fast_tokenizer_file([selected.name]) == selected.name

    expected = sum(path.stat().st_size for path in (selected, override, config))
    assert (
        calc_tokenizer_host_bytes_needed_by_fs(
            tokenizer_dir,
            runtime_overhead_bytes=0,
            vocabulary_names=("tokenizer.json", "spiece.model"),
            require_inspectable_files=True,
            allow_tokenizer_file_override=True,
        )
        == expected
    )


@pytest.mark.parametrize("loader_cls", [BnbQuantizedLlmInt8bCheckpointModel])
@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer2, SubModelType.Tokenizer3])
def test_bnb_t5_tokenizer_sizes_its_local_assets(loader_cls: type, submodel_type: SubModelType, tmp_path: Path):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_bytes(b"tokenizer")
    loader = _loader(loader_cls)
    config = T5Encoder_BnBLLMint8_Config.model_construct(path=str(tmp_path), name="t5")

    assert loader.get_size_fs(config, tmp_path, submodel_type) == len(b"tokenizer")


@pytest.mark.parametrize("loader_cls", [T5EncoderSingleFileLoader, T5EncoderGGUFModel])
@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer2, SubModelType.Tokenizer3])
def test_bundled_t5_tokenizer_sizes_its_assets(
    loader_cls: type, submodel_type: SubModelType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _fake_t5_tokenizer_cache(monkeypatch, warm=False)
    loader = _loader(loader_cls)
    size = calc_tokenizer_size_by_fs(_T5_TOKENIZER_DIR)
    checkpoint = _file_of_size(tmp_path / "t5.safetensors", 4096)

    assert size > 0
    assert size > checkpoint.stat().st_size
    assert loader.get_size_fs(SimpleNamespace(path=str(checkpoint)), checkpoint, submodel_type) == size


@pytest.mark.parametrize("loader_cls", [T5EncoderSingleFileLoader, T5EncoderGGUFModel])
@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer2, SubModelType.Tokenizer3])
@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_bundled_t5_tokenizer_admission_estimate_tracks_process_cache(
    loader_cls: type, submodel_type: SubModelType, warm: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    _fake_t5_tokenizer_cache(monkeypatch, warm=warm)
    checkpoint = _file_of_size(tmp_path / "t5.safetensors", 4096)
    loader = _loader(loader_cls)
    config = SimpleNamespace(path=str(checkpoint))
    disk_size = calc_tokenizer_size_by_fs(_T5_TOKENIZER_DIR)

    assert loader.get_size_fs(config, checkpoint, submodel_type) == (0 if warm else disk_size)
    assert loader._get_host_bytes_needed(config, checkpoint, submodel_type) == (0 if warm else disk_size + 130 * 2**20)
    assert loader._get_host_bytes_needed(config, checkpoint, SubModelType.TextEncoder2) is None


@pytest.mark.parametrize("loader_cls", [T5EncoderSingleFileLoader, T5EncoderGGUFModel])
def test_bundled_t5_tokenizer_cold_host_peak_is_admitted_before_loading(
    loader_cls: type, monkeypatch: pytest.MonkeyPatch
):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_Checkpoint_Config, T5Encoder_GGUF_Config

    _fake_t5_tokenizer_cache(monkeypatch, warm=False)
    checkpoint = Path("t5.safetensors")
    config_class = T5Encoder_GGUF_Config if loader_cls is T5EncoderGGUFModel else T5Encoder_Checkpoint_Config
    config = config_class.model_construct(path=str(checkpoint), name="t5", key="t5")
    loader = _loader(loader_cls)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._load_model = MagicMock(return_value=object())
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=IndexError),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= 64 * 2**20
            )
        ),
    )

    with pytest.raises(torch.OutOfMemoryError, match="host memory"):
        loader._load_and_cache(config, SubModelType.Tokenizer2)

    assert loader._ram_cache.make_room.call_args.kwargs["host_bytes_needed"] > 64 * 2**20
    loader._load_model.assert_not_called()


def test_bundled_t5_tokenizer_size_reaches_ram_admission(monkeypatch: pytest.MonkeyPatch):
    size = calc_tokenizer_size_by_fs(_T5_TOKENIZER_DIR)
    monkeypatch.setattr(model_cache_module, "_host_memory_available", lambda: size)
    monkeypatch.setattr(model_cache_module, "device_is_integrated_cuda", lambda _device: True)
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        execution_device="cpu",
        storage_device="cpu",
        logger=logging.getLogger("test-t5-tokenizer-size-admission"),
        shared_cpu_weights=SharedCpuWeightsStore(),
    )
    cache._execution_device = torch.device("cuda")
    monkeypatch.setattr(cache, "_release_allocator_blocks_for_reserve", lambda *_args, **_kwargs: False)
    try:
        assert cache.make_room(size).ram_headroom_satisfied
        assert not cache.make_room(size + 1).ram_headroom_satisfied
    finally:
        cache.shutdown()


@pytest.mark.parametrize("submodel_type", [SubModelType.Tokenizer2, SubModelType.Tokenizer3])
@pytest.mark.parametrize("inline", [False, True], ids=["standalone", "inline"])
@pytest.mark.parametrize("versioned", [False, True], ids=["direct", "versioned"])
def test_sdnq_t5_tokenizer_sizes_sibling_assets(
    tmp_path: Path, submodel_type: SubModelType, inline: bool, versioned: bool
):
    text_encoder_dir = tmp_path / "text_encoder_2"
    text_encoder_dir.mkdir()
    (text_encoder_dir / "config.json").write_text("{}")
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    canonical = tokenizer_dir / "tokenizer.json"
    canonical.write_bytes(b"{}")
    expected_disk = canonical.stat().st_size
    if versioned:
        selected = tokenizer_dir / "versions" / "tokenizer.5.10.4.json"
        selected.parent.mkdir()
        selected.write_bytes(b"{}" + b" " * 128)
        metadata = tokenizer_dir / "tokenizer_config.json"
        metadata.write_text(json.dumps({"fast_tokenizer_files": [selected.relative_to(tokenizer_dir).as_posix()]}))
        expected_disk = selected.stat().st_size + metadata.stat().st_size
    loader = _loader(T5EncoderSDNQLoader)
    config = T5Encoder_SDNQ_Config.model_construct(path=str(text_encoder_dir), name="t5")

    model_path = text_encoder_dir if inline else tmp_path
    assert loader.get_size_fs(config, model_path, submodel_type) == expected_disk
    assert loader._get_host_bytes_needed(config, model_path, submodel_type) == expected_disk + 130 * 2**20


def test_tokenizer_cold_size_uses_canonical_json_when_fast_file_metadata_is_malformed(tmp_path: Path):
    nested = tmp_path / "tokenizer.5.10.4"
    nested.mkdir()
    _file_of_size(nested / "tokenizer.json", 23)
    root = _file_of_size(tmp_path / "tokenizer.json", 101)
    config = tmp_path / "tokenizer_config.json"
    config.write_text(json.dumps({"fast_tokenizer_files": [root.name, "tokenizer.5.10.4/tokenizer.json"]}))

    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        root.stat().st_size + config.stat().st_size + 130 * 2**20
    )

    outside = _file_of_size(tmp_path.parent / "tokenizer.5.10.4.json", 211)
    config.write_text(json.dumps({"fast_tokenizer_files": [root.name, f"../{outside.name}"]}))
    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        root.stat().st_size + config.stat().st_size + 130 * 2**20
    )


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("absolute_blob_links", [False, True], ids=["relative", "absolute"])
def test_tokenizer_snapshot_symlinks_are_admitted_and_loaded_by_t5(
    fits: bool, absolute_blob_links: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_T5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux as flux_loaders

    repo = tmp_path / "hf-repo"
    blobs = repo / "blobs"
    snapshot = repo / "snapshots" / "revision"
    blobs.mkdir(parents=True)
    (snapshot / "tokenizers").mkdir(parents=True)
    selected_blob = blobs / "selected-tokenizer.json"
    selected_blob.write_bytes((_T5_TOKENIZER_DIR / "tokenizer.json").read_bytes())
    root_blob = blobs / "root-decoy.json"
    root_blob.write_bytes(b"canonical-decoy")
    config_blob = blobs / "tokenizer-config.json"
    config_blob.write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.json", "tokenizers/tokenizer.5.10.4.json"]}))
    additional_template = snapshot / "additional_chat_templates" / "snapshot.jinja"
    additional_template.parent.mkdir()
    additional_template.write_text("{{ messages }}")
    _symlink_or_skip(
        snapshot / "tokenizer.json", root_blob if absolute_blob_links else Path("../../blobs/root-decoy.json")
    )
    _symlink_or_skip(
        snapshot / "tokenizer_config.json",
        config_blob if absolute_blob_links else Path("../../blobs/tokenizer-config.json"),
    )
    _symlink_or_skip(
        snapshot / "tokenizers" / "tokenizer.5.10.4.json",
        selected_blob if absolute_blob_links else Path("../../../blobs/selected-tokenizer.json"),
    )
    _symlink_or_skip(tmp_path / "tokenizer_2", snapshot)

    expected_disk_bytes = selected_blob.stat().st_size + config_blob.stat().st_size + additional_template.stat().st_size
    expected_host_bytes = expected_disk_bytes + 130 * 2**20
    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_from_pretrained = flux_loaders.T5Tokenizer.from_pretrained
    parser_calls: list[Path] = []

    def tracking_from_pretrained(path: str | Path, **kwargs: object) -> object:
        parser_calls.append(Path(path))
        return real_from_pretrained(path, **kwargs)

    monkeypatch.setattr(flux_loaders.T5Tokenizer, "from_pretrained", tracking_from_pretrained)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (expected_host_bytes if fits else expected_host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer2) == expected_disk_bytes
    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer2)
        assert parser_calls == [tmp_path / "tokenizer_2"]
        assert len(real_from_pretrained(tmp_path / "tokenizer_2", local_files_only=True)) == 32100
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer2)
        assert parser_calls == []

    assert loader._ram_cache.make_room.call_args.args == (expected_disk_bytes,)
    assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": expected_host_bytes}


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_local_t5_external_vocab_symlink_is_admitted_and_parsed(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_T5Encoder_Config
    from invokeai.backend.model_manager.load.model_loaders import flux as flux_loaders

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    shared_vocab = tmp_path / "shared" / "tokenizer.json"
    shared_vocab.parent.mkdir()
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", shared_vocab)
    _symlink_or_skip(tokenizer_dir / "tokenizer.json", shared_vocab)
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    tokenizer_config_data = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer_config_data["fast_tokenizer_files"] = ["tokenizer.json"]
    tokenizer_config.write_text(json.dumps(tokenizer_config_data))

    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    expected_disk_bytes = shared_vocab.stat().st_size + tokenizer_config.stat().st_size
    expected_host_bytes = expected_disk_bytes + 130 * 2**20
    assert calc_tokenizer_host_bytes_needed_by_fs(tokenizer_dir) == 0

    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_from_pretrained = flux_loaders.T5Tokenizer.from_pretrained
    parser_calls: list[Path] = []

    def tracking_from_pretrained(path: str | Path, **kwargs: object) -> object:
        parser_calls.append(Path(path))
        return real_from_pretrained(path, **kwargs)

    monkeypatch.setattr(flux_loaders.T5Tokenizer, "from_pretrained", tracking_from_pretrained)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (expected_host_bytes if fits else expected_host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer2) == expected_disk_bytes
    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer2)
        assert parser_calls == [tokenizer_dir]
        assert len(real_from_pretrained(tokenizer_dir, local_files_only=True)) == 32100
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer2)
        assert parser_calls == []

    assert loader._ram_cache.make_room.call_args.args == (expected_disk_bytes,)
    assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": expected_host_bytes}


def test_local_t5_rejects_unsafe_selected_vocab_despite_canonical_decoy(tmp_path: Path):
    from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_T5Encoder_Config

    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    shared_vocab = tmp_path / "shared" / "tokenizer.json"
    shared_vocab.parent.mkdir()
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", shared_vocab)
    _symlink_or_skip(tokenizer_dir / "tokenizer.json", shared_vocab)
    _file_of_size(tmp_path / "tokenizer.5.10.4.json", 23)
    tokenizer_config_data = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer_config_data["fast_tokenizer_files"] = ["tokenizer.json", "../tokenizer.5.10.4.json"]
    (tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(tokenizer_config_data))

    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    assert calc_tokenizer_host_bytes_needed_by_fs(tokenizer_dir) == 0
    with pytest.raises(ValueError, match="tokenizer.5.10.4.json"):
        loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer2)


@pytest.mark.parametrize(
    "target_kind",
    [
        "absolute",
        "traversal",
        "other-repo",
        "directory",
        "parent-directory",
        "absolute-parent-directory",
        "aliased-parent-slot",
    ],
)
def test_tokenizer_snapshot_symlinks_reject_unsafe_targets(tmp_path: Path, target_kind: str):
    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_Gemma2Encoder_Config
    from invokeai.backend.model_manager.load.model_util import validate_local_tokenizer_file_override

    repo = tmp_path / "hf-repo"
    blobs = repo / "blobs"
    snapshot = repo / "snapshots" / "revision"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    candidate = "tokenizer.json"
    if target_kind in {"absolute", "traversal"}:
        outside = _file_of_size(tmp_path / "tokenizer.5.10.4.json", 19)
        candidate = str(outside) if target_kind == "absolute" else "../tokenizer.5.10.4.json"
    elif target_kind == "other-repo":
        other_blobs = tmp_path / "other-repo" / "blobs"
        other_blobs.mkdir(parents=True)
        outside = _file_of_size(other_blobs / "tokenizer.json", 19)
        _symlink_or_skip(snapshot / "tokenizer.json", outside)
    elif target_kind == "directory":
        target = blobs / "tokenizer-dir"
        target.mkdir()
        _symlink_or_skip(snapshot / "tokenizer.json", Path("../../blobs/tokenizer-dir"))
    elif target_kind == "aliased-parent-slot":
        other_dir = tmp_path / "other-dir"
        other_dir.mkdir()
        _symlink_or_skip(snapshot / "versions", other_dir, target_is_directory=True)
        blob = _file_of_size(blobs / "f123", 19)
        name = "tokenizer.5.10.4.json"
        _symlink_or_skip(other_dir / name, blob)
        candidate = "versions/" + name
    else:
        alias = snapshot / "blob-alias"
        _symlink_or_skip(alias, blobs, target_is_directory=True)
        target = (
            alias / "tokenizer.json"
            if target_kind == "absolute-parent-directory"
            else Path("blob-alias/tokenizer.json")
        )
        _symlink_or_skip(snapshot / "tokenizer.json", target)
        (blobs / "tokenizer.json").write_bytes(b"through-alias")

    (snapshot / "tokenizer_config.json").write_text(json.dumps({"fast_tokenizer_files": [candidate]}))
    assert calc_tokenizer_host_bytes_needed_by_fs(snapshot) == 0
    (snapshot / "tokenizer_config.json").write_text(json.dumps({"tokenizer_file": candidate}))
    with pytest.raises(ValueError, match="tokenizer_file override"):
        validate_local_tokenizer_file_override(snapshot)
    loader = _loader(Gemma2EncoderLoader)
    config = Gemma2Encoder_Gemma2Encoder_Config.model_construct(path=str(snapshot))
    with pytest.raises(ValueError, match="tokenizer_file override"):
        loader._get_host_bytes_needed(config, snapshot, SubModelType.Tokenizer)
    with pytest.raises(ValueError, match="tokenizer_file override"):
        loader._load_model(config, SubModelType.Tokenizer)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("template_format", ["processor-json", "linked-jinja"])
@pytest.mark.parametrize("snapshot_linked", [False, True], ids=["direct", "hf-snapshot-blob"])
def test_text_processor_admits_consumed_chat_template_bytes(
    fits: bool, template_format: str, snapshot_linked: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer

    tokenizer = load_bundled_qwen3_vl_tokenizer()
    repo_root = tmp_path / "hf-repo"
    processor_dir = repo_root / "snapshots" / "revision" if snapshot_linked else tmp_path / "qwen3-vl"
    processor_dir.mkdir(parents=True)
    tokenizer.save_pretrained(processor_dir)
    image_processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    video_processor = Qwen3VLVideoProcessor()
    Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
    ).save_pretrained(processor_dir)
    processor_config_path = processor_dir / "processor_config.json"
    processor_config = json.loads(processor_config_path.read_text())
    processor_config["image_processor"] = None
    processor_config["video_processor"] = None
    processor_config_path.write_text(json.dumps(processor_config))
    image_processor.save_pretrained(processor_dir)
    video_processor.save_pretrained(processor_dir)
    loader = _loader(TextLLMModelLoader)
    config = SimpleNamespace(path=str(processor_dir))
    expected_template = "{{ messages }}"
    jinja_path = processor_dir / "chat_template.jinja"
    jinja_path.unlink(missing_ok=True)
    tokenizer_host = loader._get_host_bytes_needed(config, processor_dir, SubModelType.Tokenizer)
    if template_format == "processor-json":
        chat_template = {"chat_template": expected_template, "padding": ""}
        empty_padding = json.dumps(chat_template, separators=(",", ":"))
        chat_template["padding"] = "x" * (65557 - len(empty_padding.encode()))
        chat_template_path = processor_dir / "chat_template.json"
        chat_template_path.write_text(json.dumps(chat_template, separators=(",", ":")))
        assert chat_template_path.stat().st_size == 65557
    else:
        expected_template += " " * (65432 - len(expected_template))
        chat_template_path = tmp_path / "shared_template.jinja"
        chat_template_path.write_text(expected_template)
        _symlink_or_skip(jinja_path, chat_template_path)
        assert chat_template_path.stat().st_size == 65432
        tokenizer_host += 65432
    direct_processor_host = (
        loader._get_host_bytes_needed(config, processor_dir, SubModelType.Processor) if snapshot_linked else None
    )
    if snapshot_linked:
        blob_dir = repo_root / "blobs"
        blob_dir.mkdir()
        blob = blob_dir / "processor-config-blob"
        processor_config_path.replace(blob)
        _symlink_or_skip(processor_config_path, Path("../../blobs") / blob.name)
    processor_files = [
        processor_config_path,
        processor_dir / "preprocessor_config.json",
        processor_dir / "video_preprocessor_config.json",
    ]
    processor_disk_bytes = sum(file.stat().st_size for file in processor_files)
    processor_parse_overlap_bytes = 15 * sum(file.stat().st_size for file in processor_files)
    processor_host = tokenizer_host + processor_disk_bytes + processor_parse_overlap_bytes
    if template_format == "processor-json":
        processor_host += 16 * chat_template_path.stat().st_size

    parsed_tokenizer = AutoTokenizer.from_pretrained(processor_dir, local_files_only=True)
    assert len(parsed_tokenizer) == len(tokenizer)
    if template_format == "linked-jinja":
        assert parsed_tokenizer.chat_template == expected_template
    assert loader.get_size_fs(SimpleNamespace(path=str(processor_dir)), processor_dir, SubModelType.Processor) == (
        calc_tokenizer_size_by_fs(processor_dir) + processor_disk_bytes
    )
    assert loader.get_size_fs(SimpleNamespace(path=str(processor_dir)), processor_dir, SubModelType.Tokenizer) == (
        calc_tokenizer_size_by_fs(processor_dir)
    )

    config = TextLLM_Diffusers_Config.model_construct(path=str(processor_dir), name="qwen3-vl", key="qwen3-vl")
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_from_pretrained = AutoProcessor.from_pretrained
    parser_results: list[object] = []

    def tracking_from_pretrained(path: str | Path, **kwargs: object) -> object:
        result = real_from_pretrained(path, **kwargs)
        parser_results.append(result)
        return result

    monkeypatch.setattr(AutoProcessor, "from_pretrained", tracking_from_pretrained)
    expected_disk_bytes = loader.get_size_fs(config, processor_dir, SubModelType.Processor)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (processor_host if fits else processor_host - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Processor)
        assert len(parser_results) == 1
        assert type(parser_results[0]).__name__ == "Qwen3VLProcessor"
        assert parser_results[0].chat_template == expected_template
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Processor)
        assert parser_results == []
        loader._ram_cache.put.assert_not_called()

    assert loader._ram_cache.make_room.call_args.args == (expected_disk_bytes,)
    assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": processor_host}
    if direct_processor_host is not None:
        assert processor_host == direct_processor_host
        assert loader._ram_cache.make_room.call_args.kwargs["host_bytes_needed"] == direct_processor_host
    assert loader._get_host_bytes_needed(config, processor_dir, SubModelType.Tokenizer) == tokenizer_host


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize(
    "model_type",
    ["qwen3_vl", "qwen3_vl_moe", "qwen3_5", "qwen3_5_moe"],
    ids=["qwen3-vl", "qwen3-vl-moe", "qwen3-5", "qwen3-5-moe"],
)
def test_text_llm_qwen3vl_processor_admits_mixed_unicode_legacy_template(
    fits: bool, model_type: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "qwen3-vl"
    model_path.mkdir()
    (model_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2),
        tokenizer=Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}),
        video_processor=Qwen3VLVideoProcessor(),
    ).save_pretrained(model_path)
    (model_path / "chat_template.jinja").unlink(missing_ok=True)
    for config_name in ("processor_config.json", "tokenizer_config.json"):
        config_path = model_path / config_name
        saved_config = json.loads(config_path.read_text())
        saved_config.pop("processor_class", None)
        config_path.write_text(json.dumps(saved_config))
    selected = model_path / "versions" / "tokenizer.5.10.4.json"
    selected.parent.mkdir()
    (model_path / "tokenizer.json").rename(selected)
    tokenizer_config = model_path / "tokenizer_config.json"
    metadata = json.loads(tokenizer_config.read_text())
    metadata["fast_tokenizer_files"] = [selected.relative_to(model_path).as_posix()]
    metadata["added_tokens_decoder"] = metadata.get("added_tokens_decoder", {})
    tokenizer_config.write_text(json.dumps(metadata))
    (model_path / "added_tokens.json").write_text("{}")
    template = "{{ messages }}" + "x" * (24 * 2**20) + "😀"
    chat_template_path = model_path / "chat_template.json"
    chat_template_path.write_text(json.dumps({"chat_template": template}, separators=(",", ":")))

    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name=model_type, key=model_type)
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)

    base_host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
        model_path,
        runtime_overhead_bytes=(
            QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES if model_type in {"qwen3_5", "qwen3_5_moe"} else 130 * 2**20
        ),
        include_chat_template_json=True,
        include_processor_config=True,
        processor_config_parse_overlap_copies=15,
        model_type=model_type,
        allow_inline_vocabulary=True,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
    )
    # The selected source is already in the base size; the extra parser overlap covers CPython's four-byte
    # representation of the entire decoded string after a single astral character widens the template.
    expected_host_bytes = (
        base_host_bytes + 15 * chat_template_path.stat().st_size + (model_path / "config.json").stat().st_size
    )
    expected_disk_bytes = sum(
        file.stat().st_size
        for file in (
            selected,
            tokenizer_config,
            chat_template_path,
            model_path / "processor_config.json",
            model_path / "config.json",
        )
    )
    assert loader.get_size_fs(config, model_path, SubModelType.Processor) == expected_disk_bytes
    parser_results: list[object] = []
    real_from_pretrained = AutoProcessor.from_pretrained

    def tracking_from_pretrained(path: str | Path, **kwargs: object) -> object:
        result = real_from_pretrained(path, **kwargs)
        parser_results.append(result)
        return result

    monkeypatch.setattr(AutoProcessor, "from_pretrained", tracking_from_pretrained)
    available = expected_host_bytes if fits else expected_host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Processor)
        assert len(parser_results) == 1
        assert isinstance(parser_results[0], Qwen3VLProcessor)
        assert parser_results[0].chat_template == template
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Processor)
        assert parser_results == []
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(expected_disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize(("processor_class", "copies"), [("CLIPProcessor", 2), ("UnregisteredProcessor", 15)])
def test_auto_processor_probe_sizes_known_and_unknown_classes(tmp_path: Path, processor_class: str, copies: int):
    from tokenizers import Tokenizer, models

    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import _mistral_tokenizer_host_bytes_needed
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    (tmp_path / "config.json").write_text('{"model_type": "qwen3_vl"}')
    vocab = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")).save(str(vocab))
    config = tmp_path / "processor_config.json"
    config.write_text(json.dumps({"processor_class": processor_class, "image_processor": {}, "video_processor": {}}))
    expected = 130 * 2**20 + vocab.stat().st_size + (1 + copies) * config.stat().st_size
    assert (
        _loader(TextLLMModelLoader)._get_host_bytes_needed(
            SimpleNamespace(path=str(tmp_path)), tmp_path, SubModelType.Processor
        )
        == expected + (tmp_path / "config.json").stat().st_size
    )
    assert _mistral_tokenizer_host_bytes_needed(tmp_path) == expected + (tmp_path / "config.json").stat().st_size


def test_processor_host_estimate_prices_main_config_parse_overlap_but_not_unused_splits(tmp_path: Path):
    (tmp_path / "tokenizer_config.json").write_text("{}")
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer_file.write_bytes(b"vocab")
    processor_config = tmp_path / "processor_config.json"
    processor_config.write_text(json.dumps({"image_processor": {}, "video_processor": {}}))
    _file_of_size(tmp_path / "preprocessor_config.json", 101)
    _file_of_size(tmp_path / "video_preprocessor_config.json", 203)

    disk_bytes = calc_tokenizer_size_by_fs(tmp_path, include_processor_config=True)
    host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
        tmp_path, runtime_overhead_bytes=17, include_processor_config=True
    )
    processor_config_bytes = processor_config.stat().st_size

    assert disk_bytes == (
        tokenizer_file.stat().st_size + (tmp_path / "tokenizer_config.json").stat().st_size + processor_config_bytes
    )
    assert host_bytes == disk_bytes + 17 + 2 * processor_config_bytes


def test_mistral_deeply_nested_processor_config_keeps_valid_tokenizer_host_estimate(tmp_path: Path):
    from transformers import AutoTokenizer

    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader

    model_path = tmp_path / "mistral"
    shutil.copytree(_T5_TOKENIZER_DIR, model_path)
    processor_config = model_path / "processor_config.json"
    processor_config.write_bytes(b"[" * 10_000 + b"0" + b"]" * 10_000)
    split_config = _file_of_size(model_path / "preprocessor_config.json", 7)

    # The tokenizer remains usable even though the optional processor config exceeds Python's JSON recursion depth.
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    assert len(tokenizer) == 32100

    loader = _loader(MistralEncoderDiffusersLoader)
    expected_disk_bytes = sum(
        (model_path / name).stat().st_size
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            processor_config.name,
            split_config.name,
        )
    )
    expected_host_bytes = (
        expected_disk_bytes + 130 * 2**20 + 15 * (processor_config.stat().st_size + split_config.stat().st_size)
    )

    assert processor_config.stat().st_size < 2**20
    assert loader.get_size_fs(SimpleNamespace(), model_path, SubModelType.Tokenizer) == expected_disk_bytes
    assert loader._get_host_bytes_needed(SimpleNamespace(), model_path, SubModelType.Tokenizer) == expected_host_bytes


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_text_llm_admits_inline_qwen2_tokenizer_vocabulary(fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    from transformers import AutoTokenizer, Qwen2Tokenizer

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "qwen2"
    model_path.mkdir()
    (model_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    tokenizer_config_path = model_path / "tokenizer_config.json"
    tokenizer_config_path.write_text(
        json.dumps({"tokenizer_class": "Qwen2Tokenizer", "vocab": {"<|endoftext|>": 0, "a": 1}})
    )
    expected_disk_bytes = tokenizer_config_path.stat().st_size + (model_path / "config.json").stat().st_size
    expected_host_bytes = expected_disk_bytes + 130 * 2**20
    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="qwen2", key="qwen2")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_from_pretrained = AutoTokenizer.from_pretrained
    parser_results: list[object] = []

    def tracking_from_pretrained(path: str | Path, **kwargs: object) -> object:
        result = real_from_pretrained(path, **kwargs)
        parser_results.append(result)
        return result

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tracking_from_pretrained)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (expected_host_bytes if fits else expected_host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        assert len(parser_results) == 1
        assert isinstance(parser_results[0], Qwen2Tokenizer)
        assert parser_results[0].encode("a", add_special_tokens=False) == [1]
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert parser_results == []
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(expected_disk_bytes, host_bytes_needed=expected_host_bytes)


def test_mistral_selects_and_admits_inline_qwen2_tokenizer(tmp_path: Path):
    from transformers import Qwen2Tokenizer

    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    sibling = tmp_path / "tokenizer"
    sibling.mkdir()
    config_file = sibling / "tokenizer_config.json"
    config_file.write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer", "vocab": {"<|endoftext|>": 0, "a": 1}}))
    tokenizer = mistral_encoder._load_tokenizer_for_model(tmp_path, MagicMock(), MistralVariantType.Cow)
    assert isinstance(tokenizer, Qwen2Tokenizer)
    assert tokenizer.encode("a", add_special_tokens=False) == [1]
    loader = _loader(mistral_encoder.MistralEncoderDiffusersLoader)
    assert loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == (
        config_file.stat().st_size + 130 * 2**20
    )
    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == config_file.stat().st_size


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_text_llm_gemma4_processor_admits_feature_extractor_split(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import (
        AutoProcessor,
        AutoTokenizer,
        Gemma4ImageProcessor,
        Gemma4VideoProcessor,
        Qwen2Tokenizer,
        Wav2Vec2FeatureExtractor,
    )

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "gemma4"
    model_path.mkdir()
    (model_path / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    tokenizer = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1, "<|image|>": 2, "<|boi|>": 3, "<|eoi|>": 4})
    tokenizer.save_pretrained(model_path)
    image_processor = Gemma4ImageProcessor()
    video_processor = Gemma4VideoProcessor()
    processor_config_path = model_path / "processor_config.json"
    processor_config_path.write_text(
        json.dumps(
            {
                "image_processor": image_processor.to_dict(),
                "video_processor": video_processor.to_dict(),
            }
        )
    )
    feature_extractor_bytes = json.dumps(Wav2Vec2FeatureExtractor(sampling_rate=16000).to_dict()).encode()
    feature_extractor_path = model_path / "preprocessor_config.json"
    feature_extractor_path.write_bytes(feature_extractor_bytes + b" " * (988_165 - len(feature_extractor_bytes)))
    chat_template_path = model_path / "chat_template.json"
    chat_template_path.write_text(json.dumps({"chat_template": "{{ messages }}"}, separators=(",", ":")))

    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="gemma4", key="gemma4")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_tokenizer_from_pretrained = AutoTokenizer.from_pretrained
    tokenizer_calls: list[Path] = []

    def tokenizer_from_pretrained(path: str | Path, **kwargs: object) -> object:
        tokenizer_calls.append(Path(path))
        result = real_tokenizer_from_pretrained(path, **kwargs)
        result.image_token_id = 2
        result.image_token = "<|image|>"
        result.boi_token = "<|boi|>"
        result.eoi_token = "<|eoi|>"
        return result

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_from_pretrained)
    real_processor_from_pretrained = AutoProcessor.from_pretrained
    processor_results: list[object] = []

    def processor_from_pretrained(path: str | Path, **kwargs: object) -> object:
        result = real_processor_from_pretrained(path, **kwargs)
        processor_results.append(result)
        return result

    monkeypatch.setattr(AutoProcessor, "from_pretrained", processor_from_pretrained)
    processor_config_bytes = processor_config_path.stat().st_size
    tokenizer_disk_bytes = calc_tokenizer_size_by_fs(model_path)
    disk_bytes = (
        tokenizer_disk_bytes
        + processor_config_bytes
        + feature_extractor_path.stat().st_size
        + (model_path / "config.json").stat().st_size
    )
    expected_host_bytes = (
        disk_bytes
        + 130 * 2**20
        + 2 * (processor_config_bytes + feature_extractor_path.stat().st_size)
        + 15 * chat_template_path.stat().st_size
    )
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (expected_host_bytes if fits else expected_host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Processor)
        assert len(processor_results) == 1
        assert type(processor_results[0]).__name__ == "Gemma4Processor"
        assert processor_results[0].feature_extractor.sampling_rate == 16000
        assert tokenizer_calls == [model_path]
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Processor)
        assert processor_results == []
        assert tokenizer_calls == []
        loader._ram_cache.put.assert_not_called()

    assert loader._ram_cache.make_room.call_args.args == (disk_bytes,)
    assert loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": expected_host_bytes}


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("split_only", [False, True], ids=["processor-config", "split-only"])
def test_mistral_local_processor_ladder_admits_processor_configs(
    fits: bool, split_only: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "mistral"
    tokenizer_path = model_path / "tokenizer"
    tokenizer_path.mkdir(parents=True)
    tokenizer = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1})
    image_processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    video_processor = Qwen3VLVideoProcessor()
    Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=tokenizer,
        video_processor=video_processor,
    ).save_pretrained(tokenizer_path)
    processor_config_path = tokenizer_path / "processor_config.json"
    processor_config = json.loads(processor_config_path.read_text())
    processor_config["image_processor"] = None
    processor_config["video_processor"] = None
    processor_config_path.write_text(json.dumps(processor_config))
    image_processor.save_pretrained(tokenizer_path)
    video_processor.save_pretrained(tokenizer_path)
    if split_only:
        processor_config_path.unlink()
        (tokenizer_path / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))

        # Only the model type identifies the processor in this layout.
        for name in ("preprocessor_config.json", "video_preprocessor_config.json", "tokenizer_config.json"):
            file = tokenizer_path / name
            metadata = json.loads(file.read_text())
            metadata.pop("processor_class", None)
            file.write_text(json.dumps(metadata))

    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(model_path), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderDiffusersLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_processor_from_pretrained = AutoProcessor.from_pretrained
    processor_results: list[object] = []

    def processor_from_pretrained(path: str | Path, **kwargs: object) -> object:
        result = real_processor_from_pretrained(path, **kwargs)
        processor_results.append(result)
        return result

    monkeypatch.setattr(AutoProcessor, "from_pretrained", processor_from_pretrained)
    real_tokenizer_from_pretrained = AutoTokenizer.from_pretrained
    tokenizer_results: list[object] = []

    def tokenizer_from_pretrained(path: str | Path, **kwargs: object) -> object:
        result = real_tokenizer_from_pretrained(path, **kwargs)
        tokenizer_results.append(result)
        return result

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_from_pretrained)
    disk_bytes = calc_tokenizer_size_by_fs(tokenizer_path, include_processor_config=True, include_model_config=True)
    if (jinja_path := tokenizer_path / "chat_template.jinja").is_file():
        disk_bytes += jinja_path.stat().st_size
    processor_config_names = ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json")
    processor_config_bytes = sum(
        (tokenizer_path / name).stat().st_size for name in processor_config_names if (tokenizer_path / name).is_file()
    )
    expected_host_bytes = disk_bytes + 130 * 2**20 + 15 * processor_config_bytes
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (expected_host_bytes if fits else expected_host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        assert len(processor_results) == 1
        assert type(processor_results[0]).__name__ == "Qwen3VLProcessor"
        assert len(tokenizer_results) == 1
        assert tokenizer_results[0].name_or_path == str(tokenizer_path)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert processor_results == []
        assert tokenizer_results == []
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_mistral_tokenizer_file_override_is_admitted_and_loaded(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import AutoProcessor, AutoTokenizer

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType
    from invokeai.backend.util.devices import TorchDevice

    model_path = tmp_path / "mistral"
    model_path.mkdir()
    (model_path / "config.json").write_text('{"model_type":"mistral3"}', encoding="utf-8")

    def write_tokenizer(path: Path, tokens: list[str]) -> None:
        backend = Tokenizer(
            WordLevel({"<unk>": 0, **{token: index + 1 for index, token in enumerate(tokens)}}, unk_token="<unk>")
        )
        backend.pre_tokenizer = Whitespace()
        backend.save(str(path))

    write_tokenizer(model_path / "tokenizer.json", ["root_only"])
    override = model_path / "override.json"
    write_tokenizer(override, [f"override_{index}" for index in range(256)])
    (model_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "tokenizer_file": "override.json",
                "unk_token": "<unk>",
            }
        ),
        encoding="utf-8",
    )
    expected_disk_bytes = sum(
        (model_path / name).stat().st_size
        for name in ("tokenizer.json", "override.json", "tokenizer_config.json", "config.json")
    )
    expected_host_bytes = expected_disk_bytes + 130 * 2**20
    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(model_path), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderDiffusersLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda _config: model_path
    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.float32)
    parser_calls: list[str] = []
    real_processor_from_pretrained = AutoProcessor.from_pretrained
    real_tokenizer_from_pretrained = AutoTokenizer.from_pretrained

    def processor_from_pretrained(*args, **kwargs):
        parser_calls.append("processor")
        return real_processor_from_pretrained(*args, **kwargs)

    def tokenizer_from_pretrained(*args, **kwargs):
        parser_calls.append("tokenizer")
        return real_tokenizer_from_pretrained(*args, **kwargs)

    monkeypatch.setattr(AutoProcessor, "from_pretrained", processor_from_pretrained)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_from_pretrained)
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
        assert parser_calls == ["processor", "tokenizer"]
        assert loader._ram_cache.make_room.call_args == call(expected_disk_bytes, host_bytes_needed=expected_host_bytes)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert parser_calls == []
        loader._ram_cache.put.assert_not_called()
        assert loader._ram_cache.make_room.call_args == call(expected_disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_mistral_metadata_only_processor_probe_falls_through_to_root_t5_tokenizer(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer, T5Tokenizer

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "mistral"
    shutil.copytree(_T5_TOKENIZER_DIR, model_path)
    tokenizer_path = model_path / "tokenizer"
    tokenizer_path.mkdir()
    sibling_processor_config = tokenizer_path / "processor_config.json"
    sibling_processor_config.write_text(json.dumps({"processor_class": "Qwen3VLProcessor"}))

    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(model_path), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderDiffusersLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_processor_from_pretrained = AutoProcessor.from_pretrained
    processor_calls: list[Path] = []

    def processor_from_pretrained(path: str | Path, **kwargs: object) -> object:
        processor_calls.append(Path(path))
        return real_processor_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoProcessor, "from_pretrained", processor_from_pretrained)
    real_tokenizer_from_pretrained = AutoTokenizer.from_pretrained
    tokenizer_calls: list[Path] = []

    def tokenizer_from_pretrained(path: str | Path, **kwargs: object) -> object:
        tokenizer_calls.append(Path(path))
        return real_tokenizer_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_from_pretrained)

    selected_files = (
        model_path / "tokenizer.json",
        model_path / "tokenizer_config.json",
    )
    selected_bytes = sum(file.stat().st_size for file in selected_files if file.is_file())
    disk_bytes = selected_bytes
    selected_host_bytes = selected_bytes + 130 * 2**20
    probe_bytes = 16 * sibling_processor_config.stat().st_size
    expected_host_bytes = max(selected_host_bytes, probe_bytes)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (expected_host_bytes if fits else expected_host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        assert processor_calls == [tokenizer_path, model_path]
        assert tokenizer_calls == [tokenizer_path, model_path]
        model = loader._ram_cache.put.call_args.kwargs["model"]
        assert isinstance(model, T5Tokenizer)
        assert len(model) == 32100
        assert model.name_or_path == str(model_path)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert processor_calls == []
        assert tokenizer_calls == []
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)


def test_mistral_failed_sibling_processor_probe_admits_legacy_template_before_root_t5_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import (
        MistralEncoderDiffusersLoader,
    )
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "mistral"
    shutil.copytree(_T5_TOKENIZER_DIR, model_path)
    tokenizer_path = model_path / "tokenizer"
    tokenizer_path.mkdir()
    image_processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    video_processor = Qwen3VLVideoProcessor()
    Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}),
        video_processor=video_processor,
    ).save_pretrained(tokenizer_path)
    processor_config_path = tokenizer_path / "processor_config.json"
    processor_config = json.loads(processor_config_path.read_text())
    processor_config["image_processor"] = None
    processor_config["video_processor"] = None
    processor_config_path.write_text(json.dumps(processor_config))
    image_processor.save_pretrained(tokenizer_path)
    video_processor.save_pretrained(tokenizer_path)
    (tokenizer_path / "chat_template.jinja").unlink(missing_ok=True)
    template = "{{ messages }}" + "x" * (24 * 2**20) + "😀"
    chat_template_path = tokenizer_path / "chat_template.json"
    chat_template_path.write_text(json.dumps({"chat_template": template}, separators=(",", ":")))
    # Keep processor metadata but remove every supported vocabulary so the sibling rung parses and then fails;
    # the real T5 tokenizer at the root remains the selected fallback.
    for name in (*HF_TOKENIZER_VOCABULARY_FILES, "tokenizer.json.gz"):
        (tokenizer_path / name).unlink(missing_ok=True)
    (tokenizer_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "UnavailableTokenizer"}))

    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(model_path), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderDiffusersLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    processor_calls: list[Path] = []
    tokenizer_calls: list[Path] = []
    real_processor_from_pretrained = AutoProcessor.from_pretrained
    real_tokenizer_from_pretrained = AutoTokenizer.from_pretrained

    def processor_from_pretrained(path: str | Path, **kwargs: object) -> object:
        processor_calls.append(Path(path))
        return real_processor_from_pretrained(path, **kwargs)

    def tokenizer_from_pretrained(path: str | Path, **kwargs: object) -> object:
        tokenizer_calls.append(Path(path))
        return real_tokenizer_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoProcessor, "from_pretrained", processor_from_pretrained)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_from_pretrained)

    root_host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
        model_path,
        runtime_overhead_bytes=130 * 2**20,
        vocabulary_names=HF_TOKENIZER_VOCABULARY_FILES,
        include_chat_template_json=True,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
        skip_invalid_fast_tokenizer_selection=True,
    )
    sibling_probe_disk_and_config_overlap = calc_tokenizer_host_bytes_needed_by_fs(
        tokenizer_path,
        runtime_overhead_bytes=0,
        vocabulary_names=(),
        include_chat_template_json=True,
        chat_template_json_parse_overlap_copies=15,
        include_processor_config=True,
        processor_config_parse_overlap_copies=15,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
        skip_invalid_fast_tokenizer_selection=True,
    )
    expected_host_bytes = max(
        root_host_bytes,
        sibling_probe_disk_and_config_overlap,
    )
    assert expected_host_bytes > 300 * 2**20
    disk_bytes = loader.get_size_fs(config, model_path, SubModelType.Tokenizer)
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(return_value=None),
    )

    loader._load_and_cache(config, SubModelType.Tokenizer)

    model = loader._ram_cache.put.call_args.kwargs["model"]
    from transformers import T5Tokenizer

    assert isinstance(model, T5Tokenizer)
    assert len(model) == 32100
    assert model.name_or_path == str(model_path)
    assert processor_calls[0] == tokenizer_path
    assert tokenizer_path in tokenizer_calls
    assert tokenizer_calls[-1] == model_path
    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("sibling_filename", ["tokenizer.json", "tekken.json"])
def test_mistral_corrupt_sibling_tokenizer_admits_root_processor_fallback(
    fits: bool, sibling_filename: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import (
        MistralEncoderDiffusersLoader,
    )
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "mistral"
    model_path.mkdir()
    image_processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    video_processor = Qwen3VLVideoProcessor()
    Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}),
        video_processor=video_processor,
    ).save_pretrained(model_path)
    (model_path / "chat_template.jinja").unlink(missing_ok=True)
    tokenizer_path = model_path / "tokenizer"
    tokenizer_path.mkdir()
    corrupt_tokenizer = tokenizer_path / sibling_filename
    corrupt_tokenizer.write_bytes(b"{ this is not tokenizer json")
    template = "{{ messages }}" + "x" * (24 * 2**20) + "😀"
    chat_template_path = model_path / "chat_template.json"
    chat_template_path.write_text(json.dumps({"chat_template": template}, separators=(",", ":")))

    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(model_path), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderDiffusersLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_processor_from_pretrained = AutoProcessor.from_pretrained
    processor_paths: list[Path] = []

    def tracking_processor_from_pretrained(path: str | Path, **kwargs: object) -> object:
        processor_paths.append(Path(path))
        return real_processor_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoProcessor, "from_pretrained", tracking_processor_from_pretrained)
    real_from_pretrained = AutoTokenizer.from_pretrained
    tokenizer_paths: list[Path] = []

    def tracking_from_pretrained(path: str | Path, **kwargs: object) -> object:
        tokenizer_paths.append(Path(path))
        return real_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tracking_from_pretrained)
    if sibling_filename == "tekken.json":
        sibling_host_bytes = max(corrupt_tokenizer.stat().st_size, 108 * 2**20)
    else:
        sibling_host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
            tokenizer_path,
            runtime_overhead_bytes=130 * 2**20,
            vocabulary_names=HF_TOKENIZER_VOCABULARY_FILES,
            include_chat_template_json=True,
            allow_external_vocabulary_symlinks=True,
            require_inspectable_files=True,
            skip_invalid_fast_tokenizer_selection=True,
        )
    root_host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
        model_path,
        runtime_overhead_bytes=130 * 2**20,
        vocabulary_names=HF_TOKENIZER_VOCABULARY_FILES,
        include_chat_template_json=True,
        chat_template_json_parse_overlap_copies=15,
        include_processor_config=True,
        model_type="qwen3_vl",
        processor_config_parse_overlap_copies=15,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
        skip_invalid_fast_tokenizer_selection=True,
    )
    expected_host_bytes = max(sibling_host_bytes, root_host_bytes)
    assert expected_host_bytes > 300 * 2**20
    disk_bytes = loader.get_size_fs(config, model_path, SubModelType.Tokenizer)
    assert disk_bytes == corrupt_tokenizer.stat().st_size
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= (expected_host_bytes if fits else expected_host_bytes - 1)
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert processor_paths == []
        assert tokenizer_paths == []
        loader._ram_cache.put.assert_not_called()
        loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)
        return

    processor = loader._ram_cache.put.call_args.kwargs["model"]
    assert isinstance(processor, Qwen3VLProcessor)
    assert processor.chat_template == template
    assert processor.image_processor.patch_size == 16
    assert type(processor.video_processor).__name__ == "Qwen3VLVideoProcessor"
    assert processor_paths[0] == tokenizer_path
    assert processor_paths[-1] == model_path
    assert model_path in tokenizer_paths
    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_mistral_corrupt_embedded_tekken_admits_root_processor_fallback(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from safetensors.torch import save_file
    from transformers import AutoProcessor, AutoTokenizer, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import (
        TOKENIZER_EMBEDDED_RUNTIME_MULTIPLIER,
        MistralEncoderDiffusersLoader,
    )
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "mistral"
    model_path.mkdir()
    image_processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    video_processor = Qwen3VLVideoProcessor()
    Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}),
        video_processor=video_processor,
    ).save_pretrained(model_path)
    (model_path / "chat_template.jinja").unlink(missing_ok=True)
    text_encoder_path = model_path / "text_encoder"
    text_encoder_path.mkdir()
    embedded_path = text_encoder_path / "model.safetensors"
    payload = b"{ not valid Tekken JSON"
    save_file({"tekken_model": torch.tensor(list(payload), dtype=torch.uint8)}, embedded_path)
    template = "{{ messages }}" + "x" * (24 * 2**20) + "😀"
    chat_template_path = model_path / "chat_template.json"
    chat_template_path.write_text(json.dumps({"chat_template": template}, separators=(",", ":")))

    config = MistralEncoder_Diffusers_Config.model_construct(
        path=str(model_path), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderDiffusersLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    real_processor_from_pretrained = AutoProcessor.from_pretrained
    processor_paths: list[Path] = []

    def tracking_processor_from_pretrained(path: str | Path, **kwargs: object) -> object:
        processor_paths.append(Path(path))
        return real_processor_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoProcessor, "from_pretrained", tracking_processor_from_pretrained)
    real_tokenizer_from_pretrained = AutoTokenizer.from_pretrained
    tokenizer_paths: list[Path] = []

    def tracking_tokenizer_from_pretrained(path: str | Path, **kwargs: object) -> object:
        tokenizer_paths.append(Path(path))
        return real_tokenizer_from_pretrained(path, **kwargs)

    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tracking_tokenizer_from_pretrained)
    root_host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
        model_path,
        runtime_overhead_bytes=130 * 2**20,
        vocabulary_names=HF_TOKENIZER_VOCABULARY_FILES,
        include_chat_template_json=True,
        chat_template_json_parse_overlap_copies=15,
        include_processor_config=True,
        model_type="qwen3_vl",
        processor_config_parse_overlap_copies=15,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
        skip_invalid_fast_tokenizer_selection=True,
    )
    expected_host_bytes = max(len(payload) * TOKENIZER_EMBEDDED_RUNTIME_MULTIPLIER, root_host_bytes)
    assert expected_host_bytes > 300 * 2**20
    disk_bytes = loader.get_size_fs(config, model_path, SubModelType.Tokenizer)
    assert disk_bytes == len(payload)
    available = expected_host_bytes if fits else expected_host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        processor = loader._ram_cache.put.call_args.kwargs["model"]
        assert isinstance(processor, Qwen3VLProcessor)
        assert processor.chat_template == template
        assert processor_paths[-1] == model_path
        assert model_path in tokenizer_paths
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert processor_paths == []
        assert tokenizer_paths == []
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize(
    ("submodel", "layout"),
    [
        pytest.param(SubModelType.Tokenizer, "legacy-template", id="tokenizer"),
        pytest.param(SubModelType.Processor, "legacy-template", id="processor"),
        pytest.param(SubModelType.Processor, "embedded-template", id="processor-embedded-template"),
        pytest.param(SubModelType.Processor, "unicode-embedded-template", id="processor-unicode-embedded-template"),
        pytest.param(SubModelType.Processor, "split-config", id="processor-split-config"),
        pytest.param(SubModelType.Processor, "stale-split-config", id="processor-stale-split-config"),
        pytest.param(SubModelType.Tokenizer, "inline-vocab", id="tokenizer-inline-vocab"),
    ],
)
def test_qwen_image_2_1_admits_tokenizer_and_processor_from_processor_directory(
    fits: bool, submodel: SubModelType, layout: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.main import Main_Diffusers_QwenImage21_Config
    from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel

    processor_dir = tmp_path / "processor"
    tokenizer_config_path = processor_dir / "tokenizer_config.json"
    processor_config_path = processor_dir / "processor_config.json"
    vocab = {"<|endoftext|>": 0, "a": 1}
    if layout == "inline-vocab":
        processor_dir.mkdir()
        tokenizer_config_path.write_text(json.dumps({"tokenizer_class": "Qwen2Tokenizer", "vocab": vocab}))
    elif layout == "split-config":
        processor_dir.mkdir()
        Qwen2Tokenizer(vocab=vocab).save_pretrained(processor_dir)
        (processor_dir / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "Qwen2VLImageProcessor",
                    "patch_size": 32,
                    "merge_size": 2,
                    "temporal_patch_size": 2,
                    "min_pixels": 4096,
                    "max_pixels": 8192,
                }
            )
        )
        (processor_dir / "video_preprocessor_config.json").write_text(
            json.dumps({"video_processor_type": "Qwen3VLVideoProcessor", "min_pixels": 4096, "max_pixels": 8192})
        )
        (processor_dir / "processor_config.json").write_text(
            json.dumps({"processor_class": "Qwen3VLProcessor", "image_processor": None, "video_processor": None})
        )
    else:
        Qwen3VLProcessor(
            image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2),
            tokenizer=Qwen2Tokenizer(vocab=vocab),
            video_processor=Qwen3VLVideoProcessor(),
        ).save_pretrained(processor_dir)
        if layout == "stale-split-config":
            (processor_dir / "preprocessor_config.json").write_text(json.dumps({"patch_size": 99}) + " " * 2**20)
            (processor_dir / "video_preprocessor_config.json").write_text(json.dumps({"merge_size": 99}) + " " * 2**20)
    (tmp_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImage21Pipeline", "processor": ["transformers", "Qwen3VLProcessor"]})
    )

    template = "{{ messages }}"
    legacy_template_bytes = 0
    if layout == "legacy-template":
        template_path = processor_dir / "chat_template.json"
        template_path.write_text(json.dumps({"chat_template": template}))
        legacy_template_bytes = template_path.stat().st_size
    elif layout in ("embedded-template", "unicode-embedded-template"):
        template += "x" * (72 * 2**20) if layout == "embedded-template" else "😀" * (1 * 2**20)
        processor_config = json.loads(processor_config_path.read_text())
        processor_config["chat_template"] = template
        processor_config_path.write_text(
            json.dumps(processor_config, ensure_ascii=layout != "unicode-embedded-template"), encoding="utf-8"
        )
    elif layout in ("split-config", "stale-split-config"):
        template = None

    tokenizer_bytes = tokenizer_config_path.stat().st_size
    if layout != "inline-vocab":
        tokenizer_bytes += (processor_dir / "tokenizer.json").stat().st_size
    is_processor = submodel is SubModelType.Processor
    processor_names = (
        ("processor_config.json",)
        if layout == "stale-split-config"
        else ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json")
    )
    processor_bytes = (
        sum((processor_dir / name).stat().st_size for name in processor_names if (processor_dir / name).exists())
        if is_processor
        else 0
    )
    disk_bytes = tokenizer_bytes + legacy_template_bytes + processor_bytes
    processor_config_parse_overlap = (
        15 * sum((processor_dir / name).stat().st_size for name in processor_names if (processor_dir / name).exists())
        if is_processor
        else 0
    )
    legacy_template_parse_overlap = 15 * legacy_template_bytes if is_processor and layout == "legacy-template" else 0
    host_bytes = (
        (disk_bytes if is_processor else tokenizer_bytes)
        + 130 * 2**20
        + processor_config_parse_overlap
        + legacy_template_parse_overlap
    )
    host_available = host_bytes if fits else host_bytes - 1
    parser = AutoProcessor if is_processor else AutoTokenizer
    from_pretrained = MagicMock(wraps=parser.from_pretrained)
    monkeypatch.setattr(parser, "from_pretrained", from_pretrained)

    config = Main_Diffusers_QwenImage21_Config.model_construct(path=str(tmp_path), name="qwen-image-2.1", key="qwen21")
    loader = _loader(QwenImage21DiffusersModel)
    loader._app_config = SimpleNamespace(models_path=tmp_path, log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= host_available
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, submodel)
        from_pretrained.assert_called_once_with(processor_dir, local_files_only=True)
        model = loader._ram_cache.put.call_args.kwargs["model"]
        if is_processor:
            assert isinstance(model, Qwen3VLProcessor)
            assert model.chat_template == template
            if layout == "stale-split-config":
                assert model.image_processor.patch_size == 16
                assert model.video_processor.merge_size == 2
            model = model.tokenizer
        assert model.encode("a", add_special_tokens=False) == [1]
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel)
        from_pretrained.assert_not_called()
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=host_bytes)


def test_qwen_image_2_1_refuses_oversized_inline_vocab_config(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel

    processor_dir = tmp_path / "processor"
    processor_dir.mkdir()
    tokenizer_config = json.dumps({"tokenizer_class": "Qwen2Tokenizer", "vocab": {"<|endoftext|>": 0, "a": 1}})
    (processor_dir / "tokenizer_config.json").write_text(tokenizer_config + " " * 2**20)

    loader = _loader(QwenImage21DiffusersModel)
    with pytest.raises(ValueError, match=r"tokenizer_config\.json.*inspection limit"):
        loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("template_kind", ["ascii72", "mixed24"], ids=["ascii-72mib", "mixed-unicode-24mib"])
def test_qwen_image_legacy_template_parse_overlap_is_admitted(
    fits: bool, template_kind: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.main import Main_Diffusers_QwenImage21_Config
    from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel

    model_path = tmp_path / "qwen-image"
    processor_path = model_path / "processor"
    processor_path.mkdir(parents=True)
    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2),
        tokenizer=Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}),
        video_processor=Qwen3VLVideoProcessor(),
    ).save_pretrained(processor_path)
    (processor_path / "chat_template.jinja").unlink(missing_ok=True)
    if template_kind == "ascii72":
        template = "{{ messages }}" + "x" * (72 * 2**20)
        min_template_bytes = 72 * 2**20
    else:
        # A single astral code point widens CPython's entire decoded string to four-byte characters.
        template = "{{ messages }}" + "x" * (24 * 2**20) + "😀"
        min_template_bytes = 24 * 2**20
    chat_template_path = processor_path / "chat_template.json"
    chat_template_path.write_text(json.dumps({"chat_template": template}, separators=(",", ":")))
    assert chat_template_path.stat().st_size >= min_template_bytes
    (model_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImage21Pipeline", "processor": ["transformers", "Qwen3VLProcessor"]})
    )

    loader = _loader(QwenImage21DiffusersModel)
    config = Main_Diffusers_QwenImage21_Config.model_construct(
        path=str(model_path), name="qwen-image", key="qwen-image"
    )
    loader._app_config = SimpleNamespace(models_path=tmp_path, log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    real_from_pretrained = AutoProcessor.from_pretrained
    from_pretrained = MagicMock(wraps=real_from_pretrained)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", from_pretrained)

    expected_host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
        model_path,
        SubModelType.Processor.value,
        include_chat_template_json=True,
        chat_template_json_parse_overlap_copies=15,
        include_processor_config=True,
        processor_config_parse_overlap_copies=15,
        allow_inline_vocabulary=True,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
    )
    expected_disk_bytes = loader.get_size_fs(config, model_path, SubModelType.Processor)
    available = expected_host_bytes if fits else expected_host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Processor)
        parsed_processor = loader._ram_cache.put.call_args.kwargs["model"]
        assert isinstance(parsed_processor, Qwen3VLProcessor)
        assert parsed_processor.chat_template == template
        from_pretrained.assert_called_once_with(processor_path, local_files_only=True)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Processor)
        from_pretrained.assert_not_called()
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(expected_disk_bytes, host_bytes_needed=expected_host_bytes)


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("inline_vocab", [False, True], ids=["vocab-file", "inline-vocab"])
def test_qwen_image_selected_split_processor_config_parse_overlap_is_admitted(
    fits: bool, inline_vocab: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.main import Main_Diffusers_QwenImage21_Config
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import _mistral_tokenizer_host_bytes_needed
    from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "qwen-image"
    processor_path = model_path / SubModelType.Processor.value
    processor_path.mkdir(parents=True)
    image_processor = Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2)
    video_processor = Qwen3VLVideoProcessor()
    Qwen3VLProcessor(
        image_processor=image_processor,
        tokenizer=Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}),
        video_processor=video_processor,
    ).save_pretrained(processor_path)
    if inline_vocab:
        (processor_path / "tokenizer.json").unlink()
        tokenizer_config_file = processor_path / "tokenizer_config.json"
        metadata = json.loads(tokenizer_config_file.read_text())
        metadata.update(vocab={"<|endoftext|>": 0, "a": 1}, merges=[])
        tokenizer_config_file.write_text(json.dumps(metadata))
    processor_config_path = processor_path / "processor_config.json"
    processor_config = json.loads(processor_config_path.read_text())
    processor_config["image_processor"] = None
    processor_config["video_processor"] = None
    processor_config_path.write_text(json.dumps(processor_config))
    image_processor.save_pretrained(processor_path)
    video_processor.save_pretrained(processor_path)
    preprocessor_config_path = processor_path / "preprocessor_config.json"
    valid_preprocessor_config = preprocessor_config_path.read_bytes()
    preprocessor_config_path.write_bytes(
        valid_preprocessor_config + b" " * (24 * 2**20 - len(valid_preprocessor_config))
    )
    (model_path / "model_index.json").write_text(
        json.dumps({"_class_name": "QwenImage21Pipeline", "processor": ["transformers", "Qwen3VLProcessor"]})
    )

    config = Main_Diffusers_QwenImage21_Config.model_construct(
        path=str(model_path), name="qwen-image", key="qwen-image"
    )
    loader = _loader(QwenImage21DiffusersModel)
    loader._app_config = SimpleNamespace(models_path=tmp_path, log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    real_from_pretrained = AutoProcessor.from_pretrained
    from_pretrained = MagicMock(wraps=real_from_pretrained)
    monkeypatch.setattr(AutoProcessor, "from_pretrained", from_pretrained)

    expected_host_bytes = calc_tokenizer_host_bytes_needed_by_fs(
        model_path,
        SubModelType.Processor.value,
        include_processor_config=True,
        processor_config_parse_overlap_copies=0,
        allow_inline_vocabulary=True,
        allow_external_vocabulary_symlinks=True,
        require_inspectable_files=True,
    ) + 15 * sum(
        (processor_path / name).stat().st_size
        for name in ("processor_config.json", "preprocessor_config.json", "video_preprocessor_config.json")
    )
    # The generic loader constructs the same processor from this folder.
    assert (
        _loader(TextLLMModelLoader)._get_host_bytes_needed(config, processor_path, SubModelType.Processor)
        == expected_host_bytes
    )
    assert _mistral_tokenizer_host_bytes_needed(processor_path) == expected_host_bytes
    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Processor) == expected_host_bytes
    expected_disk_bytes = loader.get_size_fs(config, model_path, SubModelType.Processor)
    assert preprocessor_config_path.stat().st_size == 24 * 2**20
    available = expected_host_bytes if fits else expected_host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    if fits:
        loader._load_and_cache(config, SubModelType.Processor)
        model = loader._ram_cache.put.call_args.kwargs["model"]
        assert isinstance(model, Qwen3VLProcessor)
        assert model.image_processor.patch_size == 16
        assert type(model.video_processor).__name__ == "Qwen3VLVideoProcessor"
        from_pretrained.assert_called_once_with(processor_path, local_files_only=True)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Processor)
        from_pretrained.assert_not_called()
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(expected_disk_bytes, host_bytes_needed=expected_host_bytes)


def test_processor_oversized_config_charges_all_split_files(tmp_path: Path):
    from transformers import Qwen2Tokenizer

    processor_dir = tmp_path / "processor"
    processor_dir.mkdir()
    Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}).save_pretrained(processor_dir)
    processor_config = json.dumps({"image_processor": {}, "video_processor": {}}).encode() + b" " * 2**20
    (processor_dir / "processor_config.json").write_bytes(processor_config)
    preprocessor_config = _file_of_size(processor_dir / "preprocessor_config.json", 101)
    video_preprocessor_config = _file_of_size(processor_dir / "video_preprocessor_config.json", 203)

    expected = sum(
        (processor_dir / name).stat().st_size
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "preprocessor_config.json",
            "video_preprocessor_config.json",
        )
    )
    assert calc_tokenizer_size_by_fs(processor_dir, include_processor_config=True) == expected
    assert preprocessor_config.stat().st_size + video_preprocessor_config.stat().st_size == 304


@pytest.mark.parametrize("link_directory", [True, False], ids=["external-directory", "external-nested-file"])
def test_text_llm_cold_admission_refuses_external_additional_templates(link_directory: bool, tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "model"
    model_path.mkdir()
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", model_path / "tokenizer.json")
    external = tmp_path / "shared"
    external.mkdir()
    template = external / "template.jinja"
    template.write_text("{{ messages }}")
    templates = model_path / "additional_chat_templates"
    if link_directory:
        _symlink_or_skip(templates, external, target_is_directory=True)
    else:
        templates.mkdir()
        _symlink_or_skip(templates / template.name, template)

    loader = _loader(TextLLMModelLoader)
    with pytest.raises(ValueError, match="additional_chat_templates"):
        loader._get_host_bytes_needed(SimpleNamespace(), model_path, SubModelType.Tokenizer)


def test_tokenizer_cold_size_handles_tekken_only_and_does_not_charge_tekken_decoy(tmp_path: Path):
    tekken = _file_of_size(tmp_path / "tekken.json", 37)
    config = _file_of_size(tmp_path / "tokenizer_config.json", 11)

    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        tekken.stat().st_size + config.stat().st_size + 130 * 2**20
    )

    tokenizer = _file_of_size(tmp_path / "tokenizer.json", 19)
    assert calc_tokenizer_size_by_fs(tmp_path, include_runtime_overhead=True) == (
        tokenizer.stat().st_size + config.stat().st_size + 130 * 2**20
    )


def test_local_t5_host_estimate_uses_only_t5_vocabulary_and_consumed_templates(tmp_path: Path):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    spiece = _file_of_size(tokenizer_dir / "spiece.model", 13)
    config = tokenizer_dir / "tokenizer_config.json"
    config.write_text("{}")
    template = _file_of_size(tokenizer_dir / "chat_template.jinja", 17)
    _file_of_size(tokenizer_dir / "tekken.json", 101)
    _file_of_size(tokenizer_dir / "tokenizer.model", 103)
    _file_of_size(tokenizer_dir / "vocab.json", 107)
    _file_of_size(tokenizer_dir / "merges.txt", 109)
    loader = _loader(T5EncoderCheckpointModel)

    assert loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer2) == (
        spiece.stat().st_size + config.stat().st_size + template.stat().st_size + 130 * 2**20
    )


@pytest.mark.parametrize("layout", ["sibling", "root"])
def test_mistral_sentencepiece_selection_ignores_gzip_decoy(
    layout: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    tokenizer_path = tmp_path / "tokenizer" if layout == "sibling" else tmp_path
    tokenizer_path.mkdir(exist_ok=True)
    spiece = tokenizer_path / "spiece.model"
    shutil.copyfile(_T5_SENTENCEPIECE_FIXTURE, spiece)
    config = tokenizer_path / "tokenizer_config.json"
    config.write_text('{"tokenizer_class": "T5Tokenizer", "fast_tokenizer_files": ["tokenizer.json"]}')
    template = tokenizer_path / "chat_template.jinja"
    template.write_text("{{ messages }}")
    (tokenizer_path / "tokenizer.json.gz").write_bytes(gzip.compress(b"{}"))
    monkeypatch.setattr(
        mistral_encoder, "_load_tokenizer_from_hf", MagicMock(side_effect=AssertionError("expected local tokenizer"))
    )

    tokenizer = mistral_encoder._load_tokenizer_for_model(tmp_path, MagicMock(), MistralVariantType.Cow)
    assert Path(tokenizer.name_or_path).resolve() == tokenizer_path.resolve()
    assert tokenizer.encode("hello world", add_special_tokens=False) == [21820, 296]
    assert tokenizer.chat_template == "{{ messages }}"

    loader = _loader(MistralEncoderDiffusersLoader)
    selected_bytes = sum(file.stat().st_size for file in (spiece, config, template))
    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == selected_bytes
    assert loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == (
        selected_bytes + 130 * 2**20
    )


@pytest.mark.parametrize("layout", ["sibling", "root"])
def test_mistral_local_tokenizer_admission_counts_linked_vocabulary_and_processor_template(
    layout: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "model"
    tokenizer_path = model_path / "tokenizer" if layout == "sibling" else model_path
    tokenizer_path.mkdir(parents=True)
    shared = tmp_path / "shared"
    shared.mkdir()
    vocab = shared / "tokenizer.json"
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", vocab)
    _symlink_or_skip(tokenizer_path / vocab.name, vocab)
    config = tokenizer_path / "tokenizer_config.json"
    config_data = json.loads((_T5_TOKENIZER_DIR / config.name).read_text(encoding="utf-8"))
    config_data["fast_tokenizer_files"] = ["tokenizer.json"]
    config.write_text(json.dumps(config_data))
    template = shared / "chat_template.json"
    template.write_text(json.dumps({"chat_template": "{{ messages }}"}))
    _symlink_or_skip(tokenizer_path / template.name, template)
    monkeypatch.setattr(
        mistral_encoder, "_load_tokenizer_from_hf", MagicMock(side_effect=AssertionError("expected local tokenizer"))
    )

    tokenizer = mistral_encoder._load_tokenizer_for_model(model_path, MagicMock(), MistralVariantType.Cow)
    assert Path(tokenizer.name_or_path).resolve() == tokenizer_path.resolve()
    assert len(tokenizer) == 32100
    assert tokenizer.encode("hello world", add_special_tokens=False) == [21820, 296]
    loader = _loader(MistralEncoderDiffusersLoader)
    selected_bytes = sum(file.stat().st_size for file in (vocab, config, template))
    assert loader.get_size_fs(SimpleNamespace(), model_path, SubModelType.Tokenizer) == selected_bytes
    assert loader._get_host_bytes_needed(SimpleNamespace(), model_path, SubModelType.Tokenizer) == (
        selected_bytes + 130 * 2**20 + 15 * template.stat().st_size
    )


@pytest.mark.parametrize("layout", ["inline", "config-only", "no-vocabulary"])
@pytest.mark.parametrize("optional_sibling", [True, False], ids=["skip-sibling", "strict-root"])
def test_mistral_hf_probe_rejects_external_templates_before_parsing(
    layout: str, optional_sibling: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    model_path = tmp_path / "model"
    model_path.mkdir()
    probe = model_path
    if optional_sibling:
        for name in ("tokenizer_config.json", "tokenizer.json"):
            shutil.copyfile(_T5_TOKENIZER_DIR / name, model_path / name)
        probe = model_path / "tokenizer"
        probe.mkdir()
    if layout == "inline":
        (probe / "tokenizer_config.json").write_text(
            json.dumps({"tokenizer_class": "Qwen2Tokenizer", "vocab": {"<|endoftext|>": 0, "a": 1}})
        )
    else:
        (probe / "config.json").write_text('{"model_type":"qwen2"}')
        if layout == "config-only":
            from transformers import AutoTokenizer, Qwen2Tokenizer

            Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}).backend_tokenizer.save(str(probe / "tokenizer.json"))
            assert AutoTokenizer.from_pretrained(probe, local_files_only=True).encode(
                "a", add_special_tokens=False
            ) == [1]
    external = tmp_path / "shared"
    external.mkdir()
    template = external / "outside-model.jinja"
    template.write_text("{{ messages }}")
    _symlink_or_skip(probe / "additional_chat_templates", external, target_is_directory=True)

    reads = MagicMock(wraps=open)
    monkeypatch.setattr("builtins.open", reads)
    loader = _loader(mistral_encoder.MistralEncoderDiffusersLoader)
    if optional_sibling:
        disk_bytes = sum((model_path / name).stat().st_size for name in ("tokenizer_config.json", "tokenizer.json"))
        assert loader.get_size_fs(SimpleNamespace(), model_path, SubModelType.Tokenizer) == disk_bytes
        assert (
            loader._get_host_bytes_needed(SimpleNamespace(), model_path, SubModelType.Tokenizer)
            == disk_bytes + 130 * 2**20
        )
        tokenizer = mistral_encoder._load_tokenizer_for_model(model_path, MagicMock(), MistralVariantType.Cow)
        assert Path(tokenizer.name_or_path).resolve() == model_path.resolve()
        assert len(tokenizer) == 32100
    else:
        with pytest.raises(ValueError, match="additional_chat_templates"):
            loader._get_host_bytes_needed(SimpleNamespace(), model_path, SubModelType.Tokenizer)
        with pytest.raises(ValueError, match="additional_chat_templates"):
            mistral_encoder._load_tokenizer_for_model(model_path, MagicMock(), MistralVariantType.Cow)
    assert not any(str(args[0]).endswith(template.name) for args, _ in reads.call_args_list)


def test_mistral_gzip_only_sibling_falls_back_to_root_tokenizer(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderDiffusersLoader
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    sibling = tmp_path / "tokenizer"
    sibling.mkdir()
    _file_of_size(sibling / "tokenizer.json.gz", 211)
    _file_of_size(sibling / "tokenizer_config.json", 13)
    root_tokenizer = tmp_path / "tokenizer.json"
    root_config = tmp_path / "tokenizer_config.json"
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer.json", root_tokenizer)
    shutil.copyfile(_T5_TOKENIZER_DIR / "tokenizer_config.json", root_config)
    loader = _loader(MistralEncoderDiffusersLoader)

    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == (
        root_tokenizer.stat().st_size + root_config.stat().st_size
    )
    assert loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == (
        calc_tokenizer_host_bytes_needed_by_fs(tmp_path)
    )
    tokenizer = mistral_encoder._load_tokenizer_for_model(tmp_path, MagicMock(), MistralVariantType.Cow)
    assert len(tokenizer) == 32100
    assert Path(tokenizer.name_or_path).resolve() == tmp_path.resolve()


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_text_llm_sentencepiece_bpe_vocab_is_admitted_before_parsing(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoTokenizer

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    model_path = tmp_path / "xlm-roberta"
    model_path.mkdir()
    vocab = _file_of_size(model_path / "sentencepiece.bpe.model", 4096)
    tokenizer_config = model_path / "tokenizer_config.json"
    tokenizer_config.write_text(json.dumps({"tokenizer_class": "XLMRobertaTokenizer", "added_tokens_decoder": {}}))
    disk_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size
    host_bytes = disk_bytes + 130 * 2**20
    config = TextLLM_Diffusers_Config.model_construct(path=str(model_path), name="xlm-roberta", key="xlm-roberta")
    loader = _loader(TextLLMModelLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    parser = MagicMock(return_value=AutoTokenizer.from_pretrained(_T5_TOKENIZER_DIR, local_files_only=True))
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", parser)
    available = host_bytes if fits else host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    assert loader.get_size_fs(config, model_path, SubModelType.Tokenizer) == disk_bytes
    assert loader._get_host_bytes_needed(config, model_path, SubModelType.Tokenizer) == host_bytes
    if fits:
        loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_called_once()
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("family", ["qwen21", "minimax_h3"])
@pytest.mark.parametrize("load_submodel", [SubModelType.Tokenizer, SubModelType.Processor])
def test_diffusers_tokenizer_override_is_admitted_and_loaded(
    fits: bool, family: str, load_submodel: SubModelType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer

    from invokeai.backend.model_manager.load.model_util import (
        TOKENIZER_RUNTIME_OVERHEAD_BYTES,
        calc_tokenizer_host_bytes_needed_by_fs,
        calc_tokenizer_size_by_fs,
    )

    model_path = tmp_path / family
    submodel = SubModelType.Processor if family == "qwen21" else load_submodel
    tokenizer_path = model_path / submodel.value
    tokenizer_path.mkdir(parents=True)
    override = tokenizer_path / "bundled-tokenizer.json"
    override_data = json.loads((_T5_TOKENIZER_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    override_data["model"]["vocab"].append(["<override>", 0.0])
    override.write_text(json.dumps(override_data))
    config_path = tokenizer_path / "tokenizer_config.json"
    tokenizer_config = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    tokenizer_config["tokenizer_file"] = str(override.resolve())
    tokenizer_config["added_tokens_decoder"] = {}
    config_path.write_text(json.dumps(tokenizer_config))
    tokenizer_config["tokenizer_file"] = override.name
    (tmp_path / override.name).write_text(json.dumps(tokenizer_config))
    model_config = tokenizer_path / "config.json"
    model_config.write_text(json.dumps({"model_type": "t5"}) + " " * 2**20)
    disk_bytes = override.stat().st_size + config_path.stat().st_size + model_config.stat().st_size
    host_bytes = disk_bytes + TOKENIZER_RUNTIME_OVERHEAD_BYTES

    if family == "qwen21":
        from invokeai.backend.model_manager.configs.main import Main_Diffusers_QwenImage21_Config
        from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel

        config = Main_Diffusers_QwenImage21_Config.model_construct(path=str(model_path), name=family, key=family)
        loader = _loader(QwenImage21DiffusersModel)
        size_submodel = load_submodel
    else:
        from invokeai.backend.model_manager.configs.main import Main_Diffusers_MiniMaxH3_Config
        from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3DiffusersModel, TorchDevice

        config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(model_path), name=family, key=family)
        loader = _loader(MiniMaxH3DiffusersModel)
        size_submodel = load_submodel
        monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: torch.device("cpu"))
        monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.float32)

    loader._app_config = SimpleNamespace(models_path=tmp_path, log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    loader._get_execution_device = lambda *_args: torch.device("cpu")
    parser_cls = AutoTokenizer if load_submodel is SubModelType.Tokenizer else AutoProcessor
    parser = (
        MagicMock(wraps=parser_cls.from_pretrained)
        if load_submodel is SubModelType.Tokenizer
        else MagicMock(return_value=object())
    )
    monkeypatch.setattr(parser_cls, "from_pretrained", parser)
    available = host_bytes if fits else host_bytes - 1
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: True,
        make_room=MagicMock(
            side_effect=lambda _size, *, host_bytes_needed: SimpleNamespace(
                ram_headroom_satisfied=host_bytes_needed <= available
            )
        ),
        put=MagicMock(return_value=None),
    )

    assert loader.get_size_fs(config, model_path, size_submodel) == disk_bytes
    assert loader._get_host_bytes_needed(config, model_path, size_submodel) == host_bytes
    assert (
        calc_tokenizer_size_by_fs(
            model_path,
            submodel.value,
            include_model_config=True,
            allow_tokenizer_file_override=True,
        )
        == disk_bytes
    )
    assert (
        calc_tokenizer_host_bytes_needed_by_fs(
            model_path,
            submodel.value,
            include_model_config=True,
            allow_tokenizer_file_override=True,
        )
        == host_bytes
    )

    if fits:
        loader._load_and_cache(config, load_submodel)
        parser.assert_called_once_with(
            tokenizer_path,
            local_files_only=True,
            tokenizer_file=str(override.resolve()),
        )
        if load_submodel is SubModelType.Tokenizer:
            tokenizer = loader._ram_cache.put.call_args.kwargs["model"]
            assert tokenizer.convert_tokens_to_ids("<override>") != tokenizer.unk_token_id
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, load_submodel)
        parser.assert_not_called()
        loader._ram_cache.put.assert_not_called()
