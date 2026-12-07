import base64
import functools
import gzip
import json
import logging
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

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
    expected = len(b"tokenizer asset") + QWEN35_TOKENIZER_RUNTIME_OVERHEAD_BYTES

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


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_text_llm_tekken_tokenizer_admission_precedes_real_parser(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from tokenizers import Tokenizer, models

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders import text_llm as loader_module
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from tests.backend.model_manager.load.test_mistral_tokenizer_ladder import _write_valid_tekken

    model_path = tmp_path / "mistral"
    model_path.mkdir()
    (model_path / "config.json").write_text('{"model_type": "mistral3"}', encoding="utf-8")
    tekken = model_path / "tekken.json"
    _write_valid_tekken(tekken)
    tokenizer_json = model_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"[UNK]": 0, "decoy": 1}, unk_token="[UNK]")).save(str(tokenizer_json))
    disk_bytes = tekken.stat().st_size + tokenizer_json.stat().st_size
    expected_host_bytes = tekken.stat().st_size + 130 * 2**20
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
    else:
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, SubModelType.Tokenizer)
        assert parser_results == []
        loader._ram_cache.put.assert_not_called()

    loader._ram_cache.make_room.assert_called_once_with(disk_bytes, host_bytes_needed=expected_host_bytes)


def _write_nested_t5_tokenizer(
    model_path: Path, *, config_target: Path | None = None, oversized: bool = False
) -> tuple[Path, Path]:
    tokenizer_config = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text())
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


@pytest.mark.parametrize("linked", [False, True], ids=["direct-config", "linked-config"])
def test_text_llm_oversized_tokenizer_config_loads_without_host_admission(linked: bool, tmp_path: Path):
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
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
    loader._ram_cache = SimpleNamespace(
        get_with_first_use_claim=MagicMock(side_effect=[IndexError, IndexError, (object(), None)]),
        shared_cpu_weights=None,
        execution_device=torch.device("cpu"),
        host_admission_applies=lambda: False,
        make_room=MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=True)),
        put=MagicMock(),
    )

    loader._load_and_cache(config, SubModelType.Tokenizer)

    loaded_tokenizer = loader._ram_cache.put.call_args.kwargs["model"]
    assert type(loaded_tokenizer).__name__ == "T5Tokenizer"
    assert len(loaded_tokenizer) == 32100
    assert loader._ram_cache.make_room.call_count == 1


@pytest.mark.parametrize("asset", ["text-llm-vocab", "text-llm-config", "t5-config", "text-llm-bpe", "text-llm-llama"])
@pytest.mark.parametrize("admission", ["exact-fit", "one-byte-short", "disabled"])
def test_linked_tokenizer_assets_are_admitted_and_parsed(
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
    if asset in {"text-llm-bpe", "text-llm-llama"}:
        shared = tmp_path / "shared"
        shared.mkdir()
        if asset == "text-llm-bpe":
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
        for vocab_file in vocab_files:
            _symlink_or_skip(tokenizer_path / vocab_file.name, vocab_file)
        tokenizer_config = tokenizer_path / "tokenizer_config.json"
        tokenizer_config.write_text(
            json.dumps({"tokenizer_class": expected_class, "fast_tokenizer_files": ["tokenizer.json"]})
        )
        disk_bytes = sum(file.stat().st_size for file in (*vocab_files, tokenizer_config))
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
        disk_bytes = tokenizer_config.stat().st_size + (tokenizer_path / "special_tokens_map.json").stat().st_size
        vocab_files = (vocab,)
    host_bytes = sum(file.stat().st_size for file in (*vocab_files, tokenizer_config)) + 130 * 2**20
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
    loader._ram_cache.make_room.assert_called_once_with(
        disk_bytes, host_bytes_needed=disk_bytes if admission == "disabled" else host_bytes
    )


@pytest.mark.parametrize("loader_kind", ["text-llm", "gemma2"])
@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_transformers_native_tokenizer_admission_ignores_gzip_decoy(
    loader_kind: str, fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from transformers import AutoTokenizer

    from invokeai.backend.model_manager.configs.gemma2_encoder import Gemma2Encoder_Gemma2Encoder_Config
    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader

    config_cls, loader_cls = (
        (TextLLM_Diffusers_Config, TextLLMModelLoader)
        if loader_kind == "text-llm"
        else (Gemma2Encoder_Gemma2Encoder_Config, Gemma2EncoderLoader)
    )
    vocab = tmp_path / "tokenizer.model"
    shutil.copyfile(_T5_SENTENCEPIECE_FIXTURE, vocab)
    tokenizer_config = tmp_path / "tokenizer_config.json"
    tokenizer_config.write_text('{"tokenizer_class": "LlamaTokenizer", "fast_tokenizer_files": ["tokenizer.json"]}')
    gzip_decoy = tmp_path / "tokenizer.json.gz"
    gzip_decoy.write_bytes(gzip.compress(b"{}"))
    host_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size + 130 * 2**20
    disk_bytes = vocab.stat().st_size + tokenizer_config.stat().st_size + gzip_decoy.stat().st_size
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
    config = _file_of_size(model_path / "tokenizer_config.json", 11)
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


def test_mistral_embedded_safetensors_tokenizer_size_uses_tensor_metadata(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    import torch
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder

    checkpoint = tmp_path / "mistral.safetensors"
    save_file({"tekken_model": torch.zeros(17, dtype=torch.uint8)}, str(checkpoint))

    monkeypatch.setattr(mistral_encoder, "_extract_tekken_bytes", lambda _path: (_ for _ in ()).throw(AssertionError()))
    loader = _loader(MistralEncoderCheckpointLoader)

    assert loader.get_size_fs(SimpleNamespace(), checkpoint, SubModelType.Tokenizer) == 17
    assert loader._get_host_bytes_needed(SimpleNamespace(), checkpoint, SubModelType.Tokenizer) == 17 * 8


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
    (tmp_path / "tokenizer.json").write_bytes(b"root-tokenizer" * 62)
    (tmp_path / "chat_template.json").write_bytes(b"root-template")
    loader = _loader(MistralEncoderDiffusersLoader)

    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == (
        len(b"root-tokenizer") * 62 + (tmp_path / "chat_template.json").stat().st_size
    )
    assert loader._get_host_bytes_needed(
        SimpleNamespace(), tmp_path, SubModelType.Tokenizer
    ) == calc_tokenizer_host_bytes_needed_by_fs(tmp_path, include_chat_template_json=True)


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
    assert loader._get_host_bytes_needed(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == expected + 130 * 2**20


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
    assert loader._get_host_bytes_needed(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == expected + 130 * 2**20


@pytest.mark.parametrize(
    "sibling_config",
    [
        pytest.param(
            '{"fast_tokenizer_files": ["tokenizer.json", "tokenizer.5.10.4/tokenizer.json"]}',
            id="malformed-fast-file",
        ),
        pytest.param('{"metadata": ' + "9" * 5000 + "}", id="oversized-integer"),
        pytest.param('{"metadata": ' + "[" * 16000 + "0" + "]" * 16000 + "}", id="deeply-nested-json"),
    ],
)
def test_mistral_malformed_nested_fast_file_does_not_mask_valid_root_tokenizer(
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
    expected_disk = (model_dir / "tokenizer.json").stat().st_size + (model_dir / "tokenizer_config.json").stat().st_size
    assert loader.get_size_fs(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == expected_disk
    assert loader._get_host_bytes_needed(SimpleNamespace(), model_dir, SubModelType.Tokenizer) == (
        expected_disk + 130 * 2**20
    )


def test_mistral_checkpoint_without_embedded_tokenizer_admits_hf_fallback_before_parser(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from safetensors.torch import save_file

    from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Checkpoint_Config
    from invokeai.backend.model_manager.load.model_loaders import mistral_encoder
    from invokeai.backend.model_manager.taxonomy import MistralVariantType

    checkpoint = tmp_path / "mistral_without_tekken.safetensors"
    save_file({"model.embed_tokens.weight": torch.ones(1)}, checkpoint)
    config = MistralEncoder_Checkpoint_Config.model_construct(
        path=str(checkpoint), name="mistral", key="mistral", variant=MistralVariantType.Cow
    )
    loader = _loader(MistralEncoderCheckpointLoader)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader.config_check = None
    loader._get_model_path = lambda model_config: Path(model_config.path)
    hf_fallback_parser = MagicMock(return_value=object())
    monkeypatch.setattr(mistral_encoder, "_load_tokenizer_from_hf", hf_fallback_parser)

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

    assert loader.get_size_fs(config, checkpoint, SubModelType.Tokenizer) == 0

    # The real model-path wrapper must recognize this valid checkpoint as having no embedded
    # Tekken payload and dispatch to the canonical HuggingFace fallback.
    fallback_tokenizer = object()
    hf_fallback_parser.return_value = fallback_tokenizer
    assert (
        mistral_encoder._load_tokenizer_for_model(checkpoint, loader._logger, MistralVariantType.Cow)
        is fallback_tokenizer
    )
    hf_fallback_parser.assert_called_once()
    hf_fallback_parser.reset_mock()

    with pytest.raises(torch.OutOfMemoryError, match="host memory"):
        loader._load_and_cache(config, SubModelType.Tokenizer)

    assert loader._ram_cache.make_room.call_args.kwargs["host_bytes_needed"] > 0
    hf_fallback_parser.assert_not_called()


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

    assert loader.get_size_fs(SimpleNamespace(), tmp_path, SubModelType.Tokenizer) == len(b"tokenizer") + len(b"config")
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


def test_flux_sdnq_t5_sentencepiece_host_estimate_uses_resolved_submodel_path(tmp_path: Path):
    from invokeai.backend.model_manager.load.model_loaders.flux import FluxSDNQDiffusersModel

    selected = tmp_path / "custom_t5_tokenizer"
    selected.mkdir()
    vocab_bytes = len(b"selected-vocab")
    (selected / "spiece.model").write_bytes(b"selected-vocab")
    decoy = tmp_path / SubModelType.Tokenizer2.value
    decoy.mkdir()
    (decoy / "spiece.model").write_bytes(b"wrong tokenizer" * 100)
    config = SimpleNamespace(
        path=str(tmp_path),
        submodels={SubModelType.Tokenizer2: SimpleNamespace(path_or_prefix=selected.name)},
        repo_variant=None,
    )
    loader = _loader(FluxSDNQDiffusersModel)

    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer2) == 0
    assert loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer2) == vocab_bytes + 130 * 2**20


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
    expected_disk_bytes = (
        canonical_tokenizer.stat().st_size if include_canonical else 0
    ) + tokenizer_config.stat().st_size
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


def test_local_t5_future_versioned_tokenizer_without_canonical_vocab_is_zero(tmp_path: Path):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.5.10.5.json").write_bytes(b"future tokenizer")
    (tokenizer_dir / "tokenizer_config.json").write_text(
        json.dumps({"fast_tokenizer_files": ["tokenizer.5.10.5.json"]})
    )
    loader = _loader(T5EncoderCheckpointModel)

    assert loader._get_host_bytes_needed(SimpleNamespace(path=str(tmp_path)), tmp_path, SubModelType.Tokenizer2) == 0


def test_local_t5_malformed_tokenizer_config_keeps_direct_estimate(tmp_path: Path):
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_bytes(b"canonical")
    (tokenizer_dir / "tokenizer.5.10.4.json").write_bytes(b"unselected" * 100)
    tokenizer_config = tokenizer_dir / "tokenizer_config.json"
    tokenizer_config.write_bytes(b"{")
    expected = sum(file.stat().st_size for file in (tokenizer_dir / "tokenizer.json", tokenizer_config)) + 130 * 2**20
    loader = _loader(T5EncoderCheckpointModel)

    assert (
        loader._get_host_bytes_needed(SimpleNamespace(path=str(tmp_path)), tmp_path, SubModelType.Tokenizer2)
        == expected
    )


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
    assert loader._ram_cache.make_room.call_count == (0 if host_admission else 1)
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
def test_sdnq_t5_tokenizer_sizes_sibling_assets(tmp_path: Path, submodel_type: SubModelType, inline: bool):
    text_encoder_dir = tmp_path / "text_encoder_2"
    text_encoder_dir.mkdir()
    (text_encoder_dir / "config.json").write_text("{}")
    tokenizer_dir = tmp_path / "tokenizer_2"
    tokenizer_dir.mkdir()
    (tokenizer_dir / "tokenizer.json").write_bytes(b"tokenizer")
    loader = _loader(T5EncoderSDNQLoader)
    config = T5Encoder_SDNQ_Config.model_construct(path=str(text_encoder_dir), name="t5")

    model_path = text_encoder_dir if inline else tmp_path
    assert loader.get_size_fs(config, model_path, submodel_type) == len(b"tokenizer")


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
def test_tokenizer_snapshot_symlinks_are_admitted_and_loaded_by_t5(
    fits: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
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
    _symlink_or_skip(snapshot / "tokenizer.json", Path("../../blobs/root-decoy.json"))
    _symlink_or_skip(snapshot / "tokenizer_config.json", Path("../../blobs/tokenizer-config.json"))
    _symlink_or_skip(snapshot / "tokenizers" / "tokenizer.5.10.4.json", Path("../../../blobs/selected-tokenizer.json"))
    _symlink_or_skip(tmp_path / "tokenizer_2", snapshot)

    expected_disk_bytes = root_blob.stat().st_size + config_blob.stat().st_size
    expected_host_bytes = (
        selected_blob.stat().st_size + config_blob.stat().st_size + additional_template.stat().st_size + 130 * 2**20
    )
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
    tokenizer_config_data = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text())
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
    tokenizer_config_data = json.loads((_T5_TOKENIZER_DIR / "tokenizer_config.json").read_text())
    tokenizer_config_data["fast_tokenizer_files"] = ["tokenizer.json", "../tokenizer.5.10.4.json"]
    (tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(tokenizer_config_data))

    config = T5Encoder_T5Encoder_Config.model_construct(path=str(tmp_path), name="t5", key="t5")
    loader = _loader(T5EncoderCheckpointModel)
    assert calc_tokenizer_host_bytes_needed_by_fs(tokenizer_dir) == 0
    with pytest.raises(ValueError, match="tokenizer.5.10.4.json"):
        loader._get_host_bytes_needed(config, tmp_path, SubModelType.Tokenizer2)


@pytest.mark.parametrize("target_kind", ["absolute", "traversal", "other-repo", "directory", "parent-directory"])
def test_tokenizer_snapshot_symlinks_reject_unsafe_targets(tmp_path: Path, target_kind: str):
    repo = tmp_path / "hf-repo"
    blobs = repo / "blobs"
    snapshot = repo / "snapshots" / "revision"
    blobs.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    if target_kind in {"absolute", "traversal"}:
        outside = _file_of_size(tmp_path / "tokenizer.5.10.4.json", 19)
        candidate = str(outside) if target_kind == "absolute" else "../tokenizer.5.10.4.json"
        (snapshot / "tokenizer_config.json").write_text(json.dumps({"fast_tokenizer_files": [candidate]}))
    elif target_kind == "other-repo":
        other_blobs = tmp_path / "other-repo" / "blobs"
        other_blobs.mkdir(parents=True)
        outside = _file_of_size(other_blobs / "tokenizer.json", 19)
        _symlink_or_skip(snapshot / "tokenizer.json", outside)
        (snapshot / "tokenizer_config.json").write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.json"]}))
    elif target_kind == "directory":
        target = blobs / "tokenizer-dir"
        target.mkdir()
        _symlink_or_skip(snapshot / "tokenizer.json", Path("../../blobs/tokenizer-dir"))
        (snapshot / "tokenizer_config.json").write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.json"]}))
    else:
        alias = snapshot / "blob-alias"
        _symlink_or_skip(alias, blobs, target_is_directory=True)
        _symlink_or_skip(snapshot / "tokenizer.json", Path("blob-alias/tokenizer.json"))
        (blobs / "tokenizer.json").write_bytes(b"through-alias")
        (snapshot / "tokenizer_config.json").write_text(json.dumps({"fast_tokenizer_files": ["tokenizer.json"]}))

    assert calc_tokenizer_host_bytes_needed_by_fs(snapshot) == 0


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("template_format", ["processor-json", "linked-jinja"])
def test_text_processor_admits_consumed_chat_template_bytes(
    fits: bool, template_format: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    from transformers import AutoProcessor, AutoTokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
    from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
    from invokeai.backend.model_manager.taxonomy import SubModelType
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer

    tokenizer = load_bundled_qwen3_vl_tokenizer()
    processor_dir = tmp_path / "qwen3-vl"
    processor_dir.mkdir()
    tokenizer.save_pretrained(processor_dir)
    Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
    ).save_pretrained(processor_dir)
    loader = _loader(TextLLMModelLoader)
    config = SimpleNamespace(path=str(processor_dir))
    expected_template = "{{ messages }}"
    jinja_path = processor_dir / "chat_template.jinja"
    jinja_path.unlink(missing_ok=True)
    tokenizer_host = loader._get_host_bytes_needed(config, processor_dir, SubModelType.Tokenizer)
    processor_host = loader._get_host_bytes_needed(config, processor_dir, SubModelType.Processor)
    assert tokenizer_host == processor_host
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
    processor_host += chat_template_path.stat().st_size

    parsed_tokenizer = AutoTokenizer.from_pretrained(processor_dir, local_files_only=True)
    assert len(parsed_tokenizer) == len(tokenizer)
    if template_format == "linked-jinja":
        assert parsed_tokenizer.chat_template == expected_template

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
    assert loader._get_host_bytes_needed(config, processor_dir, SubModelType.Tokenizer) == tokenizer_host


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
    config = _file_of_size(tokenizer_dir / "tokenizer_config.json", 7)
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
    config_data = json.loads((_T5_TOKENIZER_DIR / config.name).read_text())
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
        selected_bytes + 130 * 2**20
    )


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
