"""Cold tokenizer admission uses measured allowances, without changing the native parser."""

import builtins
import io
import json
import os
import shutil
from pathlib import Path
from unittest.mock import MagicMock

import gguf
import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import GemmaTokenizer

from invokeai.backend.model_manager.configs.gemma2_encoder import (
    Gemma2Encoder_Gemma2Encoder_Config,
    Gemma2Encoder_GGUF_Config,
)
from invokeai.backend.model_manager.configs.gemma4_encoder import (
    Gemma4Encoder_Gemma4Encoder_LTX2_Config,
    Gemma4Encoder_GGUF_LTX2_Config,
)
from invokeai.backend.model_manager.configs.main import (
    Main_Diffusers_Flux3_Config,
    Main_Diffusers_Ideogram4_Config,
    Main_Diffusers_Krea2_Config,
    Main_Diffusers_MiniMaxH3_Config,
    Main_Diffusers_MossImage_Config,
    Main_Diffusers_QwenImage21_Config,
    Main_Diffusers_Wan_Config,
)
from invokeai.backend.model_manager.configs.mistral_encoder import (
    MistralEncoder_Checkpoint_Config,
    MistralEncoder_Diffusers_Config,
    MistralEncoder_GGUF_Config,
)
from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_encoder import (
    Qwen3Encoder_Checkpoint_Config,
    Qwen3Encoder_Qwen3Encoder_Config,
)
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import Qwen3VLEncoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.t5_encoder import (
    T5Encoder_Checkpoint_Config,
    T5Encoder_GGUF_Config,
    T5Encoder_SDNQ_Config,
    T5Encoder_T5Encoder_Config,
)
from invokeai.backend.model_manager.configs.text_llm import TextLLM_Checkpoint_Config, TextLLM_Diffusers_Config
from invokeai.backend.model_manager.configs.wan_t5_encoder import WanT5Encoder_WanT5Encoder_Config
from invokeai.backend.model_manager.load.model_loaders.flux import (
    T5EncoderCheckpointModel,
    T5EncoderGGUFModel,
    T5EncoderSDNQLoader,
    T5EncoderSingleFileLoader,
)
from invokeai.backend.model_manager.load.model_loaders.flux3 import Flux3DiffusersModel
from invokeai.backend.model_manager.load.model_loaders.gemma2_encoder import (
    Gemma2EncoderGGUFLoader,
    Gemma2EncoderLoader,
)
from invokeai.backend.model_manager.load.model_loaders.ideogram4 import Ideogram4DiffusersModel
from invokeai.backend.model_manager.load.model_loaders.krea2 import Krea2DiffusersModel, Qwen3VLEncoderCheckpointLoader
from invokeai.backend.model_manager.load.model_loaders.ltx2 import LTX2Gemma4EncoderGGUFModel, LTX2Gemma4EncoderModel
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3DiffusersModel
from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import (
    MistralEncoderCheckpointLoader,
    MistralEncoderDiffusersLoader,
    MistralEncoderGGUFLoader,
)
from invokeai.backend.model_manager.load.model_loaders.moss_image import MossImageDiffusersModel
from invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder import Qwen35EncoderCheckpointLoader
from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel
from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMCheckpointLoader, TextLLMModelLoader
from invokeai.backend.model_manager.load.model_loaders.wan import WanDiffusersModel, WanT5EncoderLoader
from invokeai.backend.model_manager.load.model_loaders.z_image import (
    Qwen3EncoderCheckpointLoader,
    Qwen3EncoderLoader,
)
from invokeai.backend.model_manager.load.model_util import TOKENIZER_RUNTIME_OVERHEAD_BYTES
from invokeai.backend.model_manager.taxonomy import MistralVariantType, SubModelType
from invokeai.backend.quantization.gguf import loaders as gguf_loaders
from invokeai.backend.qwen3.qwen3_tokenizer import load_bundled_qwen3_tokenizer
from invokeai.backend.qwen3_5.qwen3_5_encoder import load_bundled_qwen3_5_tokenizer
from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer
from invokeai.backend.t5.t5_tokenizer import _TOKENIZER_DIR as T5_TOKENIZER_DIR
from invokeai.backend.t5.t5_tokenizer import load_bundled_t5_tokenizer
from tests.backend.model_manager.load.gemma4_gguf_fixture import tokenizer_files, write_gemma4_gguf
from tests.fixtures.tokenizer_admission import AdmissionCache, make_loader

MIB = 2**20


def admit_local_tokenizer(config, loader_cls, submodel, admission, *, disk_bytes, measured_mib):
    cache = AdmissionCache(integrated=admission != "dedicated", headroom=(64 if admission == "short" else 1024) * MIB)
    loader = make_loader(loader_cls, cache)
    parser = MagicMock(wraps=loader._load_model)
    loader._load_model = parser

    loaded = None
    if admission == "short":
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel)
        parser.assert_not_called()
        assert cache.model is None
    else:
        loaded, _ = loader._load_and_cache(config, submodel)
        assert loaded is cache.model
        cache.headroom = 0
        assert loader._load_and_cache(config, submodel)[0] is loaded
        parser.assert_called_once()

    [(size, host)] = cache.requests
    assert size == disk_bytes
    assert host == size if admission == "dedicated" else host >= disk_bytes + measured_mib * MIB
    if loaded is not None:
        # No process-wide reuse for local vocabularies: a different cache owns a fresh parser.
        warm_cache = AdmissionCache(integrated=cache.integrated, headroom=64 * MIB)
        warm_loader = make_loader(loader_cls, warm_cache)
        if cache.integrated:
            with pytest.raises(torch.OutOfMemoryError, match="host memory"):
                warm_loader._load_and_cache(config, submodel)
            assert warm_cache.model is None
        else:
            warm, _ = warm_loader._load_and_cache(config, submodel)
            assert warm is not loaded
        assert warm_cache.requests == [(size, host)]
    return loaded


@pytest.mark.parametrize(
    "loader_cls, config_cls, submodel, model_type, measured_mib",
    [
        (TextLLMModelLoader, TextLLM_Diffusers_Config, SubModelType.Tokenizer, "gemma3", 307),
        # The same LTX-2 Gemma4 assets also parse through generic TextLLM: peak 436.79 MiB
        # minus 30.70 MiB tokenizer files, rounded up to 407 MiB.
        (TextLLMModelLoader, TextLLM_Diffusers_Config, SubModelType.Tokenizer, "gemma4_unified_text", 407),
        (Gemma2EncoderLoader, Gemma2Encoder_Gemma2Encoder_Config, SubModelType.Tokenizer, "gemma2", 256),
        (T5EncoderCheckpointModel, T5Encoder_T5Encoder_Config, SubModelType.Tokenizer2, None, 38),
        (Qwen3EncoderLoader, Qwen3Encoder_Qwen3Encoder_Config, SubModelType.Tokenizer, "qwen3", 119),
    ],
    ids=["gemma3-text-llm", "gemma4-text-llm", "gemma2", "t5", "qwen3-folder"],
)
@pytest.mark.parametrize("layout", ["oversized", "stale-override", "stale-vocab"])
@pytest.mark.parametrize("admission", ["integrated", "dedicated", "short"])
def test_valid_local_tokenizers_keep_native_loading(
    tmp_path, monkeypatch, loader_cls, config_cls, submodel, model_type, measured_mib, layout, admission
):
    folder = tmp_path / submodel.value if submodel is SubModelType.Tokenizer2 else tmp_path
    if submodel is SubModelType.Tokenizer2:
        shutil.copytree(T5_TOKENIZER_DIR, folder)
    else:
        GemmaTokenizer(vocab={"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "music": 4}).save_pretrained(folder)
        (folder / "config.json").write_text(json.dumps({"model_type": model_type}))
    metadata = folder / "tokenizer_config.json"
    config_data = json.loads(metadata.read_text())
    if layout == "oversized":
        config_data["padding_metadata"] = "x" * (1600 * 1024)
    else:
        config_data["vocab_file" if layout == "stale-vocab" else "tokenizer_file"] = str(
            tmp_path / "old-install" / "tokenizer.json"
        )
    metadata.write_text(json.dumps(config_data))
    disk_bytes = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
    # The tokenizer submodel must not reserve the whole encoder's weight file.
    (tmp_path / "model.safetensors").write_bytes(b"weights" * 1000)
    config = config_cls.model_construct(path=str(tmp_path), name="local", key="local")
    cache = AdmissionCache(integrated=admission != "dedicated", headroom=0 if admission == "short" else 512 * MIB)
    loader = make_loader(loader_cls, cache)
    parser = MagicMock(wraps=loader._load_model)
    monkeypatch.setattr(loader, "_load_model", parser)

    if admission == "short":
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel)
        parser.assert_not_called()
        assert cache.model is None
    else:
        loaded, _ = loader._load_and_cache(config, submodel)
        assert loaded is cache.model
        assert loaded.encode("music")
        parser.assert_called_once()

    size, host = cache.requests[0]
    assert size == disk_bytes > 0
    if admission == "dedicated":
        assert host == size
    else:
        assert host >= disk_bytes + measured_mib * MIB


@pytest.mark.parametrize(
    "loader_cls, config_cls, folder_name, submodel, measured_mib",
    [
        (TextLLMModelLoader, TextLLM_Diffusers_Config, "", SubModelType.Processor, 119),
        (QwenImage21DiffusersModel, Main_Diffusers_QwenImage21_Config, "processor", SubModelType.Tokenizer, 119),
        (QwenImage21DiffusersModel, Main_Diffusers_QwenImage21_Config, "processor", SubModelType.Processor, 119),
        (MiniMaxH3DiffusersModel, Main_Diffusers_MiniMaxH3_Config, "tokenizer", SubModelType.Tokenizer, 119),
        (MiniMaxH3DiffusersModel, Main_Diffusers_MiniMaxH3_Config, "processor", SubModelType.Processor, 119),
        (Flux3DiffusersModel, Main_Diffusers_Flux3_Config, "text_encoder", SubModelType.Tokenizer, 119),
        (Krea2DiffusersModel, Main_Diffusers_Krea2_Config, "tokenizer", SubModelType.Processor, 119),
        (MistralEncoderDiffusersLoader, MistralEncoder_Diffusers_Config, "tokenizer", SubModelType.Tokenizer, 104),
        (WanT5EncoderLoader, WanT5Encoder_WanT5Encoder_Config, "text_encoder", SubModelType.Tokenizer, 479),
        (WanDiffusersModel, Main_Diffusers_Wan_Config, "tokenizer", SubModelType.Tokenizer, 479),
        (Ideogram4DiffusersModel, Main_Diffusers_Ideogram4_Config, "tokenizer", SubModelType.Tokenizer, 110),
        # Publisher revision 85975793: 316.77 MiB parser peak minus 19.07 MiB tokenizer files.
        (MossImageDiffusersModel, Main_Diffusers_MossImage_Config, "tokenizer", SubModelType.Tokenizer, 298),
        (Qwen3EncoderLoader, Qwen3Encoder_Qwen3Encoder_Config, "", SubModelType.Tokenizer, 119),
        (Qwen3EncoderLoader, Qwen3Encoder_Qwen3Encoder_Config, "tokenizer", SubModelType.Tokenizer, 119),
    ],
    ids=[
        "text-processor",
        "qwen21-tokenizer",
        "qwen21-processor",
        "minimax-tokenizer",
        "minimax-processor",
        "flux3",
        "krea-processor",
        "mistral",
        "wan-encoder",
        "wan-pipeline",
        "ideogram4",
        "moss-image",
        "qwen3-folder",
        "qwen3-folder-nested",
    ],
)
@pytest.mark.parametrize("admission", ["integrated", "dedicated", "short"])
def test_family_admission_uses_tokenizer_and_processor_files(
    tmp_path, monkeypatch, loader_cls, config_cls, folder_name, submodel, measured_mib, admission
):
    from transformers import Qwen2Tokenizer, Qwen2VLImageProcessor, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    if loader_cls is MistralEncoderDiffusersLoader:
        from invokeai.backend.model_manager.load.model_loaders import mistral_encoder

        monkeypatch.setattr(
            mistral_encoder,
            "_load_tokenizer_from_hf",
            MagicMock(side_effect=AssertionError("Unexpected remote fallback")),
        )
    folder = tmp_path / folder_name
    folder.mkdir(exist_ok=True)
    if loader_cls is Qwen3EncoderLoader and folder_name:
        (tmp_path / "text_encoder").mkdir()  # what makes the folder the nested layout
    if loader_cls in (WanDiffusersModel, WanT5EncoderLoader, MistralEncoderDiffusersLoader):
        shutil.copytree(T5_TOKENIZER_DIR, folder, dirs_exist_ok=True)
    else:
        tokenizer = Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1})
        processor = Qwen3VLProcessor(
            image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2),
            tokenizer=tokenizer,
            video_processor=Qwen3VLVideoProcessor(),
        )
        if submodel is SubModelType.Processor:
            processor.save_pretrained(folder)
        else:
            tokenizer.save_pretrained(folder)
    # Stale native vocab paths are ignored by Transformers when canonical files exist.
    metadata = folder / "tokenizer_config.json"
    metadata.write_text(json.dumps(json.loads(metadata.read_text()) | {"vocab_file": str(tmp_path / "old.model")}))
    disk_bytes = sum(p.stat().st_size for p in folder.iterdir() if p.is_file())
    (folder / "model.safetensors").write_bytes(b"not a tokenizer weight file")
    config = config_cls.model_construct(
        path=str(tmp_path), name="family", key="family", variant=MistralVariantType.Mistral24B
    )
    iterdir = Path.iterdir
    scans = []

    def count_scan(path):
        if path == folder:
            scans.append(path)
        return iterdir(path)

    monkeypatch.setattr(Path, "iterdir", count_scan)
    loaded = admit_local_tokenizer(
        config, loader_cls, submodel, admission, disk_bytes=disk_bytes, measured_mib=measured_mib
    )
    if admission == "short":
        # Before any parsing, one file scan provides both reservation estimates.
        assert len(scans) == 1
    else:
        tokenizer = loaded.tokenizer if submodel is SubModelType.Processor else loaded
        assert tokenizer.encode("a", add_special_tokens=False)


@pytest.mark.parametrize("integrated", [True, False])
@pytest.mark.parametrize("directory_exists", [True, False])
def test_empty_tokenizer_assets_still_reserve_cold_parser_allowance(tmp_path, integrated, directory_exists):
    config = Main_Diffusers_MiniMaxH3_Config.model_construct(path=str(tmp_path), name="empty")
    if directory_exists:
        (tmp_path / "tokenizer").mkdir()
    loader = make_loader(MiniMaxH3DiffusersModel, AdmissionCache(integrated=integrated, headroom=0))
    assert loader._get_load_size_estimates(config, tmp_path, SubModelType.Tokenizer, include_host=integrated) == (
        0,
        130 * MIB if integrated else None,
    )


@pytest.mark.parametrize("integrated", [True, False])
def test_missing_sdnq_tokenizer_directory_has_no_parser_allowance(tmp_path, integrated):
    encoder = tmp_path / "text_encoder_2"
    encoder.mkdir()
    (encoder / "config.json").write_text("{}")
    config = T5Encoder_SDNQ_Config.model_construct(path=str(tmp_path), name="missing")
    loader = make_loader(T5EncoderSDNQLoader, AdmissionCache(integrated=integrated, headroom=0))

    # SDNQ rejects a missing tokenizer directory before parsing; no cold allowance is needed.
    assert loader._get_load_size_estimates(config, tmp_path, SubModelType.Tokenizer2, include_host=integrated) == (
        0,
        0 if integrated else None,
    )


def test_ltx2_unspecified_submodel_retains_cache_only_estimate(tmp_path):
    folder = tmp_path / "assets"
    folder.mkdir()
    (folder / "tokenizer.json").write_bytes(b"tokenizer")
    (folder / "encoder.safetensors").write_bytes(b"weights")
    config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(
        path=str(tmp_path), subfolder="assets", name="folder", weight_file="encoder.safetensors"
    )
    loader = make_loader(LTX2Gemma4EncoderModel, AdmissionCache(integrated=True, headroom=0))
    assert loader.get_size_fs(config, tmp_path) == 9
    assert loader._get_host_bytes_needed(config, tmp_path) is None
    assert loader._get_load_size_estimates(config, tmp_path, include_host=True) == (9, None)


@pytest.mark.parametrize(
    "asset_type",
    [None, gguf.GGMLQuantizationType.I8, gguf.GGMLQuantizationType.I16],
    ids=["folder", "gguf-i8", "gguf-i16"],
)
@pytest.mark.parametrize("admission", ["integrated", "dedicated", "short"])
def test_ltx2_gemma4_tokenizer_admission(tmp_path, monkeypatch, asset_type, admission):
    files = tokenizer_files()
    disk_bytes = sum(len(content) for content in files.values())
    if asset_type is not None:
        if asset_type is gguf.GGMLQuantizationType.I16:
            disk_bytes *= 2
        path = tmp_path / "encoder.gguf"
        write_gemma4_gguf(path, asset_type=asset_type)
        loader_cls = LTX2Gemma4EncoderGGUFModel
        config = Gemma4Encoder_GGUF_LTX2_Config.model_construct(path=str(path), name="packed", key="packed")
        reader = MagicMock(wraps=gguf_loaders._open_gguf_reader)
        monkeypatch.setattr(gguf_loaders, "_open_gguf_reader", reader)
    else:
        folder = tmp_path / "gemma4"
        folder.mkdir()
        for name, content in files.items():
            (folder / name).write_bytes(content)
        (folder / "encoder.safetensors").write_bytes(b"weights")
        loader_cls = LTX2Gemma4EncoderModel
        config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(
            path=str(tmp_path), subfolder="gemma4", weight_file="encoder.safetensors", name="folder", key="folder"
        )
    # DeepBeepMeep/LTX-2 1798f80b: 437.62 MiB parser peak minus 30.70 MiB tokenizer files.
    tokenizer = admit_local_tokenizer(
        config, loader_cls, SubModelType.Tokenizer, admission, disk_bytes=disk_bytes, measured_mib=407
    )
    if admission != "short":
        assert tokenizer.encode("w1 w2") == [7, 8]

    if asset_type is not None:
        # One header read per new cache admission, plus one payload read for a successful load;
        # same-cache hits do not read. The fresh cache is short on integrated, but loads on dedicated.
        assert reader.call_count == {"integrated": 3, "dedicated": 4, "short": 1}[admission]


@pytest.mark.parametrize(
    "asset_type, packed_multiplier", [(gguf.GGMLQuantizationType.I8, 1), (gguf.GGMLQuantizationType.I16, 2)]
)
def test_ltx2_packed_tokenizer_accounts_for_retained_assets(tmp_path, asset_type, packed_multiplier):
    files = tokenizer_files()
    folder = tmp_path / "gemma4"
    folder.mkdir()
    for name, content in files.items():
        (folder / name).write_bytes(content)
    path = tmp_path / "encoder.gguf"
    write_gemma4_gguf(path, asset_type=asset_type)
    folder_config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(
        path=str(folder), subfolder="", weight_file="encoder.safetensors", name="folder", key="folder"
    )
    packed_config = Gemma4Encoder_GGUF_LTX2_Config.model_construct(path=str(path), name="packed", key="packed")
    requests = []
    for cls, config in ((LTX2Gemma4EncoderModel, folder_config), (LTX2Gemma4EncoderGGUFModel, packed_config)):
        cache = AdmissionCache(integrated=True, headroom=64 * MIB)
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            make_loader(cls, cache)._load_and_cache(config, SubModelType.Tokenizer)
        requests.append(cache.requests[0])
    (folder_disk, folder_host), (packed_disk, packed_host) = requests
    tokenizer_bytes = sum(len(content) for content in files.values())
    assert folder_disk == tokenizer_bytes
    assert packed_disk == packed_multiplier * tokenizer_bytes
    # On these small fixtures parsing dominates extraction. Both parse identical files, but the packed
    # loader still owns the copied tensors while parsing (including the full I16 storage).
    assert packed_host == folder_host + packed_disk


@pytest.mark.parametrize(
    "loader_cls, config_cls, submodel, bundled, measured_mib",
    [
        (T5EncoderGGUFModel, T5Encoder_GGUF_Config, SubModelType.Tokenizer2, load_bundled_t5_tokenizer, 38),
        (
            T5EncoderSingleFileLoader,
            T5Encoder_Checkpoint_Config,
            SubModelType.Tokenizer3,
            load_bundled_t5_tokenizer,
            38,
        ),
        (
            Qwen3EncoderCheckpointLoader,
            Qwen3Encoder_Checkpoint_Config,
            SubModelType.Tokenizer,
            load_bundled_qwen3_tokenizer,
            119,
        ),
        (
            Qwen3EncoderLoader,
            Qwen3Encoder_Qwen3Encoder_Config,
            SubModelType.Tokenizer,
            load_bundled_qwen3_tokenizer,
            119,
        ),
        (
            Qwen35EncoderCheckpointLoader,
            Qwen35Encoder_Checkpoint_Config,
            SubModelType.Tokenizer,
            load_bundled_qwen3_5_tokenizer,
            213,
        ),
        (
            Qwen3VLEncoderCheckpointLoader,
            Qwen3VLEncoder_Checkpoint_Config,
            SubModelType.Processor,
            load_bundled_qwen3_vl_tokenizer,
            119,
        ),
        (
            TextLLMCheckpointLoader,
            TextLLM_Checkpoint_Config,
            SubModelType.Tokenizer,
            load_bundled_qwen3_5_tokenizer,
            213,
        ),
        (
            TextLLMCheckpointLoader,
            TextLLM_Checkpoint_Config,
            SubModelType.Processor,
            load_bundled_qwen3_5_tokenizer,
            213,
        ),
    ],
    ids=[
        "t5-gguf",
        "t5-single",
        "qwen3",
        "qwen3-folder",
        "qwen3.5",
        "qwen3-vl",
        "text-llm-tokenizer",
        "text-llm-processor",
    ],
)
def test_bundled_tokenizer_cold_and_process_warm(tmp_path, loader_cls, config_cls, submodel, bundled, measured_mib):
    checkpoint = tmp_path / "encoder.safetensors"
    checkpoint.write_bytes(b"no tokenizer payload")
    # The folder loader is given a folder that holds no vocabulary; the others a checkpoint file.
    model_path = tmp_path if loader_cls is Qwen3EncoderLoader else checkpoint
    config = config_cls.model_construct(path=str(model_path), name="bundled", key="bundled")
    # TextLLM deliberately owns a separate tokenizer to avoid concurrent truncating encodes.
    private = loader_cls is TextLLMCheckpointLoader
    bundled.cache_clear()
    try:
        cache = AdmissionCache(integrated=True, headroom=64 * MIB if private else 0)
        loader = make_loader(loader_cls, cache)
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel)
        assert bundled.cache_info().currsize == 0
        [(cold_disk, cold_host)] = cache.requests
        assert cold_disk > 0
        assert cold_host >= measured_mib * MIB
        cache.headroom = 512 * MIB
        loaded, _ = loader._load_and_cache(config, submodel)
        tokenizer = loaded.tokenizer if submodel is SubModelType.Processor else loaded
        assert tokenizer.encode("a cat")
        cache.headroom = 0
        assert loader._load_and_cache(config, submodel)[0] is loaded
        warm_cache = AdmissionCache(integrated=True, headroom=0)
        warm_loader = make_loader(loader_cls, warm_cache)
        if private:
            process_tokenizer = bundled()
            assert tokenizer is not process_tokenizer
            # Even with the process cache warm, a private instance must budget a new parse.
            with pytest.raises(torch.OutOfMemoryError, match="host memory"):
                warm_loader._load_and_cache(config, submodel)
            assert warm_cache.requests == [(cold_disk, cold_host)]
            warm_cache.headroom = 512 * MIB
            warm, _ = warm_loader._load_and_cache(config, submodel)
            warm_tokenizer = warm.tokenizer if submodel is SubModelType.Processor else warm
            assert warm_tokenizer is not tokenizer and warm_tokenizer is not process_tokenizer
            assert warm_tokenizer.encode("a cat") == tokenizer.encode("a cat")
        else:
            # A different loader/cache reuses the already memoized tokenizer with no cold charge.
            warm, _ = warm_loader._load_and_cache(config, submodel)
            assert (warm.tokenizer if submodel is SubModelType.Processor else warm) is tokenizer
            assert warm_cache.requests == [(0, 0)]
    finally:
        bundled.cache_clear()


def test_wan_externally_linked_tokenizer_keeps_main_parser(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    shutil.copyfile(T5_TOKENIZER_DIR / "tokenizer_config.json", folder / "tokenizer_config.json")
    try:
        (folder / "tokenizer.json").symlink_to(T5_TOKENIZER_DIR / "tokenizer.json")
    except (NotImplementedError, OSError) as exc:
        import sys

        if sys.platform == "win32" and (
            isinstance(exc, NotImplementedError) or getattr(exc, "winerror", None) in (5, 1314)
        ):
            pytest.skip(f"symlinks unavailable: {exc}")
        raise
    config = WanT5Encoder_WanT5Encoder_Config.model_construct(path=str(folder), name="linked", key="linked")
    cache = AdmissionCache(integrated=True, headroom=1024 * MIB)
    tokenizer, _ = make_loader(WanT5EncoderLoader, cache)._load_and_cache(config, SubModelType.Tokenizer)
    assert tokenizer.encode("a cat")
    [(size, host)] = cache.requests
    assert size == sum(p.stat().st_size for p in folder.iterdir())
    assert host >= 479 * MIB


@pytest.mark.parametrize(
    "loader_cls, config_cls, measured_mib",
    [
        (Gemma2EncoderGGUFLoader, Gemma2Encoder_GGUF_Config, 743),
        (MistralEncoderGGUFLoader, MistralEncoder_GGUF_Config, 108),
        (MistralEncoderCheckpointLoader, MistralEncoder_Checkpoint_Config, 108),
    ],
    ids=["gemma2-gguf", "mistral-gguf", "mistral-checkpoint"],
)
def test_embedded_tokenizer_admits_host_before_reading_payload(
    tmp_path, monkeypatch, loader_cls, config_cls, measured_mib
):
    from safetensors.torch import save_file

    checkpoint = tmp_path / ("encoder.safetensors" if loader_cls is MistralEncoderCheckpointLoader else "encoder.gguf")
    if checkpoint.suffix == ".safetensors":
        save_file({"tekken_model": torch.zeros(512, dtype=torch.uint8), "weight": torch.zeros(1024)}, checkpoint)
    else:
        checkpoint.write_bytes(b"dummy GGUF; admission must not parse header")
    config = config_cls.model_construct(
        path=str(checkpoint),
        name="inline",
        key="inline",
        **(
            {"variant": MistralVariantType.Mistral24B}
            if config_cls
            in (MistralEncoder_Diffusers_Config, MistralEncoder_GGUF_Config, MistralEncoder_Checkpoint_Config)
            else {}
        ),
    )
    cache = AdmissionCache(integrated=True, headroom=64 * MIB)
    loader = make_loader(loader_cls, cache)
    parser = MagicMock(side_effect=AssertionError("tokenizer parser ran before host admission"))
    monkeypatch.setattr(loader, "_load_model", parser)
    with pytest.raises(torch.OutOfMemoryError, match="host memory"):
        loader._load_and_cache(config, SubModelType.Tokenizer)
    parser.assert_not_called()
    [(size, host)] = cache.requests
    assert size != checkpoint.stat().st_size
    assert host >= measured_mib * MIB


def test_sizing_a_qwen3_folder_tokenizer_reads_no_file(tmp_path, monkeypatch):
    from transformers import Qwen2Tokenizer

    Qwen2Tokenizer(vocab={"<|endoftext|>": 0, "a": 1}).save_pretrained(tmp_path)
    assert (tmp_path / "tokenizer.json").is_file()
    metadata = tmp_path / "tokenizer_config.json"
    metadata.write_text(json.dumps(json.loads(metadata.read_text()) | {"padding_metadata": "x" * (1600 * 1024)}))
    disk_bytes = sum(p.stat().st_size for p in tmp_path.iterdir() if p.is_file())
    (tmp_path / "model.safetensors").write_bytes(b"weights" * 1000)
    cache = AdmissionCache(integrated=True, headroom=0)
    loader = make_loader(Qwen3EncoderLoader, cache)
    parser = MagicMock(wraps=loader._load_model)
    monkeypatch.setattr(loader, "_load_model", parser)
    config = Qwen3Encoder_Qwen3Encoder_Config.model_construct(path=str(tmp_path), name="local", key="local")

    real_open = io.open
    opened = []

    def recording_open(file, *args, **kwargs):
        opened.append(file)
        return real_open(file, *args, **kwargs)

    # pathlib opens through io.open, a bare open() through builtins.
    monkeypatch.setattr(io, "open", recording_open)
    monkeypatch.setattr(builtins, "open", recording_open)

    with pytest.raises(torch.OutOfMemoryError, match="host memory"):
        loader._load_and_cache(config, SubModelType.Tokenizer)

    parser.assert_not_called()
    assert cache.model is None
    [(size, host)] = cache.requests
    assert size == disk_bytes
    assert host >= disk_bytes + 119 * MIB
    paths = [Path(file) for file in opened if isinstance(file, (str, os.PathLike))]
    in_model_folder = [path for path in paths if path.is_relative_to(tmp_path)]
    assert in_model_folder == []


def test_a_qwen3_folders_config_selected_vocabulary_is_charged_before_it_is_parsed(tmp_path, monkeypatch):
    # A name of the folder's own, which Transformers reads because it searches for the versioned name.
    vocabulary = tmp_path / "my_tokenizer.4.0.0.json"
    Tokenizer(models.WordLevel({"a": 0}, unk_token="a")).save(str(vocabulary))
    with vocabulary.open("ab") as file:
        file.write(b" " * (4 * MIB))
    metadata = tmp_path / "tokenizer_config.json"
    metadata.write_text(json.dumps({"fast_tokenizer_files": [vocabulary.name]}))
    disk_bytes = vocabulary.stat().st_size + metadata.stat().st_size
    # Room for the other file and the parser allowance, not for the vocabulary as well.
    cache = AdmissionCache(integrated=True, headroom=TOKENIZER_RUNTIME_OVERHEAD_BYTES + 2 * MIB)
    loader = make_loader(Qwen3EncoderLoader, cache)
    parser = MagicMock(wraps=loader._load_model)
    monkeypatch.setattr(loader, "_load_model", parser)
    config = Qwen3Encoder_Qwen3Encoder_Config.model_construct(path=str(tmp_path), name="local", key="local")

    with pytest.raises(torch.OutOfMemoryError, match="host memory"):
        loader._load_and_cache(config, SubModelType.Tokenizer)

    parser.assert_not_called()
    assert cache.requests == [(disk_bytes, disk_bytes + TOKENIZER_RUNTIME_OVERHEAD_BYTES)]
