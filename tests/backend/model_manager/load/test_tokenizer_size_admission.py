"""Cold tokenizer admission uses measured allowances, without changing the native parser."""

import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from transformers import GemmaTokenizer

from invokeai.backend.model_manager.configs.gemma2_encoder import (
    Gemma2Encoder_Gemma2Encoder_Config,
    Gemma2Encoder_GGUF_Config,
)
from invokeai.backend.model_manager.configs.main import (
    Main_Diffusers_Flux3_Config,
    Main_Diffusers_Krea2_Config,
    Main_Diffusers_MiniMaxH3_Config,
    Main_Diffusers_QwenImage21_Config,
    Main_Diffusers_Wan_Config,
)
from invokeai.backend.model_manager.configs.mistral_encoder import (
    MistralEncoder_Checkpoint_Config,
    MistralEncoder_Diffusers_Config,
    MistralEncoder_GGUF_Config,
)
from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_encoder import Qwen3Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import Qwen3VLEncoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.t5_encoder import (
    T5Encoder_Checkpoint_Config,
    T5Encoder_GGUF_Config,
    T5Encoder_T5Encoder_Config,
)
from invokeai.backend.model_manager.configs.text_llm import TextLLM_Diffusers_Config
from invokeai.backend.model_manager.configs.wan_t5_encoder import WanT5Encoder_WanT5Encoder_Config
from invokeai.backend.model_manager.load.model_loaders.flux import (
    T5EncoderCheckpointModel,
    T5EncoderGGUFModel,
    T5EncoderSingleFileLoader,
)
from invokeai.backend.model_manager.load.model_loaders.flux3 import Flux3DiffusersModel
from invokeai.backend.model_manager.load.model_loaders.gemma2_encoder import (
    Gemma2EncoderGGUFLoader,
    Gemma2EncoderLoader,
)
from invokeai.backend.model_manager.load.model_loaders.krea2 import Krea2DiffusersModel, Qwen3VLEncoderCheckpointLoader
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import MiniMaxH3DiffusersModel
from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import (
    MistralEncoderCheckpointLoader,
    MistralEncoderDiffusersLoader,
    MistralEncoderGGUFLoader,
)
from invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder import Qwen35EncoderCheckpointLoader
from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21DiffusersModel
from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMModelLoader
from invokeai.backend.model_manager.load.model_loaders.wan import WanDiffusersModel, WanT5EncoderLoader
from invokeai.backend.model_manager.load.model_loaders.z_image import Qwen3EncoderCheckpointLoader
from invokeai.backend.model_manager.taxonomy import MistralVariantType, SubModelType
from invokeai.backend.qwen3.qwen3_tokenizer import load_bundled_qwen3_tokenizer
from invokeai.backend.qwen3_5.qwen3_5_encoder import load_bundled_qwen3_5_tokenizer
from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer
from invokeai.backend.t5.t5_tokenizer import _TOKENIZER_DIR as T5_TOKENIZER_DIR
from invokeai.backend.t5.t5_tokenizer import load_bundled_t5_tokenizer

MIB = 2**20


class AdmissionCache:
    """Exercise the loader's cold miss, admission, insertion, and subsequent cache hit."""

    def __init__(self, *, integrated: bool, headroom: int):
        self.execution_device = torch.device("cuda")
        self.shared_cpu_weights = None
        self.integrated = integrated
        self.headroom = headroom
        self.requests = []
        self.model = None

    def host_admission_applies(self):
        return self.integrated

    def get_with_first_use_claim(self, **_):
        if self.model is None:
            raise IndexError
        return self.model, None

    def make_room(self, size, *, host_bytes_needed):
        self.requests.append((size, host_bytes_needed))
        return SimpleNamespace(ram_headroom_satisfied=not self.integrated or host_bytes_needed <= self.headroom)

    def put(self, _key, *, model, **_):
        self.model = model


def make_loader(cls, cache):
    loader = object.__new__(cls)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader._ram_cache = cache
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    loader._get_model_path = lambda config: Path(config.path)
    loader.config_check = None
    return loader


@pytest.mark.parametrize(
    "loader_cls, config_cls, submodel, measured_mib",
    [
        (TextLLMModelLoader, TextLLM_Diffusers_Config, SubModelType.Tokenizer, 307),
        (Gemma2EncoderLoader, Gemma2Encoder_Gemma2Encoder_Config, SubModelType.Tokenizer, 256),
        (T5EncoderCheckpointModel, T5Encoder_T5Encoder_Config, SubModelType.Tokenizer2, 38),
    ],
    ids=["gemma3-text-llm", "gemma2", "t5"],
)
@pytest.mark.parametrize("layout", ["oversized", "stale-override", "stale-vocab"])
@pytest.mark.parametrize("admission", ["integrated", "dedicated", "short"])
def test_valid_local_tokenizers_keep_native_loading(
    tmp_path, monkeypatch, loader_cls, config_cls, submodel, measured_mib, layout, admission
):
    folder = tmp_path / submodel.value if submodel is SubModelType.Tokenizer2 else tmp_path
    if submodel is SubModelType.Tokenizer2:
        shutil.copytree(T5_TOKENIZER_DIR, folder)
    else:
        GemmaTokenizer(vocab={"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "music": 4}).save_pretrained(folder)
        (folder / "config.json").write_text(
            json.dumps({"model_type": "gemma3" if loader_cls is TextLLMModelLoader else "gemma2"})
        )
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
        assert host >= measured_mib * MIB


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
    cache = AdmissionCache(integrated=admission != "dedicated", headroom=0 if admission == "short" else 1024 * MIB)
    loader = make_loader(loader_cls, cache)
    parser = MagicMock(wraps=loader._load_model)
    monkeypatch.setattr(loader, "_load_model", parser)
    if admission == "short":
        with pytest.raises(torch.OutOfMemoryError, match="host memory"):
            loader._load_and_cache(config, submodel)
        parser.assert_not_called()
    else:
        loaded, _ = loader._load_and_cache(config, submodel)
        tokenizer = loaded.tokenizer if submodel is SubModelType.Processor else loaded
        assert tokenizer.encode("a", add_special_tokens=False)
        cache.headroom = 0  # a cache hit has no new parsing/admission demand
        assert loader._load_and_cache(config, submodel)[0] is loaded
        parser.assert_called_once()
    [(size, host)] = cache.requests
    assert size == disk_bytes
    assert host == size if admission == "dedicated" else host >= max(size, measured_mib * MIB)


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
    ],
    ids=["t5-gguf", "t5-single", "qwen3", "qwen3.5", "qwen3-vl"],
)
def test_bundled_tokenizer_cold_and_process_warm(tmp_path, loader_cls, config_cls, submodel, bundled, measured_mib):
    checkpoint = tmp_path / "encoder.safetensors"
    checkpoint.write_bytes(b"no tokenizer payload")
    config = config_cls.model_construct(path=str(checkpoint), name="bundled", key="bundled")
    bundled.cache_clear()
    try:
        cache = AdmissionCache(integrated=True, headroom=0)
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
        # A different loader/cache reuses the already memoized tokenizer with no cold charge.
        warm_cache = AdmissionCache(integrated=True, headroom=0)
        warm, _ = make_loader(loader_cls, warm_cache)._load_and_cache(config, submodel)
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
