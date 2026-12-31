"""The cache makes room for a single-file checkpoint before its payload is read into process memory.

A float8 checkpoint is read with ``pread``, so its tensors are ordinary process memory the OS cannot reclaim, unlike
the page cache an mmap load leaves them in. The room for that read is made by the loader base class, which asks the
cache for the file's size before ``_load_model`` runs; the single-file loaders reserve again later for the state dict
they build, which replaces that request rather than adding to it (``make_room`` holds nothing).
"""

import ast
import gc
import json
import sys
import threading
import time
import weakref
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest
import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from safetensors.torch import save_file

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.backend.model_manager.configs.birefnet import BiRefNet_Checkpoint_Config, BiRefNet_Diffusers_Config
from invokeai.backend.model_manager.configs.clip_embed import CLIPEmbed_Checkpoint_L_Config
from invokeai.backend.model_manager.configs.gemma4_encoder import Gemma4Encoder_Gemma4Encoder_LTX2_Config
from invokeai.backend.model_manager.configs.kandinsky_image_sr import KandinskyImageSR_Checkpoint_Config
from invokeai.backend.model_manager.configs.main import (
    Main_BnBNF4_FLUX_Config,
    Main_Checkpoint_Anima_Config,
    Main_Checkpoint_ErnieImage_Config,
    Main_Checkpoint_Flux2_Config,
    Main_Checkpoint_Flux3_Config,
    Main_Checkpoint_FLUX_Config,
    Main_Checkpoint_Ideogram4_Config,
    Main_Checkpoint_Krea2_Config,
    Main_Checkpoint_LTX2_Config,
    Main_Checkpoint_MiniMaxH3_Config,
    Main_Checkpoint_MiniMaxH3Image_Config,
    Main_Checkpoint_MossImage_Config,
    Main_Checkpoint_QwenImage21_Config,
    Main_Checkpoint_QwenImage_Config,
    Main_Checkpoint_Wan_Config,
    Main_Checkpoint_ZImage_Config,
    Main_Diffusers_Flux3_Config,
    Main_Diffusers_Krea2_Config,
    Main_Diffusers_LTX2_Config,
    Main_Diffusers_Wan_Config,
    Main_Diffusers_ZImage_Config,
)
from invokeai.backend.model_manager.configs.mistral_encoder import MistralEncoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_encoder import Qwen3Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
    Qwen3VLEncoder_Checkpoint_Config,
    Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config,
)
from invokeai.backend.model_manager.configs.qwen_vl_encoder import QwenVLEncoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.roles import view_as
from invokeai.backend.model_manager.configs.t5_encoder import T5Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.text_llm import TextLLM_Checkpoint_Config
from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders.anima import AnimaCheckpointModel
from invokeai.backend.model_manager.load.model_loaders.birefnet import BiRefNetLoader
from invokeai.backend.model_manager.load.model_loaders.ernie_image import ErnieImageCheckpointModel
from invokeai.backend.model_manager.load.model_loaders.flux import (
    CLIPSingleFileLoader,
    Flux2CheckpointModel,
    FluxBnbQuantizednf4bCheckpointModel,
    FluxCheckpointModel,
    T5EncoderSingleFileLoader,
)
from invokeai.backend.model_manager.load.model_loaders.flux3 import Flux3CheckpointModel, Flux3DiffusersModel
from invokeai.backend.model_manager.load.model_loaders.ideogram4 import Ideogram4CheckpointModel
from invokeai.backend.model_manager.load.model_loaders.kandinsky_image_sr import KandinskyImageSRCheckpointLoader
from invokeai.backend.model_manager.load.model_loaders.krea2 import (
    Krea2CheckpointModel,
    Krea2DiffusersModel,
    Qwen3VLEncoderCheckpointLoader,
)
from invokeai.backend.model_manager.load.model_loaders.ltx2 import (
    LTX2CheckpointModel,
    LTX2FolderModel,
    LTX2Gemma4EncoderModel,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import (
    MiniMaxH3CheckpointModel,
    MiniMaxH3TextEncoderCheckpointModel,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3_image import MiniMaxH3ImageCheckpointModel
from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import (
    MistralEncoderCheckpointLoader,
    _TekkenRawTextAdapter,
)
from invokeai.backend.model_manager.load.model_loaders.moss_image import MossImageCheckpointModel
from invokeai.backend.model_manager.load.model_loaders.qwen3_5_encoder import Qwen35EncoderCheckpointLoader
from invokeai.backend.model_manager.load.model_loaders.qwen_image import (
    QwenImageCheckpointModel,
    QwenVLEncoderCheckpointLoader,
)
from invokeai.backend.model_manager.load.model_loaders.qwen_image_2_1 import QwenImage21CheckpointModel
from invokeai.backend.model_manager.load.model_loaders.text_llm import TextLLMCheckpointLoader, TextLLMQwen3VLLoader
from invokeai.backend.model_manager.load.model_loaders.wan import WanCheckpointModel, WanDiffusersModel
from invokeai.backend.model_manager.load.model_loaders.z_image import (
    Qwen3EncoderCheckpointLoader,
    ZImageCheckpointModel,
    ZImageDiffusersModel,
)
from invokeai.backend.model_manager.taxonomy import ModelRepoVariant, ModelType, SubModelType
from invokeai.backend.quantization.fp8_scaled import load_safetensors_checkpoint, read_safetensors_metadata
from invokeai.backend.util import _windows_weight_transfer, devices
from invokeai.backend.util.device_pool import GENERATION_DEVICE_POOL
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.logging import InvokeAILogger
from tests.backend.model_manager.conftest import patch_integrated_cuda
from tests.fixtures.model_roles import qwen3_vl_encoder_file
from tests.fixtures.safetensors_files import record_reads

_ALLOWED_DIRECT_VARIANT_CALLS = {
    (
        "invokeai/backend/model_manager/load/model_loaders/generic_diffusers.py",
        "GenericDiffusersLoader._load_pretrained_variant",
    ),
    ("invokeai/backend/model_manager/load/model_loaders/onnx.py", "OnnyxDiffusersModel._load_model"),
}


def _direct_from_pretrained_variant_calls() -> list[tuple[str, int, str]]:
    repo_root = Path(__file__).resolve().parents[4]
    loader_root = repo_root / "invokeai/backend/model_manager/load/model_loaders"
    calls = []
    for path in sorted(loader_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "from_pretrained"
                and any(keyword.arg == "variant" for keyword in node.keywords)
            ):
                continue
            context = []
            parent = parents.get(node)
            while parent is not None:
                if isinstance(parent, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    context.append(parent.name)
                parent = parents.get(parent)
            calls.append((path.relative_to(repo_root).as_posix(), node.lineno, ".".join(reversed(context))))
    return calls


@pytest.mark.platform_independent
def test_only_admitted_loaders_pass_variant_directly_to_from_pretrained() -> None:
    calls = _direct_from_pretrained_variant_calls()
    counts = Counter((path, context) for path, _, context in calls)
    unexpected = [call for call in calls if (call[0], call[2]) not in _ALLOWED_DIRECT_VARIANT_CALLS]
    duplicate_allowed_sites = [
        call
        for call in calls
        if (call[0], call[2]) in _ALLOWED_DIRECT_VARIANT_CALLS and counts[(call[0], call[2])] != 1
    ]
    missing_allowed_sites = _ALLOWED_DIRECT_VARIANT_CALLS - counts.keys()

    assert not unexpected and not duplicate_allowed_sites and not missing_allowed_sites, (
        "Only the shared retry helper and strict ONNX load may pass `variant` directly to `from_pretrained`; "
        f"unexpected sites (file, line, owner): {unexpected}; duplicate allowlisted sites: "
        f"{duplicate_allowed_sites}; missing allowlisted sites: {sorted(missing_allowed_sites)}"
    )


# Formats left outside the Windows commit check by scope: folder formats, whose shards are read one at a time and
# mostly are not covered (documented in the page-file section of the low-VRAM docs), GGUF, ONNX and embeddings.
# A registration for them needs no declaration.
_FORMATS_OUTSIDE_THE_COMMIT_CHECK = {
    "diffusers": "folder format, shards read one at a time, mostly not covered (LTX2FolderModel declares its file)",
    "gguf_quantized": "read by the GGUF reader, not safetensors",
    "olive": "an ONNX runtime folder",
    "onnx": "an ONNX runtime folder",
    "embedding_file": "a textual-inversion embedding, a few kB",
    "embedding_folder": "a textual-inversion embedding, a few kB",
    "gemma2_encoder": "a folder read by from_pretrained",
    "mistral_encoder": "a folder read by from_pretrained",
    "qwen3_encoder": "a folder read by from_pretrained",
    "qwen_vl_encoder": "a folder read by from_pretrained",
    "t5_encoder": "a folder read by from_pretrained",
    "wan_t5_encoder": "a folder read by from_pretrained",
    "invokeai": "an IP-Adapter folder",
}

_SDNQ_REASON = (
    "sdnq_sd_loader maps a single SDNQ file whole, or each shard of a folder; no declaration tells the two apart "
    '("mmap" would charge twice a whole shard folder), so not covered'
)

# Registrations of other formats that declare no `_safetensors_readers`, with the reason none is needed. A loader that
# reads a checkpoint through safetensors' mmap declares it, so the Windows commit check covers the read.
_UNDECLARED_LOADERS = {
    "anima.AnimaControlNetLLLiteModel": "LLLite ControlNet, tens of MB",
    "anima.AnimaIPAdapterModelLoader": "IP-Adapter projections and gates, well under 1 GB",
    "controlnet.ControlNetLoader": "SD 1.x/2.x/SDXL ControlNet, up to about 2.5 GB (SDXL); load_file, not covered",
    "flux.BnbQuantizedLlmInt8bCheckpointModel": "load_file of the ~5 GB T5 int8 state dict from a folder; not covered",
    "flux.Flux2VAELoader": "VAE, about 340 MB",
    "flux.Flux2SDNQCheckpointModel": _SDNQ_REASON,
    "flux.FluxControlnetModel": "XLabs about 1.4 GB, InstantX Union about 6.6 GB; load_file, not covered",
    "flux.FluxIpAdapterModel": "XLabs IP-Adapter, about 1 GB; load_file, not covered",
    "flux.FluxReduxModelLoader": "Redux projection, about 130 MB",
    "flux.FluxSDNQDiffusersModel": _SDNQ_REASON,
    "flux.FluxVAELoader": "VAE, about 340 MB",
    "flux.T5EncoderSDNQLoader": "a folder of SDNQ shards, each mapped by sdnq_sd_loader's load_file; not covered",
    "fun_controlnet.Flux2FunControlNetLoader": "Fun ControlNet, several GB; load_file, not covered",
    "ip_adapter.IPAdapterInvokeAILoader": "IP-Adapter, up to about 1 GB; not covered",
    "krea2.Qwen3VLEncoderLoader": "a folder read by from_pretrained",
    "lora.LoRALoader": "LoRA files are patches, typically below 2 GB; not covered",
    "ltx2.LTX2DurationHeadLoader": "duration head, a few MB",
    "pid_decoder.PiDDecoderLoader": "PiD decoder, tens of MB",
    "qwen_image_controlnet.QwenImageControlNetLoader": "ControlNet, a few GB; load_file, not covered",
    "sd3.SD3CheckpointModel": "reads every tensor with pread into owned memory",
    "spandrel_image_to_image.SpandrelImageToImageModelLoader": "upscaler, normally below 200 MB",
    "stable_diffusion.StableDiffusionDiffusersModel": (
        "diffusers from_single_file also reads .ckpt; its commit peak is not measured"
    ),
    "tiny_autoencoder.TinyAutoencoderLoader": "tiny VAE, about 10 MB",
    "vae.VAELoader": (
        "VAE, mostly up to about 340 MB; the Wan 2.2 TI2V-5B VAE is about 2.6 GiB as fp32; load_file, not covered"
    ),
    "wan.WanCheckpointModel": "reads every tensor with pread into owned memory",
    "z_image.Qwen3EncoderSDNQLoader": _SDNQ_REASON,
    "z_image.ZImageSDNQCheckpointModel": _SDNQ_REASON,
    "z_image.ZImageFunControlNetLoader": "Fun ControlNet, about 3 GB; load_file, not covered",
}


def _registrations() -> list[tuple[str, type[ModelLoader]]]:
    import importlib
    import pkgutil

    from invokeai.backend.model_manager.load import model_loaders
    from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry

    for module in pkgutil.iter_modules(model_loaders.__path__):
        importlib.import_module(f"{model_loaders.__name__}.{module.name}")
    return list(ModelLoaderRegistry._registry.items())


def _undeclared_registrations() -> set[str]:
    return {
        f"{loader.__module__.rpartition('.')[2]}.{loader.__qualname__}"
        for key, loader in _registrations()
        if key.rpartition("-")[2] not in _FORMATS_OUTSIDE_THE_COMMIT_CHECK and not loader._safetensors_readers
    }


@pytest.mark.platform_independent
def test_every_loader_declares_its_safetensors_reader_or_is_listed_with_a_reason() -> None:
    undeclared = _undeclared_registrations()

    unexpected = sorted(undeclared - _UNDECLARED_LOADERS.keys())
    stale = sorted(_UNDECLARED_LOADERS.keys() - undeclared)

    assert not unexpected and not stale, (
        "A loader that reads a checkpoint through safetensors' mmap must declare `_safetensors_readers`, so Windows "
        "checks commit before the read; one that cannot need it is listed with its reason. "
        f"Undeclared and unlisted: {unexpected}. Listed but declared or no longer registered: {stale}."
    )


def _is_cached(cache: ModelCache, key: str) -> bool:
    try:
        cache.get(key)
    except IndexError:
        return False
    return True


class _ReadsAnFp8File(ModelLoader):
    """What every single-file loader does first: read the checkpoint through the shared helper."""

    def _load_model(self, config: Any, submodel_type: Any = None) -> torch.nn.Module:
        load_safetensors_checkpoint(Path(config.path))
        return torch.nn.Linear(2, 2)


def test_room_for_the_file_is_made_before_the_first_tensor_is_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "model.safetensors"
    save_file(
        {
            "a.weight": torch.ones(64, 64).to(torch.float8_e4m3fn),
            "a.bias": torch.zeros(64, dtype=torch.bfloat16),
            "norm.weight": torch.ones(64, dtype=torch.bfloat16),
        },
        str(path),
    )
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        # Room for about 10 kB: the cached model below leaves less than the file needs, so room has to be made.
        max_ram_cache_size_gb=1e-5,
        max_vram_cache_size_gb=0.0,
        execution_device="cpu",
        logger=InvokeAILogger.get_logger("test"),
        shared_cpu_weights=None,
    )
    cache.put("evictable", torch.nn.Linear(40, 40, bias=False))  # 6.4 kB
    log = record_reads(monkeypatch)
    real_make_room = cache.make_room

    def make_room(bytes_needed: int, *, host_bytes_needed: int | None = None):
        result = real_make_room(bytes_needed, host_bytes_needed=host_bytes_needed)
        # One ordered list with the reads: what was asked for, and whether the cached model was evicted by then.
        log.events.append(("make_room", f"{bytes_needed} evicted={not _is_cached(cache, 'evictable')}"))
        return result

    monkeypatch.setattr(cache, "make_room", make_room)
    app_config = InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path)
    loader = _ReadsAnFp8File(app_config, InvokeAILogger.get_logger("test"), cache)
    config = Main_Checkpoint_Krea2_Config.model_construct(
        key="k", name="model", path=str(path), cpu_only=None, repo_variant=None
    )

    loader.load_model(config)

    assert log.backends == ["pread"], "the file holds a float8 weight, so it is read into owned memory"
    kinds = [event[0] for event in log.events]
    first_read = kinds.index("read")
    asked = [event for event in log.events[:first_read] if event[0] == "make_room"]
    assert asked, f"nothing made room before the first read: {log.events}"
    # The room is for at least what the read puts into memory (the header is not payload) and no more than the file,
    # and the cache has evicted what stood in the way by the time the first tensor is read.
    size, evicted = asked[0][1].split(" evicted=")
    assert path.stat().st_size - 1024 <= int(size) <= path.stat().st_size
    assert evicted == "True"


@pytest.fixture
def cold_loader(monkeypatch, tmp_path):
    logger = InvokeAILogger.get_logger("test")
    cache = ModelCache(
        execution_device_working_mem_gb=0.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=True,
        max_ram_cache_size_gb=1.0,
        max_vram_cache_size_gb=0.0,
        execution_device="cpu",
        logger=logger,
        shared_cpu_weights=None,
    )
    monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: True)
    config = InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path)

    def build(loader_cls, headroom):
        monkeypatch.setattr(
            "invokeai.backend.model_manager.load.model_cache.memory_manager._host_memory_available", lambda: headroom
        )
        return loader_cls(config, logger, cache)

    yield build
    cache.shutdown()


# Every loader that declares `_safetensors_readers`, per submodel: "mmap" for an explicit mapped read, "auto" for the
# helper's conditional reader (mmap except fp8/pread). FluxCheckpointModel also has its own bundle estimator for
# selected transformer payload and converted scales; a bundle is covered in a test of its own below.
_COVERED_LOADS = [
    (CLIPSingleFileLoader, CLIPEmbed_Checkpoint_L_Config, SubModelType.TextEncoder, "auto"),
    (ErnieImageCheckpointModel, Main_Checkpoint_ErnieImage_Config, SubModelType.Transformer, "auto"),
    (Ideogram4CheckpointModel, Main_Checkpoint_Ideogram4_Config, SubModelType.Transformer, "auto"),
    (KandinskyImageSRCheckpointLoader, KandinskyImageSR_Checkpoint_Config, SubModelType.Transformer, "auto"),
    (Krea2CheckpointModel, Main_Checkpoint_Krea2_Config, SubModelType.Transformer, "auto"),
    (FluxCheckpointModel, Main_Checkpoint_FLUX_Config, SubModelType.Transformer, "auto"),
    (Flux2CheckpointModel, Main_Checkpoint_Flux2_Config, SubModelType.Transformer, "auto"),
    (FluxBnbQuantizednf4bCheckpointModel, Main_BnBNF4_FLUX_Config, SubModelType.Transformer, "mmap"),
    (Flux3CheckpointModel, Main_Checkpoint_Flux3_Config, SubModelType.Transformer, "auto"),
    (MiniMaxH3ImageCheckpointModel, Main_Checkpoint_MiniMaxH3Image_Config, SubModelType.Transformer, "auto"),
    (MiniMaxH3CheckpointModel, Main_Checkpoint_MiniMaxH3_Config, SubModelType.Transformer, "mmap"),
    (MossImageCheckpointModel, Main_Checkpoint_MossImage_Config, SubModelType.Transformer, "auto"),
    (Qwen3VLEncoderCheckpointLoader, Qwen3VLEncoder_Checkpoint_Config, SubModelType.TextEncoder, "auto"),
    (
        MiniMaxH3TextEncoderCheckpointModel,
        Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config,
        SubModelType.TextEncoder,
        "mmap",
    ),
    (MistralEncoderCheckpointLoader, MistralEncoder_Checkpoint_Config, SubModelType.TextEncoder, "auto"),
    (Qwen35EncoderCheckpointLoader, Qwen35Encoder_Checkpoint_Config, SubModelType.TextEncoder, "auto"),
    (QwenImageCheckpointModel, Main_Checkpoint_QwenImage_Config, SubModelType.Transformer, "auto"),
    (QwenImage21CheckpointModel, Main_Checkpoint_QwenImage21_Config, SubModelType.Transformer, "auto"),
    (QwenVLEncoderCheckpointLoader, QwenVLEncoder_Checkpoint_Config, SubModelType.TextEncoder, "auto"),
    (T5EncoderSingleFileLoader, T5Encoder_Checkpoint_Config, SubModelType.TextEncoder2, "auto"),
    (T5EncoderSingleFileLoader, T5Encoder_Checkpoint_Config, SubModelType.TextEncoder3, "auto"),
    (TextLLMCheckpointLoader, TextLLM_Checkpoint_Config, None, "auto"),
    (ZImageCheckpointModel, Main_Checkpoint_ZImage_Config, SubModelType.Transformer, "auto"),
    (Qwen3EncoderCheckpointLoader, Qwen3Encoder_Checkpoint_Config, SubModelType.TextEncoder, "auto"),
    (AnimaCheckpointModel, Main_Checkpoint_Anima_Config, SubModelType.Transformer, "auto"),
    (LTX2CheckpointModel, Main_Checkpoint_LTX2_Config, SubModelType.Transformer, "mmap"),
    (LTX2FolderModel, Main_Diffusers_LTX2_Config, SubModelType.Transformer, "mmap"),
    (LTX2Gemma4EncoderModel, Gemma4Encoder_Gemma4Encoder_LTX2_Config, SubModelType.TextEncoder, "mmap"),
    (BiRefNetLoader, BiRefNet_Checkpoint_Config, None, "mmap"),
    (BiRefNetLoader, BiRefNet_Diffusers_Config, None, "mmap"),
]
# The declared load of a loader that takes an unnamed submodel for its only one, asked for the way its node asks.
_UNNAMED_SUBMODEL_LOADS = [
    (KandinskyImageSRCheckpointLoader, KandinskyImageSR_Checkpoint_Config, None, "auto"),
]
# Covered in a test of its own: the record is a Qwen3-VL encoder viewed as a Text LLM.
_TEXT_LLM_QWEN3_VL_LOAD = (TextLLMQwen3VLLoader, None, "auto")

# What the folder formats among them need to find the weight file in the folder.
_FOLDER_CONFIG_FIELDS = {
    Main_Diffusers_LTX2_Config: {"components": {"transformer": "weights.safetensors"}},
    Gemma4Encoder_Gemma4Encoder_LTX2_Config: {"subfolder": "", "weight_file": "weights.safetensors"},
    BiRefNet_Diffusers_Config: {},
}


@pytest.mark.parametrize(("loader_cls", "config_cls", "submodel", "reader"), _COVERED_LOADS + _UNNAMED_SUBMODEL_LOADS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["mapped", "owned"])
def test_windows_cold_load_checks_commit_for_the_selected_safetensors_reader(
    cold_loader, monkeypatch, tmp_path, loader_cls, config_cls, submodel, reader, dtype
):
    path = tmp_path / "weights.safetensors"
    save_file({"layer.weight": torch.zeros(32, 32, dtype=dtype)}, path)
    model_path = tmp_path if config_cls in _FOLDER_CONFIG_FIELDS else path
    fields = _FOLDER_CONFIG_FIELDS.get(config_cls, {})
    if config_cls in (Main_Checkpoint_LTX2_Config, Main_Diffusers_LTX2_Config):
        fields = {**fields, "generation": "2.5"}
    config = config_cls.model_construct(key="key", name="model", path=str(model_path), cpu_only=True, **fields)
    size = path.stat().st_size
    loader = cold_loader(loader_cls, 4 * size)
    patch_integrated_cuda(monkeypatch, platform="win32")
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * size))
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 2 * size)
    opened: list[object] = []
    monkeypatch.setattr(loader, "_load_model", lambda *args: opened.append(args) or torch.nn.Linear(2, 2))
    # Explicit mmap readers map either dtype; auto readers mmap dense weights and pread fp8 weights.
    if reader == "mmap" or dtype == torch.bfloat16:
        with pytest.raises(torch.OutOfMemoryError, match="Windows commit"):
            loader.load_model(config, submodel)
        assert opened == [], "the file was opened although its commit was not available"
    else:
        loader.load_model(config, submodel)
        assert len(opened) == 1


@pytest.mark.platform_independent
def test_every_declared_safetensors_reader_has_a_commit_check_case() -> None:
    """The declared submodels and modes are exactly the ones listed here, and each listed one is loaded on a simulated
    Windows. A declaration that disagrees with this list fails. What the list states a loader reads is not compared
    with its `_load_model`, and a submodel a loader maps without declaring it is not found."""
    declared = {
        (loader, submodel, reader)
        for _, loader in _registrations()
        for submodel, reader in loader._safetensors_readers.items()
    }
    listed = {(loader, submodel, reader) for loader, _, submodel, reader in _COVERED_LOADS}
    listed.add(_TEXT_LLM_QWEN3_VL_LOAD)

    assert declared == listed


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["mapped", "owned"])
def test_windows_qwen3_vl_text_llm_checks_commit_for_the_encoder_file(cold_loader, monkeypatch, tmp_path, dtype):
    path = tmp_path / "qwen3vl.safetensors"
    save_file({"layer.weight": torch.zeros(32, 32, dtype=dtype)}, path)
    record = qwen3_vl_encoder_file("vl").model_copy(update={"path": str(path), "cpu_only": True})
    config = view_as(record, ModelType.TextLLM)
    size = path.stat().st_size
    loader = cold_loader(TextLLMQwen3VLLoader, 4 * size)
    patch_integrated_cuda(monkeypatch, platform="win32")
    # This loader builds its decoder loader during the load, which then asks for the device's dtype: take the path of a
    # machine with a CUDA GPU on every machine.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * size))
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 2 * size)
    monkeypatch.setattr(loader, "_load_model", lambda *_: torch.nn.Linear(2, 2))
    if dtype == torch.bfloat16:
        with pytest.raises(torch.OutOfMemoryError, match="Windows commit"):
            loader.load_model(config)
    else:
        loader.load_model(config)


@pytest.mark.parametrize(("platform", "include_host"), [("linux", True), ("linux", False)])
def test_sizing_skips_the_header_when_the_reader_cannot_affect_admission(monkeypatch, tmp_path, platform, include_host):
    patch_integrated_cuda(monkeypatch, platform=platform)
    path = tmp_path / "unreadable.safetensors"
    path.write_bytes(b"bad header")
    config = Main_Checkpoint_Krea2_Config.model_construct(path=str(path))
    loader = object.__new__(Krea2CheckpointModel)
    assert loader._get_load_size_estimates(config, path, SubModelType.Transformer, include_host=include_host) == (
        path.stat().st_size,
        None,
    )


def test_windows_bundle_accounts_for_the_entire_mapping_but_caches_only_selected_tensors(
    cold_loader, monkeypatch, tmp_path
):
    path = tmp_path / "all.safetensors"
    save_file(
        {"model.diffusion_model.lin.weight": torch.ones(8, 8), "first_stage_model.vae.weight": torch.ones(32, 32)},
        path,
    )
    config = Main_Checkpoint_Anima_Config.model_construct(path=str(path))
    file_bytes = path.stat().st_size
    loader = cold_loader(AnimaCheckpointModel, file_bytes)
    patch_integrated_cuda(monkeypatch, platform="win32")
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=file_bytes))
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 2 * file_bytes - 1)
    size, demand = loader._get_load_size_estimates(config, path, SubModelType.Transformer, include_host=True)
    assert size == 256
    with pytest.raises(MemoryError, match="Windows commit"):
        loader._ram_cache.memory_manager.admit_construction(size, host_bytes_needed=demand)


def test_metadata_does_not_open_the_payload_again(monkeypatch, tmp_path):
    path = tmp_path / "layer.safetensors"
    save_file({"layer.weight": torch.ones(32)}, path, metadata={"hint": "keep"})
    log = record_reads(
        monkeypatch,
        "invokeai.backend.quantization.fp8_scaled",
        "invokeai.backend.model_manager.model_on_disk",
    )
    sd = load_safetensors_checkpoint(path)
    assert read_safetensors_metadata(path) == {"hint": "keep"}
    assert log.tensors == sd
    assert log.backends == ["mmap"]


@pytest.mark.parametrize("local", [False, True], ids=["configured", "local"])
def test_failed_retrieval_abandons_admission_even_while_traceback_is_retained(cold_loader, tmp_path, local):
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(1)}, path)
    loader = cold_loader(_ReadsAnFp8File, 2**20)
    cache = loader.ram_cache

    cleared = threading.Event()
    released = threading.Event()
    model_ref = None

    def fail_lookup(model_key, **_):
        nonlocal model_ref
        model_ref = weakref.ref(cache._cached_models[model_key].cached_model.model, lambda _: released.set())
        # Invalidate during the handoff. The admission shields this record until abandonment.
        assert cache.drop_model(model_key) == 0
        raise RuntimeError("failed after insertion")

    cache.on_cache_models_cleared(lambda **_: cleared.set())
    cache.on_cache_hit(fail_lookup)
    with pytest.raises(RuntimeError, match="failed after insertion") as error:
        if local:
            ModelLoadService(InvokeAIAppConfig(), cache).load_model_from_path(
                path, loader=lambda _: torch.nn.Linear(1, 1)
            )
        else:
            loader.load_model(
                Main_Checkpoint_Krea2_Config.model_construct(
                    key="m", name="m", path=str(path), cpu_only=True, repo_variant=None
                )
            )

    assert error.traceback[-1].name == "fail_lookup"
    assert cleared.wait(timeout=5), "failed retrieval left the stale model shielded"
    assert not cache._cached_models
    # The cleanup worker drops its last reference after notifying observers of the eviction.
    assert released.wait(timeout=5), "the traceback kept the evicted model alive"
    assert model_ref is not None and model_ref() is None


@pytest.mark.parametrize(
    ("loader_cls", "config_cls"),
    [(AnimaCheckpointModel, Main_Checkpoint_Anima_Config), (WanCheckpointModel, Main_Checkpoint_Wan_Config)],
)
@pytest.mark.parametrize("headroom", [255, 256])
def test_bundled_transformer_admits_only_its_selected_tensors(
    cold_loader, tmp_path, monkeypatch, loader_cls, config_cls, headroom
):
    path = tmp_path / "all.safetensors"
    save_file(
        {"model.diffusion_model.lin.weight": torch.ones(8, 8), "first_stage_model.vae.weight": torch.ones(32, 32)},
        path,
    )
    config = config_cls.model_construct(key="all", name="all", path=str(path), cpu_only=True, repo_variant=None)
    loader = cold_loader(loader_cls, headroom)
    patch_integrated_cuda(monkeypatch, platform="linux")
    built = []

    def construct(*args):
        built.append(True)
        return torch.nn.Linear(8, 8, bias=False)

    monkeypatch.setattr(loader, "_load_model", construct)
    if headroom < 256:
        with pytest.raises(torch.OutOfMemoryError, match="Insufficient host memory"):
            loader.load_model(config, SubModelType.Transformer)
        assert not built
    else:
        loader.load_model(config, SubModelType.Transformer)
        assert built


@pytest.mark.parametrize(("sharded", "fits"), [(False, False), (False, True), (True, False), (True, True)])
def test_missing_diffusers_variant_admits_default_weights_before_retry(cold_loader, tmp_path, sharded, fits):
    from diffusers import WanTransformer3DModel

    folder = tmp_path / "transformer"
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        in_channels=4,
        out_channels=4,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=1,
        ffn_dim=8,
        text_dim=8,
    )
    model.save_pretrained(folder, safe_serialization=sharded, max_shard_size="10KB" if sharded else "1GB")
    (tmp_path / "model_index.json").write_text('{"transformer": ["diffusers", "WanTransformer3DModel"]}')
    (folder / "unrelated.fp16.safetensors").write_bytes(bytes(64))
    (folder / "adapter.safetensors").write_bytes(bytes(128))
    (folder / "adapter.safetensors.index.json").write_text('{"metadata":{"total_size":1}}')
    if sharded:
        # Diffusers chooses its index even when a competing unsharded checkpoint exists. Admission
        # must stat the shards it actually reads; the index's advisory total_size can be stale.
        checkpoint_size = sum(file.stat().st_size for file in folder.glob("diffusion_pytorch_model-*.safetensors"))
        index_file = folder / "diffusion_pytorch_model.safetensors.index.json"
        index = json.loads(index_file.read_text())
        index["metadata"]["total_size"] = 1
        index_file.write_text(json.dumps(index))
        (folder / "diffusion_pytorch_model.safetensors").write_bytes(bytes(2 * checkpoint_size))
    else:
        checkpoint = folder / "diffusion_pytorch_model.bin"
        checkpoint_size = checkpoint.stat().st_size
        if fits:
            # ModelMixin falls back to this single file when no safetensors checkpoint exists; a competing
            # PyTorch index and larger shards must not change the payload admitted for that fallback.
            shard_names = (
                "diffusion_pytorch_model-00001-of-00002.bin",
                "diffusion_pytorch_model-00002-of-00002.bin",
            )
            for shard_name in shard_names:
                (folder / shard_name).write_bytes(bytes(checkpoint_size))
            (folder / "diffusion_pytorch_model.bin.index.json").write_text(
                json.dumps(
                    {
                        "metadata": {"total_size": checkpoint_size * len(shard_names)},
                        "weight_map": {f"unused.{i}": shard_name for i, shard_name in enumerate(shard_names)},
                    }
                )
            )

    config = Main_Diffusers_Wan_Config.model_construct(
        key="wan", name="Wan fp16 variant", path=str(tmp_path), repo_variant=ModelRepoVariant.FP16, cpu_only=True
    )
    loader = cold_loader(WanDiffusersModel, checkpoint_size if fits else checkpoint_size - 1)
    if fits:
        loader.load_model(config, SubModelType.Transformer)
    else:
        with pytest.raises(torch.OutOfMemoryError, match="Insufficient host memory") as refusal:
            loader.load_model(config, SubModelType.Transformer)

        assert type(refusal.value) is torch.OutOfMemoryError
        message = str(refusal.value)
        assert message.count("model '") == 1
        assert message.startswith("Loading model 'Wan fp16 variant (transformer)' failed:")
        assert f"{checkpoint_size / 2**20:.2f} MiB model-load allocation" in message


def test_missing_transformers_variant_prefers_the_single_file_to_a_stale_index(cold_loader, tmp_path):
    from transformers import T5Config, T5EncoderModel

    folder = tmp_path / "text_encoder"
    T5EncoderModel(T5Config(d_model=8, d_kv=4, d_ff=16, num_layers=1, num_heads=2, vocab_size=32)).save_pretrained(
        folder
    )
    (tmp_path / "model_index.json").write_text('{"text_encoder": ["transformers", "T5EncoderModel"]}')
    (folder / "model.safetensors.index.json").write_text(
        '{"metadata":{"total_size":99999999},"weight_map":{"unused":"missing-shard.safetensors"}}'
    )
    config = Main_Diffusers_Wan_Config.model_construct(
        key="t5", name="t5", path=str(tmp_path), repo_variant=ModelRepoVariant.FP16, cpu_only=True
    )
    loader = cold_loader(WanDiffusersModel, (folder / "model.safetensors").stat().st_size)
    loader.load_model(config, SubModelType.TextEncoder)


def test_flux3_tokenizer_admits_cold_parse_before_opening_json(cold_loader, tmp_path):
    folder = tmp_path / "text_encoder"
    folder.mkdir()
    (folder / "tokenizer.json").write_text("{}")
    config = Main_Diffusers_Flux3_Config.model_construct(
        key="flux3", name="flux3", path=str(tmp_path), repo_variant=None, cpu_only=True
    )

    with pytest.raises(torch.OutOfMemoryError, match="Insufficient host memory"):
        cold_loader(Flux3DiffusersModel, 64 * 2**20).load_model(config, SubModelType.Tokenizer)


@pytest.mark.parametrize(
    ("loader_cls", "config_cls", "module_path"),
    [
        (Krea2DiffusersModel, Main_Diffusers_Krea2_Config, "krea2"),
        (ZImageDiffusersModel, Main_Diffusers_ZImage_Config, "z_image"),
    ],
)
def test_krea_and_zimage_variant_fallbacks_admit_weights_before_retry(
    cold_loader, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, loader_cls, config_cls, module_path: str
) -> None:
    folder = tmp_path / "transformer"
    folder.mkdir()
    checkpoint = folder / "diffusion_pytorch_model.safetensors"
    checkpoint.write_bytes(bytes(256))
    config = config_cls.model_construct(
        key="fallback", name="fallback", path=str(tmp_path), repo_variant=ModelRepoVariant.FP16, cpu_only=True
    )

    class FakeDiffusersModel:
        calls: list[dict[str, Any]] = []

        @classmethod
        def from_pretrained(cls, _path, **kwargs):
            cls.calls.append(kwargs)
            if kwargs.get("variant"):
                raise OSError("no file named diffusion_pytorch_model.fp16.safetensors")
            return torch.nn.Linear(1, 1)

    loader = cold_loader(loader_cls, 255)
    loader.get_hf_load_class = lambda *_args: FakeDiffusersModel
    loader._decision = lambda *_args: SimpleNamespace(dtype=torch.float32)
    loader._apply_fp8_layerwise_casting = lambda model, *_args: model
    if module_path == "z_image":
        from invokeai.backend.model_manager.load.model_loaders import z_image

        loader._is_sdnq_folder = lambda *_args: False
        monkeypatch.setattr(z_image, "resolve_submodel_path", lambda _config, _submodel, path: path)

    cache = loader._ram_cache
    calls: list[tuple[int, int | None]] = []
    make_room = cache.make_room

    def record_make_room(bytes_needed: int, *, host_bytes_needed: int | None = None):
        calls.append((bytes_needed, host_bytes_needed))
        return make_room(bytes_needed, host_bytes_needed=host_bytes_needed)

    cache.make_room = record_make_room
    with pytest.raises(MemoryError, match="Insufficient host memory"):
        loader._load_model(config, SubModelType.Transformer)

    assert calls == [(checkpoint.stat().st_size, checkpoint.stat().st_size)]
    assert len(FakeDiffusersModel.calls) == 1
    assert FakeDiffusersModel.calls[0]["variant"] == "fp16"

    # A retry without a host limit should read the untagged file without walking its size first.
    monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.generic_diffusers._untagged_weights_size",
        lambda *_: pytest.fail("unexpected fallback size walk"),
    )
    calls.clear()
    FakeDiffusersModel.calls.clear()
    loader._load_model(config, SubModelType.Transformer)
    assert [call.get("variant") for call in FakeDiffusersModel.calls] == ["fp16", None]
    assert calls == []


@pytest.fixture
def discrete_windows(cold_loader, monkeypatch, tmp_path):
    """A cold mapped-safetensors load on Windows without integrated CUDA, and the probe calls and waits it makes."""
    path = tmp_path / "weights.safetensors"
    save_file({"layer.weight": torch.zeros(32, 32, dtype=torch.bfloat16)}, path)
    size = path.stat().st_size
    loader = cold_loader(MiniMaxH3TextEncoderCheckpointModel, 4 * size)
    cache = loader._ram_cache
    simulated_sys = SimpleNamespace(platform="win32", maxsize=sys.maxsize)
    monkeypatch.setattr(devices, "sys", simulated_sys)
    monkeypatch.setattr(memory_manager, "sys", simulated_sys)
    # The wait before an early refusal is recorded instead of slept. Only the memory manager's `time` is replaced: the
    # cache's threads and this file's polling loops keep the real one.
    waits: list[float] = []
    during_wait: list[Callable[[], None]] = []

    def wait(seconds: float) -> None:
        waits.append(seconds)
        for event in during_wait:
            event()

    monkeypatch.setattr(memory_manager, "time", SimpleNamespace(sleep=wait, time=time.time))
    monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: False)
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 5 * 2**30)
    # The commit bound counts torch's unused allocator blocks: none here, also on a machine with a GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    built: list[bool] = []
    monkeypatch.setattr(loader, "_load_model", lambda *_: built.append(True) or torch.nn.Linear(2, 2))
    config = Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config.model_construct(
        key="key", name="model", path=str(path), cpu_only=True
    )
    probes: list[int] = []

    def set_probe(can_commit):
        def probe(nbytes: int) -> bool:
            probes.append(nbytes)
            return can_commit()

        monkeypatch.setattr(devices, "windows_can_commit", probe)

    # A full collection walks the whole worker heap, and every load here runs several. Freezing what exists by now
    # leaves them the objects the test creates.
    gc.freeze()
    yield SimpleNamespace(
        loader=loader,
        cache=cache,
        config=config,
        size=size,
        built=built,
        probes=probes,
        set_probe=set_probe,
        waits=waits,
        during_wait=during_wait,
    )
    gc.unfreeze()


def test_windows_discrete_load_proceeds_when_commit_is_available(discrete_windows):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    w.set_probe(lambda: True)

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    # Reading maps the file twice at the peak, plus slack of min(1 GiB, file) (the file itself here).
    assert set(w.probes) == {3 * w.size}
    assert _is_cached(w.cache, "idle")


@pytest.fixture
def no_automatic_gc():
    """Only an explicit collection frees a reference cycle: Python's own could run at any allocation."""
    gc.disable()
    yield
    gc.enable()


def _model_in_a_reference_cycle(on_collected: Callable[[], None]) -> torch.nn.Module:
    """A model that outlives its cache entry until a collection, which then calls `on_collected`."""
    model = torch.nn.Linear(4, 4)
    # A plain attribute: the module tree, and with it the cache's size walk, stays as it is.
    object.__setattr__(model, "cycle", [model])
    weakref.finalize(model, on_collected)
    return model


def _put_locked_before(cache: ModelCache, locked_key: str, *idle_keys: str):
    """Cache `locked_key` as the least recently used entry and lock it through the cache, so a sweep must pass it."""
    cache.put(locked_key, torch.nn.Linear(4, 4))
    record = cache.get(locked_key)
    cache.lock(record, None)
    for key in idle_keys:
        cache.put(key, torch.nn.Linear(4, 4), prefetch=True)
    assert cache._cache_stack.index(locked_key) < min(cache._cache_stack.index(key) for key in idle_keys)
    return record


def test_windows_discrete_load_evicts_idle_models_only_until_commit_is_available(discrete_windows):
    w = discrete_windows
    locked = _put_locked_before(w.cache, "locked", "oldest", "newest")
    try:
        # The sweep passes the locked entry, drops the least recently used idle model, and then commit suffices.
        w.set_probe(lambda: "oldest" not in w.cache._cached_models)

        w.loader.load_model(w.config, SubModelType.TextEncoder)

        assert w.built
        assert not _is_cached(w.cache, "oldest")
        assert "newest" in w.cache._cached_models
        assert "locked" in w.cache._cached_models
    finally:
        w.cache.unlock(locked)


def test_windows_discrete_load_releases_the_allocator_cache_before_evicting(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    released: list[bool] = []
    monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda cls, force=False: released.append(True)))
    w.set_probe(lambda: bool(released))

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    assert released
    assert _is_cached(w.cache, "idle")


@pytest.fixture
def peer_windows(discrete_windows, monkeypatch, tmp_path):
    """`discrete_windows` with two device caches on one RamBudget: the loader's and a peer's."""
    from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
    from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore

    store = SharedCpuWeightsStore()
    budget = RamBudget(max_bytes=2**30, shared_store=store)
    caches = [
        ModelCache(
            execution_device_working_mem_gb=0.0,
            enable_partial_loading=False,
            keep_ram_copy_of_weights=True,
            max_ram_cache_size_gb=1.0,
            max_vram_cache_size_gb=0.0,
            execution_device="cpu",
            logger=InvokeAILogger.get_logger("test"),
            shared_cpu_weights=store,
            ram_budget=budget,
        )
        for _ in range(2)
    ]
    cache, peer = caches
    monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: False)
    loader = MiniMaxH3TextEncoderCheckpointModel(
        InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path), InvokeAILogger.get_logger("test"), cache
    )
    built: list[bool] = []
    monkeypatch.setattr(loader, "_load_model", lambda *_: built.append(True) or torch.nn.Linear(2, 2))
    w = discrete_windows
    yield SimpleNamespace(
        loader=loader,
        cache=cache,
        peer=peer,
        store=store,
        built=built,
        config=w.config,
        set_probe=w.set_probe,
        waits=w.waits,
    )
    for each in caches:
        each.shutdown()


def test_windows_discrete_load_evicts_a_peer_cache_when_commit_stays_short(peer_windows):
    w = peer_windows
    # A peer sweep honors the unclaimed put() grace, so the peer model is cached as a prefetch.
    w.peer.put("peer-idle", torch.nn.Linear(4, 4), prefetch=True)
    w.set_probe(lambda: "peer-idle" not in w.peer._cached_models)

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    assert not _is_cached(w.peer, "peer-idle")


def test_windows_discrete_load_sweeps_the_local_cache_before_a_peer_cache(peer_windows, monkeypatch):
    w = peer_windows
    w.cache.put("local-idle", torch.nn.Linear(4, 4), prefetch=True)
    w.peer.put("peer-idle", torch.nn.Linear(4, 4), prefetch=True)
    # Whether the local model was already gone at each release of the allocator.
    released_after_local_eviction: list[bool] = []
    monkeypatch.setattr(
        TorchDevice,
        "empty_cache",
        classmethod(
            lambda cls, force=False: released_after_local_eviction.append("local-idle" not in w.cache._cached_models)
        ),
    )
    w.set_probe(lambda: True in released_after_local_eviction)

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    assert not _is_cached(w.cache, "local-idle")
    assert _is_cached(w.peer, "peer-idle")


def test_windows_commit_sweep_collects_what_a_peer_sweep_evicted(peer_windows, monkeypatch, no_automatic_gc):
    w = peer_windows
    collected: list[bool] = []
    w.peer.put("peer-cycle", _model_in_a_reference_cycle(lambda: collected.append(True)), prefetch=True)
    need = 41 * 2**30
    # Dropping the peer's entry frees nothing until its model is collected.
    _simulate_commit(monkeypatch, lambda: need if collected else need - 100)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert collected


def test_windows_commit_sweep_leaves_a_peer_alone_when_local_garbage_was_enough(
    peer_windows, monkeypatch, no_automatic_gc
):
    w = peer_windows
    collected: list[bool] = []
    w.cache.put("cycle", _model_in_a_reference_cycle(lambda: collected.append(True)), prefetch=True)
    # An entry the sweep passes, so it probes again after the eviction and before it collects.
    w.cache.put("fresh", torch.nn.Linear(4, 4))
    w.peer.put("peer-idle", torch.nn.Linear(4, 4), prefetch=True)
    released_after_collection: list[bool] = []
    monkeypatch.setattr(
        TorchDevice,
        "empty_cache",
        classmethod(lambda cls, force=False: released_after_collection.append(bool(collected))),
    )
    need = 41 * 2**30
    # The commit comes back once the allocator is released after the collection.
    _simulate_commit(monkeypatch, lambda: need if True in released_after_collection else need - 100)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.cache, "cycle")
    assert _is_cached(w.peer, "peer-idle")


@pytest.mark.parametrize("cached_in", ["cache", "peer"])
def test_windows_commit_sweep_spares_a_model_in_its_unclaimed_put_grace(peer_windows, monkeypatch, cached_in):
    w = peer_windows
    holder = getattr(w, cached_in)
    holder.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    holder.put("fresh", torch.nn.Linear(4, 4))
    assert holder._cached_models["fresh"].awaiting_first_use
    need = 41 * 2**30
    # Short by less than the bound allows, so the sweep runs, and short still once the idle model is gone.
    _simulate_commit(monkeypatch, lambda: need - 100)

    with pytest.raises(MemoryError, match="needs about 41.0 GiB"):
        w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(holder, "idle")
    assert "fresh" in holder._cached_models


def test_windows_discrete_load_refuses_before_reading_when_commit_stays_short(discrete_windows):
    w = discrete_windows
    # The locked entry is the oldest, so the sweep has to pass it to reach the idle one.
    locked = _put_locked_before(w.cache, "locked", "idle")
    w.set_probe(lambda: False)
    try:
        with pytest.raises(torch.OutOfMemoryError) as refusal:
            w.loader.load_model(w.config, SubModelType.TextEncoder)

        message = str(refusal.value)
        assert (
            "Windows cannot provide enough virtual memory to read 'weights.safetensors': reading it needs about "
            "0.0 GiB of committed memory (RAM plus page file)"
        ) in message
        assert (
            "Close other programs or enlarge the Windows page file: "
            "https://invoke.ai/configuration/optimization/low-vram-mode/#windows-page-file"
        ) in message
        assert not w.built
        assert not _is_cached(w.cache, "idle")
        assert "locked" in w.cache._cached_models
    finally:
        w.cache.unlock(locked)


@pytest.mark.parametrize(
    ("free_bytes", "swept", "available", "growth"),
    [
        (12 * 2**30, False, ", and only about 12.0 GiB is available", " by up to about 29.0 GiB"),
        (12 * 2**30, True, ", and only about 12.0 GiB is available", " by about 29.0 GiB"),
        # Rounded up: a small gap is not "0.0 GiB".
        (41 * 2**30 - 40 * 2**20, False, ", and only about 41.0 GiB is available", " by up to about 0.1 GiB"),
        (80 * 2**30, False, "", ""),
        (None, False, "", ""),
    ],
    ids=["short", "short-after-a-sweep", "barely-short", "not-short", "unknown"],
)
def test_windows_refusal_reports_available_commit_and_page_file_growth_only_when_short(
    discrete_windows, monkeypatch, free_bytes, swept, available, growth
):
    w = discrete_windows
    if swept:
        # An entry without a known size: nothing is refused up front, and the sweep fails.
        w.cache.put("opaque", SimpleNamespace(), prefetch=True)
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: free_bytes)
    w.set_probe(lambda: False)

    # Two mappings of the 20 GiB file plus 1 GiB to build from: 41 GiB.
    with pytest.raises(MemoryError) as refusal:
        w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    message = str(refusal.value)
    assert (
        "to read 'big.safetensors': reading it needs about 41.0 GiB of committed memory (RAM plus page file)"
        f"{available}. Close other programs or enlarge the Windows page file{growth}: https"
    ) in message
    assert "after unloading" not in message
    # Only the refusal that saves the sweep waits first.
    assert bool(w.waits) is not swept


def test_windows_probe_asks_for_the_read_peak_not_the_read_plus_construction(discrete_windows):
    w = discrete_windows
    w.set_probe(lambda: True)
    # Layerwise storage builds up to the whole file privately, but only after the doubled mapping is gone.
    demand = memory_manager.MappedSafetensors(20 * 2**30, 20 * 2**30, "big.safetensors")

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=demand)

    # 2 x 20 GiB for the mappings plus 1 GiB of slack, not 60 GiB.
    assert set(w.probes) == {41 * 2**30}


def test_windows_commit_is_not_probed_off_windows(discrete_windows, monkeypatch):
    w = discrete_windows
    w.set_probe(lambda: pytest.fail("the commit probe must not run"))
    monkeypatch.setattr(memory_manager, "sys", SimpleNamespace(platform="linux", maxsize=sys.maxsize))

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built


def test_windows_bundled_flux_transformer_checks_commit_for_the_whole_mapped_file(
    discrete_windows, monkeypatch, tmp_path
):
    w = discrete_windows
    path = tmp_path / "bundle.safetensors"
    save_file(
        {
            "model.diffusion_model.double_blocks.0.img_attn.norm.key_norm.scale": torch.zeros(4, dtype=torch.bfloat16),
            "model.diffusion_model.img_in.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
            "text_encoders.clip.weight": torch.zeros(64, 64, dtype=torch.bfloat16),
        },
        path,
    )
    loader = FluxCheckpointModel(
        InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path), InvokeAILogger.get_logger("test"), w.cache
    )
    monkeypatch.setattr(loader, "_load_model", lambda *_: torch.nn.Linear(2, 2))
    w.set_probe(lambda: True)
    config = Main_Checkpoint_FLUX_Config.model_construct(key="bundle", name="bundle", path=str(path), cpu_only=True)

    loader.load_model(config, SubModelType.Transformer)

    # The whole file is mapped twice, not only the selected tensors, with a file smaller than 1 GiB as its own slack.
    assert set(w.probes) == {3 * path.stat().st_size}


def test_windows_discrete_load_proceeds_when_commit_cannot_be_probed(discrete_windows):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    w.set_probe(lambda: None)

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    assert _is_cached(w.cache, "idle")


def test_windows_commit_sweep_never_forces_the_allocator_release(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    forced: list[bool] = []
    monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda cls, force=False: forced.append(force)))
    w.set_probe(lambda: False)

    with pytest.raises(torch.OutOfMemoryError, match="Windows"):
        w.loader.load_model(w.config, SubModelType.TextEncoder)

    # A forced trim frees a busy peer's blocks: the probe would pass on commit the peer takes back during the read.
    assert forced and not any(forced)


def test_windows_commit_sweep_releases_the_allocator_after_each_eviction(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("oldest", torch.nn.Linear(4, 4), prefetch=True)
    w.cache.put("newest", torch.nn.Linear(4, 4), prefetch=True)
    released_after_eviction: list[bool] = []
    monkeypatch.setattr(
        TorchDevice,
        "empty_cache",
        classmethod(lambda cls, force=False: released_after_eviction.append("oldest" not in w.cache._cached_models)),
    )
    # The first eviction is enough, but only once the allocator has returned what it freed.
    w.set_probe(lambda: True in released_after_eviction)

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    assert not _is_cached(w.cache, "oldest")
    assert _is_cached(w.cache, "newest")
    # Before the sweep, after collecting garbage, after the one eviction, and once more as the sweep ends: not once
    # per probe.
    assert released_after_eviction == [False, False, True, True]


def _demand_20_gib() -> memory_manager.MappedSafetensors:
    """A read peaking at 41 GiB, far above anything the tiny test models could give back."""
    return memory_manager.MappedSafetensors(20 * 2**30, 2**30, "big.safetensors")


def _simulate_commit(monkeypatch, available) -> None:
    monkeypatch.setattr(devices, "windows_can_commit", lambda nbytes: nbytes <= available())


def _tekken_adapter():
    """FLUX.2's own tokenizer wrapper, which is no transformers tokenizer; its contents do not matter here."""
    return object.__new__(_TekkenRawTextAdapter)


@pytest.mark.parametrize(
    "extra_entry", [None, DDIMScheduler, _tekken_adapter], ids=["models", "with-a-scheduler", "with-tekken"]
)
def test_windows_impossible_read_is_refused_without_evicting_anything(peer_windows, monkeypatch, extra_entry):
    w = peer_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    w.peer.put("peer-idle", torch.nn.Linear(4, 4), prefetch=True)
    if extra_entry is not None:
        # Holds no tensors, so the cache records no size for it.
        w.cache.put("tensorless", extra_entry(), prefetch=True)
    cached = set(w.cache._cached_models)
    _simulate_commit(monkeypatch, lambda: 30 * 2**30)

    # A model far above the RAM cache cap, as `admit_load` passes it: making room for it alone would empty the cache.
    with pytest.raises(MemoryError, match="needs about 41.0 GiB"):
        w.cache.memory_manager.admit_construction(20 * 2**30, host_bytes_needed=_demand_20_gib())

    assert set(w.cache._cached_models) == cached
    assert _is_cached(w.peer, "peer-idle")
    assert w.waits == [memory_manager._COMMIT_REFUSAL_RECHECK_SECONDS]


def test_windows_read_is_not_refused_when_commit_becomes_available_during_the_wait(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    free = [30 * 2**30]
    _simulate_commit(monkeypatch, lambda: free[0])
    # As a system-managed page file that grows after the first probes.
    w.during_wait.append(lambda: free.__setitem__(0, 41 * 2**30))

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert w.waits == [memory_manager._COMMIT_REFUSAL_RECHECK_SECONDS]
    assert _is_cached(w.cache, "idle")


def test_windows_read_is_not_refused_for_commit_that_only_garbage_holds(discrete_windows, monkeypatch, no_automatic_gc):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    free = [30 * 2**30]
    _simulate_commit(monkeypatch, lambda: free[0])
    # No cache entry accounts for it: the bound alone would fall far short of the 41 GiB.
    _model_in_a_reference_cycle(lambda: free.__setitem__(0, 41 * 2**30))

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert w.waits == []
    assert _is_cached(w.cache, "idle")


def test_windows_commit_sweep_runs_when_a_peer_session_starts_during_the_wait(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    busy = [False]
    monkeypatch.setattr(GENERATION_DEVICE_POOL, "any_other_device_busy", lambda _device: busy[0])
    w.during_wait.append(lambda: busy.__setitem__(0, True))
    _simulate_commit(monkeypatch, lambda: 30 * 2**30)

    with pytest.raises(MemoryError):
        w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert len(w.waits) == 1
    assert not _is_cached(w.cache, "idle")


def test_windows_commit_sweep_runs_when_a_cached_model_is_locked_during_the_wait(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("used", torch.nn.Linear(4, 4), prefetch=True)
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    record = w.cache.get("used")
    # Neither the probe nor the device pool sees this lock, only a bound taken again after the wait.
    w.during_wait.append(lambda: w.cache.lock(record, None))
    _simulate_commit(monkeypatch, lambda: 30 * 2**30)

    try:
        with pytest.raises(MemoryError):
            w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

        assert len(w.waits) == 1
        assert not _is_cached(w.cache, "idle")
        assert "used" in w.cache._cached_models
    finally:
        w.cache.unlock(record)


@pytest.mark.parametrize("unlock_at", ["after-the-bound", "during-the-local-eviction"])
def test_windows_commit_sweep_reaches_a_peer_model_unlocked_during_the_load(peer_windows, monkeypatch, unlock_at):
    w = peer_windows
    w.cache.put("local-idle", torch.nn.Linear(4, 4), prefetch=True)
    w.peer.put("peer-model", torch.nn.Linear(4, 4), prefetch=True)
    record = w.peer.get("peer-model")
    w.peer.lock(record, None)
    locked = [True]

    def unlock() -> None:
        if locked:
            locked.clear()
            w.peer.unlock(record)

    # The peer's model stands for the 11 GiB that are missing: the read fits once it has been dropped.
    _simulate_commit(monkeypatch, lambda: 30 * 2**30 if "peer-model" in w.peer._cached_models else 41 * 2**30)
    if unlock_at == "after-the-bound":
        bound = w.cache.memory_manager._windows_releasable_commit_bound

        def bound_then_unlock():
            result = bound()
            unlock()
            return result

        monkeypatch.setattr(w.cache.memory_manager, "_windows_releasable_commit_bound", bound_then_unlock)
    else:
        monkeypatch.setattr(
            TorchDevice,
            "empty_cache",
            classmethod(lambda cls, force=False: None if "local-idle" in w.cache._cached_models else unlock()),
        )

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.peer, "peer-model")


@pytest.mark.parametrize("held_by", ["a-lock", "a-first-use-hold"])
def test_windows_commit_sweep_reaches_an_own_model_released_during_the_load(discrete_windows, monkeypatch, held_by):
    """Another thread of this cache (Expand Prompt on an API thread, say) may be using a model and release it."""
    w = discrete_windows
    w.cache.put("held", torch.nn.Linear(4, 4), prefetch=True)
    # The held model stands for the 11 GiB that are missing: the read fits once it has been dropped.
    _simulate_commit(monkeypatch, lambda: 30 * 2**30 if "held" in w.cache._cached_models else 41 * 2**30)
    if held_by == "a-lock":
        record = w.cache.get("held")
        w.cache.lock(record, None)
        bound = w.cache.memory_manager._windows_releasable_commit_bound

        def bound_then_unlock():
            result = bound()
            w.cache.unlock(record)
            return result

        monkeypatch.setattr(w.cache.memory_manager, "_windows_releasable_commit_bound", bound_then_unlock)
    else:
        # A wrapper that is dropped without being entered: the cache's worker releases its hold.
        record, claim = w.cache.get_with_first_use_claim("held")
        wrappers = [LoadedModelWithoutConfig(cache_record=record, cache=w.cache, first_use_claim=claim)]
        del claim
        assert record.first_use_holds == 1
        make_room = w.cache.make_room

        def make_room_then_drop_the_wrapper(*args, **kwargs):
            result = make_room(*args, **kwargs)
            wrappers.clear()
            deadline = time.monotonic() + 5
            while record.first_use_holds and time.monotonic() < deadline:
                time.sleep(0.01)
            assert record.first_use_holds == 0
            return result

        monkeypatch.setattr(w.cache, "make_room", make_room_then_drop_the_wrapper)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.cache, "held")


def test_windows_commit_sweep_runs_when_a_peer_session_starts_after_the_bound(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    busy = [False]
    monkeypatch.setattr(GENERATION_DEVICE_POOL, "any_other_device_busy", lambda _device: busy[0])
    bound = w.cache.memory_manager._windows_releasable_commit_bound

    def bound_then_a_session_starts():
        result = bound()
        busy[0] = True
        return result

    monkeypatch.setattr(w.cache.memory_manager, "_windows_releasable_commit_bound", bound_then_a_session_starts)
    _simulate_commit(monkeypatch, lambda: 30 * 2**30)

    with pytest.raises(MemoryError):
        w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.cache, "idle")


def test_windows_commit_sweep_runs_while_another_device_is_mid_session(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    monkeypatch.setattr(GENERATION_DEVICE_POOL, "any_other_device_busy", lambda _device: True)
    _simulate_commit(monkeypatch, lambda: 30 * 2**30)

    with pytest.raises(MemoryError):
        w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    # What that session holds may come free during the sweep, so nothing is refused up front.
    assert not _is_cached(w.cache, "idle")


def test_windows_commit_sweep_runs_while_a_peer_cache_is_busy(peer_windows, monkeypatch):
    w = peer_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    _simulate_commit(monkeypatch, lambda: 30 * 2**30)
    held, done = threading.Event(), threading.Event()

    def hold_the_peer_lock() -> None:
        with w.peer._lock:
            held.set()
            done.wait(timeout=30)

    thread = threading.Thread(target=hold_the_peer_lock)
    thread.start()
    try:
        assert held.wait(timeout=5)
        with pytest.raises(MemoryError):
            w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())
    finally:
        done.set()
        thread.join()

    assert not _is_cached(w.cache, "idle")


def test_windows_commit_bound_allows_for_entries_without_tensors(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("scheduler", DDIMScheduler(), prefetch=True)
    monkeypatch.setattr(memory_manager, "_COMMIT_BOUND_SLACK", 0)
    need = 41 * 2**30
    _simulate_commit(monkeypatch, lambda: need - 512 * 2**20 if "scheduler" in w.cache._cached_models else need)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.cache, "scheduler")


def test_windows_commit_bound_counts_whole_file_mappings(discrete_windows, monkeypatch):
    w = discrete_windows
    model = torch.nn.Linear(4, 4, bias=False)
    # Storage torch did not allocate itself, as a view of a mapped file is: the bound asks Windows what backs it.
    model.weight = torch.nn.Parameter(torch.from_numpy(np.zeros((4, 4), dtype=np.float32)))
    w.cache.put("mapped", model, prefetch=True)
    monkeypatch.setattr(memory_manager, "_COMMIT_BOUND_SLACK", 0)
    mapping = 8 * 2**30
    monkeypatch.setattr(_windows_weight_transfer, "mapped_allocation", lambda start, _nbytes: (start, mapping))
    need = 41 * 2**30
    _simulate_commit(monkeypatch, lambda: need - mapping // 2 if "mapped" in w.cache._cached_models else need)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.cache, "mapped")


def test_windows_commit_bound_sees_shared_weights_queued_for_release(peer_windows, monkeypatch):
    w = peer_windows
    w.store.acquire("finalized", {"weight": torch.zeros(4)})
    # As a finalizer does when the collection runs it: the release is only queued.
    w.store.release_deferred("finalized")
    need = 41 * 2**30
    _simulate_commit(monkeypatch, lambda: need - 5 * 2**30 if "finalized" in w.store._entries else need)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())


def test_windows_commit_sweep_runs_when_eviction_can_cover_the_read(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    need = 41 * 2**30
    _simulate_commit(monkeypatch, lambda: need - 100 if "idle" in w.cache._cached_models else need)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.cache, "idle")


def test_windows_commit_sweep_runs_when_an_entry_has_no_known_size(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    w.cache.put("opaque", SimpleNamespace(), prefetch=True)
    _simulate_commit(monkeypatch, lambda: 30 * 2**30)

    with pytest.raises(MemoryError):
        w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    # Without a bound on what it holds, nothing is refused up front: the sweep tries.
    assert not _is_cached(w.cache, "idle")


def test_windows_commit_bound_counts_unused_allocator_blocks(discrete_windows, monkeypatch):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4), prefetch=True)
    monkeypatch.setattr(memory_manager, "_COMMIT_BOUND_SLACK", 0)
    need, unused, model_bytes = 41 * 2**30, 8 * 2**30, 4 * 4 * 4 + 4 * 4
    released_after_eviction: list[bool] = []
    monkeypatch.setattr(
        TorchDevice,
        "empty_cache",
        classmethod(lambda cls, force=False: released_after_eviction.append("idle" not in w.cache._cached_models)),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _index: unused)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _index: 0)
    # The blocks come back only with a release after the eviction (as when a busy peer defers the earlier ones), so
    # the read fits only by both together.
    _simulate_commit(monkeypatch, lambda: need if True in released_after_eviction else need - unused - model_bytes)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.cache, "idle")


def test_windows_commit_bound_counts_peer_caches(peer_windows, monkeypatch):
    w = peer_windows
    monkeypatch.setattr(memory_manager, "_COMMIT_BOUND_SLACK", 0)
    w.peer.put("peer-idle", torch.nn.Linear(4, 4), prefetch=True)
    need, model_bytes = 41 * 2**30, 4 * 4 * 4 + 4 * 4
    _simulate_commit(monkeypatch, lambda: need - model_bytes if "peer-idle" in w.peer._cached_models else need)

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=_demand_20_gib())

    assert not _is_cached(w.peer, "peer-idle")
