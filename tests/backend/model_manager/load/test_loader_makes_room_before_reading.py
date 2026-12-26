"""The cache makes room for a single-file checkpoint before its payload is read into process memory.

A float8 checkpoint is read with ``pread``, so its tensors are ordinary process memory the OS cannot reclaim, unlike
the page cache an mmap load leaves them in. The room for that read is made by the loader base class, which asks the
cache for the file's size before ``_load_model`` runs; the single-file loaders reserve again later for the state dict
they build, which replaces that request rather than adding to it (``make_room`` holds nothing).
"""

import ast
import json
import sys
import threading
import weakref
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.backend.model_manager.configs.clip_embed import CLIPEmbed_Checkpoint_L_Config
from invokeai.backend.model_manager.configs.main import (
    Main_BnBNF4_FLUX_Config,
    Main_Checkpoint_Anima_Config,
    Main_Checkpoint_ErnieImage_Config,
    Main_Checkpoint_Flux2_Config,
    Main_Checkpoint_Flux3_Config,
    Main_Checkpoint_FLUX_Config,
    Main_Checkpoint_Ideogram4_Config,
    Main_Checkpoint_Krea2_Config,
    Main_Checkpoint_MiniMaxH3_Config,
    Main_Checkpoint_MiniMaxH3Image_Config,
    Main_Checkpoint_MossImage_Config,
    Main_Checkpoint_QwenImage21_Config,
    Main_Checkpoint_QwenImage_Config,
    Main_Checkpoint_Wan_Config,
    Main_Checkpoint_ZImage_Config,
    Main_Diffusers_Flux3_Config,
    Main_Diffusers_Krea2_Config,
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
from invokeai.backend.model_manager.load.load_default import ModelLoader
from invokeai.backend.model_manager.load.model_cache import memory_manager
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders.anima import AnimaCheckpointModel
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
from invokeai.backend.model_manager.load.model_loaders.krea2 import (
    Krea2CheckpointModel,
    Krea2DiffusersModel,
    Qwen3VLEncoderCheckpointLoader,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3 import (
    MiniMaxH3CheckpointModel,
    MiniMaxH3TextEncoderCheckpointModel,
)
from invokeai.backend.model_manager.load.model_loaders.minimax_h3_image import MiniMaxH3ImageCheckpointModel
from invokeai.backend.model_manager.load.model_loaders.mistral_encoder import MistralEncoderCheckpointLoader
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
from invokeai.backend.util import devices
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
    "vae.VAELoader": "VAE, up to about 340 MB",
    "wan.WanCheckpointModel": "reads every tensor with pread into owned memory",
    "z_image.Qwen3EncoderSDNQLoader": _SDNQ_REASON,
    "z_image.ZImageSDNQCheckpointModel": _SDNQ_REASON,
    "z_image.ZImageFunControlNetLoader": "Fun ControlNet, about 3 GB; load_file, not covered",
}


def _undeclared_registrations() -> set[str]:
    import importlib
    import pkgutil

    from invokeai.backend.model_manager.load import model_loaders
    from invokeai.backend.model_manager.load.model_loader_registry import ModelLoaderRegistry

    for module in pkgutil.iter_modules(model_loaders.__path__):
        importlib.import_module(f"{model_loaders.__name__}.{module.name}")
    return {
        f"{loader.__module__.rpartition('.')[2]}.{loader.__qualname__}"
        for key, loader in ModelLoaderRegistry._registry.items()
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


# "auto" is the helper's conditional reader (mmap except fp8/pread). FluxCheckpointModel also has its own bundle
# estimator for selected transformer payload and converted scales; a bundle is covered in a test of its own below.
@pytest.mark.parametrize(
    ("loader_cls", "config_cls", "submodel", "reader"),
    [
        (CLIPSingleFileLoader, CLIPEmbed_Checkpoint_L_Config, SubModelType.TextEncoder, "auto"),
        (ErnieImageCheckpointModel, Main_Checkpoint_ErnieImage_Config, SubModelType.Transformer, "auto"),
        (Ideogram4CheckpointModel, Main_Checkpoint_Ideogram4_Config, SubModelType.Transformer, "auto"),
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
    ],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["mapped", "owned"])
def test_windows_cold_load_checks_commit_for_the_selected_safetensors_reader(
    cold_loader, monkeypatch, tmp_path, loader_cls, config_cls, submodel, reader, dtype
):
    path = tmp_path / "weights.safetensors"
    save_file({"layer.weight": torch.zeros(32, 32, dtype=dtype)}, path)
    config = config_cls.model_construct(key="key", name="model", path=str(path), cpu_only=True)
    size = path.stat().st_size
    loader = cold_loader(loader_cls, 4 * size)
    patch_integrated_cuda(monkeypatch, platform="win32")
    monkeypatch.setattr(devices.psutil, "virtual_memory", lambda: SimpleNamespace(available=4 * size))
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 2 * size)
    monkeypatch.setattr(loader, "_load_model", lambda *_: torch.nn.Linear(2, 2))
    # Explicit mmap readers map either dtype; auto readers mmap dense weights and pread fp8 weights.
    if reader == "mmap" or dtype == torch.bfloat16:
        with pytest.raises(torch.OutOfMemoryError, match="Windows commit"):
            loader.load_model(config, submodel)
    else:
        loader.load_model(config, submodel)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["mapped", "owned"])
def test_windows_qwen3_vl_text_llm_checks_commit_for_the_encoder_file(cold_loader, monkeypatch, tmp_path, dtype):
    path = tmp_path / "qwen3vl.safetensors"
    save_file({"layer.weight": torch.zeros(32, 32, dtype=dtype)}, path)
    record = qwen3_vl_encoder_file("vl").model_copy(update={"path": str(path), "cpu_only": True})
    config = view_as(record, ModelType.TextLLM)
    size = path.stat().st_size
    loader = cold_loader(TextLLMQwen3VLLoader, 4 * size)
    patch_integrated_cuda(monkeypatch, platform="win32")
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


def test_metadata_does_not_open_a_second_mmap_over_the_payload(monkeypatch, tmp_path):
    path = tmp_path / "layer.safetensors"
    save_file({"layer.weight": torch.ones(32)}, path, metadata={"hint": "keep"})
    log = record_reads(monkeypatch)
    sd = load_safetensors_checkpoint(path)
    assert read_safetensors_metadata(path) == {"hint": "keep"}
    assert log.tensors == sd
    assert log.backends == ["mmap", "pread"]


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
    """A cold mapped-safetensors load on Windows without integrated CUDA, and the probe calls it makes."""
    path = tmp_path / "weights.safetensors"
    save_file({"layer.weight": torch.zeros(32, 32, dtype=torch.bfloat16)}, path)
    size = path.stat().st_size
    loader = cold_loader(MiniMaxH3TextEncoderCheckpointModel, 4 * size)
    cache = loader._ram_cache
    simulated_sys = SimpleNamespace(platform="win32", maxsize=sys.maxsize)
    monkeypatch.setattr(devices, "sys", simulated_sys)
    monkeypatch.setattr(memory_manager, "sys", simulated_sys)
    monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: False)
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: 5 * 2**30)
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

    return SimpleNamespace(
        loader=loader, cache=cache, config=config, size=size, built=built, probes=probes, set_probe=set_probe
    )


def test_windows_discrete_load_proceeds_when_commit_is_available(discrete_windows):
    w = discrete_windows
    w.cache.put("idle", torch.nn.Linear(4, 4))
    w.set_probe(lambda: True)

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    # Reading maps the file twice at the peak, plus slack of min(1 GiB, file) (the file itself here).
    assert set(w.probes) == {3 * w.size}
    assert _is_cached(w.cache, "idle")


def _put_locked_before(cache: ModelCache, locked_key: str, *idle_keys: str):
    """Cache `locked_key` as the least recently used entry and lock it through the cache, so a sweep must pass it."""
    cache.put(locked_key, torch.nn.Linear(4, 4))
    record = cache.get(locked_key)
    cache.lock(record, None)
    for key in idle_keys:
        cache.put(key, torch.nn.Linear(4, 4))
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
    w.cache.put("idle", torch.nn.Linear(4, 4))
    released: list[bool] = []
    monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda cls, force=False: released.append(True)))
    w.set_probe(lambda: bool(released))

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    assert released
    assert _is_cached(w.cache, "idle")


def test_windows_discrete_load_releases_the_allocator_cache_with_nothing_cached(discrete_windows, monkeypatch):
    w = discrete_windows
    released: list[bool] = []
    monkeypatch.setattr(TorchDevice, "empty_cache", classmethod(lambda cls, force=False: released.append(True)))
    w.set_probe(lambda: bool(released))

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    assert w.built
    assert released


def test_windows_discrete_load_evicts_a_peer_cache_when_commit_stays_short(discrete_windows, monkeypatch, tmp_path):
    from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
    from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore

    w = discrete_windows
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
    try:
        monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: False)
        loader = MiniMaxH3TextEncoderCheckpointModel(
            InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path), InvokeAILogger.get_logger("test"), cache
        )
        monkeypatch.setattr(loader, "_load_model", lambda *_: w.built.append(True) or torch.nn.Linear(2, 2))
        # A peer sweep honors the unclaimed put() grace, so the peer model is cached as a prefetch.
        peer.put("peer-idle", torch.nn.Linear(4, 4), prefetch=True)
        w.set_probe(lambda: "peer-idle" not in peer._cached_models)

        loader.load_model(w.config, SubModelType.TextEncoder)

        assert w.built
        assert not _is_cached(peer, "peer-idle")
    finally:
        for each in caches:
            each.shutdown()


def test_windows_discrete_load_sweeps_the_local_cache_before_a_peer_cache(discrete_windows, monkeypatch, tmp_path):
    from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
    from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore

    w = discrete_windows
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
    try:
        monkeypatch.setattr(cache.memory_manager, "host_admission_applies", lambda: False)
        loader = MiniMaxH3TextEncoderCheckpointModel(
            InvokeAIAppConfig(use_memory_db=True, models_dir=tmp_path), InvokeAILogger.get_logger("test"), cache
        )
        monkeypatch.setattr(loader, "_load_model", lambda *_: w.built.append(True) or torch.nn.Linear(2, 2))
        cache.put("local-idle", torch.nn.Linear(4, 4), prefetch=True)
        peer.put("peer-idle", torch.nn.Linear(4, 4), prefetch=True)
        # Whether the local model was already gone at each release of the allocator.
        released_after_local_eviction: list[bool] = []
        monkeypatch.setattr(
            TorchDevice,
            "empty_cache",
            classmethod(
                lambda cls, force=False: released_after_local_eviction.append("local-idle" not in cache._cached_models)
            ),
        )
        w.set_probe(lambda: True in released_after_local_eviction)

        loader.load_model(w.config, SubModelType.TextEncoder)

        assert w.built
        assert not _is_cached(cache, "local-idle")
        assert _is_cached(peer, "peer-idle")
    finally:
        for each in caches:
            each.shutdown()


def test_windows_commit_sweep_reaches_a_model_still_in_its_unclaimed_put_grace(discrete_windows):
    w = discrete_windows
    w.cache.put("fresh", torch.nn.Linear(4, 4))
    w.cache._cached_models["fresh"].awaiting_first_use = True
    w.set_probe(lambda: "fresh" not in w.cache._cached_models)

    w.loader.load_model(w.config, SubModelType.TextEncoder)

    # Like make_room, this synchronous sweep leaves no orphaned grace standing in the way of a load.
    assert w.built
    assert not _is_cached(w.cache, "fresh")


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
    ("free_gib", "clause"),
    [(12, ", and only about 12.0 GiB is available"), (80, None), (None, None)],
)
def test_windows_refusal_names_the_available_commit_only_when_it_is_short(
    discrete_windows, monkeypatch, free_gib, clause
):
    w = discrete_windows
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: None if free_gib is None else free_gib * 2**30)
    w.set_probe(lambda: False)
    # Two mappings of the 20 GiB file plus 1 GiB to build from: 41 GiB.
    demand = memory_manager.MappedSafetensors(20 * 2**30, 2**30, "big.safetensors")

    with pytest.raises(MemoryError) as refusal:
        w.cache.memory_manager.admit_construction(0, host_bytes_needed=demand)

    message = str(refusal.value)
    assert (
        "to read 'big.safetensors': reading it needs about 41.0 GiB of committed memory (RAM plus page file)" in message
    )
    assert "after unloading" not in message
    if clause is None:
        assert "only about" not in message
    else:
        assert clause in message


def test_windows_probe_asks_for_the_read_peak_not_the_read_plus_construction(discrete_windows):
    w = discrete_windows
    w.set_probe(lambda: True)
    # Layerwise storage builds up to the whole file privately, but only after the doubled mapping is gone.
    demand = memory_manager.MappedSafetensors(20 * 2**30, 20 * 2**30, "big.safetensors")

    w.cache.memory_manager.admit_construction(0, host_bytes_needed=demand)

    # 2 x 20 GiB for the mappings plus 1 GiB of slack, not 60 GiB.
    assert w.probes == [41 * 2**30]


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

    size, demand = loader._get_load_size_estimates(config, path, SubModelType.Transformer, include_host=True)
    loader.load_model(config, SubModelType.Transformer)

    # The transformer is the scale (4 x bf16) and the weight (64 x bf16); nothing is converted. Its tensors are views
    # of the mapping. The estimate's construction bytes are min(1 GiB, file) = the file here, which exceeds the copied
    # scales (none), so it is the larger of the two.
    assert size == (4 + 64) * 2
    assert demand == memory_manager.MappedSafetensors(path.stat().st_size, path.stat().st_size)
    # The whole file is mapped twice, with a file smaller than 1 GiB as its own slack: 3 x file.
    assert set(w.probes) == {3 * path.stat().st_size}
