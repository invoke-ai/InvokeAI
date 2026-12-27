"""A shared standalone Qwen3-VL model is constructed and cached under its consumer's dtype policy.

Only device capabilities are simulated. Production loading, tiny real weights, cache lookups and cross-cache
CPU-weight adoption run normally; no accelerator kernels are exercised.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.model_load.model_load_default import ModelLoadService
from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
    Qwen3VLEncoder_Checkpoint_Config,
    Qwen3VLEncoder_GGUF_Config,
    Qwen3VLEncoder_Qwen3VLEncoder_Config,
    Qwen3VLVisionTower_GGUF_Config,
)
from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.model_manager.load.model_loaders.krea2 import Qwen3VLEncoderGGUFLoader
from invokeai.backend.model_manager.taxonomy import BaseModelType, Qwen3VLVariantType, SubModelType
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.util.devices import TorchDevice
from tests.backend.model_manager.load.qwen3vl_gguf_fixture import (
    tiny_qwen3vl_config,
    write_llamacpp_qwen3vl_gguf,
)
from tests.backend.model_manager.load.test_fp8_shared_weight_variants import _loader
from tests.backend.model_manager.load.test_qwen3_vl_vision_tower_loader import _llamacpp_tensors, _write_mmproj


def _model_record(monkeypatch, tmp_path, container, cpu_only):
    from transformers import Qwen3VLModel
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    architecture = tiny_qwen3vl_config()
    common = {
        "key": "shared-encoder",
        "name": "shared-encoder",
        "cpu_only": cpu_only,
        "variant": Qwen3VLVariantType.Qwen3VL_4B,
    }
    if container == "gguf":
        path = tmp_path / "encoder.gguf"
        write_llamacpp_qwen3vl_gguf(path, architecture)
        monkeypatch.setattr(Qwen3VLEncoderGGUFLoader, "_load_te_config", lambda *_args: architecture)
        record = Qwen3VLEncoder_GGUF_Config.model_construct(path=str(path), **common)
    elif container == "mmproj":
        path = tmp_path / "mmproj.gguf"
        # The fixture spells the llama.cpp tensor names independently of the loader's mapping.
        architecture.vision_config.depth = 3
        architecture.vision_config.deepstack_visual_indexes = [1, 2]
        tower = Qwen3VLVisionModel(architecture.vision_config)
        _write_mmproj(path, _llamacpp_tensors(tower))
        monkeypatch.setattr(
            "invokeai.backend.model_manager.load.model_loaders.qwen3_vl_vision_tower.load_bundled_qwen3_vl_config_dict",
            lambda _variant: architecture.to_dict(),
        )
        record = Qwen3VLVisionTower_GGUF_Config.model_construct(path=str(path), **common)
    else:
        source = Qwen3VLModel(architecture)
        if container == "directory":
            path = tmp_path / "encoder"
            source.save_pretrained(path)
            record = Qwen3VLEncoder_Qwen3VLEncoder_Config.model_construct(path=str(path), **common)
        else:
            path = tmp_path / "encoder.safetensors"
            save_file(source.state_dict(), path)
            monkeypatch.setattr(
                "invokeai.backend.model_manager.load.model_loaders.krea2.Qwen3VLEncoderCheckpointLoader._load_te_config",
                lambda *_args: architecture,
            )
            record = Qwen3VLEncoder_Checkpoint_Config.model_construct(path=str(path), **common)
    return record


@pytest.mark.parametrize(
    ("container", "component"),
    [
        ("checkpoint", SubModelType.TextEncoder),
        ("checkpoint", SubModelType.VisionEncoder),
        ("directory", SubModelType.TextEncoder),
        ("directory", SubModelType.VisionEncoder),
        ("gguf", SubModelType.TextEncoder),
        ("mmproj", None),
    ],
)
@pytest.mark.parametrize("cpu_only", [False, True], ids=["session-gpu", "cpu-only"])
def test_krea2_standalone_dtype_is_partitioned_at_the_loading_and_shared_cache_boundary(
    monkeypatch, tmp_path, container, component, cpu_only
):
    record = _model_record(monkeypatch, tmp_path, container, cpu_only)
    snapshot = record.model_dump()
    capability_devices = []
    session_device = torch.device("cuda:0")

    def capability(device):
        capability_devices.append(device)
        return (7, 5) if device.index == 0 else (8, 0)

    monkeypatch.setattr(TorchDevice, "choose_torch_device", lambda: session_device)
    monkeypatch.setattr(TorchDevice, "choose_torch_dtype", lambda: torch.float32)
    # Model the allocation-only BF16 probe that both devices pass, without allocating on a GPU.
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", lambda _device: torch.bfloat16)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device=None: "NVIDIA GeForce RTX 2080")
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.load_default._device_supports_fp8_storage", lambda *_args: False
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.load_default.should_keep_fp8_weights", lambda _device: False
    )

    shared = SharedCpuWeightsStore()
    budget = RamBudget(10**8, shared)
    # Cache execution stays on CPU; loader/session devices select policies, as in the other device-sharing tests.
    cache = _loader(Qwen3VLEncoderGGUFLoader, shared, budget, "cuda:0", tmp_path)._ram_cache
    peer_cache = _loader(Qwen3VLEncoderGGUFLoader, shared, budget, "cuda:1", tmp_path)._ram_cache
    identifier = ModelIdentifierField(
        key=record.key,
        hash="hash",
        name=record.name,
        base=BaseModelType.Any,
        type=record.type,
        submodel_type=component,
    )

    def models_for(ram_cache):
        service = ModelLoadService(app_config=InvokeAIAppConfig(models_dir=tmp_path), ram_cache=ram_cache)
        services = SimpleNamespace(
            model_manager=SimpleNamespace(
                store=SimpleNamespace(get_model=lambda _key: record),
                load=service,
            )
        )
        return ModelsInterface(services, SimpleNamespace(queue_item=SimpleNamespace(user_id="user")), MagicMock())

    def weight(model):
        return (
            model.patch_embed.proj.weight
            if container == "mmproj" or component is SubModelType.VisionEncoder
            else model.language_model.embed_tokens.weight
        )

    handles = []
    try:
        models = models_for(cache)
        default = models.load(identifier)
        krea = models.load(identifier, model_family=BaseModelType.Krea2)
        handles.extend([default, krea])
        expected = torch.bfloat16 if cpu_only else torch.float16
        assert weight(krea.model).dtype is expected
        assert weight(default.model).dtype is torch.bfloat16
        assert (weight(krea.model).data_ptr() == weight(default.model).data_ptr()) is cpu_only
        if container == "gguf":
            packed = krea.model.language_model.layers[0].self_attn.q_proj.weight
            assert isinstance(packed, GGMLTensor) and packed.compute_dtype is expected
        for family in (BaseModelType.QwenImage21, BaseModelType.Ideogram4, BaseModelType.Flux3):
            other = models.load(identifier, model_family=family)
            handles.append(other)
            assert weight(other.model).data_ptr() == weight(default.model).data_ptr()
        repeated = models.load(identifier, model_family=BaseModelType.Krea2)
        handles.append(repeated)
        assert weight(repeated.model).data_ptr() == weight(krea.model).data_ptr()

        # An Ampere session's Krea-2 load may adopt BF16 from the other consumer, but never its FP16 variant.
        session_device = torch.device("cuda:1")
        peer = models_for(peer_cache).load(identifier, model_family=BaseModelType.Krea2)
        handles.append(peer)
        assert weight(peer.model).dtype is torch.bfloat16
        assert weight(peer.model).data_ptr() == weight(default.model).data_ptr()
        assert record.model_dump() == snapshot
        if cpu_only:
            assert capability_devices == []
        else:
            assert torch.device("cuda:0") in capability_devices and torch.device("cuda:1") in capability_devices
    finally:
        handles.clear()
        cache.shutdown()
        peer_cache.shutdown()
