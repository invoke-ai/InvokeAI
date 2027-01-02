from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Krea2_Config,
    Main_Diffusers_Krea2_Config,
    Main_GGUF_Krea2_Config,
)
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
    Qwen3VLEncoder_Checkpoint_Config,
    Qwen3VLEncoder_Qwen3VLEncoder_Config,
)
from invokeai.backend.model_manager.load.model_loaders import krea2 as krea2_module
from invokeai.backend.model_manager.load.model_loaders.krea2 import (
    Krea2CheckpointModel,
    Krea2DiffusersModel,
    Krea2GGUFCheckpointModel,
    Qwen3VLEncoderCheckpointLoader,
    Qwen3VLEncoderLoader,
)
from invokeai.backend.model_manager.taxonomy import BaseModelType, Krea2VariantType, Qwen3VLVariantType, SubModelType
from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, Int4ConvrotLinear, Int8ConvrotLinear
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.safetensors_files import record_reads, served_checkpoint


@pytest.fixture(autouse=True)
def _stubbed_checkpoints_are_owned(monkeypatch):
    backend = krea2_module.safetensors_backend

    def backend_or_owned(path):
        try:
            return backend(path)
        except Exception:
            return "pread"

    monkeypatch.setattr(krea2_module, "safetensors_backend", backend_or_owned)


class _TinyVisionTowerHost(torch.nn.Module):
    """A model whose only relevant feature is that it has a tower to drop."""

    def __init__(self) -> None:
        super().__init__()
        self.visual = _TinyVisionTower()


class _TinyVisionTower(torch.nn.Module):
    """Stands in for `Qwen3VLModel.visual`, which the encoder loaders drop before loading."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(2, 2, bias=False)


class _TinyKrea2Transformer(torch.nn.Module):
    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(2, 2))


def test_single_file_loader_constructs_and_materializes_model(monkeypatch, tmp_path) -> None:
    import diffusers

    checkpoint_path = tmp_path / "krea2.safetensors"
    checkpoint_path.touch()
    config = Main_Checkpoint_Krea2_Config.model_construct(
        path=str(checkpoint_path), variant=Krea2VariantType.Turbo, fp8_storage=None
    )
    ram_cache = admission_cache()
    loader = object.__new__(Krea2CheckpointModel)
    loader._ram_cache = ram_cache
    # ModelLoader.__init__ always sets a logger; this test bypasses __init__, so supply one.
    loader._logger = MagicMock()
    # `ModelLoader.__init__` sets this on the real object; `_keep_fp8_weights` reads it to ask
    # whether this device can hold fp8 at all.
    loader._torch_device = torch.device("cpu")
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model

    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", _TinyKrea2Transformer, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.load_safetensors_checkpoint",
        served_checkpoint({"weight": torch.ones(2, 2)}),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    model = loader._load_from_singlefile(config)

    assert isinstance(model, _TinyKrea2Transformer)
    assert model.weight.device.type == "cpu"
    assert torch.equal(model.weight, torch.ones(2, 2))
    ram_cache.make_room.assert_called_once()


def test_single_file_loader_decodes_an_int8_convrot_checkpoint(monkeypatch, tmp_path) -> None:
    """The decode has to be *wired in*, not merely available.

    Every other test of this feature exercises the helpers directly, so deleting the call from
    `_load_from_singlefile` would leave them all green while the loader silently produced a
    scaled-but-still-rotated model. This one drives the loader itself and checks the weight that
    actually reaches the module.
    """
    import json

    import diffusers

    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, build_regular_hadamard

    torch.manual_seed(0)
    original = torch.randn(4, CONVROT_GROUP_SIZE)
    hadamard = build_regular_hadamard(CONVROT_GROUP_SIZE)
    rotated = (original.view(4, 1, CONVROT_GROUP_SIZE) @ hadamard.T).view(4, CONVROT_GROUP_SIZE)
    scale = rotated.abs().amax(dim=1, keepdim=True) / 127.0
    marker = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE})
    # A marker is always `<layer>.comfy_quant`; a quantized weight is a submodule's, never the
    # model's own, so the fixture mirrors that.
    state_dict = {
        "proj.weight": torch.clamp(torch.round(rotated / scale), -128, 127).to(torch.int8),
        "proj.weight_scale": scale.to(torch.float32),
        "proj.comfy_quant": torch.frombuffer(bytearray(marker.encode("utf-8")), dtype=torch.uint8),
    }

    class _TinyInt8Krea2Transformer(torch.nn.Module):
        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
            self.dense = torch.nn.Linear(8, 4, bias=False)

    # An unquantized neighbour, stored narrower than the compute dtype, so the reservation below
    # has to get three widths right rather than one.
    state_dict["dense.weight"] = torch.ones(4, 8, dtype=torch.float16)

    checkpoint_path = tmp_path / "krea2_int8_convrot.safetensors"
    checkpoint_path.touch()
    config = Main_Checkpoint_Krea2_Config.model_construct(
        path=str(checkpoint_path), variant=Krea2VariantType.Turbo, fp8_storage=None
    )
    loader = object.__new__(Krea2CheckpointModel)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model

    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", _TinyInt8Krea2Transformer, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.load_safetensors_checkpoint",
        served_checkpoint(state_dict),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    model = loader._load_from_singlefile(config)

    # The reservation must be what the load actually occupies, counted by hand rather than by the
    # function under test: the int8 weight at one byte (charging it the compute dtype's width asked
    # the cache to free twice what this load needs, evicting other models for room nobody used),
    # its scale at the fp32 it is pinned at, and the dense fp16 neighbour at the compute width it
    # is cast to. Summing `state_dict` instead would be summing the wrong object -- the loader
    # rebinds `sd` at `drop_unconsumed_quantization_sidecars` and mutates the copy.
    (reserved,), _ = loader._ram_cache.make_room.call_args
    assert reserved == 4 * CONVROT_GROUP_SIZE * 1 + 4 * 1 * 4 + 4 * 8 * torch.float32.itemsize

    # This is also what pins the one-or-the-other split in the loader: the fixture's int8 weight
    # carries a `.weight_scale`, which is exactly what an fp8 scaled layer looks like from outside.
    # Route it down the fp8 path and it is scaled but never un-rotated -- `load_state_dict` then
    # refuses the still-int8 tensor, and failing that the correlation below does. (Verified by
    # forcing the branch: the test fails.)
    #
    # The weight stays quantized: that is the whole point of the swap, and it is what keeps a
    # 12 GB checkpoint at 12 GB instead of the ~24 GB a dense decode would produce.
    assert isinstance(model.proj, Int8ConvrotLinear)
    assert model.proj.weight.dtype is torch.int8
    logs = [call.args[0] for call in loader._logger.info.call_args_list]
    # The storage line states what was installed and says nothing about compute.
    assert (
        "Krea-2: kept 1 of 1 marked int8/int4 layer(s) packed (int8_tensorwise checkpoint; 0 int4, 1 int8); "
        "decoded 0 to float32."
    ) in logs
    assert not any("per forward" in line or "int8_compute" in line for line in logs)

    # And it still computes the un-rotated weight, which the fp8 path alone would never produce.
    dequantized = model.proj._dequantized_weight(torch.device("cpu"), torch.float32).flatten()
    assert torch.corrcoef(torch.stack([dequantized, original.flatten()]))[0, 1] > 0.999
    assert torch.corrcoef(torch.stack([dequantized, rotated.flatten()]))[0, 1].abs() < 0.2


def test_single_file_loader_keeps_a_mixed_int4_build_named_only_in_its_header_packed(monkeypatch, tmp_path) -> None:
    """The Starnodes converter deletes every per-tensor marker and names its layers in `_quantization_metadata`
    alone, and most published int4 builds mix int8 layers in. Both have to be read, each layer installed as it is
    stored, and the reservation has to charge the packed layer the half byte per weight it actually occupies."""
    import json

    import diffusers

    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE
    from tests.fixtures.quantized_payloads import (
        comfy_quant_marker,
        convrot_w4a4_marker,
        quantize_convrot,
        quantize_convrot_int4,
    )

    torch.manual_seed(0)
    original = torch.randn(4, CONVROT_GROUP_SIZE)
    int4 = quantize_convrot_int4(original)
    int8 = quantize_convrot(torch.randn(4, CONVROT_GROUP_SIZE))
    int8_marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE}
    state_dict = {
        "packed.weight": int4.packed,
        "packed.weight_scale": int4.scale.view(-1),
        "wide.weight": int8.codes,
        "wide.weight_scale": int8.scale,
        "wide.comfy_quant": comfy_quant_marker(int8_marker),
    }
    header = {
        "_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {"packed": convrot_w4a4_marker()}})
    }

    class _TinyMixedKrea2Transformer(torch.nn.Module):
        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.packed = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
            self.wide = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)

    checkpoint_path = tmp_path / "krea2Int4Convrot_v10Turbo.safetensors"
    checkpoint_path.touch()
    config = Main_Checkpoint_Krea2_Config.model_construct(
        path=str(checkpoint_path), variant=Krea2VariantType.Turbo, fp8_storage=None
    )
    loader = object.__new__(Krea2CheckpointModel)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model

    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", _TinyMixedKrea2Transformer, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.load_safetensors_checkpoint",
        served_checkpoint(state_dict),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.read_safetensors_metadata", lambda *_args: header
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    model = loader._load_from_singlefile(config)

    (reserved,), _ = loader._ram_cache.make_room.call_args
    assert reserved == (4 * CONVROT_GROUP_SIZE // 2 + 4 * 4) + (4 * CONVROT_GROUP_SIZE + 4 * 4)
    assert type(model.packed) is Int4ConvrotLinear and type(model.wide) is Int8ConvrotLinear
    decoded = model.packed._dequantized_weight(torch.device("cpu"), torch.float32)
    assert torch.allclose(decoded, int4.dequantized, atol=1e-5)
    assert torch.corrcoef(torch.stack([decoded.flatten(), original.flatten()]))[0, 1] > 0.98


def test_diffusers_loader_reaches_transformer_from_pretrained(monkeypatch, tmp_path) -> None:
    config = Main_Diffusers_Krea2_Config.model_construct(path=str(tmp_path), repo_variant=None)
    loader = object.__new__(Krea2DiffusersModel)
    loader._torch_device = torch.device("cpu")
    loaded_model = object()
    load_class = SimpleNamespace(from_pretrained=MagicMock(return_value=loaded_model))
    loader.get_hf_load_class = lambda _path, _submodel: load_class
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    model = loader._load_model(config, SubModelType.Transformer)

    assert model is loaded_model
    load_class.from_pretrained.assert_called_once_with(
        tmp_path / "transformer", torch_dtype=torch.float32, variant=None
    )


def _pre_ampere_gpu(monkeypatch) -> torch.device:
    """An NVIDIA GPU of compute capability 7.5, which accepts bfloat16 but emulates its math."""
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _device=None: (7, 5))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _device=None: "NVIDIA GeForce RTX 2080")
    # The bfloat16 probe itself, which such a GPU passes.
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device=None: torch.bfloat16,
    )
    return torch.device("cuda:0")


@pytest.mark.parametrize(
    ("submodel_type", "expected"),
    [
        (SubModelType.Transformer, torch.float16),
        (SubModelType.TextEncoder, torch.float16),
        (SubModelType.VisionEncoder, torch.float16),
        (SubModelType.VAE, torch.bfloat16),
    ],
)
def test_diffusers_loader_runs_krea2_components_in_float16_on_pre_ampere_gpus(
    monkeypatch, submodel_type, expected
) -> None:
    """The components the Krea-2 nodes run opt into float16; the VAE keeps the shared bfloat16-safe policy."""
    device = _pre_ampere_gpu(monkeypatch)
    config = Main_Diffusers_Krea2_Config.model_construct(repo_variant=None)

    assert object.__new__(Krea2DiffusersModel)._select_model_dtype(config, submodel_type, device) is expected


def test_pre_ampere_float16_reaches_krea2_checkpoints_and_opted_in_qwen3_vl_encoders(monkeypatch) -> None:
    """A standalone Qwen3-VL encoder is shared with families that have not opted into float16."""
    device = _pre_ampere_gpu(monkeypatch)
    transformer = Main_Checkpoint_Krea2_Config.model_construct()
    encoder = Qwen3VLEncoder_Checkpoint_Config.model_construct()

    transformer_dtype = object.__new__(Krea2CheckpointModel)._select_model_dtype(
        transformer, SubModelType.Transformer, device
    )
    loader = object.__new__(Qwen3VLEncoderCheckpointLoader)
    assert loader._select_model_dtype(encoder, SubModelType.TextEncoder, device) is torch.bfloat16
    loader.model_family = BaseModelType.Krea2

    assert transformer_dtype is torch.float16
    assert loader._select_model_dtype(encoder, SubModelType.TextEncoder, device) is torch.float16


def _bare_gguf_loader(device: str = "cpu") -> Krea2GGUFCheckpointModel:
    """A GGUF loader with its device and an isolated admission callback."""
    loader = object.__new__(Krea2GGUFCheckpointModel)
    loader._torch_device = torch.device(device)
    loader._load_decision = None
    loader._logger = MagicMock()
    loader._ram_cache = MagicMock()
    return loader


def test_gguf_loader_constructs_and_materializes_model(monkeypatch, tmp_path) -> None:
    import diffusers

    checkpoint_path = tmp_path / "krea2.gguf"
    checkpoint_path.touch()
    config = Main_GGUF_Krea2_Config.model_construct(path=str(checkpoint_path), variant=Krea2VariantType.Turbo)
    loader = _bare_gguf_loader()

    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", _TinyKrea2Transformer, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.gguf_sd_loader",
        lambda _path, *, compute_dtype, **_kwargs: {"weight": torch.ones(2, 2, dtype=compute_dtype)},
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    model = loader._load_from_gguf(config)

    assert isinstance(model, _TinyKrea2Transformer)
    assert model.weight.device.type == "cpu"
    assert torch.equal(model.weight, torch.ones(2, 2))


@pytest.mark.parametrize(("device_type", "expected"), [("mps", torch.float32), ("cpu", torch.bfloat16)])
def test_gguf_loader_dequantizes_to_the_dtype_denoise_feeds_it(monkeypatch, tmp_path, device_type, expected) -> None:
    """Denoise picks its inference dtype from the same policy; a GGUF loader that disagrees breaks every matmul."""
    config = Main_GGUF_Krea2_Config.model_construct(path=str(tmp_path / "krea2.gguf"), variant=Krea2VariantType.Turbo)
    compute_dtypes: list[torch.dtype] = []

    class _Stop(Exception):
        pass

    def _record(_path, *, compute_dtype, **_kwargs):
        compute_dtypes.append(compute_dtype)
        raise _Stop

    monkeypatch.setattr("invokeai.backend.model_manager.load.model_loaders.krea2.gguf_sd_loader", _record)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device(device_type),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.bfloat16,
    )

    with pytest.raises(_Stop):
        _bare_gguf_loader(device_type)._load_from_gguf(config)

    assert compute_dtypes == [expected]


@pytest.mark.parametrize("reverse", [False, True])
def test_gguf_cache_does_not_share_weights_between_pre_ampere_and_ampere_gpus(monkeypatch, tmp_path, reverse) -> None:
    """The GGUF compute dtype is baked into the tensors, so a 7.5 and an 8.6 card must not adopt one another's copy."""
    import diffusers

    from invokeai.backend.model_manager.load.model_cache.ram_budget import RamBudget
    from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
    from tests.backend.model_manager.load.test_fp8_shared_weight_variants import _load, _loader

    capabilities = {"cuda:0": (7, 5), "cuda:1": (8, 6)}
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capabilities[str(device)])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA GeForce RTX 2080")
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda device=None: torch.bfloat16))
    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", _TinyKrea2Transformer, raising=False)
    reads: list[torch.dtype] = []

    def _read(_path, *, compute_dtype, **_kwargs):
        reads.append(compute_dtype)
        return {"weight": torch.ones(2, 2, dtype=compute_dtype)}

    monkeypatch.setattr(krea2_module, "gguf_sd_loader", _read)
    path = tmp_path / "krea2.gguf"
    path.touch()
    config = Main_GGUF_Krea2_Config.model_construct(
        key="krea2", name="krea2", path=str(path), variant=Krea2VariantType.Turbo
    )
    store = SharedCpuWeightsStore()
    budget = RamBudget(10**9, store)
    old = _loader(Krea2GGUFCheckpointModel, store, budget, "cuda:0", tmp_path)
    new = _loader(Krea2GGUFCheckpointModel, store, budget, "cuda:1", tmp_path)
    try:
        models = {
            loader: _load(loader, config, SubModelType.Transformer)
            for loader in ([new, old] if reverse else [old, new])
        }
        assert models[old].weight.dtype == torch.float16
        assert models[new].weight.dtype == torch.bfloat16
        assert old._get_cache_key(config, SubModelType.Transformer) != new._get_cache_key(
            config, SubModelType.Transformer
        )
        assert sorted(reads, key=str) == [torch.bfloat16, torch.float16]
    finally:
        for loader in (old, new):
            loader._ram_cache.shutdown()


def _gguf_driver(monkeypatch, path, model_class, *, compute_dtype=torch.float32):
    import diffusers

    config = Main_GGUF_Krea2_Config.model_construct(path=str(path), variant=Krea2VariantType.Turbo)
    loader = _bare_gguf_loader()
    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", model_class, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: compute_dtype,
    )
    return loader, config


def test_gguf_loader_keeps_a_q8_cr_layer_int8_through_the_native_rename(monkeypatch, tmp_path) -> None:
    """A ComfyUI-GGUF Q8_CR file names its layers natively, and its markers are read before the rename
    to diffusers keys -- which carries the scale along with the weight but not the marker. The marker has
    to follow the weight's own rename, or `wq` never becomes an `Int8ConvrotLinear` and its codes land in
    a plain Linear. The dense neighbours stay the GGMLTensors the GGUF path always produced."""
    from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
    from tests.fixtures.quantized_payloads import q8_cr_marker, quantize_convrot, write_gguf

    width = _TinyNativeKrea2.WIDTH
    # The smallest regular Hadamard: the tiny model is narrower than the 256 every real build uses.
    group_size = 4
    torch.manual_seed(7)
    payload = quantize_convrot(torch.randn(width, width), group_size=group_size)
    tensors = {
        **_native_block(width),
        "blocks.0.attn.wq.weight": payload.codes,
        "blocks.0.attn.wq.weight_scale": payload.scale,
    }
    path = tmp_path / "krea2_q8_cr.gguf"
    write_gguf(path, tensors, quant={"blocks.0.attn.wq.weight": q8_cr_marker(group_size=group_size)})
    loader, config = _gguf_driver(monkeypatch, path, _TinyNativeKrea2)

    model = loader._load_from_gguf(config)

    to_q = model.transformer_blocks[0].attn.to_q
    assert isinstance(to_q, Int8ConvrotLinear)
    assert to_q.weight.dtype is torch.int8
    assert torch.allclose(to_q._dequantized_weight(torch.device("cpu"), torch.float32), payload.dequantized, atol=1e-5)
    assert isinstance(model.img_in.weight, GGMLTensor)


def test_gguf_loader_validates_q8_cr_scale_in_the_configured_dtype(monkeypatch, tmp_path) -> None:
    from tests.fixtures.quantized_payloads import q8_cr_marker, write_gguf

    width = _TinyNativeKrea2.WIDTH
    tensors = {
        **_native_block(width),
        "blocks.0.attn.wq.weight": torch.zeros(width, width, dtype=torch.int8),
        "blocks.0.attn.wq.weight_scale": torch.full((width, 1), 3.4e38, dtype=torch.float32),
    }
    path = tmp_path / "krea2_q8_cr_bf16.gguf"
    write_gguf(path, tensors, quant={"blocks.0.attn.wq.weight": q8_cr_marker(group_size=4)})
    loader, config = _gguf_driver(monkeypatch, path, _TinyNativeKrea2, compute_dtype=torch.bfloat16)

    with pytest.raises(
        ValueError,
        match=r"Krea-2 GGUF INT8 layer 'transformer_blocks\.0\.attn\.to_q'.*non-finite weight_scale.*bfloat16",
    ):
        loader._load_from_gguf(config)


def test_gguf_loader_reserves_before_decoding_a_suspect_rotation(monkeypatch, tmp_path) -> None:
    from invokeai.backend.quantization import int8_convrot
    from tests.fixtures.quantized_payloads import q8_cr_marker, write_gguf

    width = _TinyNativeKrea2.WIDTH
    tensors = {
        **_native_block(width),
        "blocks.0.attn.wq.weight": torch.ones(width, width, dtype=torch.int8),
        "blocks.0.attn.wq.weight_scale": torch.tensor(1.5e38),
    }
    path = tmp_path / "krea2_q8_cr_suspect.gguf"
    write_gguf(path, tensors, quant={"blocks.0.attn.wq.weight": q8_cr_marker(group_size=4)})
    loader, config = _gguf_driver(monkeypatch, path, _TinyNativeKrea2)
    reserve = MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=False))
    loader._ram_cache = admission_cache(reserve)
    decode = MagicMock(side_effect=AssertionError("rotation started before host admission"))
    monkeypatch.setattr(int8_convrot, "build_regular_hadamard", decode)

    with pytest.raises(MemoryError, match="Insufficient host memory"):
        loader._load_from_gguf(config)

    reserve.assert_called_once()
    assert reserve.call_args.kwargs["host_bytes_needed"] > 0
    decode.assert_not_called()


def test_gguf_loader_keeps_a_q4_cr_layer_packed_through_the_native_rename(monkeypatch, tmp_path) -> None:
    """Q4_CR's codes are stored packed and its scale in fp16; both have to reach an `Int4ConvrotLinear` under the
    weight's diffusers name, decoding to the round trip with the scale ComfyUI-GGUF actually stored."""
    from tests.fixtures.quantized_payloads import q4_cr_marker, quantize_convrot_int4, write_gguf

    width = _TinyNativeKrea2.WIDTH
    group_size = 4
    torch.manual_seed(8)
    payload = quantize_convrot_int4(torch.randn(width, width), group_size=group_size)
    stored_scale = payload.scale.view(-1).half()
    tensors = {
        **_native_block(width),
        "blocks.0.attn.wq.weight": payload.packed,
        "blocks.0.attn.wq.weight_scale": stored_scale,
    }
    path = tmp_path / "krea2TurboINT4GGUF.gguf"
    write_gguf(path, tensors, quant={"blocks.0.attn.wq.weight": q4_cr_marker(width, width, group_size=group_size)})
    loader, config = _gguf_driver(monkeypatch, path, _TinyNativeKrea2)

    model = loader._load_from_gguf(config)

    to_q = model.transformer_blocks[0].attn.to_q
    assert isinstance(to_q, Int4ConvrotLinear)
    assert to_q.weight.shape == (width, width // 2)
    # Each row of the round trip is proportional to its scale, so the fp16 rounding of the stored scale is exact.
    expected = payload.dequantized * (stored_scale.float() / payload.scale.view(-1)).unsqueeze(1)
    assert torch.allclose(to_q._dequantized_weight(torch.device("cpu"), torch.float32), expected, atol=1e-5)


def test_gguf_loader_refuses_an_i8_tensor_no_metadata_claims(monkeypatch, tmp_path) -> None:
    """`gguf` has no dequantizer for `I8`, so an unclaimed int8 tensor used to load and then fail on the
    first denoise step with `Dequantization for I8 is not yet implemented`."""
    from tests.fixtures.quantized_payloads import write_gguf

    path = tmp_path / "krea2_unmarked.gguf"
    write_gguf(
        path, {**_native_block(_TinyNativeKrea2.WIDTH), "blocks.0.attn.wq.weight": torch.zeros(8, 8, dtype=torch.int8)}
    )
    loader, config = _gguf_driver(monkeypatch, path, _TinyNativeKrea2)

    with pytest.raises(ValueError, match="blocks.0.attn.wq.weight"):
        loader._load_from_gguf(config)


def test_checkpoint_encoder_loader_decodes_int8_and_does_not_call_it_fp8(monkeypatch, tmp_path) -> None:
    """The encoder path carries the same hazard as the transformer, plus one of its own.

    `source_is_fp8` answers yes to any `.weight_scale` key. Left to itself an int8 encoder would
    be scaled, never un-rotated, and then kept "fp8-resident" over weights that were never fp8.
    Decoding first removes the int8 scales, so the detection sees what it was written to see.
    """
    import json

    import transformers
    from safetensors import torch as safetensors_torch

    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, build_regular_hadamard

    torch.manual_seed(0)
    original = torch.randn(4, CONVROT_GROUP_SIZE)
    hadamard = build_regular_hadamard(CONVROT_GROUP_SIZE)
    rotated = (original.view(4, 1, CONVROT_GROUP_SIZE) @ hadamard.T).view(4, CONVROT_GROUP_SIZE)
    scale = rotated.abs().amax(dim=1, keepdim=True) / 127.0
    marker = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE})
    state_dict = {
        "proj.weight": torch.clamp(torch.round(rotated / scale), -128, 127).to(torch.int8),
        "proj.weight_scale": scale.to(torch.float32),
        "proj.comfy_quant": torch.frombuffer(bytearray(marker.encode("utf-8")), dtype=torch.uint8),
    }

    class _TinyLanguageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)

    class _TinyEncoder(torch.nn.Module):
        """`_remap_qwen3vl_singlefile_keys` routes bare keys under `language_model.`, so the
        fixture keeps the checkpoint's spelling and lets the remap do its job."""

        def __init__(self) -> None:
            super().__init__()
            self.language_model = _TinyLanguageModel()
            self.visual = _TinyVisionTower()

        @classmethod
        def _from_config(cls, _config):
            return cls()

    checkpoint_path = tmp_path / "qwen3vl_int8_convrot.safetensors"
    safetensors_torch.save_file(state_dict, str(checkpoint_path))
    config = Qwen3VLEncoder_Checkpoint_Config.model_construct(path=str(checkpoint_path), name="encoder")

    fp8_calls: list = []
    loader = object.__new__(Qwen3VLEncoderCheckpointLoader)
    loader._ram_cache = admission_cache()
    loader._torch_device = torch.device("cpu")
    loader._logger = MagicMock()
    loader._load_te_config = lambda _config: SimpleNamespace()
    loader._apply_fp8_to_nn_module = lambda *a, **k: fp8_calls.append(a)

    monkeypatch.setattr(transformers, "Qwen3VLModel", _TinyEncoder, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.load_default._device_supports_fp8_storage",
        lambda _device, _logger: True,
    )

    model = loader._load_text_encoder(config)

    assert isinstance(model.language_model.proj, Int8ConvrotLinear)
    assert model.language_model.proj.weight.dtype is torch.int8
    dequantized = model.language_model.proj._dequantized_weight(torch.device("cpu"), torch.float32).flatten()
    assert torch.corrcoef(torch.stack([dequantized, original.flatten()]))[0, 1] > 0.999
    assert fp8_calls == [], "an int8 encoder must not be treated as an fp8 one"


def test_directory_encoder_loader_reaches_transformers_from_pretrained(monkeypatch, tmp_path) -> None:
    import transformers

    (tmp_path / "config.json").write_text("{}")
    config = Qwen3VLEncoder_Qwen3VLEncoder_Config.model_construct(path=str(tmp_path))
    loader = object.__new__(Qwen3VLEncoderLoader)
    loader._torch_device = torch.device("cpu")
    text_config = SimpleNamespace(rope_parameters={"rope_type": "default"}, rope_scaling=None)
    encoder_config = SimpleNamespace(text_config=text_config)
    # Carries a vision tower, because the loader drops it on what `from_pretrained` returns.
    loaded_model = _TinyVisionTowerHost()
    from_pretrained = MagicMock(return_value=loaded_model)

    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.AutoConfig.from_pretrained",
        lambda *_args, **_kwargs: encoder_config,
    )
    monkeypatch.setattr(transformers.Qwen3VLModel, "from_pretrained", from_pretrained)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    model = loader._load_model(config, SubModelType.TextEncoder)

    assert model is loaded_model
    assert text_config.rope_scaling == text_config.rope_parameters
    from_pretrained.assert_called_once_with(
        tmp_path,
        config=encoder_config,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )


def test_directory_encoder_loader_estimates_standalone_root_weights(tmp_path) -> None:
    (tmp_path / "config.json").write_text("{}")
    weight_size = 4096
    (tmp_path / "model.safetensors").write_bytes(b"\0" * weight_size)
    config = Qwen3VLEncoder_Qwen3VLEncoder_Config.model_construct(path=str(tmp_path))
    loader = object.__new__(Qwen3VLEncoderLoader)

    estimated_size = loader.get_size_fs(config, tmp_path, SubModelType.TextEncoder)

    assert estimated_size == weight_size


def test_an_int8_weight_without_a_marker_is_refused(monkeypatch, tmp_path) -> None:
    """A weight the markers do not claim would be cast to the compute dtype as raw int8 codes.

    Unscaled and un-derotated, into a model that loads clean and generates noise. Z-Image has always
    refused this; Krea-2 accepted it silently, and `parse_comfy_quant_marker` being tolerant makes
    the case reachable through a marker that merely fails to parse.
    """
    import json

    import diffusers

    class _TinyInt8Krea2Transformer(torch.nn.Module):
        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.marked = torch.nn.Linear(8, 8, bias=False)
            self.unmarked = torch.nn.Linear(8, 8, bias=False)

    marker = json.dumps({"format": "int8_tensorwise", "convrot": False})
    state_dict = {
        "marked.weight": torch.zeros(8, 8, dtype=torch.int8),
        "marked.weight_scale": torch.ones(8, 1, dtype=torch.float32),
        "marked.comfy_quant": torch.frombuffer(bytearray(marker.encode("utf-8")), dtype=torch.uint8),
        # No marker at all: the orphan.
        "unmarked.weight": torch.zeros(8, 8, dtype=torch.int8),
    }

    checkpoint_path = tmp_path / "krea2_int8_convrot.safetensors"
    checkpoint_path.touch()
    config = Main_Checkpoint_Krea2_Config.model_construct(
        path=str(checkpoint_path), variant=Krea2VariantType.Turbo, fp8_storage=None
    )
    loader = object.__new__(Krea2CheckpointModel)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()

    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", _TinyInt8Krea2Transformer, raising=False)
    loader._torch_device = torch.device("cpu")
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.load_safetensors_checkpoint",
        served_checkpoint(state_dict),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    with pytest.raises(ValueError) as excinfo:
        loader._load_from_singlefile(config)

    assert "unmarked.weight" in str(excinfo.value)


def _int8_convrot_pair(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Mirror of comfy-quants: rotate along the input dim, then per-output-channel int8."""
    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, build_regular_hadamard

    out_features, in_features = weight.shape
    hadamard = build_regular_hadamard(CONVROT_GROUP_SIZE, dtype=weight.dtype)
    rotated = (weight.view(out_features, in_features // CONVROT_GROUP_SIZE, CONVROT_GROUP_SIZE) @ hadamard.T).view(
        out_features, in_features
    )
    scale = rotated.abs().amax(dim=1, keepdim=True) / 127.0
    return torch.clamp(torch.round(rotated / scale), -128, 127).to(torch.int8), scale.to(torch.float32)


def _int8_marker_blob(**overrides) -> torch.Tensor:
    import json

    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE

    marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE, **overrides}
    return torch.frombuffer(bytearray(json.dumps(marker).encode("utf-8")), dtype=torch.uint8).clone()


def _int8_transformer_driver(monkeypatch, tmp_path, model_class, state_dict, *, written: bool = False):
    """The loader over ``state_dict``, served in place of the file read, or with ``written`` over a real file."""
    import diffusers
    from safetensors import torch as safetensors_torch

    checkpoint_path = tmp_path / "krea2_int8_convrot.safetensors"
    checkpoint_path.touch()
    config = Main_Checkpoint_Krea2_Config.model_construct(
        path=str(checkpoint_path), variant=Krea2VariantType.Turbo, fp8_storage=None
    )
    loader = object.__new__(Krea2CheckpointModel)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model

    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", model_class, raising=False)
    if written:
        safetensors_torch.save_file(state_dict, str(checkpoint_path))
    else:
        monkeypatch.setattr(
            "invokeai.backend.model_manager.load.model_loaders.krea2.load_safetensors_checkpoint",
            served_checkpoint(state_dict),
        )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )
    return loader, config


def test_a_precision_sensitive_layer_is_not_left_int8(monkeypatch, tmp_path) -> None:
    """Krea-2 declares `time_embed` (and the norms), and `time_embed.linear_1/linear_2` are
    ordinary quantized Linears in a ComfyUI export. The fp8 branch has always dequantized those;
    the int8 branch never consulted the list, so they stayed int8 and reported `torch.int8` as
    their weight dtype to anything that reads it."""
    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE

    class _TinyKrea2WithTimeEmbed(torch.nn.Module):
        _skip_layerwise_casting_patterns = ["time_embed", "norm"]

        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.time_embed = torch.nn.Module()
            self.time_embed.linear_1 = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
            self.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)

    torch.manual_seed(5)
    sensitive = torch.randn(4, CONVROT_GROUP_SIZE)
    sensitive_q, sensitive_scale = _int8_convrot_pair(sensitive)
    ordinary_q, ordinary_scale = _int8_convrot_pair(torch.randn(4, CONVROT_GROUP_SIZE))
    state_dict = {
        "time_embed.linear_1.weight": sensitive_q,
        "time_embed.linear_1.weight_scale": sensitive_scale,
        "time_embed.linear_1.comfy_quant": _int8_marker_blob(),
        "proj.weight": ordinary_q,
        "proj.weight_scale": ordinary_scale,
        "proj.comfy_quant": _int8_marker_blob(),
    }
    loader, config = _int8_transformer_driver(monkeypatch, tmp_path, _TinyKrea2WithTimeEmbed, state_dict)

    model = loader._load_from_singlefile(config)

    assert not isinstance(model.time_embed.linear_1, Int8ConvrotLinear)
    assert model.time_embed.linear_1.weight.dtype is torch.float32
    assert torch.corrcoef(torch.stack([model.time_embed.linear_1.weight.flatten(), sensitive.flatten()]))[0, 1] > 0.999
    assert isinstance(model.proj, Int8ConvrotLinear)
    assert model.proj.weight.dtype is torch.int8


@pytest.mark.parametrize("weight_storage", ["default", "dense"])
def test_a_checkpoint_mixing_int8_and_fp8_is_refused(monkeypatch, tmp_path, weight_storage) -> None:
    """The int8 branch skips the whole fp8 pipeline, so a layer belonging to the other scheme is
    cast to the compute dtype without its scale while its orphaned `weight_scale` is swallowed by
    `strict=False`. With a scale of 4.0 that weight loads a factor 4 low, in silence. The
    "a checkpoint carries one format or the other" premise was documented and never enforced."""
    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE

    class _TinyMixedKrea2(torch.nn.Module):
        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
            self.fp8_proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)

    torch.manual_seed(6)
    quantized, scale = _int8_convrot_pair(torch.randn(4, CONVROT_GROUP_SIZE))
    state_dict = {
        "proj.weight": quantized,
        "proj.weight_scale": scale,
        "proj.comfy_quant": _int8_marker_blob(),
        "fp8_proj.weight": torch.ones(4, CONVROT_GROUP_SIZE).to(torch.float8_e4m3fn),
        "fp8_proj.weight_scale": torch.tensor(4.0),
        "fp8_proj.comfy_quant": torch.frombuffer(bytearray(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8).clone(),
    }
    loader, config = _int8_transformer_driver(monkeypatch, tmp_path, _TinyMixedKrea2, state_dict)
    config.default_settings = MainModelDefaultSettings(weight_storage=weight_storage)

    with pytest.raises(ValueError, match=r"weight scale\(s\) that no int8 or int4 convrot marker claims"):
        loader._load_from_singlefile(config)


def test_the_encoder_names_itself_when_refusing_an_unmarked_int8_weight(monkeypatch, tmp_path) -> None:
    """The refusal quoted "Krea-2" and `model.layers.*` keys for an encoder file -- an architecture
    the message names and keys that do not exist in a transformer, pointing at the wrong file."""
    import transformers
    from safetensors import torch as safetensors_torch

    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE

    state_dict = {"model.layers.0.self_attn.q_proj.weight": torch.zeros(4, CONVROT_GROUP_SIZE, dtype=torch.int8)}

    class _TinyEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.visual = _TinyVisionTower()

        @classmethod
        def _from_config(cls, _config):
            return cls()

    checkpoint_path = tmp_path / "qwen3vl_int8_convrot.safetensors"
    safetensors_torch.save_file(state_dict, str(checkpoint_path))
    config = Qwen3VLEncoder_Checkpoint_Config.model_construct(path=str(checkpoint_path), name="encoder")

    loader = object.__new__(Qwen3VLEncoderCheckpointLoader)
    loader._ram_cache = admission_cache()
    loader._torch_device = torch.device("cpu")
    loader._logger = MagicMock()
    loader._load_te_config = lambda _config: SimpleNamespace()

    monkeypatch.setattr(transformers, "Qwen3VLModel", _TinyEncoder, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    with pytest.raises(ValueError, match=r"Qwen3-VL encoder checkpoint has 1 int8 weight\(s\)"):
        loader._load_text_encoder(config)


@pytest.mark.parametrize("bundled_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["dense", "scaled-fp8"])
def test_a_merged_encoder_checkpoint_is_not_mistaken_for_a_mixed_format_one(
    monkeypatch, tmp_path, bundled_dtype
) -> None:
    """These loaders do not prefix-filter the state dict, so a merged single file's bundled
    submodel is in `sd` too and `strict=False` is what discards it. The mixed-format refusal has to
    key on a weight *this model consumes*, not on any stray key that ends in a scale.

    The `scaled-fp8` case is the one an all-in-one ComfyUI export actually produces: an int8
    transformer beside an fp8 text encoder. Those keys are never loaded, so they cannot load
    unscaled -- refusing them would fail a checkpoint that works."""
    import json

    import transformers
    from safetensors import torch as safetensors_torch

    from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, build_regular_hadamard

    torch.manual_seed(7)
    original = torch.randn(4, CONVROT_GROUP_SIZE)
    hadamard = build_regular_hadamard(CONVROT_GROUP_SIZE)
    rotated = (original.view(4, 1, CONVROT_GROUP_SIZE) @ hadamard.T).view(4, CONVROT_GROUP_SIZE)
    scale = rotated.abs().amax(dim=1, keepdim=True) / 127.0
    marker = json.dumps({"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE})
    state_dict = {
        "proj.weight": torch.clamp(torch.round(rotated / scale), -128, 127).to(torch.int8),
        "proj.weight_scale": scale.to(torch.float32),
        "proj.comfy_quant": torch.frombuffer(bytearray(marker.encode("utf-8")), dtype=torch.uint8).clone(),
        # A bundled submodel: not this model's, discarded by `strict=False`, and not a reason to
        # refuse -- whether it is dense or carries a quantization scheme of its own.
        "bundled.block.weight": torch.ones(4, 4).to(bundled_dtype),
        "bundled.block.weight_scale": torch.ones(4, 1),
    }

    class _TinyLanguageModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)

    class _TinyEncoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _TinyLanguageModel()
            self.visual = _TinyVisionTower()

        @classmethod
        def _from_config(cls, _config):
            return cls()

    checkpoint_path = tmp_path / "qwen3vl_int8_convrot.safetensors"
    safetensors_torch.save_file(state_dict, str(checkpoint_path))
    config = Qwen3VLEncoder_Checkpoint_Config.model_construct(path=str(checkpoint_path), name="encoder")

    loader = object.__new__(Qwen3VLEncoderCheckpointLoader)
    loader._ram_cache = admission_cache()
    loader._torch_device = torch.device("cpu")
    loader._logger = MagicMock()
    loader._load_te_config = lambda _config: SimpleNamespace()
    loader._apply_fp8_to_nn_module = lambda *a, **k: None

    monkeypatch.setattr(transformers, "Qwen3VLModel", _TinyEncoder, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.float32,
    )

    model = loader._load_text_encoder(config)

    assert isinstance(model.language_model.proj, Int8ConvrotLinear)


def test_the_tokenizer_comes_from_the_bundle_and_never_the_network(monkeypatch) -> None:
    """The failure this replaces was silent, not loud.

    The loader used to fetch the repo's `config.json` first, so on a first run the HF cache held
    the config and none of the tokenizer files. `from_pretrained(..., local_files_only=True)` then
    returned a tokenizer with a one-token vocabulary instead of raising, every prompt encoded to an
    empty sequence, and the image was generated from no conditioning at all. Serving the vendored
    copy removes the half-populated state that made it reachable — so the guarantee worth pinning
    is that nothing here consults the hub. What the vendored tokenizer actually encodes is covered
    in `tests/backend/qwen3_vl/test_qwen3_vl_assets.py`.
    """
    import invokeai.backend.model_manager.load.model_loaders.krea2 as module

    sentinel = object()
    monkeypatch.setattr(module, "load_bundled_qwen3_vl_tokenizer", lambda: sentinel)
    monkeypatch.setattr(
        module,
        "AutoTokenizer",
        SimpleNamespace(
            from_pretrained=lambda *a, **k: pytest.fail("the loader reached HuggingFace for a bundled tokenizer")
        ),
    )

    loader = object.__new__(Qwen3VLEncoderCheckpointLoader)
    config = Qwen3VLEncoder_Checkpoint_Config.model_construct(
        path="unused.safetensors", variant=Qwen3VLVariantType.Qwen3VL_4B, name="tiny"
    )

    assert loader._load_model(config, SubModelType.Tokenizer) is sentinel


def test_each_qwen3_vl_variant_loads_its_own_bundled_config() -> None:
    """The variant's whole purpose: nothing in a single file says which Qwen3-VL it is.

    Every other test here stubs `_load_te_config` out, so a table that mapped both variants to the
    4B config would leave them all green while the loader built a 4B architecture from an 8B
    checkpoint — the mismatch `_variant_from_hidden_size` exists to prevent, one layer further on.
    """
    loader = object.__new__(Qwen3VLEncoderCheckpointLoader)

    widths = {
        variant: loader._load_te_config(SimpleNamespace(variant=variant)).text_config.hidden_size
        for variant in (Qwen3VLVariantType.Qwen3VL_4B, Qwen3VLVariantType.Qwen3VL_8B)
    }

    assert widths == {Qwen3VLVariantType.Qwen3VL_4B: 2560, Qwen3VLVariantType.Qwen3VL_8B: 4096}


class _TinyNativeKrea2Block(torch.nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        # The diffusers names the native `prenorm.scale` and `attn.wq.weight` convert to.
        self.norm1 = torch.nn.Module()
        self.norm1.weight = torch.nn.Parameter(torch.empty(width))
        self.attn = torch.nn.Module()
        self.attn.to_q = torch.nn.Linear(width, width, bias=False)
        # Where the native `attn.wk.weight` lands: one convrot group wide, so an int8 build can rotate it.
        self.attn.to_k = torch.nn.Linear(CONVROT_GROUP_SIZE, 128, bias=False)
        # Where the native `blocks.0.mod.lin` lands, reshaped `(6H,)` to `(6, H)`.
        self.scale_shift_table = torch.nn.Parameter(torch.empty(6, width))


class _TinyNativeKrea2(torch.nn.Module):
    WIDTH = 8

    def __init__(self, **_kwargs) -> None:
        super().__init__()
        # Where the native `first.weight` / `first.bias` land: a Linear *with* a bias, which the
        # in-block projections are not.
        self.img_in = torch.nn.Linear(self.WIDTH, self.WIDTH, bias=True)
        self.transformer_blocks = torch.nn.ModuleList([_TinyNativeKrea2Block(self.WIDTH)])


def _native_driver(monkeypatch, tmp_path, state_dict, header: dict | None = None):
    import diffusers

    from invokeai.backend.model_manager.load.model_loaders import krea2
    from tests.fixtures.loader_seams import Seam, prepare

    checkpoint = tmp_path / "krea2_native.safetensors"
    checkpoint.touch()
    config = Main_Checkpoint_Krea2_Config.model_construct(
        path=str(checkpoint), variant=Krea2VariantType.Turbo, fp8_storage=None
    )
    seam = Seam(loader=Krea2CheckpointModel, module=krea2, patches_device=True)
    run = prepare(
        seam,
        monkeypatch,
        state_dict=state_dict,
        metadata=header,
        geometry=lambda patch: patch.setattr(diffusers, "Krea2Transformer2DModel", _TinyNativeKrea2, raising=False),
    )
    return run, config


def _native_block(width: int) -> dict[str, torch.Tensor]:
    """The dense remainder of one native block, so every module the tiny model declares is filled."""
    return {
        "first.bias": torch.zeros(width),
        "first.weight": torch.zeros(width, width),
        "blocks.0.prenorm.scale": torch.ones(width),
        "blocks.0.attn.wq.weight": torch.zeros(width, width),
        "blocks.0.attn.wk.weight": torch.zeros(128, CONVROT_GROUP_SIZE),
        "blocks.0.mod.lin": torch.zeros(6 * width),
    }


@pytest.mark.parametrize("declared", ["per_tensor_marker", "header"])
def test_a_native_int8_layer_is_decoded_under_its_diffusers_name(monkeypatch, tmp_path, declared: str) -> None:
    """The two places a native build names an int8 layer reach the model by different routes: a per-tensor marker
    is carried across the rename with the scales, a header entry is re-keyed through the conversion's path map."""
    import json

    from tests.fixtures.quantized_payloads import comfy_quant_marker, quantize_convrot

    torch.manual_seed(0)
    payload = quantize_convrot(torch.randn(128, CONVROT_GROUP_SIZE))
    marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE}
    state_dict = {
        **_native_block(_TinyNativeKrea2.WIDTH),
        "blocks.0.attn.wk.weight": payload.codes,
        "blocks.0.attn.wk.weight_scale": payload.scale,
    }
    header = None
    if declared == "per_tensor_marker":
        state_dict["blocks.0.attn.wk.comfy_quant"] = comfy_quant_marker(marker)
    else:
        header = {"_quantization_metadata": json.dumps({"layers": {"blocks.0.attn.wk": marker}})}
    run, config = _native_driver(monkeypatch, tmp_path, state_dict, header)

    model = run.load(config)

    to_k = model.transformer_blocks[0].attn.to_k
    assert isinstance(to_k, Int8ConvrotLinear) and to_k.convrot is True
    torch.testing.assert_close(
        to_k._dequantized_weight(torch.device("cpu"), torch.float32), payload.dequantized, rtol=1e-5, atol=1e-5
    )


def test_a_quantized_norm_keeps_its_scale_through_the_native_rename(monkeypatch, tmp_path) -> None:
    """A native Krea-2 norm stores its parameter as `scale`, not `weight`, and the converter sends
    `blocks.0.prenorm.scale` to `transformer_blocks.0.norm1.weight`. The side channel is detached
    before that rename and reattached after it -- at the destination a probe inferred by pushing
    `blocks.0.prenorm.weight` through the converter. That matches no norm rule and comes back as
    `transformer_blocks.0.prenorm`. No such module; the scale was reported orphaned at INFO and
    dropped, and the norm loaded as its raw fp8 codes (measured: 320 where the file encodes 0.997).

    `reattach_layer_sidechannel`'s own docstring names the producer: one that "quantizes everything"
    writes `<path>.scale` for a norm. The destination *is* a `.weight` after the rename, so extraction
    pairs it correctly once the scale lands there. The mapping now comes from the conversion's own
    `key_map`, which records where each tensor actually went.

    Two controls, because a mapping built per tensor can go wrong per module: a Linear without a bias,
    and one with -- `first.bias` sorts before `first.weight`, as safetensors serves them, and only
    the weight names a module a scale can hang on.
    """
    from tests.fixtures.quantized_payloads import quantize_scaled_fp8

    width = _TinyNativeKrea2.WIDTH
    torch.manual_seed(0)
    norm_payload = quantize_scaled_fp8(torch.rand(width) + 0.5)
    linear_payload = quantize_scaled_fp8(torch.randn(width, width))
    biased_payload = quantize_scaled_fp8(torch.randn(width, width))
    state_dict = {
        **_native_block(width),
        "first.weight": biased_payload.codes,
        "first.weight_scale": biased_payload.scale,
        "blocks.0.prenorm.scale": norm_payload.codes,
        "blocks.0.prenorm.weight_scale": norm_payload.scale,
        "blocks.0.attn.wq.weight": linear_payload.codes,
        "blocks.0.attn.wq.weight_scale": linear_payload.scale,
    }
    assert state_dict["blocks.0.prenorm.scale"].dtype is torch.float8_e4m3fn
    run, config = _native_driver(monkeypatch, tmp_path, state_dict)

    model = run.load(config)

    block = model.transformer_blocks[0]
    # The controls: Linears, whose parameter *is* named `weight`, with and without a bias beside it.
    assert torch.allclose(block.attn.to_q.weight.float(), linear_payload.dequantized, atol=1e-5)
    assert torch.allclose(model.img_in.weight.float(), biased_payload.dequantized, atol=1e-5)
    # The norm, measured against the value the file encodes rather than the raw codes it carries.
    assert torch.allclose(block.norm1.weight.float(), norm_payload.dequantized, atol=1e-5), (
        f"norm loaded as {block.norm1.weight.float()[:3].tolist()}, "
        f"file encodes {norm_payload.dequantized[:3].tolist()}"
    )


def test_an_int8_norm_with_a_native_scale_parameter_is_widened_and_scaled(monkeypatch, tmp_path) -> None:
    from tests.fixtures.quantized_payloads import comfy_quant_marker

    width = _TinyNativeKrea2.WIDTH
    codes = torch.arange(-width // 2, width // 2, dtype=torch.int8)
    state_dict = {
        **_native_block(width),
        "blocks.0.prenorm.scale": codes,
        "blocks.0.prenorm.weight_scale": torch.tensor(0.25),
        "blocks.0.prenorm.comfy_quant": comfy_quant_marker({"format": "int8_tensorwise", "convrot": False}),
    }
    run, config = _native_driver(monkeypatch, tmp_path, state_dict)

    model = run.load(config)

    torch.testing.assert_close(model.transformer_blocks[0].norm1.weight, codes.float() * 0.25)


def test_a_scale_on_a_reshaped_table_is_reported_rather_than_silently_absorbed(monkeypatch, tmp_path) -> None:
    """`blocks.0.mod.lin` becomes `transformer_blocks.0.scale_shift_table`: a reshaped table with no
    `.weight` to pair a scale with. It must get *no* destination, so the loader reports the loss.
    Taking the stem of whatever key the converter produced would give `transformer_blocks.0` -- a real
    module -- so the scale would be reattached there, counted as placed, and then dropped by
    extraction without a word. Measured: that is what a looser mapping does. The report is the only
    honest outcome available.

    This guards the `.weight`-only rule rather than reproducing the defect the norm cell covers: the
    old probe orphaned this module too, for a different reason.
    """
    from tests.fixtures.quantized_payloads import quantize_scaled_fp8

    width = _TinyNativeKrea2.WIDTH
    table = quantize_scaled_fp8(torch.rand(6 * width))
    state_dict = {**_native_block(width), "blocks.0.mod.lin": table.codes, "blocks.0.mod.weight_scale": table.scale}
    run, config = _native_driver(monkeypatch, tmp_path, state_dict)

    run.load(config)

    reports = [call.args[0] for call in run.loader._logger.info.call_args_list if "side-channel" in call.args[0]]
    assert reports and "blocks.0.mod" in reports[0], f"the lost scale was not reported: {reports}"


def test_an_nvfp4_layer_missing_its_global_scale_is_refused_before_the_cache_is_evicted(monkeypatch, tmp_path) -> None:
    """The degraded nvfp4 half-state, at this seam rather than at the detector.

    A packed uint8 weight with a block-scale grid and no `weight_scale_2` is the state a guard keyed
    on `weight_scale_2` -- the key the decode itself keys on -- lets straight through.
    `find_nvfp4_layers` refuses it and `test_nvfp4.py` pins that; what only a seam can answer is
    whether this loader reaches the detector before it asks the cache for room. Krea-2 pops on the
    *native* keys, before the conversion that remaps the payload paths, so the refusal has to survive
    being upstream of the rename as well as upstream of the reservation.
    """
    # A whole number of cuBLAS tiles -- 128 rows, 8 blocks of 16 -- rather than the tiny model's
    # width, which would give an empty grid. The refusal reads only the key pairing and the uint8
    # dtype, so it fires either way; a layer no nvfp4 build could contain is the wrong thing to
    # assert against, and it would stop representing the state if that check is ever tightened.
    state_dict = {
        **_native_block(_TinyNativeKrea2.WIDTH),
        "blocks.0.attn.wq.weight": torch.zeros(128, 64, dtype=torch.uint8),
        "blocks.0.attn.wq.weight_scale": torch.zeros(128, 8).to(torch.float8_e4m3fn),
    }
    run, config = _native_driver(monkeypatch, tmp_path, state_dict)

    with pytest.raises(ValueError, match="with a weight_scale but no weight_scale_2"):
        run.load(config)

    assert run.reserved == []


def test_gguf_loader_holds_rms_norm_weights_in_fp32_as_stored(monkeypatch, tmp_path) -> None:
    """#10117: a bf16 norm weight against Krea2RMSNorm's float32 input rounds `1 + weight` and skips the fused kernel."""
    import gguf
    from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm

    from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor

    class _NormHost(torch.nn.Module):
        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.norm = Krea2RMSNorm(4)

    stored = torch.tensor([0.1234567, -0.0101, 0.5, 3e-4])  # not representable in bf16
    checkpoint_path = tmp_path / "krea2.gguf"
    loader, config = _gguf_driver(monkeypatch, checkpoint_path, _NormHost)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_krea2_transformer_dtype",
        lambda **_kwargs: torch.bfloat16,
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.gguf_sd_loader",
        lambda _path, *, compute_dtype, **_kwargs: {
            "norm.weight": GGMLTensor(
                stored.clone(),
                ggml_quantization_type=gguf.GGMLQuantizationType.F32,
                tensor_shape=stored.shape,
                compute_dtype=compute_dtype,
            )
        },
    )

    model = loader._load_from_gguf(config)

    assert type(model.norm.weight.data) is torch.Tensor
    assert model.norm.weight.dtype == torch.float32
    assert torch.equal(model.norm.weight.data, stored)


@pytest.mark.parametrize("stored_dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
def test_single_file_loader_holds_rms_norm_weights_in_fp32_as_stored(monkeypatch, tmp_path, stored_dtype) -> None:
    """#10117: the bf16 state-dict cast must not round a norm weight before it is widened to float32."""
    import diffusers
    from diffusers.models.transformers.transformer_krea2 import Krea2RMSNorm

    class _NormHost(torch.nn.Module):
        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.norm = Krea2RMSNorm(4)
            self.proj = torch.nn.Linear(4, 4, bias=False)

    stored = torch.tensor([0.1234567, -0.0101, 0.5, 3e-4]).to(stored_dtype)  # not representable in bf16
    assert not torch.equal(stored.to(torch.bfloat16).to(stored_dtype), stored)
    served_norm = stored.clone()
    checkpoint_path = tmp_path / "krea2.safetensors"
    checkpoint_path.touch()
    config = Main_Checkpoint_Krea2_Config.model_construct(
        path=str(checkpoint_path), variant=Krea2VariantType.Turbo, fp8_storage=None
    )
    loader = object.__new__(Krea2CheckpointModel)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model
    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", _NormHost, raising=False)
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.load_safetensors_checkpoint",
        served_checkpoint({"norm.weight": served_norm, "proj.weight": torch.ones(4, 4, dtype=stored_dtype)}),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_torch_device",
        lambda: torch.device("cpu"),
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.krea2.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.bfloat16,
    )

    model = loader._load_from_singlefile(config)

    assert model.norm.weight.dtype == torch.float32
    assert torch.equal(model.norm.weight.data, stored.to(torch.float32))
    assert model.proj.weight.dtype == torch.bfloat16
    # A checkpoint tensor is an mmap view of the file; keeping it would pin the file for the model's lifetime.
    assert model.norm.weight.untyped_storage().data_ptr() != served_norm.untyped_storage().data_ptr()


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."], ids=["bare", "comfyui-prefixed"])
def test_the_final_layers_the_conversion_discards_are_never_read(monkeypatch, tmp_path, prefix: str) -> None:
    """`last.up` and `last.down` of a native checkpoint have no module in the diffusers model. Read through ``pread``
    they would cost their size in process memory only to be dropped."""
    from invokeai.backend.model_manager.configs.main import KREA2_DISCARDED_NATIVE_FINAL_LAYERS

    class _TinyKrea2(torch.nn.Module):
        def __init__(self, **_kwargs) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(4, 4, bias=False)

    state_dict = {f"{prefix}proj.weight": torch.ones(4, 4)}
    for layer in KREA2_DISCARDED_NATIVE_FINAL_LAYERS:
        state_dict[f"{prefix}{layer}.weight"] = torch.ones(8, 8).to(torch.float8_e4m3fn)
        state_dict[f"{prefix}{layer}.weight_scale"] = torch.tensor(1.0)
    loader, config = _int8_transformer_driver(monkeypatch, tmp_path, _TinyKrea2, state_dict, written=True)
    log = record_reads(monkeypatch)

    loader._load_from_singlefile(config)

    assert set(log.tensors) == {f"{prefix}proj.weight"}


def test_krea_mxfp8_decode_reserves_host_bytes_before_expanding_scale(monkeypatch, tmp_path) -> None:
    import diffusers
    from safetensors import torch as safetensors_torch

    from invokeai.backend.quantization import single_file_checkpoint
    from invokeai.backend.quantization.fp8_scaled import FP8_DTYPE
    from tests.fixtures.quantized_payloads import comfy_quant_marker, mxfp8_tensors

    class WideBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1 = torch.nn.Module()
            self.norm1.weight = torch.nn.Parameter(torch.empty(128))
            self.attn = torch.nn.Module()
            self.attn.to_q = torch.nn.Linear(128, 128, bias=False)
            self.attn.to_k = torch.nn.Linear(CONVROT_GROUP_SIZE, 128, bias=False)
            self.scale_shift_table = torch.nn.Parameter(torch.empty(6, 128))

    class WideModel(torch.nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()
            self.img_in = torch.nn.Linear(128, 128)
            self.transformer_blocks = torch.nn.ModuleList([WideBlock()])

    payload, _ = mxfp8_tensors("blocks.0.attn.wq", torch.full((128, 4), 127, dtype=torch.uint8))
    payload.update(_native_block(128))
    payload["blocks.0.attn.wq.comfy_quant"] = comfy_quant_marker({"format": "mxfp8"})
    payload["blocks.0.attn.wq.weight"] = torch.ones(128, 128, dtype=FP8_DTYPE)
    checkpoint_path = tmp_path / "krea2_mxfp8.safetensors"
    safetensors_torch.save_file(payload, str(checkpoint_path))
    config = Main_Checkpoint_Krea2_Config.model_construct(
        path=str(checkpoint_path), variant=Krea2VariantType.Turbo, fp8_storage=None
    )
    loader = object.__new__(Krea2CheckpointModel)
    loader._ram_cache = admission_cache(MagicMock(return_value=SimpleNamespace(ram_headroom_satisfied=False)))
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    monkeypatch.setattr(diffusers, "Krea2Transformer2DModel", WideModel, raising=False)

    extracted = False
    original_extract = single_file_checkpoint.extract_fp8_scaled_layers

    def observe_extract(*args, **kwargs):
        nonlocal extracted
        extracted = True
        return original_extract(*args, **kwargs)

    monkeypatch.setattr(single_file_checkpoint, "extract_fp8_scaled_layers", observe_extract)
    with pytest.raises(MemoryError, match="Insufficient host memory"):
        loader._load_from_singlefile(config)

    loader._ram_cache.make_room.assert_called_once()
    assert loader._ram_cache.make_room.call_args.kwargs["host_bytes_needed"] > 128 * 4
    assert extracted is False


def test_qwen3vl_tower_drops_folded_fp8_scale_before_loading_model(monkeypatch) -> None:
    import weakref

    from invokeai.backend.model_manager.load.model_loaders import krea2 as krea2_module
    from invokeai.backend.quantization import single_file_checkpoint
    from invokeai.backend.quantization.fp8_scaled import extract_fp8_scaled_layers
    from tests.fixtures.quantized_payloads import quantize_scaled_fp8

    payload = quantize_scaled_fp8(torch.ones(2, 2))
    captured_scale = None

    def capture_layers(sd, **kwargs):
        nonlocal captured_scale
        layers = extract_fp8_scaled_layers(sd, **kwargs)
        captured_scale = weakref.ref(next(iter(layers.values())).weight_scale)
        return layers

    class TinyVision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = torch.nn.Linear(2, 2, bias=False)

        @classmethod
        def _from_config(cls, _config):
            return cls()

    load_started_with_live_scale = None

    def observe_load(model, state_dict, **kwargs):
        nonlocal load_started_with_live_scale
        load_started_with_live_scale = captured_scale() is not None
        return model.load_state_dict(state_dict, strict=False, assign=kwargs.get("assign", False))

    monkeypatch.setattr(
        krea2_module,
        "read_qwen3vl_visual_tower_tensors",
        lambda _files, _mapped_storage_ids=None: {
            "proj.weight": payload.codes,
            "proj.weight_scale": payload.scale,
        },
    )
    monkeypatch.setattr(krea2_module, "_remap_qwen3vl_tower_keys", lambda entries: entries)
    monkeypatch.setattr(single_file_checkpoint, "extract_fp8_scaled_layers", capture_layers)
    monkeypatch.setattr(krea2_module, "load_state_dict_ignoring_extras", observe_load)
    monkeypatch.setattr("transformers.models.qwen3_vl.modeling_qwen3_vl.Qwen3VLVisionModel", TinyVision)

    krea2_module._load_qwen3vl_visual_tower(
        [], SimpleNamespace(), torch.float32, reserve=lambda _bytes, **_kwargs: None
    )

    assert load_started_with_live_scale is False
