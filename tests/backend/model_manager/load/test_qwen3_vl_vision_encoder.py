"""Serving the Qwen3-VL vision tower and processor as their own submodels, for Krea-2's edit mode.

The encoders drop their tower (see `test_qwen3_vl_visual_tower.py`); `SubModelType.VisionEncoder` loads it
back as a separate cache entry, from the same files, reading only the ``visual.*`` tensors. A real tiny
`Qwen3VLModel` supplies both the files and the reference tower every load is compared against.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.main import Main_Diffusers_Krea2_Config
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
    Qwen3VLEncoder_Checkpoint_Config,
    Qwen3VLEncoder_GGUF_Config,
    Qwen3VLEncoder_Qwen3VLEncoder_Config,
)
from invokeai.backend.model_manager.load.model_loaders.krea2 import (
    Krea2DiffusersModel,
    Qwen3VLEncoderCheckpointLoader,
    Qwen3VLEncoderGGUFLoader,
    Qwen3VLEncoderLoader,
)
from invokeai.backend.model_manager.load.model_util import calc_model_size_by_data, calc_tokenizer_size_by_fs
from invokeai.backend.model_manager.taxonomy import Qwen3VLVariantType, SubModelType
from invokeai.backend.model_manager.util.qwen3_vl import (
    qwen3vl_visual_tower_files,
    qwen3vl_visual_tower_nbytes,
    read_qwen3vl_visual_tower_tensors,
)
from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, Int8ConvrotLinear, build_regular_hadamard
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer
from tests.backend.model_manager.load.qwen3vl_gguf_fixture import tiny_qwen3vl_config
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.quantized_payloads import (
    MX_BLOCK_SIZE,
    comfy_quant_marker,
    mxfp8_marker,
    mxfp8_tensors,
    nvfp4_signed_tensors,
)
from tests.fixtures.safetensors_files import needs_mapping_that_shows_file_writes, tensors_reading_the_file

_LOADERS = "invokeai.backend.model_manager.load.model_loaders.krea2"


@pytest.fixture(autouse=True)
def _cpu_float32(monkeypatch):
    """Load at float32 on the CPU, so a loaded tower can be compared to the reference exactly."""
    monkeypatch.setattr(f"{_LOADERS}.TorchDevice.choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(f"{_LOADERS}.TorchDevice.choose_bfloat16_safe_dtype", lambda _device: torch.float32)


def _tiny_encoder(te_config=None):
    from transformers import Qwen3VLModel

    torch.manual_seed(0)
    return Qwen3VLModel(te_config or tiny_qwen3vl_config()).eval()


def _tower_bytes(encoder) -> int:
    return sum(t.nelement() * t.element_size() for t in encoder.visual.state_dict().values())


def _assert_same_tower(tower, reference) -> None:
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    assert isinstance(tower, Qwen3VLVisionModel)
    loaded, expected = tower.state_dict(), reference.visual.state_dict()
    assert loaded.keys() == expected.keys()
    for key, value in expected.items():
        assert torch.equal(loaded[key], value), key
    # The cache sizes an entry by what it holds: the tower alone, not the encoder it came from.
    resident = [*reference.visual.parameters(), *reference.visual.buffers()]
    assert calc_model_size_by_data(MagicMock(), tower) == sum(t.nelement() * t.element_size() for t in resident)


def _loader(cls):
    loader = object.__new__(cls)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    return loader


def _single_file(
    path: Path, state_dict: dict[str, torch.Tensor], te_config, metadata: dict[str, str] | None = None
) -> Qwen3VLEncoderCheckpointLoader:
    save_file({k: v.contiguous() for k, v in state_dict.items()}, str(path), metadata=metadata)
    loader = _loader(Qwen3VLEncoderCheckpointLoader)
    loader._load_te_config = lambda _config: te_config
    return loader


def _checkpoint_config(path: Path) -> Qwen3VLEncoder_Checkpoint_Config:
    return Qwen3VLEncoder_Checkpoint_Config.model_construct(
        path=str(path), variant=Qwen3VLVariantType.Qwen3VL_4B, name="tiny"
    )


# --- single file -----------------------------------------------------------------------------------


@pytest.mark.parametrize("prefixed", [False, True], ids=["transformers_layout", "comfyui_layout"])
def test_the_single_file_serves_the_tower_it_carries(tmp_path: Path, prefixed: bool) -> None:
    reference = _tiny_encoder()
    state_dict = dict(reference.state_dict())
    if prefixed:
        state_dict = {f"model.{k}": v for k, v in state_dict.items()}
    path = tmp_path / "qwen3vl_tiny.safetensors"
    loader = _single_file(path, state_dict, tiny_qwen3vl_config())

    tower = loader._load_model(_checkpoint_config(path), SubModelType.VisionEncoder)

    _assert_same_tower(tower, reference)


def test_only_the_tower_tensors_are_read(tmp_path: Path) -> None:
    reference = _tiny_encoder()
    state_dict = {f"model.{k}": v for k, v in reference.state_dict().items()}
    path = tmp_path / "qwen3vl_tiny.safetensors"
    save_file({k: v.contiguous() for k, v in state_dict.items()}, str(path))

    tensors = read_qwen3vl_visual_tower_tensors([path])

    assert set(tensors) == {k for k in state_dict if k.startswith("model.visual.")}


@needs_mapping_that_shows_file_writes
def test_dense_mixed_component_owns_only_the_selected_tensors(tmp_path: Path) -> None:
    path = tmp_path / "mixed.safetensors"
    visual = torch.arange(8, dtype=torch.float32)
    language = torch.ones(1024 * 1024, dtype=torch.float32)
    save_file({"visual.weight": visual, "language_model.weight": language}, str(path))

    mapped_storage_ids: set[int] = set()
    tensors = read_qwen3vl_visual_tower_tensors([path], mapped_storage_ids)

    assert set(tensors) == {"visual.weight"}
    assert torch.equal(tensors["visual.weight"], visual)
    assert mapped_storage_ids == set()
    assert tensors_reading_the_file(tensors, path) == []


@needs_mapping_that_shows_file_writes
def test_dense_vision_only_shard_remains_mapped(tmp_path: Path) -> None:
    path = tmp_path / "vision-only.safetensors"
    visual = torch.arange(8, dtype=torch.float32)
    save_file({"visual.weight": visual}, str(path))

    mapped_storage_ids: set[int] = set()
    tensors = read_qwen3vl_visual_tower_tensors([path], mapped_storage_ids)

    assert torch.equal(tensors["visual.weight"], visual)
    assert mapped_storage_ids == {tensors["visual.weight"].untyped_storage().data_ptr()}
    assert tensors_reading_the_file(tensors, path) == ["visual.weight"]


def test_mixed_shards_report_only_mmap_tower_storages(tmp_path: Path) -> None:
    """A pread FP8 shard and mmap dense shard must not be collapsed into one ownership flag."""
    mmap_path = tmp_path / "model-00001-of-00002.safetensors"
    pread_path = tmp_path / "model-00002-of-00002.safetensors"
    mmap_tensor = torch.ones(2, dtype=torch.bfloat16)
    pread_tensor = torch.zeros(2, dtype=torch.bfloat16)
    save_file({"model.visual.blocks.0.norm1.weight": mmap_tensor}, str(mmap_path))
    save_file(
        {
            "model.visual.blocks.0.norm2.weight": pread_tensor,
            "model.language_model.layers.0.mlp.weight": torch.ones(4, 4, dtype=torch.float8_e4m3fn),
        },
        str(pread_path),
    )

    mapped_storage_ids: set[int] = set()
    tensors = read_qwen3vl_visual_tower_tensors([mmap_path, pread_path], mapped_storage_ids)

    assert mapped_storage_ids == {tensors["model.visual.blocks.0.norm1.weight"].untyped_storage().data_ptr()}
    assert tensors["model.visual.blocks.0.norm2.weight"].untyped_storage().data_ptr() not in mapped_storage_ids


def test_the_cache_reserves_the_tower_not_the_file(monkeypatch, tmp_path: Path) -> None:
    """`_load_and_cache` reserves `get_size_fs` before the load. Sized by the file, a tower load would evict
    ten times what it needs on the real 4B (0.77 of 8.27 GiB)."""
    reference = _tiny_encoder()
    path = tmp_path / "qwen3vl_tiny.safetensors"
    loader = _single_file(path, dict(reference.state_dict()), tiny_qwen3vl_config())
    config = _checkpoint_config(path)
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import (
        _TOKENIZER_DIR,
        load_bundled_qwen3_vl_tokenizer,
    )

    monkeypatch.setattr(load_bundled_qwen3_vl_tokenizer, "cache_info", lambda: SimpleNamespace(currsize=0))

    assert loader.get_size_fs(config, path, SubModelType.VisionEncoder) == _tower_bytes(reference)
    assert loader.get_size_fs(config, path, SubModelType.Processor) == calc_tokenizer_size_by_fs(_TOKENIZER_DIR)
    assert loader.get_size_fs(config, path, SubModelType.TextEncoder) == path.stat().st_size > _tower_bytes(reference)


def test_an_int8_tower_stays_int8(tmp_path: Path) -> None:
    """ComfyUI's int8_tensorwise repacks of the 4B quantize the tower's Linears as well (105 of them). Those
    have to come back as `Int8ConvrotLinear` -- cast to the compute dtype instead, the raw codes would load
    clean and see noise."""
    te_config = tiny_qwen3vl_config()
    te_config.text_config.hidden_size = CONVROT_GROUP_SIZE
    te_config.vision_config.hidden_size = CONVROT_GROUP_SIZE
    te_config.vision_config.out_hidden_size = CONVROT_GROUP_SIZE
    reference = _tiny_encoder(te_config)
    state_dict = {f"model.{k}": v for k, v in reference.state_dict().items()}

    layer = "model.visual.blocks.0.attn.proj"
    original = state_dict[f"{layer}.weight"].float()
    hadamard = build_regular_hadamard(CONVROT_GROUP_SIZE)
    rows = original.shape[0]
    rotated = (original.view(rows, -1, CONVROT_GROUP_SIZE) @ hadamard.T).view(rows, -1)
    scale = rotated.abs().amax(dim=1, keepdim=True) / 127.0
    marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE}
    state_dict[f"{layer}.weight"] = torch.clamp(torch.round(rotated / scale), -128, 127).to(torch.int8)
    state_dict[f"{layer}.weight_scale"] = scale.to(torch.float32)
    state_dict[f"{layer}.comfy_quant"] = comfy_quant_marker({**marker, "full_precision_matrix_mult": False})
    path = tmp_path / "qwen3vl_int8.safetensors"
    header = {"layers": {layer: {"full_precision_matrix_mult": True}}}
    loader = _single_file(path, state_dict, te_config, {"_quantization_metadata": json.dumps(header)})

    tower = loader._load_model(_checkpoint_config(path), SubModelType.VisionEncoder)

    projection = tower.blocks[0].attn.proj
    assert isinstance(projection, Int8ConvrotLinear) and projection.convrot
    assert projection.full_precision_matmul and not projection.int8_matmul_eligible
    x = torch.randn(4, CONVROT_GROUP_SIZE)
    torch.testing.assert_close(tower.blocks[0].attn.proj(x), reference.visual.blocks[0].attn.proj(x), atol=0.05, rtol=0)
    assert torch.equal(tower.blocks[1].attn.proj.weight, reference.visual.blocks[1].attn.proj.weight)


# Tower Linears of the tiny config that are whole nvfp4 scale tiles (128 rows by 64 columns): one in a block, one
# in the merger.
_NVFP4_TOWER_LAYERS = ("blocks.0.mlp.linear_fc1", "merger.linear_fc1")


def _nvfp4_tower_checkpoint(naming: str):
    """A ComfyUI-layout file whose tower packs `_NVFP4_TOWER_LAYERS`, named in `.comfy_quant` markers or the header;
    and the reference encoder, its Linears there set to the +-0.5 weights the packed codes stand for."""
    reference = _tiny_encoder()
    state_dict = {f"model.{k}": v for k, v in reference.state_dict().items()}
    header: dict[str, dict[str, str]] = {}
    generator = torch.Generator().manual_seed(1)
    for layer in _NVFP4_TOWER_LAYERS:
        path = f"model.visual.{layer}"
        linear = reference.visual.get_submodule(layer)
        tensors, weight = nvfp4_signed_tensors(path, torch.rand(linear.weight.shape, generator=generator) > 0.5)
        del state_dict[f"{path}.weight"]
        state_dict.update(tensors)
        if naming == "marker":
            state_dict[f"{path}.comfy_quant"] = comfy_quant_marker({"format": "nvfp4"})
        else:
            header[path] = {"format": "nvfp4"}
        with torch.no_grad():
            linear.weight.copy_(weight)
    metadata = {"_quantization_metadata": json.dumps({"layers": header})} if header else None
    return state_dict, metadata, reference


def _packed_bytes(linear: torch.nn.Linear) -> int:
    """An nvfp4 layer as held: two codes per byte, an e4m3 scale per 16 weights, a float32 global scale."""
    rows, columns = linear.weight.shape
    return rows * columns // 2 + rows * (columns // 16) + 4


def _dense_elements(reference, *replaced_layers: str) -> int:
    replaced = {f"{layer}.weight" for layer in replaced_layers}
    return sum(t.nelement() for key, t in reference.visual.state_dict().items() if key not in replaced)


def _reserved(loader) -> list[int]:
    return [call.args[0] for call in loader._ram_cache.make_room.call_args_list]


@pytest.mark.parametrize("naming", ["marker", "header"])
def test_an_nvfp4_tower_stays_packed_and_is_reserved_as_held(tmp_path: Path, naming: str) -> None:
    """A repack that packs the tower too. Read as plain Linears, its packed weights would lose their scales to the
    fp8 extraction and fail the load on their halved width."""
    state_dict, metadata, reference = _nvfp4_tower_checkpoint(naming)
    path = tmp_path / "qwen3vl_nvfp4.safetensors"
    loader = _single_file(path, state_dict, tiny_qwen3vl_config(), metadata)

    tower = loader._load_model(_checkpoint_config(path), SubModelType.VisionEncoder)

    for layer in _NVFP4_TOWER_LAYERS:
        assert isinstance(tower.get_submodule(layer), NVFP4Linear), layer
    # One image of 4x4 patches, flattened as the processor hands them to the tower.
    vision = reference.visual.config
    patches = torch.randn(16, vision.in_channels * vision.temporal_patch_size * vision.patch_size**2)
    grid = torch.tensor([[1, 4, 4]])
    with torch.no_grad():
        torch.testing.assert_close(
            tower(patches, grid_thw=grid).pooler_output, reference.visual(patches, grid_thw=grid).pooler_output
        )
    # One reservation: the rest at the compute dtype, the packed layers as held.
    packed = sum(_packed_bytes(reference.visual.get_submodule(layer)) for layer in _NVFP4_TOWER_LAYERS)
    dense = _dense_elements(reference, *_NVFP4_TOWER_LAYERS) * torch.float32.itemsize
    assert _reserved(loader) == [dense + packed]


def test_an_int8_neighbour_leaves_the_nvfp4_tower_layers_packed_and_reserved(tmp_path: Path) -> None:
    """An int8 layer sends the tower down the int8 branch, whose reservation is its only one, so it has to count the
    packed layers that left the state dict."""
    state_dict, metadata, reference = _nvfp4_tower_checkpoint("marker")
    int8 = "blocks.1.attn.proj"
    rows, columns = reference.visual.get_submodule(int8).weight.shape
    codes = torch.randint(-127, 128, (rows, columns), dtype=torch.int8, generator=torch.Generator().manual_seed(2))
    scale = torch.rand(rows, 1, generator=torch.Generator().manual_seed(3)) + 0.5
    state_dict[f"model.visual.{int8}.weight"] = codes
    state_dict[f"model.visual.{int8}.weight_scale"] = scale
    state_dict[f"model.visual.{int8}.comfy_quant"] = comfy_quant_marker({"format": "int8_tensorwise", "convrot": False})
    path = tmp_path / "qwen3vl_int8_nvfp4.safetensors"
    loader = _single_file(path, state_dict, tiny_qwen3vl_config(), metadata)

    tower = loader._load_model(_checkpoint_config(path), SubModelType.VisionEncoder)

    for layer in _NVFP4_TOWER_LAYERS:
        assert isinstance(tower.get_submodule(layer), NVFP4Linear), layer
    int8_module = tower.get_submodule(int8)
    assert isinstance(int8_module, Int8ConvrotLinear)
    torch.testing.assert_close(
        int8_module._dequantized_weight(torch.device("cpu"), torch.float32), codes.float() * scale
    )
    packed = sum(_packed_bytes(reference.visual.get_submodule(layer)) for layer in _NVFP4_TOWER_LAYERS)
    held_int8 = codes.nelement() + scale.nelement() * scale.element_size()
    dense = _dense_elements(reference, *_NVFP4_TOWER_LAYERS, int8) * torch.float32.itemsize
    assert _reserved(loader) == [dense + held_int8 + packed]


_FIRST_PACKED = f"model.visual.{_NVFP4_TOWER_LAYERS[0]}"


def _sharded_nvfp4_tower(tmp_path: Path, first: dict, second: dict, *, marked: bool):
    state_dict, _, _ = _nvfp4_tower_checkpoint("marker")
    if not marked:
        del state_dict[f"{_FIRST_PACKED}.comfy_quant"]
    weight = f"{_FIRST_PACKED}.weight"
    first_shard = {weight: state_dict.pop(weight)}
    for name, tensors, entry in (("a", first_shard, first), ("b", state_dict, second)):
        layers = {
            _FIRST_PACKED: entry,
            "model.language_model.layers.0.mlp.gate_proj": {"full_precision_matrix_mult": "unrelated"},
        }
        save_file(
            {key: tensor.contiguous() for key, tensor in tensors.items()},
            tmp_path / f"{name}.safetensors",
            metadata={"_quantization_metadata": json.dumps({"layers": layers})},
        )
    tiny_qwen3vl_config().save_pretrained(tmp_path)
    config = Qwen3VLEncoder_Qwen3VLEncoder_Config.model_construct(
        path=str(tmp_path), variant=Qwen3VLVariantType.Qwen3VL_4B, name="tiny"
    )
    return _loader(Qwen3VLEncoderLoader)._load_model(config, SubModelType.VisionEncoder)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("marked", [False, True], ids=["header_only", "marked"])
def test_shard_order_cannot_clear_a_tower_nvfp4_precision_hint(tmp_path: Path, reverse: bool, marked: bool) -> None:
    required = {"full_precision_matrix_mult": True}
    other = {"format": "nvfp4", "full_precision_matrix_mult": False} if marked else {"format": "nvfp4"}
    first, second = (other, required) if reverse else (required, other)

    tower = _sharded_nvfp4_tower(tmp_path, first, second, marked=marked)

    restricted, neighbor = (tower.get_submodule(layer) for layer in _NVFP4_TOWER_LAYERS)
    assert restricted.full_precision_matmul and restricted.native_ineligibility_reason == "static_hint"
    assert not neighbor.full_precision_matmul and neighbor.native_ineligibility_reason is None


@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        ({"format": "int8_tensorwise"}, "conflicting formats"),
        ({"full_precision_matrix_mult": "false"}, "full_precision_matrix_mult must be a boolean"),
    ],
)
def test_a_later_valid_tower_declaration_cannot_mask_a_bad_shard(tmp_path: Path, invalid: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=reason) as error:
        _sharded_nvfp4_tower(tmp_path, invalid, {"format": "nvfp4"}, marked=True)
    assert _FIRST_PACKED in str(error.value)


@pytest.mark.parametrize(
    ("mutate", "reason"),
    [
        pytest.param(
            lambda sd: sd.pop(f"{_FIRST_PACKED}.comfy_quant"), "no ComfyUI `comfy_quant` marker", id="unnamed"
        ),
        pytest.param(lambda sd: sd.pop(f"{_FIRST_PACKED}.weight_scale_2"), "no weight_scale_2", id="no-global-scale"),
        pytest.param(lambda sd: sd.update({f"{_FIRST_PACKED}.pre_quant_scale": torch.ones(64)}), "AWQ", id="awq"),
    ],
)
def test_an_undecodable_nvfp4_tower_layer_is_refused_as_the_vision_tower(tmp_path: Path, mutate, reason: str) -> None:
    """Identification ignores the tower, so that it never blocks text-only use; the refusal comes at this load, and
    has to say which part of the encoder failed and what it is needed for."""
    state_dict, metadata, _ = _nvfp4_tower_checkpoint("marker")
    mutate(state_dict)
    path = tmp_path / "qwen3vl_nvfp4.safetensors"
    loader = _single_file(path, state_dict, tiny_qwen3vl_config(), metadata)

    with pytest.raises(ValueError, match="Qwen3-VL vision tower, which reference images need") as e:
        loader._load_model(_checkpoint_config(path), SubModelType.VisionEncoder)

    assert reason in str(e.value)
    assert _reserved(loader) == []


def test_an_mxfp8_tower_layer_is_refused_even_when_its_marker_names_the_format(tmp_path: Path) -> None:
    """The tower folds every scaled layer and reads no layer hints, so an MX exponent grid is never decoded here."""
    te_config = tiny_qwen3vl_config()
    # Wide enough for one whole 128x128 grid tile in `blocks.0.mlp.linear_fc1`.
    te_config.vision_config.hidden_size = 128
    state_dict = {f"model.{k}": v for k, v in _tiny_encoder(te_config).state_dict().items()}
    path = "model.visual.blocks.0.mlp.linear_fc1"
    tensors, _ = mxfp8_tensors(path, torch.full((128, 128 // MX_BLOCK_SIZE), 127))
    state_dict.update(tensors)
    state_dict[f"{path}.comfy_quant"] = comfy_quant_marker(mxfp8_marker())
    file = tmp_path / "qwen3vl_mxfp8.safetensors"
    loader = _single_file(file, state_dict, te_config)

    with pytest.raises(NotImplementedError, match="MXFP8"):
        loader._load_model(_checkpoint_config(file), SubModelType.VisionEncoder)
    assert _reserved(loader) == []


def test_a_file_without_a_tower_is_refused(tmp_path: Path) -> None:
    reference = _tiny_encoder()
    language_only = {k: v for k, v in reference.state_dict().items() if not k.startswith("visual.")}
    path = tmp_path / "language_only.safetensors"
    loader = _single_file(path, language_only, tiny_qwen3vl_config())

    with pytest.raises(RuntimeError, match="no Qwen3-VL vision tower"):
        loader._load_model(_checkpoint_config(path), SubModelType.VisionEncoder)


def test_a_gguf_encoder_refuses_the_tower_by_name(tmp_path: Path) -> None:
    """llama.cpp keeps the tower in a separate mmproj file, which identification rejects."""
    config = Qwen3VLEncoder_GGUF_Config.model_construct(
        path=str(tmp_path / "enc.gguf"), variant=Qwen3VLVariantType.Qwen3VL_4B, name="tiny-gguf"
    )

    with pytest.raises(ValueError, match="'tiny-gguf' has no vision tower.*the 4B mmproj file"):
        _loader(Qwen3VLEncoderGGUFLoader)._load_model(config, SubModelType.VisionEncoder)


def test_the_single_file_processor_wraps_the_bundled_tokenizer(tmp_path: Path) -> None:
    from transformers import Qwen3VLProcessor

    processor = _loader(Qwen3VLEncoderCheckpointLoader)._load_model(
        _checkpoint_config(tmp_path / "unused.safetensors"), SubModelType.Processor
    )

    assert isinstance(processor, Qwen3VLProcessor)
    assert processor.tokenizer is load_bundled_qwen3_vl_tokenizer()
    assert processor.image_processor.patch_size == 16


# --- folders ---------------------------------------------------------------------------------------


def test_the_folder_encoder_serves_its_tower_and_processor(tmp_path: Path) -> None:
    from transformers import Qwen3VLProcessor

    reference = _tiny_encoder()
    reference.save_pretrained(tmp_path)
    load_bundled_qwen3_vl_tokenizer().save_pretrained(tmp_path)
    config = Qwen3VLEncoder_Qwen3VLEncoder_Config.model_construct(
        path=str(tmp_path), variant=Qwen3VLVariantType.Qwen3VL_4B, name="tiny"
    )
    loader = _loader(Qwen3VLEncoderLoader)

    _assert_same_tower(loader._load_model(config, SubModelType.VisionEncoder), reference)
    assert isinstance(loader._load_model(config, SubModelType.Processor), Qwen3VLProcessor)
    assert loader.get_size_fs(config, tmp_path, SubModelType.VisionEncoder) == _tower_bytes(reference)


def test_the_krea2_pipeline_serves_its_encoders_tower_and_processor(tmp_path: Path) -> None:
    """The path the "Krea-2 Turbo" starter model takes: the tower lives in ``text_encoder/``, which
    model_index.json names, but has no folder or index entry of its own."""
    from transformers import Qwen3VLProcessor

    reference = _tiny_encoder()
    reference.save_pretrained(tmp_path / "text_encoder")
    load_bundled_qwen3_vl_tokenizer().save_pretrained(tmp_path / "tokenizer")
    (tmp_path / "model_index.json").write_text("{}", encoding="utf-8")
    config = Main_Diffusers_Krea2_Config.model_construct(path=str(tmp_path), repo_variant=None)
    loader = _loader(Krea2DiffusersModel)

    _assert_same_tower(loader._load_model(config, SubModelType.VisionEncoder), reference)
    processor = loader._load_model(config, SubModelType.Processor)
    assert isinstance(processor, Qwen3VLProcessor)
    assert processor.tokenizer("a cat").input_ids == load_bundled_qwen3_vl_tokenizer()("a cat").input_ids
    assert loader.get_size_fs(config, tmp_path, SubModelType.VisionEncoder) == _tower_bytes(reference)
    assert loader.get_size_fs(config, tmp_path, SubModelType.Processor) == calc_tokenizer_size_by_fs(
        tmp_path / "tokenizer"
    )


def test_a_sharded_folder_reads_only_the_shards_holding_the_tower(tmp_path: Path) -> None:
    reference = _tiny_encoder()
    reference.save_pretrained(tmp_path, max_shard_size="100KB")
    weight_map = json.loads((tmp_path / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    tower_shards = {tmp_path / name for key, name in weight_map.items() if key.startswith("visual.")}

    files = qwen3vl_visual_tower_files(tmp_path)

    assert set(files) == tower_shards
    # The fixture has to put the language tower in shards of its own, or this shows nothing.
    assert tower_shards < {tmp_path / name for name in weight_map.values()}
    assert qwen3vl_visual_tower_nbytes(files) == _tower_bytes(reference)


def test_a_loaded_tower_lent_to_a_towerless_encoder_matches_the_intact_model(tmp_path: Path) -> None:
    """Pins what a state-dict comparison cannot: the tower is built under `init_empty_weights`, so its
    non-persistent buffers (the rotary `inv_freq`) come from construction, not from the file."""
    import copy

    from invokeai.backend.model_manager.util.qwen3_vl import attach_qwen3vl_visual_tower, drop_qwen3vl_visual_tower
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import build_qwen3_vl_processor

    te_config = tiny_qwen3vl_config()
    # The tiny vocabulary cannot hold the release's image-pad id; any in-vocabulary id serves.
    te_config.image_token_id = 5
    reference = _tiny_encoder(te_config)
    towerless = copy.deepcopy(reference)
    drop_qwen3vl_visual_tower(towerless)
    path = tmp_path / "qwen3vl_tiny.safetensors"
    tower = _single_file(path, dict(reference.state_dict()), te_config)._load_model(
        _checkpoint_config(path), SubModelType.VisionEncoder
    )

    image = build_qwen3_vl_processor(load_bundled_qwen3_vl_tokenizer()).image_processor(
        images=[torch.rand(3, 64, 64, generator=torch.Generator().manual_seed(0))],
        return_tensors="pt",
        do_rescale=False,
    )
    pads = int(image["image_grid_thw"].prod()) // 4
    input_ids = torch.tensor([[1, 2, *[5] * pads, 3, 4]])
    inputs = {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids, dtype=torch.bool),
        "mm_token_type_ids": (input_ids == 5).long(),
        "pixel_values": image["pixel_values"],
        "image_grid_thw": image["image_grid_thw"],
    }

    with torch.no_grad():
        expected = reference(**inputs, output_hidden_states=True, use_cache=False).hidden_states
        with attach_qwen3vl_visual_tower(towerless, tower):
            actual = towerless(**inputs, output_hidden_states=True, use_cache=False).hidden_states

    assert len(actual) == len(expected)
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        assert torch.equal(got, want), f"hidden state {index} differs"


@needs_mapping_that_shows_file_writes
def test_a_float8_files_visual_tower_does_not_pin_the_file(tmp_path):
    """The tower of a scaled-fp8 build is bf16 beside fp8 language weights, and as views it would keep the whole
    file mapped for as long as the tower lives."""
    path = tmp_path / "qwen3vl_fp8.safetensors"
    tower = {"model.visual.blocks.0.norm1.weight": torch.arange(65, dtype=torch.float32).to(torch.bfloat16)}
    save_file(
        {**tower, "model.language_model.layers.0.mlp.weight": torch.ones(256, 256).to(torch.float8_e4m3fn)},
        str(path),
        metadata={"format": "pt"},
    )

    tensors = read_qwen3vl_visual_tower_tensors([path])

    assert list(tensors) == list(tower)
    assert tensors_reading_the_file(tensors, path) == []
