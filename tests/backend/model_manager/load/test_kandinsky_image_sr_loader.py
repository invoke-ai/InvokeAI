"""The Kandinsky ImageSR single-file loaders on tiny real GGUF and INT8 ConvRot files in the releases' layouts."""

from pathlib import Path
from unittest.mock import MagicMock

import gguf
import pytest
import torch
from safetensors.torch import load_file, save_file

from invokeai.backend.kandinsky_image_sr.checkpoint import keeps_float32
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.kandinsky_image_sr import (
    KandinskyImageSR_Checkpoint_Config,
    KandinskyImageSR_Diffusers_Config,
    KandinskyImageSR_GGUF_Config,
)
from invokeai.backend.model_manager.load.model_loaders import kandinsky_image_sr as loader_module
from invokeai.backend.model_manager.load.model_loaders.kandinsky_image_sr import (
    KandinskyImageSRCheckpointLoader,
    KandinskyImageSRDiffusersLoader,
    KandinskyImageSRGGUFLoader,
)
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from tests.backend.kandinsky_image_sr.checkpoint_fixtures import (
    QUANTIZED_FLOAT32_WEIGHT,
    int8_state_dict,
    load_transformer,
    mark_layer,
    quantizable_weights,
    rewrite_pipeline_weights,
    shard_pipeline,
    write_gguf,
    write_int8,
    write_pipeline,
)
from tests.fixtures.loader_seams import Seam, admission_cache, prepare


def assert_transformer_dtypes(model: torch.nn.Module) -> None:
    """float32 for the modules the class keeps in float32, bf16 for every other dense tensor."""
    for name, tensor in model.state_dict().items():
        if isinstance(tensor, GGMLTensor) or tensor.dtype is torch.int8 or name.endswith(".weight_scale"):
            continue
        assert tensor.dtype == (torch.float32 if keeps_float32(name) else torch.bfloat16), name


def test_gguf_keeps_block_linears_packed_and_float32_tensors_at_their_stored_precision(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    stored = write_gguf(path)
    model = load_transformer(path)
    state_dict = model.state_dict()

    for name in quantizable_weights():
        weight = state_dict[name]
        assert isinstance(weight, GGMLTensor) and weight._ggml_quantization_type is gguf.GGMLQuantizationType.Q8_0
        # To bf16 rounding: the GGML kernel and gguf-py's reference scale the codes in different precisions.
        torch.testing.assert_close(weight.get_dequantized_tensor().float(), stored[name], rtol=2**-7, atol=1e-6)
    assert_transformer_dtypes(model)
    # Exactly as stored: F32, and the float32 weight stored as Q8_0 decoded in float32 rather than through bf16.
    for name in ("time_embed_table", "visual_transformer_blocks.1.xattn_bias_table", QUANTIZED_FLOAT32_WEIGHT):
        torch.testing.assert_close(state_dict[name], stored[name], rtol=0, atol=0)
    table = "visual_transformer_blocks.0.visual_modulation_table"
    torch.testing.assert_close(state_dict[table], stored[table].to(torch.bfloat16), rtol=0, atol=0)
    # The RoPE frequencies are not in the file; they must be real, not meta.
    assert not any(buffer.is_meta for buffer in model.buffers())


def test_int8_convrot_installs_int8_linears_and_keeps_the_float32_tables(tmp_path: Path) -> None:
    path = tmp_path / "tiny.safetensors"
    written = write_int8(path)
    model = load_transformer(path)
    state_dict = model.state_dict()

    for name in quantizable_weights():
        layer = model.get_submodule(name.removesuffix(".weight"))
        assert isinstance(layer, Int8ConvrotLinear) and layer.convrot and layer.group_size == 64
        assert torch.equal(layer.weight, written[name])
        assert torch.equal(layer.weight_scale, written[name.replace(".weight", ".weight_scale")])
    assert_transformer_dtypes(model)
    for name in (
        "time_embed_table",
        "visual_transformer_blocks.1.xattn_bias_table",
        "out_layer.modulation.out_layer.bias",
    ):
        torch.testing.assert_close(state_dict[name], written[name], rtol=0, atol=0)
    assert not any(buffer.is_meta for buffer in model.buffers())


def test_int8_weight_without_a_marker_is_refused(tmp_path: Path) -> None:
    tensors = int8_state_dict()
    unmarked = sorted(quantizable_weights())[0].removesuffix(".weight")
    del tensors[f"{unmarked}.comfy_quant"]
    path = tmp_path / "unmarked.safetensors"
    write_int8(path, tensors)
    with pytest.raises(ValueError, match="no readable int8_tensorwise marker"):
        load_transformer(path)


UNROTATED = {"format": "int8_tensorwise", "convrot": False}


def test_a_marked_layer_in_a_float32_module_is_decoded_to_float32_like_the_dense_build(tmp_path: Path) -> None:
    """The published INT8 build leaves `out_layer.modulation.out_layer` dense, but a repack may quantize it. The
    install would widen it to bf16, which the dense build never rounds through; it is decoded to float32 instead,
    and its bias stays float32 too."""
    layer = "out_layer.modulation.out_layer"
    tensors = int8_state_dict()
    codes, scale = mark_layer(tensors, layer, UNROTATED)
    path = tmp_path / "quantized_out_layer.safetensors"
    write_int8(path, tensors)

    model = load_transformer(path)

    assert type(model.get_submodule(layer)) is torch.nn.Linear
    assert model.get_submodule(layer).weight.dtype is torch.float32
    torch.testing.assert_close(model.get_submodule(layer).weight, codes.float() * scale, rtol=1e-6, atol=0)
    torch.testing.assert_close(model.get_submodule(layer).bias, tensors[f"{layer}.bias"], rtol=0, atol=0)
    assert_transformer_dtypes(model)


@pytest.mark.parametrize(
    "layer", ["out_layer.modulation.out_layer", "visual_transformer_blocks.0.self_attention.to_query"]
)
def test_a_dense_weight_that_kept_its_marker_is_refused_not_scaled(tmp_path: Path, layer: str) -> None:
    """Loading it would multiply the dense weight by a scale it no longer needs, with no error."""
    tensors = int8_state_dict()
    tensors[f"{layer}.weight"] = tensors[f"{layer}.weight"].float()
    mark_layer(tensors, layer, UNROTATED, codes=False)
    path = tmp_path / "dense_marked.safetensors"
    write_int8(path, tensors)
    with pytest.raises(ValueError, match="not int8|expected int8 weight"):
        load_transformer(path)


def test_a_one_dimensional_marked_tensor_loads_as_dequantized_not_as_a_linear(tmp_path: Path) -> None:
    layer = "visual_transformer_blocks.0.self_attention.query_norm"
    tensors = int8_state_dict()
    codes, scale = mark_layer(tensors, layer, UNROTATED)
    path = tmp_path / "marked_norm.safetensors"
    write_int8(path, tensors)

    model = load_transformer(path)

    weight = model.get_submodule(layer).weight
    assert weight.dtype is torch.bfloat16
    torch.testing.assert_close(weight, (codes.float() * scale).to(torch.bfloat16), rtol=0, atol=0)


def test_the_install_is_told_the_int8_file_is_mapped(monkeypatch, tmp_path: Path) -> None:
    """Whether the reader maps the file is what the conversion's memory accounting hangs on; the admission of the
    mapping's commit cost itself is covered in `test_loader_makes_room_before_reading.py`."""
    path = tmp_path / "tiny.safetensors"
    write_int8(path)
    config = KandinskyImageSR_Checkpoint_Config.model_construct(path=str(path), name="tiny")
    run = prepare(
        Seam(
            loader=KandinskyImageSRCheckpointLoader, module=loader_module, entry="_load_model", casts_fp8_storage=False
        ),
        monkeypatch,
    )
    run.load(config, SubModelType.Transformer)
    assert run.reservation_kwargs[-1]["source_tensors_mapped"] is True


def _diffusers_loader() -> KandinskyImageSRDiffusersLoader:
    loader = object.__new__(KandinskyImageSRDiffusersLoader)
    loader._logger = MagicMock()
    loader._ram_cache = admission_cache()
    loader._torch_device = torch.device("cpu")
    loader._torch_dtype = torch.float32
    return loader


@pytest.mark.parametrize(
    "missing", ["time_embed_table", "visual_transformer_blocks.1.visual_modulation_table"], ids=["time", "block"]
)
def test_a_folder_that_lost_a_table_after_install_is_refused_not_loaded_with_zeros(
    tmp_path: Path, missing: str
) -> None:
    """diffusers only warns about a missing persistent buffer and leaves it at its initial zeros."""
    folder = write_pipeline(tmp_path)
    config = KandinskyImageSR_Diffusers_Config.model_construct(path=str(folder), name="tiny")
    loader = _diffusers_loader()

    assert isinstance(loader._load_model(config, SubModelType.Transformer), KandinskyImageSRBakedTransformer3DModel)

    rewrite_pipeline_weights(folder, lambda tensors: tensors.pop(missing))
    with pytest.raises(ValueError, match=f"no longer matches what was installed.*missing tensor.*{missing}"):
        loader._load_model(config, SubModelType.Transformer)


def test_a_sharded_folder_whose_shard_lost_a_table_the_index_still_lists_is_refused_on_a_cold_load(
    tmp_path: Path,
) -> None:
    """diffusers takes the missing keys from the index, so it reports none and loads the table as zeros."""
    folder = write_pipeline(tmp_path)
    weight_map = shard_pipeline(folder)
    config = ModelConfigFactory.from_model_on_disk(ModelOnDisk(folder), {"hash": "blake3:test"}).config
    assert isinstance(config, KandinskyImageSR_Diffusers_Config)
    loader = _diffusers_loader()
    assert isinstance(loader._load_model(config, SubModelType.Transformer), KandinskyImageSRBakedTransformer3DModel)

    shard = folder / "transformer" / weight_map["time_embed_table"]
    tensors = load_file(shard)
    del tensors["time_embed_table"]
    save_file(tensors, str(shard), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="no longer matches what was installed.*does not hold exactly"):
        loader._load_model(config, SubModelType.Transformer)


def test_a_refused_admission_stops_the_load_before_a_marked_float32_layer_is_decoded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The decoded float32 weight and its scratch are allocated by the decode, so the room is asked first."""
    layer = "out_layer.modulation.out_layer"
    tensors = int8_state_dict()
    mark_layer(tensors, layer, UNROTATED)
    path = tmp_path / "quantized_out_layer.safetensors"
    write_int8(path, tensors)
    requests: list = []

    def refuse(cache_bytes: int, **kwargs) -> None:
        requests.append((cache_bytes, kwargs.get("host_bytes_needed")))
        raise MemoryError("no room")

    decode = MagicMock()
    monkeypatch.setattr(loader_module, "dequantize_convrot_weight", decode)
    loader = object.__new__(KandinskyImageSRCheckpointLoader)
    loader._logger = MagicMock()
    loader._ram_cache = admission_cache(make_room=refuse)
    config = KandinskyImageSR_Checkpoint_Config.model_construct(path=str(path), name="tiny")

    with pytest.raises(MemoryError, match="no room"):
        loader._load_model(config, SubModelType.Transformer)

    decode.assert_not_called()
    rows, columns = tensors[f"{layer}.weight"].shape
    assert len(requests) == 1 and requests[0][0] == 0
    # Unrotated int8 with a float32 scale: the float32 codes and the scaled float32 result are live together.
    assert requests[0][1] == 2 * rows * columns * 4


def test_a_folder_that_lost_its_config_after_install_is_refused_with_the_loaders_message(tmp_path: Path) -> None:
    folder = write_pipeline(tmp_path)
    config = KandinskyImageSR_Diffusers_Config.model_construct(path=str(folder), name="tiny")
    loader = _diffusers_loader()
    assert isinstance(loader._load_model(config, SubModelType.Transformer), KandinskyImageSRBakedTransformer3DModel)

    (folder / "transformer" / "config.json").unlink()
    with pytest.raises(ValueError, match="no longer matches what was installed.*Reinstall or re-download"):
        loader._load_model(config, SubModelType.Transformer)


def test_an_int8_table_outside_the_modules_is_refused_on_a_cold_load_not_cast_unscaled(tmp_path: Path) -> None:
    """`time_embed_table` is a top-level buffer, absent from `named_modules()`; its codes would load as raw values."""
    tensors = int8_state_dict()
    tensors["time_embed_table"] = torch.randint(-127, 128, tensors["time_embed_table"].shape, dtype=torch.int8)
    path = tmp_path / "int8_table.safetensors"
    write_int8(path, tensors)
    with pytest.raises(ValueError, match="time_embed_table"):
        load_transformer(path)


def _gguf_loader_asking(requests: list, path: Path):
    def record(cache_bytes: int, **kwargs) -> None:
        requests.append((cache_bytes, kwargs.get("host_bytes_needed")))
        raise MemoryError("no room")

    loader = object.__new__(KandinskyImageSRGGUFLoader)
    loader._logger = MagicMock()
    loader._ram_cache = admission_cache(make_room=record)
    return loader, KandinskyImageSR_GGUF_Config.model_construct(path=str(path), name="tiny")


def test_a_refused_admission_stops_a_gguf_load_before_a_quantized_float32_weight_is_decoded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only the Q8_0 weight is decoded into a new allocation, so only it is asked for: its float32 result plus the
    decode kernels' temporaries, six times that result."""
    path = tmp_path / "tiny.gguf"
    stored = write_gguf(path)
    requests: list = []
    decode = MagicMock()
    monkeypatch.setattr(GGMLTensor, "get_dequantized_tensor", decode)
    loader, config = _gguf_loader_asking(requests, path)

    with pytest.raises(MemoryError, match="no room"):
        loader._load_model(config, SubModelType.Transformer)

    decode.assert_not_called()
    result = stored[QUANTIZED_FLOAT32_WEIGHT].nelement() * 4
    assert requests == [(0, result + 6 * result)]


def test_the_released_gguf_layout_asks_for_no_decode_room(tmp_path: Path) -> None:
    """The release keeps its float32 tensors as F32, which decode to float32 as views: nothing is allocated, so
    nothing is asked for before the unpack's own admission."""
    path = tmp_path / "release.gguf"
    write_gguf(path, quantize_float32=False)
    requests: list = []
    loader, config = _gguf_loader_asking(requests, path)

    with pytest.raises(MemoryError, match="no room"):
        loader._load_model(config, SubModelType.Transformer)

    # The one request is `unpack_ggml_at_load`'s, with a cache reservation; none is the decode's `(0, ...)`.
    assert requests and all(cache_bytes != 0 for cache_bytes, _ in requests)
