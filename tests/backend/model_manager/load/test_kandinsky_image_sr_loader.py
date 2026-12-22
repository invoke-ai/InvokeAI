"""The Kandinsky ImageSR single-file loaders on tiny real GGUF and INT8 ConvRot files in the releases' layouts."""

from pathlib import Path
from unittest.mock import MagicMock

import gguf
import pytest
import torch

from invokeai.backend.kandinsky_image_sr.checkpoint import keeps_float32
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.model_manager.configs.kandinsky_image_sr import (
    KandinskyImageSR_Checkpoint_Config,
    KandinskyImageSR_Diffusers_Config,
)
from invokeai.backend.model_manager.load.model_loaders import kandinsky_image_sr as loader_module
from invokeai.backend.model_manager.load.model_loaders.kandinsky_image_sr import (
    KandinskyImageSRCheckpointLoader,
    KandinskyImageSRDiffusersLoader,
)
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


@pytest.mark.parametrize(
    "missing", ["time_embed_table", "visual_transformer_blocks.1.visual_modulation_table"], ids=["time", "block"]
)
def test_a_folder_that_lost_a_table_after_install_is_refused_not_loaded_with_zeros(
    tmp_path: Path, missing: str
) -> None:
    """diffusers only warns about a missing persistent buffer and leaves it at its initial zeros."""
    folder = write_pipeline(tmp_path)
    config = KandinskyImageSR_Diffusers_Config.model_construct(path=str(folder), name="tiny")
    loader = object.__new__(KandinskyImageSRDiffusersLoader)
    loader._logger = MagicMock()
    loader._ram_cache = admission_cache()
    loader._torch_device = torch.device("cpu")
    loader._torch_dtype = torch.float32

    assert isinstance(loader._load_model(config, SubModelType.Transformer), KandinskyImageSRBakedTransformer3DModel)

    rewrite_pipeline_weights(folder, lambda tensors: tensors.pop(missing))
    with pytest.raises(ValueError, match=f"missing_keys.*{missing}"):
        loader._load_model(config, SubModelType.Transformer)
