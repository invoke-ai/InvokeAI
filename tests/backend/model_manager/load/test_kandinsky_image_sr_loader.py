"""The Kandinsky ImageSR single-file loaders on tiny real GGUF and INT8 ConvRot files in the releases' layouts."""

from pathlib import Path

import gguf
import pytest
import torch

from invokeai.backend.kandinsky_image_sr.checkpoint import keeps_float32
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from tests.backend.kandinsky_image_sr.checkpoint_fixtures import (
    QUANTIZED_FLOAT32_WEIGHT,
    int8_state_dict,
    load_transformer,
    quantizable_weights,
    write_gguf,
    write_int8,
)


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
