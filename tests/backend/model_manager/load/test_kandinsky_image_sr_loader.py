"""The Kandinsky ImageSR single-file loaders on tiny real GGUF, INT8 ConvRot and FP8 files in the builds' layouts."""

from pathlib import Path

import gguf
import pytest
import torch

from invokeai.backend.kandinsky_image_sr.checkpoint import keeps_float32
from invokeai.backend.model_manager.configs.kandinsky_image_sr import KandinskyImageSR_Checkpoint_Config
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from tests.backend.kandinsky_image_sr.checkpoint_fixtures import (
    BAKED_OUT_CONFIG,
    QUANTIZED_FLOAT32_WEIGHT,
    int8_state_dict,
    load_transformer,
    make_loader,
    quantizable_weights,
    write_gguf,
    write_int8,
    write_table_layout,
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


@pytest.fixture(params=[True, False], ids=["fp8-storage-supported", "fp8-storage-unsupported"])
def fp8_storage_supported(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> bool:
    """What the loader asks of the device before keeping fp8 weights: the probe `_decision` makes."""
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda device, logger=None: request.param)
    return request.param


def test_the_fp8_build_keeps_its_weights_in_fp8_where_the_device_supports_it_and_folds_them_otherwise(
    tmp_path: Path, fp8_storage_supported: bool
) -> None:
    path = tmp_path / "tiny.safetensors"
    written = write_table_layout(path)
    model = load_transformer(path)
    state_dict = model.state_dict()
    dim = BAKED_OUT_CONFIG["model_dim"]

    for name in quantizable_weights(BAKED_OUT_CONFIG):
        layer = model.get_submodule(name.removesuffix(".weight"))
        scale = written[name.replace(".weight", ".weight_scale")]
        if fp8_storage_supported:
            assert layer.weight.dtype is torch.float8_e4m3fn
            assert torch.equal(layer.weight.view(torch.uint8), written[name].view(torch.uint8))
            assert torch.equal(layer.weight_scale, scale)
        else:
            assert layer.weight.dtype is torch.bfloat16 and not hasattr(layer, "weight_scale")
            assert torch.equal(layer.weight, (written[name].float() * scale).to(torch.bfloat16))
    # The marker's instruction that these layers are not multiplied in fp8 reaches the layer.
    first = model.get_submodule(sorted(quantizable_weights(BAKED_OUT_CONFIG))[0].removesuffix(".weight"))
    assert getattr(first, "_fp8_full_precision_matmul", False) is fp8_storage_supported

    # Block tables: the self-attention and feed-forward thirds of the file's table, as bf16.
    table = written["visual_transformer_blocks.1.visual_modulation.table"]
    expected = torch.cat([table[:, : 3 * dim], table[:, 6 * dim :]], dim=1).to(torch.bfloat16)
    assert torch.equal(state_dict["visual_transformer_blocks.1.visual_modulation_table"], expected)
    # The tables the class keeps in float32 are as stored; every other dense tensor is bf16.
    for name in ("out_layer.modulation.table", "time_embed_table", "visual_transformer_blocks.0.xattn_bias_table"):
        assert torch.equal(state_dict[name], written[name])
    for name, tensor in state_dict.items():
        if tensor.dtype is not torch.float8_e4m3fn:
            assert tensor.dtype == (torch.float32 if keeps_float32(name) else torch.bfloat16), name
    assert not any(buffer.is_meta for buffer in model.buffers())


def test_the_fp8_builds_cache_key_says_whether_its_weights_are_kept_in_fp8(
    tmp_path: Path, fp8_storage_supported: bool
) -> None:
    path = tmp_path / "tiny.safetensors"
    write_table_layout(path)
    config = KandinskyImageSR_Checkpoint_Config.model_construct(path=str(path), name="tiny")
    variant = make_loader(path)._cache_key_variant(config, SubModelType.Transformer)
    assert variant == ("fp8-bfloat16" if fp8_storage_supported else "full-bfloat16")


def test_a_load_without_a_submodel_type_resolves_the_transformers_fp8_decision_and_cache_key(
    tmp_path: Path, fp8_storage_supported: bool
) -> None:
    # The loader is asked with `submodel_type=None` for a single file; the key must not differ from the transformer's.
    path = tmp_path / "tiny.safetensors"
    write_table_layout(path)
    config = KandinskyImageSR_Checkpoint_Config.model_construct(key="tiny-key", path=str(path), name="tiny")
    loader = make_loader(path)
    assert loader._get_cache_key(config, None) == loader._get_cache_key(config, SubModelType.Transformer)
    assert loader._get_cache_key(config, None).endswith("fp8-bfloat16" if fp8_storage_supported else "full-bfloat16")
