"""The Kandinsky ImageSR single-file loaders on tiny real GGUF, INT8 ConvRot and FP8 files in the builds' layouts."""

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

import gguf
import numpy as np
import pytest
import torch
from diffusers import AutoencoderKL
from gguf.quants import quantize
from safetensors.torch import load_file, save_file

from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.backend.kandinsky_image_sr.checkpoint import TRANSFORMER_CONFIG_KEY, keeps_float32
from invokeai.backend.kandinsky_image_sr.transformer import KandinskyImageSRBakedTransformer3DModel
from invokeai.backend.model_manager import model_on_disk
from invokeai.backend.model_manager.configs import kandinsky_image_sr as config_module
from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
from invokeai.backend.model_manager.configs.kandinsky_image_sr import (
    KandinskyImageSR_Checkpoint_Config,
    KandinskyImageSR_Diffusers_Config,
    KandinskyImageSR_GGUF_Config,
)
from invokeai.backend.model_manager.load import load_default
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
    BAKED_OUT_CONFIG,
    INT8_MARKER,
    QUANTIZED_FLOAT32_WEIGHT,
    TINY_CONFIG,
    embedded_config,
    int8_state_dict,
    load_transformer,
    make_loader,
    mark_layer,
    quantizable_weights,
    rewrite_pipeline_weights,
    shard_pipeline,
    table_layout_state_dict,
    tiny_state_dict,
    write_gguf,
    write_int8,
    write_pipeline,
    write_table_layout,
)
from tests.fixtures.loader_seams import Seam, admission_cache, prepare
from tests.fixtures.safetensors_files import record_reads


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
    del tensors[f"{unmarked}.comfy_quant"], tensors[f"{unmarked}.weight_scale"]
    path = tmp_path / "unmarked.safetensors"
    write_int8(path, tensors)
    with pytest.raises(ValueError, match="carry no readable marker"):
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


QUERY = "visual_transformer_blocks.0.self_attention.to_query"
# Marked in these tests, so that its sidecars are beside a float32 weight too.
OUT_LAYER = "out_layer.modulation.out_layer"
NOT_DENSE = [torch.int8, torch.int32, torch.int64, torch.bool, torch.float64, torch.uint8, torch.float8_e4m3fn]


def _refused_dense(key: str, dtype: torch.dtype) -> str:
    return f"{re.escape(repr(key))} is stored as {re.escape(str(dtype))}, not float16, bfloat16 or float32"


def assert_refused_at_install_and_on_a_cold_load(path: Path, config, load: Callable, damage: Callable, message: str):
    """`damage` rewrites the installed model at `path`; identification of the result and a cold load with `config`,
    saved from the sound one, must both refuse it with `message`."""
    damage()
    result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(path), {"hash": "blake3:test"}, allow_unknown=True)
    assert result.config is None
    assert len(result.invalid_matches) == 1
    assert re.search(message, str(result.invalid_matches[0])), result.invalid_matches[0]
    with pytest.raises(ValueError, match=f"no longer matches what was installed.*{message}"):
        load(config)


def _install(path: Path):
    config = ModelConfigFactory.from_model_on_disk(ModelOnDisk(path), {"hash": "blake3:test"}).config
    assert config is not None
    return config


def _single_file_loader(cls: type):
    loader = object.__new__(cls)
    loader._logger = MagicMock()
    loader._ram_cache = admission_cache()
    return lambda config: loader._load_model(config, SubModelType.Transformer)


def _zeros(tensors: dict[str, torch.Tensor], key: str, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros(tensors[key].shape, dtype=dtype)


def _retype(file: Path, key: str, dtype: torch.dtype) -> None:
    tensors = load_file(file)
    save_file({**tensors, key: _zeros(tensors, key, dtype)}, str(file), metadata={"format": "pt"})


# Every refused dtype on one key; the other keys with one dtype, as the rule is one membership test.
@pytest.mark.parametrize(
    ("key", "dtype"),
    [
        *[("time_embed_table", dtype) for dtype in NOT_DENSE],
        # INT8 on a `.weight`: a folder has no markers that could explain it.
        (f"{QUERY}.weight", torch.int8),
        (f"{QUERY}.bias", torch.int32),
        ("visual_transformer_blocks.0.self_attention.query_norm.weight", torch.int32),
        ("visual_transformer_blocks.1.visual_modulation_table", torch.int32),
        ("visual_transformer_blocks.1.xattn_bias_table", torch.int32),
        ("out_layer.modulation.out_layer.weight", torch.int32),
    ],
    ids=str,
)
def test_a_folder_tensor_in_another_dtype_is_refused_not_cast(tmp_path: Path, key: str, dtype: torch.dtype) -> None:
    """diffusers casts whatever a tensor holds to the model's dtype, so integer codes would load unscaled."""
    folder = write_pipeline(tmp_path)
    file = folder / "transformer" / "diffusion_pytorch_model.safetensors"
    loader = _diffusers_loader()
    assert_refused_at_install_and_on_a_cold_load(
        folder,
        _install(folder),
        lambda config: loader._load_model(config, SubModelType.Transformer),
        lambda: _retype(file, key, dtype),
        _refused_dense(key, dtype),
    )


@pytest.mark.parametrize("shard", ["part-1.safetensors", "part-2.safetensors"])
def test_a_tensor_of_either_shard_in_another_dtype_is_refused(tmp_path: Path, shard: str) -> None:
    folder = write_pipeline(tmp_path)
    weight_map = shard_pipeline(folder)
    key = next(key for key, held_by in sorted(weight_map.items()) if held_by == shard)
    loader = _diffusers_loader()
    assert_refused_at_install_and_on_a_cold_load(
        folder,
        _install(folder),
        lambda config: loader._load_model(config, SubModelType.Transformer),
        lambda: _retype(folder / "transformer" / shard, key, torch.int32),
        _refused_dense(key, torch.int32),
    )


VAE_FILE = "diffusion_pytorch_model.safetensors"


def _read_owned(file: Path) -> dict[str, torch.Tensor]:
    """The file's tensors as copies, so that the file can be rewritten (Windows refuses that while it is mapped)."""
    return {key: tensor.clone() for key, tensor in load_file(file).items()}


@pytest.mark.parametrize(
    ("key", "edit", "message"),
    [
        (
            "decoder.conv_in.weight",
            lambda tensors, key: tensors.pop(key),
            "does not hold the VAE.*1 missing.*decoder.conv_in.weight",
        ),
        (
            "encoder.conv_in.bias",
            lambda tensors, key: tensors.update({key: torch.zeros(3)}),
            r"'encoder.conv_in.bias' is \(3,\), the config describes \(32,\)",
        ),
        (
            "decoder.conv_in.weight",
            lambda tensors, key: tensors.update({key: _zeros(tensors, key, torch.int8)}),
            _refused_dense("decoder.conv_in.weight", torch.int8),
        ),
    ],
    ids=["missing tensor", "wrong shape", "int8"],
)
@pytest.mark.parametrize("sharded", [False, True], ids=["one file", "second shard"])
def test_a_vae_that_is_not_its_configs_state_dict_is_refused(
    tmp_path: Path, sharded: bool, key: str, edit: Callable, message: str
) -> None:
    """diffusers only warns about a missing tensor and leaves its parameter uninitialized."""
    folder = write_pipeline(tmp_path)
    vae = folder / "vae"
    index = vae / "diffusion_pytorch_model.safetensors.index.json"
    name = VAE_FILE
    if sharded:
        # The tensor to damage alone in the second shard, so that a check which ignores the index never sees it.
        name = "part-2.safetensors"
        weights = _read_owned(vae / VAE_FILE)
        (vae / VAE_FILE).unlink()
        save_file({k: v for k, v in weights.items() if k != key}, str(vae / "part-1.safetensors"))
        save_file({key: weights[key]}, str(vae / name))
        weight_map = {k: name if k == key else "part-1.safetensors" for k in weights}
        index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))

    def damage() -> None:
        tensors = _read_owned(vae / name)
        edit(tensors, key)
        save_file(tensors, str(vae / name), metadata={"format": "pt"})
        if sharded and key not in tensors:
            listed = json.loads(index.read_text())
            del listed["weight_map"][key]
            index.write_text(json.dumps(listed))

    loader = _diffusers_loader()
    assert_refused_at_install_and_on_a_cold_load(
        folder, _install(folder), lambda config: loader._load_model(config, SubModelType.VAE), damage, message
    )


def _add_tensors(folder: Path, added: Callable[[dict[str, torch.Tensor]], dict[str, torch.Tensor]]) -> None:
    vae = folder / "vae" / VAE_FILE
    weights = _read_owned(vae)
    save_file({**weights, **added(weights)}, str(vae), metadata={"format": "pt"})


def _edit_vae_config(folder: Path, changes: dict) -> None:
    config = folder / "vae" / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), **changes}))


def _rebuild_vae(folder: Path, changes: dict) -> None:
    """Save the VAE anew from its edited config, so that its weights are that config's."""
    config = json.loads((folder / "vae" / "config.json").read_text())
    AutoencoderKL.from_config({**config, **changes}).save_pretrained(folder / "vae", safe_serialization=True)


def _decode_to_one_channel(folder: Path) -> None:
    weights = _read_owned(folder / "vae" / VAE_FILE)
    for key in ("decoder.conv_out.weight", "decoder.conv_out.bias"):
        weights[key] = weights[key][:1].clone()
    save_file(weights, str(folder / "vae" / VAE_FILE), metadata={"format": "pt"})
    _edit_vae_config(folder, {"out_channels": 1})


UNEXPECTED = "does not hold the VAE.*0 missing.*unexpected"
NOT_FLUX_LATENTS = "not the FLUX.1 VAE's latent space"
LEGACY_QUERY = "decoder.mid_block.attentions.0.query.weight"


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (
            lambda folder: _add_tensors(folder, lambda _: {"quant_conv.weight": torch.zeros(2)}),
            "1 unexpected.*quant_conv",
        ),
        # Both names of one weight: diffusers' rename would load the legacy one over the other, unreported.
        (
            lambda folder: _add_tensors(
                folder, lambda held: {LEGACY_QUERY: held["decoder.mid_block.attentions.0.to_q.weight"] + 1}
            ),
            f"1 unexpected.*{LEGACY_QUERY}",
        ),
        # A config describing less than the weights hold, which diffusers would load in part.
        (lambda folder: _edit_vae_config(folder, {"layers_per_block": 1}), UNEXPECTED),
        (lambda folder: _edit_vae_config(folder, {"_use_default_values": ["layers_per_block"]}), UNEXPECTED),
        (lambda folder: _edit_vae_config(folder, {"mid_block_add_attention": False}), UNEXPECTED),
        # Fields no tensor's shape depends on.
        (lambda folder: _edit_vae_config(folder, {"norm_num_groups": 16}), "norm_num_groups 16, the FLUX.1 VAE has 32"),
        (lambda folder: _edit_vae_config(folder, {"act_fn": "relu"}), "act_fn 'relu', the FLUX.1 VAE has 'silu'"),
        (lambda folder: _edit_vae_config(folder, {"norm_num_groups": 32.0}), "norm_num_groups 32.0, the FLUX.1"),
        # Blocks that hold the same tensors.
        (
            lambda folder: _edit_vae_config(folder, {"down_block_types": ["DownBlock2D"] + ["DownEncoderBlock2D"] * 3}),
            "its vae config has down_block_types",
        ),
        (
            lambda folder: _edit_vae_config(folder, {"up_block_types": ["UpDecoderBlock2D"] * 3 + ["UpBlock2D"]}),
            "its vae config has up_block_types",
        ),
        (
            lambda folder: _edit_vae_config(folder, {"quantization_config": {"quant_method": "torchao"}}),
            "the VAE is quantized",
        ),
        # Weights and config agree, in a VAE the upscale node cannot use.
        (
            lambda folder: _edit_vae_config(folder, {"scaling_factor": 1.5305}),
            f"scaling_factor 1.5305 and shift_factor 0.1159, {NOT_FLUX_LATENTS}",
        ),
        (
            lambda folder: _edit_vae_config(folder, {"shift_factor": None}),
            f"scaling_factor 0.3611 and shift_factor None, {NOT_FLUX_LATENTS}",
        ),
        # diffusers builds a listed field from its default, whatever the file says.
        (
            lambda folder: _edit_vae_config(folder, {"_use_default_values": ["scaling_factor"]}),
            "scaling_factor 0.18215",
        ),
        (lambda folder: _rebuild_vae(folder, {"latent_channels": 4}), f"latent_channels 4, .*{NOT_FLUX_LATENTS}"),
        (_decode_to_one_channel, "in_channels 3 and out_channels 1, an RGB VAE has 3 and 3"),
        (lambda folder: _rebuild_vae(folder, {"in_channels": 1}), "in_channels 1 and out_channels 3, an RGB"),
        # Four blocks each way, but diffusers downsamples in all of them when there is a fifth width: 16x.
        (
            lambda folder: _rebuild_vae(folder, {"block_out_channels": [32] * 5}),
            "encodes a 1024px tile to a 64x64 latent and decodes a 128x128 latent to 2048x2048px",
        ),
        # The mid block takes the fifth width, which no down block produces.
        (
            lambda folder: _rebuild_vae(folder, {"block_out_channels": [32] * 4 + [64]}),
            "does not run on a 1024px tile",
        ),
    ],
    ids=[
        "extra tensor",
        "both attention names",
        "fewer layers",
        "layers left to the default",
        "no attention",
        "norm groups",
        "activation",
        "float norm groups",
        "down block type",
        "up block type",
        "quantized",
        "scaling factor",
        "no shift",
        "scaling factor left to the default",
        "latent channels",
        "one output channel",
        "one input channel",
        "16x",
        "widths that do not chain",
    ],
)
def test_a_vae_that_would_load_as_another_model_is_refused(tmp_path: Path, damage: Callable, message: str) -> None:
    folder = write_pipeline(tmp_path)
    loader = _diffusers_loader()
    assert_refused_at_install_and_on_a_cold_load(
        folder,
        _install(folder),
        lambda config: loader._load_model(config, SubModelType.VAE),
        lambda: damage(folder),
        message,
    )


def test_a_vae_naming_its_blocks_by_diffusers_aliases_loads(tmp_path: Path) -> None:
    folder = write_pipeline(tmp_path)
    _edit_vae_config(folder, {"down_block_types": ["UNetResDownEncoderBlock2D"] * 4})

    assert isinstance(_diffusers_loader()._load_model(_install(folder), SubModelType.VAE), AutoencoderKL)


def _file_instead_of_the_vae_folder(vae: Path) -> None:
    shutil.rmtree(vae)
    vae.write_bytes(b"")


def _emptied(vae: Path) -> None:
    shutil.rmtree(vae)
    vae.mkdir()


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (shutil.rmtree, "the folder is incomplete: it has no vae folder"),
        (_file_instead_of_the_vae_folder, "the folder is incomplete: it has no vae folder"),
        (_emptied, "there is no vae/config.json"),
    ],
    ids=["missing", "a file", "empty"],
)
def test_a_folder_without_its_vae_is_refused_as_incomplete(tmp_path: Path, damage: Callable, message: str) -> None:
    folder = write_pipeline(tmp_path)
    damage(folder / "vae")

    result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(folder), {"hash": "blake3:test"}, allow_unknown=True)

    assert result.config is None
    assert [message in str(e) for e in result.invalid_matches] == [True]


def test_a_record_installed_without_a_vae_still_loads_its_transformer_and_names_what_to_connect(
    tmp_path: Path,
) -> None:
    """Such folders installed before they were refused."""
    folder = write_pipeline(tmp_path)
    shutil.rmtree(folder / "vae")
    config = KandinskyImageSR_Diffusers_Config.model_construct(key="older", path=str(folder), name="tiny")

    assert isinstance(
        _diffusers_loader()._load_model(config, SubModelType.Transformer), KandinskyImageSRBakedTransformer3DModel
    )
    loader = KandinskyImageSRDiffusersLoader(InvokeAIAppConfig(), MagicMock(), admission_cache())
    with pytest.raises(ValueError, match="has no vae folder. Connect a FLUX.1 VAE"):
        loader.load_model(config, SubModelType.VAE)


def test_a_vae_folder_with_only_pickled_weights_is_refused(tmp_path: Path) -> None:
    """A pickle has no header to check."""
    folder = write_pipeline(tmp_path)
    vae = folder / "vae"
    torch.save(load_file(vae / VAE_FILE), vae / "diffusion_pytorch_model.bin")
    (vae / VAE_FILE).unlink()

    result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(folder), {"hash": "blake3:test"}, allow_unknown=True)

    assert result.config is None
    assert [f"the vae folder has no {VAE_FILE}" in str(e) for e in result.invalid_matches] == [True]


@pytest.mark.parametrize(
    ("key", "dtype"),
    [
        *[("time_embed_table", dtype) for dtype in NOT_DENSE],
        (f"{QUERY}.bias", torch.int32),
        ("visual_transformer_blocks.0.self_attention.query_norm.weight", torch.int32),
        ("visual_transformer_blocks.1.visual_modulation_table", torch.int32),
        ("visual_transformer_blocks.1.xattn_bias_table", torch.int32),
        ("out_layer.modulation.out_layer.bias", torch.int32),
        # An unmarked int8 `.weight` is explained by the marker check, in its own words.
        ("out_layer.out_layer.weight", torch.int8),
        (f"{QUERY}.weight_scale", torch.int32),
        (f"{OUT_LAYER}.weight_scale", torch.int32),
    ],
    ids=str,
)
def test_an_int8_file_tensor_in_another_dtype_is_refused_not_cast(tmp_path: Path, key: str, dtype: torch.dtype) -> None:
    """The loader casts every dense tensor and scale, so integer codes would load unscaled."""
    tensors = int8_state_dict()
    mark_layer(tensors, OUT_LAYER, UNROTATED)
    path = tmp_path / "tiny.safetensors"
    write_int8(path, tensors)
    unmarked_int8 = dtype is torch.int8 and key.endswith(".weight")
    assert_refused_at_install_and_on_a_cold_load(
        path,
        _install(path),
        _single_file_loader(KandinskyImageSRCheckpointLoader),
        lambda: write_int8(path, {**tensors, key: _zeros(tensors, key, dtype)}),
        f"carry no readable marker.*{re.escape(key)}" if unmarked_int8 else _refused_dense(key, dtype),
    )


@pytest.mark.parametrize(
    ("layer", "dtype"),
    [
        *[(QUERY, d) for d in [torch.int32, torch.int64, torch.bool, torch.float32, torch.float64, torch.uint8]],
        (OUT_LAYER, torch.float32),
    ],
    ids=str,
)
def test_int8_codes_in_another_dtype_are_refused(tmp_path: Path, layer: str, dtype: torch.dtype) -> None:
    tensors = int8_state_dict()
    mark_layer(tensors, OUT_LAYER, UNROTATED)
    path = tmp_path / "tiny.safetensors"
    write_int8(path, tensors)
    key = f"{layer}.weight"
    assert_refused_at_install_and_on_a_cold_load(
        path,
        _install(path),
        _single_file_loader(KandinskyImageSRCheckpointLoader),
        lambda: write_int8(path, {**tensors, key: _zeros(tensors, key, dtype)}),
        f"{re.escape(repr(key))} has a quantization marker but is {re.escape(str(dtype))}, not int8",
    )


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32], ids=str)
def test_a_marker_in_another_dtype_is_refused(tmp_path: Path, dtype: torch.dtype) -> None:
    tensors = int8_state_dict()
    path = tmp_path / "tiny.safetensors"
    write_int8(path, tensors)
    key = f"{QUERY}.comfy_quant"
    assert_refused_at_install_and_on_a_cold_load(
        path,
        _install(path),
        _single_file_loader(KandinskyImageSRCheckpointLoader),
        lambda: write_int8(path, {**tensors, key: tensors[key].to(dtype)}),
        f"the marker {re.escape(repr(key))} is stored as {re.escape(str(dtype))}, not uint8",
    )


def test_a_marker_without_its_weight_is_refused(tmp_path: Path) -> None:
    """Its scale and marker would otherwise be left over for the strict load to fail on."""
    tensors = int8_state_dict()
    path = tmp_path / "tiny.safetensors"
    write_int8(path, tensors)
    marker = {"format": "float8_e4m3fn"}
    orphan = {
        "foo.comfy_quant": torch.tensor(list(json.dumps(marker).encode()), dtype=torch.uint8),
        "foo.weight_scale": torch.ones(1),
    }
    assert_refused_at_install_and_on_a_cold_load(
        path,
        _install(path),
        _single_file_loader(KandinskyImageSRCheckpointLoader),
        lambda: write_int8(path, {**tensors, **orphan}),
        "a marked layer lacks its 'foo.weight'",
    )


def test_an_int8_layout_that_changed_after_install_is_refused_on_a_cold_load(tmp_path: Path) -> None:
    """The cold load applies identification's whole rule, not only its dtypes."""
    tensors = int8_state_dict()
    path = tmp_path / "tiny.safetensors"
    write_int8(path, tensors)
    assert_refused_at_install_and_on_a_cold_load(
        path,
        _install(path),
        _single_file_loader(KandinskyImageSRCheckpointLoader),
        lambda: write_int8(path, {**tensors, f"{QUERY}.weight_scale": torch.ones(2, 2)}),
        r"has a \(2, 2\) scale for a \(64, 64\) weight",
    )


def _header_hint(layer: str, hint: object, config: dict = TINY_CONFIG) -> dict[str, str]:
    """An INT8 file's metadata whose `_quantization_metadata` entry for `layer` carries `hint`."""
    entry = {"format": "int8_tensorwise", "full_precision_matrix_mult": hint}
    return {
        TRANSFORMER_CONFIG_KEY: embedded_config(config),
        "_quantization_metadata": json.dumps({"format_version": "1.0", "layers": {layer: entry}}),
    }


@pytest.mark.parametrize("hint", ["true", None], ids=["string", "null"])
@pytest.mark.parametrize("location", ["marker", "header"])
def test_a_malformed_full_precision_hint_is_refused_before_any_weight_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str, hint: object
) -> None:
    tensors = int8_state_dict()
    path = tmp_path / "tiny.safetensors"
    write_int8(path, tensors)
    config = _install(path)
    if location == "marker":
        mark_layer(tensors, QUERY, {**INT8_MARKER, "full_precision_matrix_mult": hint})
        write_int8(path, tensors)
    else:
        write_int8(path, tensors, metadata=_header_hint(QUERY, hint))
    message = f"Layer '{re.escape(QUERY)}': full_precision_matrix_mult must be a boolean"
    reads = record_reads(monkeypatch)

    with pytest.raises(ValueError, match=message) as refused:
        _single_file_loader(KandinskyImageSRCheckpointLoader)(config)

    assert reads.events == []
    assert "no longer matches what was installed" in str(refused.value)
    result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(path), {"hash": "blake3:test"}, allow_unknown=True)
    assert result.config is None
    assert [bool(re.search(message, str(e))) for e in result.invalid_matches] == [True]


def _layers_kept_off_native_int8(tmp_path: Path, marker: bool, header_layer: str, header: bool) -> list[str]:
    """The int8 layers of a loaded file that native INT8 compute must leave alone, with `QUERY`'s marker hinted as
    `marker` and the header's entry for `header_layer` as `header`."""
    # Wide enough for the released rotation groups of 256, the only ones the int8 kernels cover.
    config = {**TINY_CONFIG, "model_dim": 256, "ff_dim": 256}
    released = {**INT8_MARKER, "convrot_groupsize": 256}
    tensors = int8_state_dict(config, released)
    mark_layer(tensors, QUERY, {**released, "full_precision_matrix_mult": marker})
    path = tmp_path / "hinted.safetensors"
    write_int8(path, tensors, metadata=_header_hint(header_layer, header, config))

    model = load_transformer(path)

    int8 = {name: module for name, module in model.named_modules() if isinstance(module, Int8ConvrotLinear)}
    assert len(int8) == len(quantizable_weights(config))
    return [name for name, module in int8.items() if not module.int8_matmul_eligible]


@pytest.mark.parametrize("header", [False, True], ids=["header false", "header true"])
@pytest.mark.parametrize("marker", [False, True], ids=["marker false", "marker true"])
def test_a_full_precision_hint_in_the_marker_or_the_header_keeps_a_layer_off_native_int8(
    tmp_path: Path, marker: bool, header: bool
) -> None:
    assert _layers_kept_off_native_int8(tmp_path, marker, QUERY, header) == ([QUERY] if marker or header else [])


@pytest.mark.parametrize("prefix", ["model.diffusion_model.", "diffusion_model."])
def test_a_header_hint_counts_under_a_checkpoint_prefix_the_tensors_do_not_carry(tmp_path: Path, prefix: str) -> None:
    assert _layers_kept_off_native_int8(tmp_path, False, f"{prefix}{QUERY}", True) == [QUERY]


@pytest.mark.parametrize(
    "write", [write_int8, write_table_layout, write_pipeline], ids=["int8 file", "fp8 file", "diffusers folder"]
)
def test_identification_opens_nothing_through_safetensors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write: Callable
) -> None:
    """Opening a file through safetensors maps all of it, which fails where address space is short."""
    path = tmp_path if write is write_pipeline else tmp_path / "tiny.safetensors"
    write(path)
    # The modules that read the file while it is identified, and safetensors' own loader.
    reads = record_reads(
        monkeypatch,
        config_module.__name__,
        model_on_disk.__name__,
        "invokeai.backend.quantization.int8_convrot",
        "invokeai.backend.quantization.fp8_scaled",
        "safetensors.torch",
    )

    config = _install(path)

    assert isinstance(config, (KandinskyImageSR_Checkpoint_Config, KandinskyImageSR_Diffusers_Config))
    assert reads.events == []


def _denied(*_args, **_kwargs):
    raise PermissionError("access denied")


def _deny_first(real: Callable) -> Callable:
    calls = []

    def read(*args, **kwargs):
        calls.append(args)
        return _denied() if len(calls) == 1 else real(*args, **kwargs)

    return read


@pytest.mark.parametrize("reader", ["header", "metadata", "metadata, once", "markers"])
def test_a_file_that_cannot_be_read_is_not_reported_as_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    """The reinstall advice would cost a download of several gigabytes for a passing error."""
    path = tmp_path / "tiny.safetensors"
    write_int8(path)
    config = _install(path)

    if reader == "header":
        monkeypatch.setattr(model_on_disk, "read_safetensors_header", _denied)
    elif reader == "markers":
        monkeypatch.setattr(ModelOnDisk, "comfy_quant_markers", _denied)
    else:
        # The load reads the file's metadata once. "once" lets a second read succeed, so a retry cannot hide the error.
        read = _denied if reader == "metadata" else _deny_first(ModelOnDisk.header_metadata)
        monkeypatch.setattr(ModelOnDisk, "header_metadata", read)

    with pytest.raises(PermissionError, match="access denied"):
        _single_file_loader(KandinskyImageSRCheckpointLoader)(config)
    if reader != "metadata, once":  # whose one failure the load has used up
        # At identification the error is the reason, rather than an unknown model registered without one.
        result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(path), {"hash": "blake3:test"}, allow_unknown=True)
        assert result.config is None
        assert ["access denied" in str(e) for e in result.invalid_matches] == [True]


def test_the_int8_markers_are_read_once_so_a_later_read_cannot_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dtype check takes markers it cannot read for missing ones, and would advise reinstalling a sound file."""
    path = tmp_path / "tiny.safetensors"
    write_int8(path)
    config = _install(path)
    real = ModelOnDisk.comfy_quant_markers
    reads: list[ModelOnDisk] = []

    def read_once(mod: ModelOnDisk, *args, **kwargs):
        # A `ModelOnDisk` is made per load and per identification.
        if mod in reads:
            return _denied()
        reads.append(mod)
        return real(mod, *args, **kwargs)

    monkeypatch.setattr(ModelOnDisk, "comfy_quant_markers", read_once)

    assert_transformer_dtypes(_single_file_loader(KandinskyImageSRCheckpointLoader)(config))
    assert _install(path).format == config.format
    assert len(reads) == 2


def test_a_gguf_that_cannot_be_read_is_not_reported_as_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf(path)
    config = _install(path)
    monkeypatch.setattr(gguf, "GGUFReader", _denied)

    with pytest.raises(PermissionError, match="access denied"):
        _single_file_loader(KandinskyImageSRGGUFLoader)(config)


def test_a_truncated_gguf_is_refused_with_the_reinstall_advice(tmp_path: Path) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf(path)
    config = _install(path)
    path.write_bytes(path.read_bytes()[:32])  # gguf-py fails here with an IndexError

    with pytest.raises(ValueError, match="no longer matches.*Reinstall"):
        _single_file_loader(KandinskyImageSRGGUFLoader)(config)


@pytest.mark.parametrize(
    ("submodel", "reader"),
    [
        (SubModelType.Transformer, "header"),
        (SubModelType.Transformer, "config"),
        (SubModelType.VAE, "header"),
        (SubModelType.VAE, "config"),
    ],
    ids=["transformer weights", "transformer config", "vae weights", "vae config"],
)
def test_a_folder_that_cannot_be_read_is_not_reported_as_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, submodel: SubModelType, reader: str
) -> None:
    """Identification gives the error as its reason, rather than registering an unknown model."""
    folder = write_pipeline(tmp_path)
    config = _install(folder)
    component = "transformer" if submodel is SubModelType.Transformer else "vae"
    if reader == "header":
        real = model_on_disk.read_safetensors_header

        def read(path: Path, *args, **kwargs):
            return _denied() if path.parent.name == component else real(path, *args, **kwargs)

        monkeypatch.setattr(model_on_disk, "read_safetensors_header", read)
    else:
        real_text = Path.read_text

        def read_text(path: Path, *args, **kwargs):
            return _denied() if path == folder / component / "config.json" else real_text(path, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", read_text)

    with pytest.raises(PermissionError, match="access denied"):
        _diffusers_loader()._load_model(config, submodel)
    result = ModelConfigFactory.from_model_on_disk(ModelOnDisk(folder), {"hash": "blake3:test"}, allow_unknown=True)
    assert result.config is None
    assert ["access denied" in str(e) for e in result.invalid_matches] == [True]


def test_a_truncated_file_is_refused_with_the_reinstall_advice(tmp_path: Path) -> None:
    """A broken download keeps its header whole."""
    path = tmp_path / "tiny.safetensors"
    write_int8(path)
    config = _install(path)
    path.write_bytes(path.read_bytes()[:-100])

    with pytest.raises(
        ValueError, match="no longer matches.*tiny.safetensors is not a complete safetensors.*Reinstall"
    ):
        _single_file_loader(KandinskyImageSRCheckpointLoader)(config)


@pytest.mark.parametrize("metadata", [{"format": "pt"}, None], ids=["other metadata", "no metadata"])
def test_a_file_that_lost_its_config_after_install_is_refused_with_the_reinstall_advice(
    tmp_path: Path, metadata: dict[str, str] | None
) -> None:
    path = tmp_path / "tiny.safetensors"
    tensors = write_int8(path)
    config = _install(path)
    save_file(tensors, str(path), metadata=metadata)

    with pytest.raises(ValueError, match="no longer matches.*the file carries no .* entry.*Reinstall"):
        _single_file_loader(KandinskyImageSRCheckpointLoader)(config)


GGML = gguf.GGMLQuantizationType


@pytest.mark.parametrize(
    ("key", "qtype", "array"),
    [
        ("time_embed_table", GGML.I8, np.int8),
        ("time_embed_table", GGML.I16, np.int16),
        ("time_embed_table", GGML.I32, np.int32),
        ("time_embed_table", GGML.I64, np.int64),
        ("time_embed_table", GGML.F64, np.float64),
        (f"{QUERY}.weight", GGML.I8, np.int8),
        (f"{QUERY}.bias", GGML.I32, np.int32),
        ("visual_transformer_blocks.1.visual_modulation_table", GGML.I32, np.int32),
    ],
    ids=lambda value: getattr(value, "name", None),
)
def test_a_gguf_tensor_in_an_unquantized_integer_or_float64_type_is_refused(
    tmp_path: Path, key: str, qtype: gguf.GGMLQuantizationType, array: type
) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf(path)
    assert_refused_at_install_and_on_a_cold_load(
        path,
        _install(path),
        _single_file_loader(KandinskyImageSRGGUFLoader),
        lambda: write_gguf(path, replace={key: (np.zeros(tiny_state_dict()[key].shape, dtype=array), qtype)}),
        f"{re.escape(repr(key))} is stored as {qtype.name}, not F32, F16, BF16 or a block quantization",
    )


# Wide enough for the longest GGML block, 256 elements, in the float32 modulation and in a block Linear.
WIDE_CONFIG = {**TINY_CONFIG, "model_dim": 256, "ff_dim": 256, "time_dim": 256}
MODULATION = "out_layer.modulation.out_layer.weight"


def _write_zero_blocks(path: Path, key: str, qtype: gguf.GGMLQuantizationType) -> tuple[int, ...]:
    """A wide GGUF with `key` stored as all-zero blocks of `qtype`; returns the tensor's shape."""
    shape = tuple(tiny_state_dict(WIDE_CONFIG)[key].shape)
    block_elements, block_bytes = gguf.GGML_QUANT_SIZES[qtype]
    blocks = np.zeros((*shape[:-1], shape[-1] // block_elements * block_bytes), dtype=np.uint8)
    write_gguf(path, WIDE_CONFIG, replace={key: (blocks, qtype)})
    return shape


@pytest.mark.parametrize("key", [MODULATION, f"{QUERY}.weight"], ids=["decoded at load", "kept packed"])
@pytest.mark.parametrize("qtype", [GGML.Q8_1, GGML.Q8_K, GGML.Q1_0], ids=lambda qtype: qtype.name)
def test_a_gguf_block_quantization_without_a_decoder_is_refused(
    tmp_path: Path, key: str, qtype: gguf.GGMLQuantizationType
) -> None:
    path = tmp_path / "tiny.gguf"
    write_gguf(path, WIDE_CONFIG)
    assert_refused_at_install_and_on_a_cold_load(
        path,
        _install(path),
        _single_file_loader(KandinskyImageSRGGUFLoader),
        lambda: _write_zero_blocks(path, key, qtype),
        f"{re.escape(repr(key))} is stored as {qtype.name}, not .* a block quantization that can be decoded",
    )


@pytest.mark.parametrize("key", [MODULATION, f"{QUERY}.weight"], ids=["decoded at load", "kept packed"])
# Q8_0 has a native decoder; IQ4_NL has only the `gguf` package's.
@pytest.mark.parametrize("qtype", [GGML.Q8_0, GGML.IQ4_NL], ids=lambda qtype: qtype.name)
def test_a_gguf_block_quantization_with_a_decoder_loads(
    tmp_path: Path, key: str, qtype: gguf.GGMLQuantizationType
) -> None:
    path = tmp_path / "tiny.gguf"
    shape = _write_zero_blocks(path, key, qtype)

    model = _single_file_loader(KandinskyImageSRGGUFLoader)(_install(path))

    weight = model.get_submodule(key.removesuffix(".weight")).weight
    if isinstance(weight, GGMLTensor):
        weight = weight.get_dequantized_tensor()
    assert torch.equal(weight.float(), torch.zeros(shape))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32], ids=str)
def test_every_floating_width_the_dense_tensors_and_scales_may_have_loads(tmp_path: Path, dtype: torch.dtype) -> None:
    tensors = {
        key: tensor.to(dtype) if tensor.is_floating_point() else tensor for key, tensor in int8_state_dict().items()
    }
    path = tmp_path / "tiny.safetensors"
    write_int8(path, tensors)
    assert_transformer_dtypes(_single_file_loader(KandinskyImageSRCheckpointLoader)(_install(path)))

    qtype = {torch.float16: GGML.F16, torch.bfloat16: GGML.BF16, torch.float32: GGML.F32}[dtype]
    gguf_path = tmp_path / "tiny.gguf"
    write_gguf(
        gguf_path,
        replace={key: (quantize(value.numpy(), qtype), qtype) for key, value in tiny_state_dict().items()},
    )
    assert_transformer_dtypes(_single_file_loader(KandinskyImageSRGGUFLoader)(_install(gguf_path)))

    folder = write_pipeline(tmp_path / "folder")
    rewrite_pipeline_weights(folder, lambda held: held.update({key: value.to(dtype) for key, value in held.items()}))
    model = _diffusers_loader()._load_model(_install(folder), SubModelType.Transformer)
    assert isinstance(model, KandinskyImageSRBakedTransformer3DModel)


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


# The first block's query projection, a layer the FP8 build stores in float8.
FP8_WEIGHT, FP8_SCALE, FP8_MARKER_KEY = f"{QUERY}.weight", f"{QUERY}.weight_scale", f"{QUERY}.comfy_quant"
FP8_BLOCK_TABLE = "visual_transformer_blocks.1.visual_modulation"


def _with(key: str, dtype: torch.dtype) -> Callable:
    return lambda tensors: {**tensors, key: _zeros(tensors, key, dtype)}


def _without(*keys: str) -> Callable:
    return lambda tensors: {key: value for key, value in tensors.items() if key not in keys}


def _marker(blob: bytes) -> Callable:
    return lambda tensors: {**tensors, FP8_MARKER_KEY: torch.tensor(list(blob), dtype=torch.uint8)}


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        # A dense tensor the class keeps in float32, in the FP8 codes' own dtype.
        (_with("time_embed_table", torch.float8_e4m3fn), _refused_dense("time_embed_table", torch.float8_e4m3fn)),
        # A block table, which the file holds under its own name.
        (_with(f"{FP8_BLOCK_TABLE}.table", torch.int32), _refused_dense(f"{FP8_BLOCK_TABLE}_table", torch.int32)),
        # int8 on an unmarked `.weight`: no int8 marker check explains it in this layout.
        (_with("out_layer.out_layer.weight", torch.int8), _refused_dense("out_layer.out_layer.weight", torch.int8)),
        (_without(FP8_MARKER_KEY, FP8_SCALE), _refused_dense(FP8_WEIGHT, torch.float8_e4m3fn)),
        # float8 too, but not the codes the loader keeps.
        (
            _with(FP8_WEIGHT, torch.float8_e5m2),
            "has a quantization marker but is torch.float8_e5m2, not float8_e4m3fn",
        ),
        (_with(FP8_SCALE, torch.int32), _refused_dense(FP8_SCALE, torch.int32)),
        (_with(FP8_MARKER_KEY, torch.int8), f"the marker '{FP8_MARKER_KEY}' is stored as torch.int8, not uint8"),
        (_without(FP8_WEIGHT), f"1 missing.*{FP8_WEIGHT}"),
        (
            lambda tensors: {
                **tensors,
                "foo.comfy_quant": tensors[FP8_MARKER_KEY].clone(),
                "foo.weight_scale": torch.ones(()),
            },
            "a marked layer lacks its 'foo.weight'",
        ),
        # The cold load ends the sentence once.
        (lambda tensors: {**tensors, FP8_SCALE: torch.ones(3)}, r"weight_scale has 3 entries.*malformed(?!\.\.)"),
        # Markers the loader would take no full-precision hint from, or that name another scheme.
        (_marker(b'{"format": "float8_e4m3fn", '), "its quantization marker cannot be read"),
        (_marker(b'{"format": "int8_tensorwise"}'), "declares 'int8_tensorwise', not 'float8_e4m3fn'"),
    ],
    ids=[
        "float32 table in fp8",
        "block table",
        "unmarked int8 weight",
        "unmarked fp8 weight",
        "codes",
        "scale",
        "marker",
        "marked weight gone",
        "marker without a weight",
        "scale that does not fit",
        "unreadable marker",
        "marker of another format",
    ],
)
def test_an_fp8_file_that_would_load_wrong_is_refused_at_install_and_on_a_cold_load(
    tmp_path: Path, damage: Callable, message: str
) -> None:
    tensors = table_layout_state_dict()
    path = tmp_path / "tiny.safetensors"
    write_table_layout(path, tensors)
    assert_refused_at_install_and_on_a_cold_load(
        path,
        _install(path),
        _single_file_loader(KandinskyImageSRCheckpointLoader),
        lambda: write_table_layout(path, damage(tensors)),
        message,
    )


def test_the_sound_fp8_file_loads_with_its_installed_config(tmp_path: Path) -> None:
    path = tmp_path / "tiny.safetensors"
    write_table_layout(path)

    model = make_loader(path)._load_model(_install(path), SubModelType.Transformer)

    assert isinstance(model, KandinskyImageSRBakedTransformer3DModel)


def test_an_fp8_marker_without_the_full_precision_hint_loads(tmp_path: Path) -> None:
    """The producer's own statement that the layer may be multiplied in fp8."""
    tensors = _marker(b'{"format": "float8_e4m3fn"}')(table_layout_state_dict())
    path = tmp_path / "tiny.safetensors"
    write_table_layout(path, tensors)

    model = make_loader(path)._load_model(_install(path), SubModelType.Transformer)

    assert isinstance(model, KandinskyImageSRBakedTransformer3DModel)


def test_a_file_cut_after_its_metadata_was_read_is_refused(tmp_path: Path) -> None:
    """Identification asks for the metadata before the rule runs; the rule must not answer from that cached read."""
    path = tmp_path / "tiny.safetensors"
    write_table_layout(path)
    mod = ModelOnDisk(path)
    assert mod.metadata()

    path.write_bytes(path.read_bytes()[:-50])

    with pytest.raises(ValueError, match="not a complete safetensors file"):
        config_module.raise_for_unloadable_transformer_file(mod)
