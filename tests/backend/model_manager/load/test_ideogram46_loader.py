"""Loader-level tests for Ideogram 4.6: the single file and the diffusers folder, in every storage scheme.

A tiny model with the released module tree is written out the way each release stores it -- original layout, fused
`qkv`, the quantization side channel beside the weights -- and loaded through the real loader. The assertions are on the
end state: the loaded transformer computes what the unquantized one does, and each quantized layer holds the weights and
scale that belonged to it, including the three projections one fused `qkv` splits into.
"""

import dataclasses
import json
from pathlib import Path

import pytest
import torch
from diffusers import Ideogram46Transformer2DModel
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Ideogram46_Config,
    Main_Diffusers_Ideogram46_Config,
)
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.model_loaders import ideogram46 as loader_module
from invokeai.backend.model_manager.load.model_loaders.ideogram46 import (
    Ideogram46CheckpointModel,
    Ideogram46DiffusersModel,
)
from invokeai.backend.model_manager.taxonomy import SubModelType
from invokeai.backend.quantization.fp8_rowwise import Fp8Linear
from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, Int8ConvrotLinear
from tests.backend.ideogram46.state_layout import original_layout
from tests.fixtures.loader_seams import Seam, prepare
from tests.fixtures.quantized_payloads import (
    comfy_quant_marker,
    quantize_convrot,
    quantize_per_row_fp8,
    quantize_scaled_fp8,
)

# Narrow everywhere the geometry allows.
SMALL = {
    "in_channels": 128,
    "ref_in_channels": 512,
    "num_layers": 2,
    "attention_head_dim": 16,
    "num_attention_heads": 2,
    "intermediate_size": 64,
    "adaln_dim": 16,
    "llm_features_dim": 26,
    "mrope_section": (4, 2, 2),
}
# convrot rotates in groups of 256 along the input dim, so the int8 cases need every block Linear that wide.
WIDE = dict(
    SMALL,
    num_layers=1,
    attention_head_dim=128,
    intermediate_size=CONVROT_GROUP_SIZE,
    adaln_dim=CONVROT_GROUP_SIZE,
    mrope_section=(24, 20, 20),
)
PROJECTIONS = ("to_q", "to_k", "to_v")
BLOCK_LINEARS = (
    "adaln_modulation",
    "attention.qkv",
    "attention.o",
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
)
MARKER = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE}


def _reference(geometry: dict) -> Ideogram46Transformer2DModel:
    torch.manual_seed(0)
    model = Ideogram46Transformer2DModel(**geometry).eval()
    for parameter in model.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return model


def _forward(model: torch.nn.Module, geometry: dict) -> torch.Tensor:
    """One text-only forward at a fixed input."""
    generator = torch.Generator().manual_seed(1)
    text, image = 3, 4
    position_ids = torch.zeros(1, text + image, 3, dtype=torch.long)
    position_ids[0, :text] = torch.arange(text)[:, None]
    position_ids[0, text:] = 65536 + torch.arange(image)[:, None]
    indicator = torch.tensor([[3] * text + [2] * image])
    with torch.no_grad():
        return model(
            hidden_states=torch.randn(1, text + image, geometry["in_channels"], generator=generator),
            timestep=torch.tensor([0.4]),
            encoder_hidden_states=torch.randn(1, text, geometry["llm_features_dim"], generator=generator),
            position_ids=position_ids,
            segment_ids=None,
            indicator=indicator,
            return_dict=False,
        )[0]


def _geometry_patch(geometry: dict):
    """Fills in what the weights cannot say (RoPE sections), as the released defaults do for the real model."""

    def install(patch: pytest.MonkeyPatch) -> None:
        patch.setattr(
            loader_module,
            "_build_transformer",
            lambda config: Ideogram46Transformer2DModel.from_config(
                {**config, "mrope_section": geometry["mrope_section"]}
            ),
        )

    return install


SEAM = Seam(loader=Ideogram46CheckpointModel, module=loader_module, entry="_load_model", patches_device=True)


def _load_checkpoint(
    monkeypatch,
    tmp_path: Path,
    state_dict: dict,
    geometry: dict,
    *,
    keep_fp8: bool = False,
    dtype: torch.dtype = torch.float32,
):
    checkpoint = tmp_path / "ideogram_4.6.safetensors"
    save_file({"probe.weight": torch.zeros(1, dtype=torch.float8_e4m3fn)}, str(checkpoint))
    config = Main_Checkpoint_Ideogram46_Config.model_construct(
        path=str(checkpoint), name="ideogram46", default_settings=MainModelDefaultSettings(fp8_storage=False)
    )
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: keep_fp8)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _device, _logger=None: True)
    run = prepare(
        dataclasses.replace(SEAM, compute_dtype=dtype),
        monkeypatch,
        state_dict=state_dict,
        metadata=None,
        geometry=_geometry_patch(geometry),
    )
    return run.load(config, SubModelType.Transformer), run


def test_a_dense_single_file_is_the_reference_model(monkeypatch, tmp_path) -> None:
    reference = _reference(SMALL)

    model, _ = _load_checkpoint(monkeypatch, tmp_path, original_layout(reference), SMALL)

    assert isinstance(model, Ideogram46Transformer2DModel)
    assert model.config.num_layers == 2  # read from the weights, not assumed
    torch.testing.assert_close(_forward(model, SMALL), _forward(reference, SMALL), rtol=1e-5, atol=1e-5)


def test_the_depth_is_the_checkpoints_not_the_released_models(monkeypatch, tmp_path) -> None:
    deeper = dict(SMALL, num_layers=5)

    model, _ = _load_checkpoint(monkeypatch, tmp_path, original_layout(_reference(deeper)), deeper)

    assert len(model.layers) == 5


def test_a_checkpoint_missing_a_weight_is_refused(monkeypatch, tmp_path) -> None:
    state_dict = original_layout(_reference(SMALL))
    del state_dict["layers.1.feed_forward.w1.weight"]

    with pytest.raises(RuntimeError, match="Missing key"):
        _load_checkpoint(monkeypatch, tmp_path, state_dict, SMALL)


def test_scaled_fp8_is_folded_per_projection_when_nothing_wants_it_packed(monkeypatch, tmp_path) -> None:
    reference = _reference(SMALL)
    state_dict = original_layout(reference)
    payload = quantize_scaled_fp8(state_dict["layers.0.attention.qkv.weight"])
    state_dict["layers.0.attention.qkv.weight"] = payload.codes
    state_dict["layers.0.attention.qkv.weight_scale"] = payload.scale
    state_dict["layers.0.attention.qkv.comfy_quant"] = comfy_quant_marker({"format": "float8_e4m3fn"})

    model, _ = _load_checkpoint(monkeypatch, tmp_path, state_dict, SMALL, keep_fp8=False)

    hidden = SMALL["attention_head_dim"] * SMALL["num_attention_heads"]
    for i, projection in enumerate(PROJECTIONS):
        weight = model.get_parameter(f"layers.0.attention.{projection}.weight")
        # Exactly the scale applied to that third of the codes: a scale left on `qkv` would leave raw codes here.
        torch.testing.assert_close(weight, payload.dequantized[i * hidden : (i + 1) * hidden], rtol=1e-6, atol=1e-6)


def test_scaled_fp8_kept_packed_keeps_each_projections_scale(monkeypatch, tmp_path) -> None:
    state_dict = original_layout(_reference(SMALL))
    payload = quantize_scaled_fp8(state_dict["layers.0.attention.qkv.weight"])
    state_dict["layers.0.attention.qkv.weight"] = payload.codes
    state_dict["layers.0.attention.qkv.weight_scale"] = payload.scale
    state_dict["layers.0.attention.qkv.comfy_quant"] = comfy_quant_marker({"format": "float8_e4m3fn"})

    model, _ = _load_checkpoint(monkeypatch, tmp_path, state_dict, SMALL, keep_fp8=True)

    for projection in PROJECTIONS:
        layer = model.get_submodule(f"layers.0.attention.{projection}")
        assert layer.weight.dtype is torch.float8_e4m3fn
        assert layer.weight_scale == payload.scale
    assert model.get_submodule("layers.0.attention.to_out.0").weight.dtype is not torch.float8_e4m3fn


def test_int8_convrot_keeps_every_projection_int8_and_un_rotated(monkeypatch, tmp_path) -> None:
    reference = _reference(WIDE)
    state_dict = original_layout(reference)
    decoded: dict[str, torch.Tensor] = {}
    for layer in BLOCK_LINEARS:
        path = f"layers.0.{layer}"
        payload = quantize_convrot(state_dict[f"{path}.weight"])
        state_dict[f"{path}.weight"], state_dict[f"{path}.weight_scale"] = payload.codes, payload.scale
        state_dict[f"{path}.comfy_quant"] = comfy_quant_marker(MARKER)
        decoded[layer] = payload.dequantized

    model, run = _load_checkpoint(monkeypatch, tmp_path, state_dict, WIDE)

    hidden = WIDE["attention_head_dim"] * WIDE["num_attention_heads"]
    expected = {
        **{
            f"attention.{p}": decoded["attention.qkv"][i * hidden : (i + 1) * hidden] for i, p in enumerate(PROJECTIONS)
        },
        "attention.to_out.0": decoded["attention.o"],
        "adaln_modulation": decoded["adaln_modulation"],
        **{k: v for k, v in decoded.items() if k.startswith("feed_forward")},
    }
    for name, weight in expected.items():
        layer = model.get_submodule(f"layers.0.{name}")
        assert isinstance(layer, Int8ConvrotLinear), name
        assert layer.weight.dtype is torch.int8
        # The rotation is undone and the right row-scale is applied: the weight the layer reads is the quantizer's own
        # round trip of that projection, not a rounder or a rotated one.
        torch.testing.assert_close(
            layer._dequantized_weight(torch.device("cpu"), torch.float32), weight, rtol=1e-4, atol=1e-5
        )
    assert run.casting_calls == 0


def test_an_unmarked_int8_weight_is_refused_not_loaded_unrotated(monkeypatch, tmp_path) -> None:
    state_dict = original_layout(_reference(WIDE))
    payload = quantize_convrot(state_dict["layers.0.attention.qkv.weight"])
    state_dict["layers.0.attention.qkv.weight"], state_dict["layers.0.attention.qkv.weight_scale"] = (
        payload.codes,
        payload.scale,
    )

    with pytest.raises(ValueError, match="int8"):
        _load_checkpoint(monkeypatch, tmp_path, state_dict, WIDE)


# --- the diffusers folder -------------------------------------------------------------------------------------------


def _linear_weights(state_dict: dict) -> list[str]:
    """The Linear weights: every 2-D weight but the two indicator embeddings."""
    return [
        key
        for key, value in state_dict.items()
        if key.endswith(".weight") and value.dim() == 2 and "indicator" not in key
    ]


def _folder(tmp_path: Path, geometry: dict) -> Path:
    folder = tmp_path / "transformer"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"_class_name": "Ideogram46Transformer2DModel", **geometry}))
    return folder


def _load_folder(
    monkeypatch,
    tmp_path: Path,
    state_dict: dict,
    geometry: dict,
    dtype: torch.dtype = torch.float32,
    *,
    fp8_storage: bool = False,
    cast_calls: list[int] | None = None,
    info: list[str] | None = None,
) -> torch.nn.Module:
    cast_calls = [] if cast_calls is None else cast_calls
    info = [] if info is None else info
    folder = _folder(tmp_path, geometry)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _device, _logger=None: True)
    monkeypatch.setattr(loader_module, "_read_transformer_state_dict", lambda _folder: dict(state_dict))
    seam = Seam(
        loader=Ideogram46DiffusersModel,
        module=loader_module,
        entry="_load_one_transformer",
        patches_device=True,
        compute_dtype=dtype,
    )
    run = prepare(seam, monkeypatch)
    config = Main_Diffusers_Ideogram46_Config.model_construct(
        path=str(folder.parent), name="ideogram46", default_settings=MainModelDefaultSettings(fp8_storage=fp8_storage)
    )
    model = run.load(folder, config)
    cast_calls.append(run.casting_calls)
    info.extend(call.args[0] for call in run.loader._logger.info.call_args_list)
    return model


def test_the_bf16_folder_in_diffusers_layout_is_the_reference_model(monkeypatch, tmp_path) -> None:
    reference = _reference(SMALL)

    model = _load_folder(monkeypatch, tmp_path, dict(reference.state_dict()), SMALL)

    torch.testing.assert_close(_forward(model, SMALL), _forward(reference, SMALL), rtol=1e-5, atol=1e-5)


def test_the_fp8_folder_in_the_original_layout_keeps_each_projections_row_scales(monkeypatch, tmp_path) -> None:
    reference = _reference(SMALL)
    state_dict = original_layout(reference)
    decoded: dict[str, torch.Tensor] = {}
    for key in _linear_weights(state_dict):
        payload = quantize_per_row_fp8(state_dict[key])
        state_dict[key], state_dict[f"{key}_scale"] = payload.codes, payload.scale
        decoded[key] = payload.dequantized

    model = _load_folder(monkeypatch, tmp_path, state_dict, SMALL)

    hidden = SMALL["attention_head_dim"] * SMALL["num_attention_heads"]
    for i, projection in enumerate(PROJECTIONS):
        layer = model.get_submodule(f"layers.0.attention.{projection}")
        assert isinstance(layer, Fp8Linear), projection
        dequantized = layer.weight.float() * layer.weight_scale[:, None]
        torch.testing.assert_close(
            dequantized, decoded["layers.0.attention.qkv.weight"][i * hidden : (i + 1) * hidden], rtol=1e-5, atol=1e-6
        )
    assert isinstance(model.get_submodule("layers.0.attention.to_out.0"), Fp8Linear)
    assert isinstance(model.t_embedding.mlp_in, Fp8Linear)


def test_the_nf4_folder_quantizes_the_linears_the_file_quantized_and_keeps_adaln_dense(monkeypatch, tmp_path) -> None:
    pytest.importorskip("bitsandbytes")
    from bitsandbytes.functional import dequantize_4bit, quantize_4bit

    from invokeai.backend.quantization.bnb_nf4 import InvokeLinearNF4

    reference = _reference(SMALL)
    state_dict = original_layout(reference)
    originals: dict[str, torch.Tensor] = {}
    for key in _linear_weights(state_dict):
        if key.endswith(".adaln_modulation.weight") and key.startswith("layers."):
            continue  # the released nf4 build keeps each block's modulation in bf16
        # Blocks of 32 keep each 32-wide qkv row one whole block, as the release's rows are whole blocks of 64; rows
        # shorter than a block decode wrongly in bitsandbytes' Linux CPU kernel.
        packed, state = quantize_4bit(state_dict[key].float(), blocksize=32, quant_type="nf4")
        originals[key] = dequantize_4bit(packed, state)
        state_dict[key] = packed
        for suffix, value in state.as_dict(packed=True).items():
            state_dict[f"{key}.{suffix}"] = value

    model = _load_folder(monkeypatch, tmp_path, state_dict, SMALL)

    assert not isinstance(model.get_submodule("layers.0.adaln_modulation"), InvokeLinearNF4)
    assert isinstance(model.get_submodule("final_layer.adaln_modulation"), InvokeLinearNF4)
    hidden = SMALL["attention_head_dim"] * SMALL["num_attention_heads"]
    for i, projection in enumerate(PROJECTIONS):
        layer = model.get_submodule(f"layers.1.attention.{projection}")
        assert isinstance(layer, InvokeLinearNF4), projection
        weight = layer.weight
        assert tuple(weight.quant_state.shape) == (hidden, hidden)
        torch.testing.assert_close(
            dequantize_4bit(weight.data, weight.quant_state),
            originals["layers.1.attention.qkv.weight"][i * hidden : (i + 1) * hidden],
            rtol=0,
            atol=0,
        )


# --- the MRoPE frequencies are not weights ----------------------------------------------------------------------------


def _fresh_inv_freq(geometry: dict) -> torch.Tensor:
    """The released formula, at the geometry's head size, with the pipeline's `rope_theta`."""
    head_dim, base = geometry["attention_head_dim"], 5_000_000
    return 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))


def _fp8_folder(reference: torch.nn.Module) -> dict:
    state_dict = original_layout(reference)
    for key in _linear_weights(state_dict):
        payload = quantize_per_row_fp8(state_dict[key])
        state_dict[key], state_dict[f"{key}_scale"] = payload.codes, payload.scale
    return state_dict


def _nf4_folder(reference: torch.nn.Module) -> dict:
    from bitsandbytes.functional import quantize_4bit

    state_dict = original_layout(reference)
    for key in _linear_weights(state_dict):
        if key.endswith(".adaln_modulation.weight") and key.startswith("layers."):
            continue
        packed, state = quantize_4bit(state_dict[key].float(), blocksize=64, quant_type="nf4")
        state_dict[key] = packed
        for suffix, value in state.as_dict(packed=True).items():
            state_dict[f"{key}.{suffix}"] = value
    return state_dict


@pytest.mark.parametrize("path", ["single-file", "bf16-folder", "fp8-folder", "nf4-folder"])
def test_the_rope_frequencies_stay_float32_when_the_model_computes_in_bf16(monkeypatch, tmp_path, path: str) -> None:
    """Non-persistent, so no checkpoint carries them and a cast to the compute dtype would round them: in bf16 the
    angle at an image position (65536 and up) moves by radians and the image comes out flat."""
    if path == "nf4-folder":
        pytest.importorskip("bitsandbytes")
    reference = _reference(SMALL)
    if path == "single-file":
        model, _ = _load_checkpoint(monkeypatch, tmp_path, original_layout(reference), SMALL, dtype=torch.bfloat16)
    else:
        state_dict = {
            "bf16-folder": lambda: dict(reference.state_dict()),
            "fp8-folder": lambda: _fp8_folder(reference),
            "nf4-folder": lambda: _nf4_folder(reference),
        }[path]()
        model = _load_folder(monkeypatch, tmp_path, state_dict, SMALL, dtype=torch.bfloat16)

    inv_freq = model.rotary_emb.inv_freq
    assert inv_freq.dtype is torch.float32
    torch.testing.assert_close(inv_freq, _fresh_inv_freq(SMALL), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_the_nf4_folders_dense_tensors_follow_the_compute_dtype(monkeypatch, tmp_path, dtype: torch.dtype) -> None:
    """The file stores norms, biases, embeddings and the blocks' `adaln_modulation` in bf16, while its nf4 layers
    compute in the session's dtype: left alone, the first matmul of a float16/float32 session meets bf16 weights."""
    pytest.importorskip("bitsandbytes")
    reference = _reference(SMALL).to(torch.bfloat16)
    model = _load_folder(monkeypatch, tmp_path, _nf4_folder(reference), SMALL, dtype=dtype)

    stray = {
        name: tensor.dtype
        for name, tensor in [*model.named_parameters(), *model.named_buffers()]
        if tensor.is_floating_point() and tensor.dtype != dtype and not name.endswith("inv_freq")
    }
    assert stray == {}
    assert model.rotary_emb.inv_freq.dtype is torch.float32
    out = _forward_in(model, SMALL, dtype)
    assert out.dtype is dtype and torch.isfinite(out).all()


def _forward_in(model: torch.nn.Module, geometry: dict, dtype: torch.dtype) -> torch.Tensor:
    text, image = 3, 4
    position_ids = torch.zeros(1, text + image, 3, dtype=torch.long)
    position_ids[0, :text] = torch.arange(text)[:, None]
    position_ids[0, text:] = 65536 + torch.arange(image)[:, None]
    with torch.no_grad():
        return model(
            hidden_states=torch.randn(1, text + image, geometry["in_channels"]).to(dtype),
            timestep=torch.tensor([0.4]).to(dtype),
            encoder_hidden_states=torch.randn(1, text, geometry["llm_features_dim"]).to(dtype),
            position_ids=position_ids,
            segment_ids=None,
            indicator=torch.tensor([[3] * text + [2] * image]),
            return_dict=False,
        )[0]


@pytest.mark.parametrize("path", ["bf16-folder", "fp8-folder"])
def test_loading_a_folder_does_not_log_the_diffusers_float32_module_warning(monkeypatch, tmp_path, path: str) -> None:
    """`ModelMixin.to` warns about modules "that should be kept in float32: []" on every cast of a model that declares
    none; the loader casts with `Module.to` instead."""
    import logging

    reference = _reference(SMALL)
    state_dict = dict(reference.state_dict()) if path == "bf16-folder" else _fp8_folder(reference)
    records: list[logging.LogRecord] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = Capture(level=logging.WARNING)
    diffusers_logger = logging.getLogger("diffusers")
    diffusers_logger.addHandler(handler)
    try:
        _load_folder(monkeypatch, tmp_path, state_dict, SMALL, dtype=torch.bfloat16)
    finally:
        diffusers_logger.removeHandler(handler)
    assert [r.getMessage() for r in records if "kept in float32" in r.getMessage()] == []


def test_a_sharded_folder_is_read_through_the_mapped_reader_and_merged(tmp_path) -> None:
    """The reader the single-file loaders use, per shard named by the index: no copy of a 17 GiB folder before
    admission, and the converted dict sees every shard (the fp8 folder's fused qkv sits in a different shard than its
    `o`)."""
    from tests.fixtures.safetensors_files import record_reads

    folder = tmp_path / "transformer"
    folder.mkdir()
    save_file({"a.weight": torch.ones(4)}, folder / "diffusion_pytorch_model-00001-of-00002.safetensors")
    save_file({"b.weight": torch.zeros(4)}, folder / "diffusion_pytorch_model-00002-of-00002.safetensors")
    (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a.weight": "diffusion_pytorch_model-00001-of-00002.safetensors",
                    "b.weight": "diffusion_pytorch_model-00002-of-00002.safetensors",
                }
            }
        )
    )

    with pytest.MonkeyPatch.context() as patch:
        log = record_reads(patch)
        state_dict = loader_module._read_transformer_state_dict(folder)

    assert sorted(state_dict) == ["a.weight", "b.weight"]
    assert log.backends == ["mmap", "mmap"]


@pytest.mark.parametrize("name", ["../outside.safetensors", "sub/../../outside.safetensors", "{absolute}"])
def test_a_shard_name_outside_the_folder_is_refused_before_anything_is_read(tmp_path, name: str) -> None:
    """The index is untrusted like the rest of the folder: a shard name must not reach a file next to the model."""
    from tests.fixtures.safetensors_files import record_reads

    outside = tmp_path / "outside.safetensors"
    save_file({"stolen.weight": torch.ones(4)}, outside)
    folder = tmp_path / "transformer"
    folder.mkdir()
    shard = name.replace("{absolute}", outside.as_posix())
    (folder / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": shard}}))

    with pytest.MonkeyPatch.context() as patch:
        log = record_reads(patch)
        with pytest.raises(ValueError, match="not a relative path inside the model folder"):
            loader_module._read_transformer_state_dict(folder)

    assert log.backends == []


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_an_ideogram_4_6_file_installed_as_ideogram_4_says_what_it_is(monkeypatch, tmp_path, prefix) -> None:
    """Version 7.0.x identified these files as Ideogram 4; loading one must name the mistake, not list missing keys."""
    from invokeai.backend.model_manager.configs.main import Main_Checkpoint_Ideogram4_Config
    from invokeai.backend.model_manager.load.model_loaders.ideogram4 import Ideogram4CheckpointModel

    path = tmp_path / "ideogram_4.6_bf16.safetensors"
    save_file(
        {f"{prefix}ref_latent_proj.weight": torch.zeros(1), f"{prefix}input_proj.weight": torch.zeros(1)}, str(path)
    )
    config = Main_Checkpoint_Ideogram4_Config.model_construct(path=str(path), name="ideogram46", branch="conditional")
    seam = Seam(loader=Ideogram4CheckpointModel, module=loader_module, entry="_load_model", patches_device=True)
    run = prepare(seam, monkeypatch)

    with pytest.raises(ValueError, match=r"Ideogram 4\.6 model, not Ideogram 4.*re-identify it"):
        run.load(config, SubModelType.Transformer)


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."])
def test_an_ideogram_4_6_gguf_installed_as_ideogram_4_says_what_it_is(monkeypatch, tmp_path, prefix) -> None:
    """The same files in GGUF: named from the header, before any tensor is read."""
    import gguf
    import numpy as np

    from invokeai.backend.model_manager.configs.main import Main_GGUF_Ideogram4_Config
    from invokeai.backend.model_manager.load.model_loaders.ideogram4 import Ideogram4GGUFModel

    path = tmp_path / "ideogram_4.6-F16.gguf"
    writer = gguf.GGUFWriter(str(path), "ideogram")
    for key in (f"{prefix}ref_latent_proj.weight", f"{prefix}input_proj.weight"):
        writer.add_tensor(key, np.zeros((2, 32), dtype=np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    config = Main_GGUF_Ideogram4_Config.model_construct(path=str(path), name="ideogram46", branch="conditional")
    seam = Seam(loader=Ideogram4GGUFModel, module=loader_module, entry="_load_model", patches_device=True)
    run = prepare(seam, monkeypatch)

    with pytest.raises(ValueError, match=r"Ideogram 4\.6 model, not Ideogram 4.*re-identify it"):
        run.load(config, SubModelType.Transformer)


@pytest.mark.parametrize(
    ("build", "casts"),
    [("bf16", 1), ("fp8", 0), ("nf4", 0)],
    ids=["bf16-casts", "fp8-skipped", "nf4-skipped"],
)
def test_fp8_storage_reaches_the_folders_transformer_only_where_it_can_apply(
    monkeypatch, tmp_path, build, casts
) -> None:
    """The bf16 build takes the cast like the single file. The fp8 and nf4 builds are quantized already and are left as
    they are, with the notice only because this record asked (identification does not set the request there)."""
    if build == "nf4":
        pytest.importorskip("bitsandbytes")
    reference = _reference(SMALL)
    state_dict = {
        "bf16": lambda: dict(reference.state_dict()),
        "fp8": lambda: _fp8_folder(reference),
        "nf4": lambda: _nf4_folder(reference),
    }[build]()
    cast_calls: list[int] = []
    info: list[str] = []

    _load_folder(monkeypatch, tmp_path, state_dict, SMALL, fp8_storage=True, cast_calls=cast_calls, info=info)

    assert cast_calls == [casts]
    assert any("FP8 Storage skipped" in line for line in info) == (build != "bf16")


def test_the_cache_key_names_the_dtype_the_loader_builds_in_every_submodel(monkeypatch, tmp_path) -> None:
    """In an fp16 session the loader still builds bf16 (`choose_bfloat16_safe_dtype`); the key and the decision have to
    say so, or a key that reads float16 hides which weights it holds."""
    from invokeai.backend.util.devices import TorchDevice

    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.bfloat16))
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _device, _logger=None: True)
    run = prepare(
        Seam(
            loader=Ideogram46DiffusersModel,
            module=loader_module,
            entry="_load_model",
            compute_dtype=torch.float16,
            casts_fp8_storage=False,
        ),
        monkeypatch,
    )

    def config(fp8_storage: bool):
        return Main_Diffusers_Ideogram46_Config.model_construct(
            path=str(tmp_path), name="ideogram46", default_settings=MainModelDefaultSettings(fp8_storage=fp8_storage)
        )

    for submodel in (SubModelType.Transformer, SubModelType.TextEncoder, SubModelType.VAE):
        assert run.loader._decision(config(False), submodel).dtype is torch.bfloat16
        assert run.loader._cache_key_variant(config(False), submodel) == "full-bfloat16"
    # The bf16 folder's opt-in storage says so, in bf16.
    assert run.loader._cache_key_variant(config(True), SubModelType.Transformer) == "fp8-bfloat16-layerwise"
    # No encoder, VAE or tokenizer takes the cast, whatever the record asks.
    assert run.loader._cache_key_variant(config(True), SubModelType.VAE) == "full-bfloat16"


def test_the_nf4_folder_admits_the_host_copies_of_its_dense_tensors(monkeypatch, tmp_path) -> None:
    """Casting norms, biases, embeddings and the bf16 modulation Linears to a wider compute dtype copies them; that
    memory is asked for beside the packed payload, and nothing is asked for in bf16, where nothing is copied."""
    pytest.importorskip("bitsandbytes")
    from invokeai.backend.model_manager.load.model_loaders.ideogram46 import _nf4_dense_cast_bytes

    state_dict = _nf4_folder(_reference(SMALL).to(torch.bfloat16))
    dense = sum(
        t.nelement()
        for k, t in state_dict.items()
        if t.is_floating_point() and not k.endswith((".absmax", ".quant_map")) and t.dtype is torch.bfloat16
    )

    assert dense > 0
    assert _nf4_dense_cast_bytes(state_dict, torch.float32) >= dense * 4
    assert _nf4_dense_cast_bytes(state_dict, torch.bfloat16) == 0
