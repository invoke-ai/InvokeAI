"""Loader-level tests for the Z-Image single-file path.

The state-dict helpers are covered elsewhere. What is pinned here is that the loader *calls*
them: deleting the swap would leave every unit test green while the loader produced a model that
loads cleanly and generates noise. These drive `_load_from_singlefile` itself and check what
reaches the module.
"""

import dataclasses
import json
from unittest.mock import MagicMock

import diffusers
import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_ZImage_Config
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.model_loaders import z_image
from invokeai.backend.model_manager.load.model_loaders.z_image import ZImageCheckpointModel
from invokeai.backend.model_manager.taxonomy import ZImageVariantType
from invokeai.backend.quantization import fp8_scaled
from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, Int8ConvrotLinear
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.loader_seams import Seam, admission_cache, assert_fp8_storage_declined, logged_info, prepare
from tests.fixtures.quantized_payloads import (
    comfy_quant_marker,
    nvfp4_codes,
    nvfp4_tensors,
    quantize_convrot,
    quantize_scaled_fp8,
)

MARKER = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE}


class _TinyBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)


class _TinyZImage(torch.nn.Module):
    """Stands in for ZImageTransformer2DModel. `layers.` is one of the loader's valid prefixes,
    so the state dict survives its filter."""

    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_TinyBlock()])


SEAM = Seam(
    loader=ZImageCheckpointModel,
    module=z_image,
    patches_device=True,
)


#: The real storage cast: `SEAM` stubs it out, for the tests that are about what reaches the module.
STORAGE_SEAM = dataclasses.replace(SEAM, casts_fp8_storage=False)


def _driver(monkeypatch, tmp_path, state_dict: dict, model_class=None, seam: Seam = SEAM):
    checkpoint = tmp_path / "z_image_int8_convrot.safetensors"
    # The loader seam replaces the checkpoint payload, but ownership selection still reads the real header.
    save_file({"_fixture": torch.zeros(1)}, checkpoint)
    config = Main_Checkpoint_ZImage_Config.model_construct(path=str(checkpoint), name="z-image")

    def geometry(patch):
        patch.setattr(diffusers, "ZImageTransformer2DModel", model_class or _TinyZImage, raising=False)

    return prepare(seam, monkeypatch, state_dict=state_dict, geometry=geometry), config


@pytest.mark.parametrize("int8_compute_enabled", [False, True])
def test_an_int8_checkpoint_loads_int8_resident_and_un_rotated(monkeypatch, tmp_path, int8_compute_enabled) -> None:
    torch.manual_seed(0)
    original = torch.randn(4, CONVROT_GROUP_SIZE)
    quantized, scale, _restored = quantize_convrot(original)
    state_dict = {
        "layers.0.proj.weight": quantized,
        "layers.0.proj.weight_scale": scale,
        "layers.0.proj.comfy_quant": comfy_quant_marker(MARKER),
    }
    run, config = _driver(monkeypatch, tmp_path, state_dict)
    monkeypatch.setattr(z_image, "is_int8_compute_enabled", lambda: int8_compute_enabled)

    model = run.load(config)

    # Resident, not decoded: that is what keeps a 5.8 GB checkpoint at 5.8 GB.
    assert isinstance(model.layers[0].proj, Int8ConvrotLinear)
    assert model.layers[0].proj.weight.dtype is torch.int8
    logs = logged_info(run.loader._logger)
    compute_message = (
        "int8_compute enabled; eligible retained int8 layers can use native kernels"
        if int8_compute_enabled
        else "int8_compute disabled; retained int8 layers dequantize per forward"
    )
    assert any(
        "Z-Image: kept 1 of 1 layer(s) in int8 (int8_tensorwise checkpoint; " in line
        and compute_message in line
        and "decoded 0 to torch.float32" in line
        for line in logs
    )

    dequantized = model.layers[0].proj._dequantized_weight(torch.device("cpu"), torch.float32).flatten()
    assert torch.corrcoef(torch.stack([dequantized, original.flatten()]))[0, 1] > 0.999
    # And specifically not the scaled-but-still-rotated weight, which is what a loader that only
    # applied the scale would produce -- silently.
    rotated = (quantized.float() * scale).flatten()
    assert torch.corrcoef(torch.stack([rotated, original.flatten()]))[0, 1].abs() < 0.2


def test_an_int8_weight_declared_only_in_the_header_is_refused(monkeypatch, tmp_path) -> None:
    """A quantized weight the loader does not recognise would be handed to a float Linear and only
    fail at forward time, if at all. Refuse at load, and say which layers.

    The header case records a deliberate asymmetry. ComfyUI writes the per-layer flags in either of
    two places, and this loader reads only the per-tensor markers for int8 -- the header is consulted
    for fp8 and nvfp4 hints alone. FLUX.1 (`flux.py:806-822`) and FLUX.2 (`:1204-1221`) merge both;
    Z-Image, its Qwen3 encoder, Krea-2, Krea-2's Qwen3-VL encoder, Ideogram 4 and the PiD decoder
    refuse; MiniMax H3's transformer and its Qwen3-VL encoder have no such check at all, so a
    header-only build dies later in `load_state_dict` on the int8 dtype without naming the scheme.

    Refusing is the *conservative* side, and that is the reason to keep it -- not the survey that
    first motivated this cell. No header entry observed says whether the weight was rotated: across
    every checkpoint on this machine, each `int8_tensorwise` header entry reads
    `{"format": "int8_tensorwise"}` and nothing more, while Ideogram 4's per-tensor markers read
    `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`. Merging the header
    here would therefore build `Int8ConvrotLinear(convrot=False)` over a rotated weight, which loads
    and generates noise. Nothing stops a producer writing `convrot` into the header -- the parser
    passes each entry through verbatim, and nvfp4 entries do carry extra keys -- so this is what has
    been observed, not a property of the format. FLUX gets away with merging because the per-tensor
    marker wins where both are present, and the one build that writes int8 header entries
    (`flux-2-klein-9b-int8-convrot`) is unrotated in both channels.

    What is not a reason: "the transport is chosen per format". That was the first version of this
    docstring and it is false. `flux-2-klein-9b-fp8` is header-only fp8 while `ideogram4_fp8_scaled`
    is marker-only fp8 -- same format, different transport -- and `flux-2-klein-9b-int8-convrot`
    writes int8 entries in *both*. The transport follows the producing tool.
    """
    torch.manual_seed(1)
    quantized, scale, _restored = quantize_convrot(torch.randn(4, CONVROT_GROUP_SIZE))
    state_dict = {"layers.0.proj.weight": quantized, "layers.0.proj.weight_scale": scale}
    run, config = _driver(monkeypatch, tmp_path, state_dict)
    monkeypatch.setattr(
        z_image,
        "read_safetensors_metadata",
        # Bare on purpose: the damaging shape is a header entry that says the format and not
        # the rotation, which is every int8 header entry observed.
        lambda _path, _logger: {
            "_quantization_metadata": json.dumps({"layers": {"layers.0.proj": {"format": "int8_tensorwise"}}})
        },
    )

    with pytest.raises(ValueError, match=r"int8 weight\(s\) with no readable int8_tensorwise marker"):
        run.load(config)


def test_an_unquantized_checkpoint_is_unaffected(monkeypatch, tmp_path) -> None:
    torch.manual_seed(2)
    weight = torch.randn(4, CONVROT_GROUP_SIZE)
    run, config = _driver(monkeypatch, tmp_path, {"layers.0.proj.weight": weight})

    model = run.load(config)

    assert isinstance(model.layers[0].proj, torch.nn.Linear)
    assert not isinstance(model.layers[0].proj, Int8ConvrotLinear)
    assert torch.equal(model.layers[0].proj.weight, weight)


class _TinyTimestepEmbedder(torch.nn.Module):
    """Z-Image's `t_embedder` in miniature. Its real forward reads `self.mlp[0].weight.dtype` to
    pick the dtype it casts its activations to, which is why the model declares it
    precision-sensitive -- and why an `Int8ConvrotLinear` there (weight dtype `torch.int8`,
    `is_floating_point()` False, no `compute_dtype` attribute) sends that branch somewhere the
    model was never meant to run."""

    def __init__(self) -> None:
        super().__init__()
        self.mlp = torch.nn.ModuleList([torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)])


class _TinyZImageWithTimestepEmbedder(_TinyZImage):
    _skip_layerwise_casting_patterns = ["t_embedder", "cap_embedder"]

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.t_embedder = _TinyTimestepEmbedder()


def test_a_precision_sensitive_layer_is_not_left_int8(monkeypatch, tmp_path) -> None:
    """The model's own `_skip_layerwise_casting_patterns` has to be honored on the int8 branch too.
    The fp8 branch always read it; the int8 branch did not, so Z-Image's timestep embedder stayed
    quantized and its forward picked its activation dtype off a `torch.int8` weight."""
    torch.manual_seed(3)
    sensitive = torch.randn(4, CONVROT_GROUP_SIZE)
    ordinary = torch.randn(4, CONVROT_GROUP_SIZE)
    sensitive_q, sensitive_scale, _ = quantize_convrot(sensitive)
    ordinary_q, ordinary_scale, _ = quantize_convrot(ordinary)
    state_dict = {
        "t_embedder.mlp.0.weight": sensitive_q,
        "t_embedder.mlp.0.weight_scale": sensitive_scale,
        "t_embedder.mlp.0.comfy_quant": comfy_quant_marker(MARKER),
        "layers.0.proj.weight": ordinary_q,
        "layers.0.proj.weight_scale": ordinary_scale,
        "layers.0.proj.comfy_quant": comfy_quant_marker(MARKER),
    }
    run, config = _driver(monkeypatch, tmp_path, state_dict, model_class=_TinyZImageWithTimestepEmbedder)

    model = run.load(config)

    embedder_linear = model.t_embedder.mlp[0]
    assert not isinstance(embedder_linear, Int8ConvrotLinear)
    assert embedder_linear.weight.dtype is torch.float32
    # Dequantized *with* its scale and derotation, not merely cast: the whole point of widening it
    # here rather than dropping the marker.
    assert torch.corrcoef(torch.stack([embedder_linear.weight.flatten(), sensitive.flatten()]))[0, 1] > 0.999

    # Everything else still pays the one byte per weight this scheme exists for.
    assert isinstance(model.layers[0].proj, Int8ConvrotLinear)
    assert model.layers[0].proj.weight.dtype is torch.int8

    # And the reservation covers the widened layer at its post-split width, not at one byte.
    reserved = run.reserved[-1]
    assert reserved >= sensitive.nelement() * 4 + ordinary_q.nelement()


class _TinyAttention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q = torch.nn.Linear(64, 128, bias=False)
        self.to_k = torch.nn.Linear(64, 128, bias=False)
        self.to_v = torch.nn.Linear(64, 128, bias=False)


class _TinyNativeBlock(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = _TinyAttention()
        self.adaLN_modulation = torch.nn.Sequential(torch.nn.Linear(64, 128))


class _TinyNvfp4TimestepEmbedder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = torch.nn.ModuleList([torch.nn.Linear(64, 128, bias=False)])


class _TinyNativeZImage(torch.nn.Module):
    """What the native-to-diffusers conversion makes of a checkpoint with a fused `attention.qkv`, beside the
    timestep embedder Z-Image declares precision-sensitive."""

    _skip_layerwise_casting_patterns = ["t_embedder", "cap_embedder"]

    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.all_x_embedder = torch.nn.ModuleDict({"2-1": torch.nn.Linear(4, 4, bias=False)})
        self.t_embedder = _TinyNvfp4TimestepEmbedder()
        self.layers = torch.nn.ModuleList([_TinyNativeBlock()])


def _nvfp4_layer(
    path: str, positive: torch.Tensor, tile_row_scales: list[float], global_scale: float
) -> dict[str, torch.Tensor]:
    """A block scale constant over each 128-row tile row, which reads the same tiled as row by row --
    so the split under test can be checked without the de-swizzle being part of the expectation."""
    grid = torch.tensor(tile_row_scales).repeat_interleave(128).unsqueeze(1).repeat(1, positive.shape[1] // 16)
    return nvfp4_tensors(path, nvfp4_codes(positive), block_scale=grid, global_scale=global_scale)


def _bf16_nvfp4_header(monkeypatch, header: dict) -> None:
    """The header naming the nvfp4 layers, and bf16 rather than the driver's float32, so a layer decoded or charged at
    any other width shows."""
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.z_image.read_safetensors_metadata",
        lambda _path, _logger: {"_quantization_metadata": json.dumps({"layers": header})},
    )
    monkeypatch.setattr(
        "invokeai.backend.model_manager.load.model_loaders.z_image.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.bfloat16,
    )


def _nvfp4_checkpoint() -> tuple[dict[str, torch.Tensor], dict, tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor]:
    """Comfy's native nvfp4 layout with the header naming its layers: the state dict, the header, the sign grids of the
    four quantized layers (qkv, modulation, timestep embedder, a bundled encoder's), the modulation bias, and the
    dense embedder."""
    torch.manual_seed(4)
    qkv, modulation, timestep, bundled = (
        torch.randint(0, 2, (rows, 64), dtype=torch.bool) for rows in (384, 128, 128, 128)
    )
    modulation_bias = torch.randn(128)
    embedder = torch.randn(4, 4)
    state_dict = {
        "x_embedder.weight": embedder,
        **_nvfp4_layer("layers.0.attention.qkv", qkv, [1.0, 2.0, 4.0], global_scale=0.5),
        "layers.0.attention.qkv.input_scale": torch.tensor(1.0),
        **_nvfp4_layer("layers.0.adaLN_modulation.0", modulation, [2.0], global_scale=0.25),
        "layers.0.adaLN_modulation.0.bias": modulation_bias,
        **_nvfp4_layer("t_embedder.mlp.0", timestep, [2.0], global_scale=0.25),
        **_nvfp4_layer("text_encoders.qwen3.layers.0.mlp.up_proj", bundled, [2.0], global_scale=0.25),
    }
    header = {
        path: {"format": "nvfp4"}
        for path in (
            "layers.0.attention.qkv",
            "layers.0.adaLN_modulation.0",
            "t_embedder.mlp.0",
            "text_encoders.qwen3.layers.0.mlp.up_proj",
        )
    }
    return state_dict, header, (qkv, modulation, timestep, bundled), modulation_bias, embedder


def test_an_nvfp4_checkpoint_loads_packed_with_its_qkv_split_on_tile_rows(monkeypatch, tmp_path) -> None:
    """Comfy's nvfp4 Z-Image build quantizes the fused `attention.qkv` and names its layers only in the
    safetensors header. The packed tensors have to leave the state dict before the key conversion and the
    scaled-fp8 extraction -- which drops block scales whose weight is not float8 -- follow the QKV split on
    whole tile rows, and come back as `NVFP4Linear` modules for the strict load. The timestep embedder is
    decoded to the compute dtype instead, since its forward picks its activation dtype off its weight, and a
    bundled encoder's layers are dropped with everything else the transformer does not hold."""
    state_dict, header, (qkv, modulation, timestep, _bundled), modulation_bias, embedder = _nvfp4_checkpoint()
    run, config = _driver(monkeypatch, tmp_path, state_dict, model_class=_TinyNativeZImage)
    _bf16_nvfp4_header(monkeypatch, header)

    model = run.load(config)

    assert run.reservation_kwargs[-1]["source_tensors_mapped"] is True

    bf16 = torch.bfloat16
    # A float32 activation, not the compute dtype: torch 2.7's CPU bf16 GEMM faults with an illegal instruction
    # on part of GitHub's windows runner fleet. These values are exact in either width, and the bias below is
    # still asserted at the width the load rounded it to.
    x = torch.randn(3, 64, dtype=torch.float32)
    attention = model.layers[0].attention
    for projection, signs, magnitude in (
        (attention.to_q, qkv[:128], 0.5),
        (attention.to_k, qkv[128:256], 1.0),
        (attention.to_v, qkv[256:], 2.0),
    ):
        assert isinstance(projection, NVFP4Linear)
        assert projection.weight.dtype is torch.uint8
        expected = torch.where(signs, magnitude, -magnitude)
        assert torch.equal(projection(x), torch.nn.functional.linear(x, expected))
    adaln = model.layers[0].adaLN_modulation[0]
    assert isinstance(adaln, NVFP4Linear)
    assert adaln.bias.dtype is bf16
    expected = torch.nn.functional.linear(x, torch.where(modulation, 0.5, -0.5), modulation_bias.to(bf16).float())
    assert torch.equal(adaln(x), expected)
    assert type(model.t_embedder.mlp[0]) is torch.nn.Linear
    # Separately from the values: `torch.equal` promotes, so it alone would accept any width.
    assert model.t_embedder.mlp[0].weight.dtype is bf16
    assert torch.equal(model.t_embedder.mlp[0].weight, torch.where(timestep, 0.5, -0.5).to(bf16))
    assert torch.equal(model.all_x_embedder["2-1"].weight, embedder.to(bf16))

    # One reservation for what the model ends up holding: the packed tensors as stored, and the decoded embedder
    # and the dense rest at two bytes. Not the bundled layer, and not the packed layers at their decoded size,
    # which would ask for about 45 KB more.
    packed = (384 + 128) * 32 + (384 + 128) * 4
    dense = 128 * 64 * 2 + 128 * 2 + 4 * 4 * 2
    assert len(run.reserved) == 1
    reserved = run.reserved[0]
    assert packed + dense <= reserved < packed + dense + 1024


def test_a_scaled_fp8_checkpoint_stays_packed_when_storage_is_on(monkeypatch, tmp_path) -> None:
    """The keep decision has to reach the loader, not only the helper it was extracted into.

    With FP8 Storage on, the checkpoint's own scaled fp8 weights are kept rather than folded into
    bf16 and re-quantized by the layerwise cast, which has no scale to apply. A loader that goes
    back to asking only about the fp8 matmul folds them again -- silently, and precisely on the
    hardware most users have, since `fp8_compute` is off by default.
    """
    torch.manual_seed(3)
    original = torch.randn(4, CONVROT_GROUP_SIZE)
    fp8 = quantize_scaled_fp8(original)
    # A distinct scale from another supported wrapper is valid beside the wrapped weight.
    state_dict = {
        "model.diffusion_model.layers.0.proj.weight": fp8.codes,
        "diffusion_model.layers.0.proj.weight_scale": fp8.scale,
    }

    run, driver_config = _driver(monkeypatch, tmp_path, state_dict)
    config = Main_Checkpoint_ZImage_Config.model_construct(
        path=driver_config.path,
        name="z-image",
        default_settings=MainModelDefaultSettings(fp8_storage=True),
    )
    # The configuration this path exists for: no fp8 matmul, but a device that can hold fp8.
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: False)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _device, _logger=None: True)

    model = run.load(config)

    proj = model.layers[0].proj
    assert proj.weight.dtype is torch.float8_e4m3fn, "folded back to a float dtype"
    assert getattr(proj, "weight_scale", None) is not None, "kept packed but without its scale"
    dequantized = (proj.weight.float() * proj.weight_scale).flatten()
    assert torch.corrcoef(torch.stack([dequantized, original.flatten()]))[0, 1] > 0.999


class _TinyNativeAttentionZImage(torch.nn.Module):
    """A converted native checkpoint holding only the embedder and one block's split attention."""

    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.all_x_embedder = torch.nn.ModuleDict({"2-1": torch.nn.Linear(4, 4, bias=False)})
        self.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.layers[0].attention = _TinyAttention()


def test_a_header_hint_on_a_native_fused_qkv_reaches_each_of_its_projections(monkeypatch, tmp_path) -> None:
    """The header names the fused `qkv` in the checkpoint's own scheme; its `full_precision_matrix_mult` must follow
    the split onto `to_q`, `to_k` and `to_v`, or the producer's instruction is silently dropped."""
    torch.manual_seed(5)
    fp8 = quantize_scaled_fp8(torch.randn(384, 64))
    state_dict = {
        "x_embedder.weight": torch.randn(4, 4),
        "layers.0.attention.qkv.weight": fp8.codes,
        "layers.0.attention.qkv.weight_scale": fp8.scale,
    }
    run, driver_config = _driver(monkeypatch, tmp_path, state_dict, model_class=_TinyNativeAttentionZImage)
    hint = {"format": "float8_e4m3fn", "full_precision_matrix_mult": True}
    monkeypatch.setattr(
        z_image,
        "read_safetensors_metadata",
        lambda _path, _logger: {"_quantization_metadata": json.dumps({"layers": {"layers.0.attention.qkv": hint}})},
    )
    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", True)
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: False)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _device, _logger=None: True)
    config = Main_Checkpoint_ZImage_Config.model_construct(
        path=driver_config.path, name="z-image", default_settings=MainModelDefaultSettings(fp8_storage=True)
    )

    model = run.load(config)

    for name in ("to_q", "to_k", "to_v"):
        projection = getattr(model.layers[0].attention, name)
        assert projection.weight.dtype is torch.float8_e4m3fn, name
        assert projection._fp8_full_precision_matmul is True, name


def test_a_bundled_encoder_s_unmarked_int8_weight_does_not_refuse_the_transformer(monkeypatch, tmp_path) -> None:
    """A merged file's bundled encoder is dropped before the unmarked-int8 refusal reads the dict: its weights are not
    the transformer's to refuse."""
    torch.manual_seed(6)
    weight = torch.randn(4, CONVROT_GROUP_SIZE)
    state_dict = {
        "layers.0.proj.weight": weight,
        "text_encoders.qwen3.layers.0.mlp.up_proj.weight": torch.ones(8, 8, dtype=torch.int8),
        "diffusion_model.model.diffusion_model.text_encoders.qwen3.layers.0.mlp.up_proj.weight": torch.ones(
            8, 8, dtype=torch.int8
        ),
    }
    run, config = _driver(monkeypatch, tmp_path, state_dict)

    model = run.load(config)

    assert torch.equal(model.layers[0].proj.weight, weight)


def test_a_comfyui_prefixed_checkpoint_loads_the_same_as_a_bare_one(monkeypatch, tmp_path) -> None:
    """The prefix strip used to be eight lines inline in this method, and nothing here noticed if it
    went away: a redistribution wrapping every key in `model.diffusion_model.` is accepted by the
    config probes, so it reaches this loader, and unstripped it hands the model a state dict in which
    every key is unexpected. Asserted against the bare load rather than a key list, so the two cannot
    drift apart."""
    torch.manual_seed(0)
    bare = {key: value.clone() for key, value in _TinyZImage().state_dict().items()}
    prefixed = {f"model.diffusion_model.{key}": value for key, value in bare.items()}

    run, config = _driver(monkeypatch, tmp_path, prefixed)
    from_prefixed = run.load(config).state_dict()
    run, config = _driver(monkeypatch, tmp_path, bare)
    from_bare = run.load(config).state_dict()

    assert set(from_prefixed) == set(from_bare)
    for key, value in from_bare.items():
        assert torch.equal(from_prefixed[key], value), key


@pytest.mark.parametrize("wrapped_dtype", [torch.float16, torch.float8_e4m3fn], ids=["fp16", "mixed-fp8"])
@pytest.mark.parametrize("alias_prefix", ["", "diffusion_model."], ids=["bare-alias", "alternate-wrapper"])
@pytest.mark.parametrize("wrapped_first", [False, True], ids=["bare-first", "wrapped-first"])
def test_wrapped_and_bare_transformer_aliases_are_refused_before_read(
    monkeypatch, tmp_path, wrapped_dtype, alias_prefix, wrapped_first
) -> None:
    bare_key = "layers.0.attention.to_q.weight"
    wrapped_key = f"model.diffusion_model.{bare_key}"
    alias_key = f"{alias_prefix}{bare_key}"
    wrapped_weight = torch.ones((4, CONVROT_GROUP_SIZE), dtype=torch.bfloat16)
    alias_weight = torch.full((4, CONVROT_GROUP_SIZE), 3, dtype=wrapped_dtype)
    entries = [(wrapped_key, wrapped_weight), (alias_key, alias_weight)]
    if wrapped_dtype is torch.float8_e4m3fn:
        entries.append((f"{alias_prefix}{bare_key.removesuffix('.weight')}.weight_scale", torch.tensor(0.5)))
    if not wrapped_first:
        entries.reverse()

    run, config = _driver(monkeypatch, tmp_path, dict(entries))

    with pytest.raises(ValueError, match="both normalize to") as error:
        run.load(config)

    assert wrapped_key in str(error.value)
    assert alias_key in str(error.value)


@pytest.mark.parametrize("collision_suffix", ["weight", "weight_scale"], ids=["weight", "fp8-sidechannel"])
@pytest.mark.parametrize(
    "nested_prefix",
    [
        "diffusion_model.model.diffusion_model.",
        "model.diffusion_model.diffusion_model.model.diffusion_model.",
    ],
    ids=["two-wrappers", "three-wrappers"],
)
def test_nested_transformer_wrappers_are_refused_from_real_safetensors(
    monkeypatch, tmp_path, collision_suffix: str, nested_prefix: str
) -> None:
    checkpoint = tmp_path / "z_image_nested_wrapper_collision.safetensors"
    layer = "layers.0.proj"
    nested_layer = f"{nested_prefix}{layer}"
    if collision_suffix == "weight":
        state_dict = {
            f"{layer}.weight": torch.ones((4, CONVROT_GROUP_SIZE), dtype=torch.bfloat16),
            f"{nested_layer}.weight": torch.full((4, CONVROT_GROUP_SIZE), 3, dtype=torch.float16),
        }
    else:
        state_dict = {
            f"{layer}.weight": torch.ones((4, CONVROT_GROUP_SIZE), dtype=torch.float8_e4m3fn),
            f"{layer}.weight_scale": torch.tensor(0.5),
            f"{nested_layer}.weight_scale": torch.tensor(0.75),
        }
    save_file(state_dict, checkpoint)

    monkeypatch.setattr(diffusers, "ZImageTransformer2DModel", _TinyZImage, raising=False)
    monkeypatch.setattr(TorchDevice, "choose_torch_device", staticmethod(lambda: torch.device("cpu")))
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _device: torch.float32))

    loader = object.__new__(ZImageCheckpointModel)
    loader._ram_cache = admission_cache()
    loader._logger = MagicMock()
    loader._torch_device = torch.device("cpu")
    loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model
    config = Main_Checkpoint_ZImage_Config.model_construct(
        path=str(checkpoint), name="z-image", variant=ZImageVariantType.Turbo
    )

    with pytest.raises(ValueError, match="nested ComfyUI wrappers") as error:
        loader._load_from_singlefile(config)

    assert f"{nested_layer}.{collision_suffix}" in str(error.value)


@pytest.mark.parametrize("collision", ["attention-out", "x-embedder", "fused-qkv", "fused-qkv-scale"])
@pytest.mark.parametrize("reverse", [False, True], ids=["first-order", "reverse-order"])
def test_native_and_diffusers_key_aliases_are_refused_before_conversion_overwrites(collision, reverse) -> None:
    match collision:
        case "attention-out":
            entries = [
                ("layers.0.attention.out.weight", torch.ones((2, 2))),
                ("layers.0.attention.to_out.0.weight", torch.ones((2, 2))),
            ]
        case "x-embedder":
            entries = [
                ("x_embedder.weight", torch.ones((4, 4))),
                ("all_x_embedder.2-1.weight", torch.ones((4, 4))),
            ]
        case "fused-qkv":
            entries = [
                ("layers.0.attention.qkv.weight", torch.ones((3, 4))),
                ("layers.0.attention.to_q.weight", torch.ones((1, 4))),
            ]
        case "fused-qkv-scale":
            entries = [
                ("layers.0.attention.qkv.weight_scale", torch.ones((3, 1))),
                ("layers.0.attention.to_q.weight_scale", torch.ones((1, 1))),
            ]
        case _:
            raise AssertionError(collision)
    if reverse:
        entries.reverse()

    with pytest.raises(ValueError, match="both map to"):
        z_image._convert_z_image_gguf_to_diffusers(dict(entries))


def test_an_nvfp4_layer_missing_its_global_scale_is_refused_before_the_cache_is_evicted(monkeypatch, tmp_path) -> None:
    """The degraded half-state, at this seam rather than at the detector.

    A packed uint8 weight with a block-scale grid and no `weight_scale_2` is the shape a guard keyed
    on `weight_scale_2` -- the key the decode keys on -- lets straight through. `find_nvfp4_layers`
    refuses it and `test_nvfp4.py` pins that; what only a seam can answer is whether this loader
    reaches the detector before it asks the cache for room, which nothing but the order of those two
    statements secures.
    """
    state_dict = {
        "x_embedder.weight": torch.randn(4, 4),
        "layers.0.attention.qkv.weight": torch.zeros(384, 32, dtype=torch.uint8),
        "layers.0.attention.qkv.weight_scale": torch.zeros(384, 4).to(torch.float8_e4m3fn),
    }
    run, config = _driver(monkeypatch, tmp_path, state_dict)

    with pytest.raises(ValueError, match="with a weight_scale but no weight_scale_2"):
        run.load(config)

    assert run.reserved == []


class _TinyZImageWithCastableLayer(_TinyZImageWithTimestepEmbedder):
    """Adds a dense layer no skip pattern protects, which is the one a storage cast would reach."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.all_x_embedder = torch.nn.ModuleDict({"2-1": torch.nn.Linear(8, 4)})


def _storage_config(config: Main_Checkpoint_ZImage_Config, fp8_storage: bool) -> Main_Checkpoint_ZImage_Config:
    return Main_Checkpoint_ZImage_Config.model_construct(
        path=config.path, name="z-image", default_settings=MainModelDefaultSettings(fp8_storage=fp8_storage)
    )


def _load_with_storage(monkeypatch, tmp_path, build) -> dict:
    """The loads of one build with FP8 Storage off and on: `{fp8_storage: (model, run)}`. `build` returns the state
    dict, the model class and an optional header naming nvfp4 layers."""
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _device, _logger=None: True)
    loads = {}
    for fp8_storage in (False, True):
        state_dict, model_class, header = build()
        run, config = _driver(monkeypatch, tmp_path, state_dict, model_class=model_class, seam=STORAGE_SEAM)
        if header is not None:
            _bf16_nvfp4_header(monkeypatch, header)
        loads[fp8_storage] = (run.load(_storage_config(config, fp8_storage)), run)
    return loads


def test_fp8_storage_leaves_an_int8_build_as_loaded(monkeypatch, tmp_path) -> None:
    """The dense layers keep the precision the build chose -- the decoded timestep embedder, and a layer that no skip
    pattern protects, which a cast that only logged would still convert: no float8 tensor, and every tensor equal to
    the load without FP8 Storage."""

    def build():
        torch.manual_seed(3)
        sensitive, ordinary = (quantize_convrot(torch.randn(4, CONVROT_GROUP_SIZE)) for _ in range(2))
        state_dict = {
            "t_embedder.mlp.0.weight": sensitive.codes,
            "t_embedder.mlp.0.weight_scale": sensitive.scale,
            "t_embedder.mlp.0.comfy_quant": comfy_quant_marker(MARKER),
            "layers.0.proj.weight": ordinary.codes,
            "layers.0.proj.weight_scale": ordinary.scale,
            "layers.0.proj.comfy_quant": comfy_quant_marker(MARKER),
            "x_embedder.weight": torch.randn(4, 8),
            "x_embedder.bias": torch.randn(4),
        }
        return state_dict, _TinyZImageWithCastableLayer, None

    loads = _load_with_storage(monkeypatch, tmp_path, build)

    model, run = loads[True]
    assert any(isinstance(module, Int8ConvrotLinear) for module in model.modules())
    assert_fp8_storage_declined(model, loads[False][0], logged_info(run.loader._logger), "z-image")


def test_fp8_storage_casts_the_dense_layers_of_an_nvfp4_build_and_leaves_its_nvfp4_buffers(
    monkeypatch, tmp_path
) -> None:
    """Turned on, FP8 Storage stores the dense layers in fp8. The nvfp4 layers are buffers, so they stay as stored."""

    def build():
        state_dict, header, *_ = _nvfp4_checkpoint()
        return state_dict, _TinyNativeZImage, header

    loads = _load_with_storage(monkeypatch, tmp_path, build)

    (plain, _), (stored, run) = loads[False], loads[True]
    packed = [name for name, module in stored.named_modules() if isinstance(module, NVFP4Linear)]
    assert packed
    for name in packed:
        for key, buffer in stored.get_submodule(name).state_dict().items():
            reference = plain.get_submodule(name).state_dict()[key]
            assert buffer.dtype is reference.dtype, (name, key)
            assert torch.equal(buffer.float(), reference.float()), (name, key)
    dense = [
        name
        for name, module in stored.named_modules()
        if isinstance(module, torch.nn.Linear) and not isinstance(module, NVFP4Linear)
    ]
    assert dense
    assert any(stored.get_submodule(name).weight.dtype is torch.float8_e4m3fn for name in dense)
    lines = logged_info(run.loader._logger)
    assert any(line.startswith("FP8 layerwise casting enabled for z-image") for line in lines)
    assert not any("FP8 Storage skipped" in line for line in lines)
