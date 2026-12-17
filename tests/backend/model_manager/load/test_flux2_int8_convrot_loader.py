"""Loader-level tests for the `int8_tensorwise` FLUX.2 path.

These drive `Flux2CheckpointModel._load_from_singlefile` and assert the end state of the module:
which layers keep their codes, what the reconstructed weight is, and what the cache was asked to
free. The geometry is the released Klein 9B layout scaled down by 16 -- same module tree and the
same two fusions, 4 tensors per block instead of 4096-wide ones.

The branch this covers is one decision: an int8 layer ships a `.weight_scale` exactly like a scaled
fp8 layer, so a loader that probes for scales first takes the whole checkpoint down the fp8 path.
There the codes are scaled but never dequantized to a dtype torch computes in.
"""

import json

import pytest
import torch

from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_Flux2_Config
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.model_loaders import flux
from invokeai.backend.model_manager.load.model_loaders.flux import Flux2CheckpointModel
from invokeai.backend.model_manager.taxonomy import Flux2VariantType, SubModelType
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from tests.fixtures.loader_seams import Seam, prepare
from tests.fixtures.quantized_payloads import comfy_quant_marker, nvfp4_signed_tensors, quantize_scaled_fp8

MARKER = {"format": "int8_tensorwise"}

H = 256  # hidden size: two 128-wide attention heads, the smallest the architecture allows
JOINT = 768  # context_embedder input; only its presence and rank matter here
IN_CHANNELS = 128  # FLUX.2's 32 latent channels x 4 packing -- what identification keys on

# `<bfl path>: (out, in)`, at the released ratios. The two fused layers are what make FLUX.2 the
# hard case: one int8 tensor and one scalar scale become three (or two) diffusers projections.
QUANTIZED: dict[str, tuple[int, int]] = {
    "double_blocks.0.img_attn.qkv": (3 * H, H),
    "double_blocks.0.img_attn.proj": (H, H),
    "double_blocks.0.img_mlp.0": (6 * H, H),
    "double_blocks.0.img_mlp.2": (H, 3 * H),
    "double_blocks.0.txt_attn.qkv": (3 * H, H),
    "double_blocks.0.txt_attn.proj": (H, H),
    "double_blocks.0.txt_mlp.0": (6 * H, H),
    "double_blocks.0.txt_mlp.2": (H, 3 * H),
    "single_blocks.0.linear1": (9 * H, H),
    "single_blocks.0.linear2": (H, 4 * H),
}

DENSE: dict[str, tuple[int, ...]] = {
    "img_in.weight": (H, IN_CHANNELS),
    "txt_in.weight": (H, JOINT),
    "time_in.in_layer.weight": (H, 256),
    "time_in.out_layer.weight": (H, H),
    "double_stream_modulation_img.lin.weight": (6 * H, H),
    "double_stream_modulation_txt.lin.weight": (6 * H, H),
    "single_stream_modulation.lin.weight": (3 * H, H),
    "final_layer.adaLN_modulation.1.weight": (2 * H, H),
    "final_layer.linear.weight": (IN_CHANNELS, H),
    "double_blocks.0.img_attn.norm.key_norm.scale": (128,),
    "double_blocks.0.img_attn.norm.query_norm.scale": (128,),
    "double_blocks.0.txt_attn.norm.key_norm.scale": (128,),
    "double_blocks.0.txt_attn.norm.query_norm.scale": (128,),
    "single_blocks.0.norm.key_norm.scale": (128,),
    "single_blocks.0.norm.query_norm.scale": (128,),
}


def _quantize_tensorwise(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """As the repack stores it: one scalar scale for the whole tensor, no rotation."""
    scale = weight.abs().max() / 127.0
    return torch.clamp(torch.round(weight / scale), -128, 127).to(torch.int8), scale.to(torch.float32)


# Stored fp32 rather than bf16, because a repack that mixes precisions in its dense remainder is
# what makes `cast_unquantized` observable at all: `load_state_dict_ignoring_extras(assign=True)`
# assigns storage dtypes straight through, so without the cast this layer lands as fp32 inside a
# bf16 model -- and the reservation, which charged it two bytes, comes up short by its size.
STORED_FP32 = "img_in.weight"

# W8A8 metadata for a mode this path does not implement. The load is not strict, but the cast and
# the reservation would both pay for it.
ACTIVATION_SCALE = "double_blocks.0.img_attn.proj.input_scale"


def _checkpoint(marker: dict | None = MARKER) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """A BFL-format state dict with every block linear stored int8, plus the float originals."""
    torch.manual_seed(0)
    sd: dict[str, torch.Tensor] = {
        key: torch.randn(*shape, dtype=torch.float32 if key == STORED_FP32 else torch.bfloat16)
        for key, shape in DENSE.items()
    }
    sd[ACTIVATION_SCALE] = torch.ones((), dtype=torch.float32)

    originals: dict[str, torch.Tensor] = {}
    for path, (out_features, in_features) in QUANTIZED.items():
        weight = torch.randn(out_features, in_features, dtype=torch.float32)
        originals[path] = weight
        sd[f"{path}.weight"], sd[f"{path}.weight_scale"] = _quantize_tensorwise(weight)
        if marker is not None:
            sd[f"{path}.comfy_quant"] = comfy_quant_marker(marker)
    return sd, originals


def _expected_reservation() -> int:
    """What the load occupies, with the four widths spelled out rather than recomputed.

    A payload that stays int8 is one byte, whatever the compute dtype. Its scalar scale is *copied*
    to each projection the fused layer becomes and stays fp32 there, so that count follows the
    destinations and not the checkpoint's ten layers. Everything else arrives at the compute width,
    including the layer the checkpoint stored as fp32 -- charged what it becomes, not what it was.
    The marker and the activation scale are dropped before the load and charged nothing.

    Charging a kept int8 payload two bytes asks the cache to evict roughly twice what an 8.8 GiB
    file needs; charging none lets the split's transient land on an unreserved cache.
    """
    int8_bytes = sum(out * inp for out, inp in QUANTIZED.values())
    # How many modules the quantized layers become: one each, except the two fused qkv that become
    # three. Counted here rather than read off the conversion, so that a wrong mapping shifts the
    # measurement without shifting what it is measured against.
    destinations = len(QUANTIZED) + 2 * 2
    scale_bytes = destinations * torch.float32.itemsize
    dense_bytes = sum(torch.Size(shape).numel() for shape in DENSE.values()) * torch.bfloat16.itemsize
    # Klein has no guidance embedder, so the loader fills one with zeros shaped like the timestep
    # embedder's two linears. It is part of what the load occupies and is reserved for.
    guidance_bytes = (H * 256 + H * H) * torch.bfloat16.itemsize
    return int8_bytes + scale_bytes + dense_bytes + guidance_bytes


SEAM = Seam(
    loader=Flux2CheckpointModel,
    module=flux,
    compute_dtype=torch.bfloat16,
    # `_load_from_singlefile` never reaches the FP8 Storage pass, and the tests that do reach it
    # through `_load_model` install their own counter. Nothing here would read this stub, and a
    # stub nothing reads is one more thing to keep true.
    casts_fp8_storage=False,
)


def _driver(
    monkeypatch,
    tmp_path,
    state_dict: dict,
    header: dict | None = None,
    *,
    fp8_storage: bool = False,
):
    checkpoint = tmp_path / "flux-2-klein-9b-int8-convrot.safetensors"
    checkpoint.touch()
    monkeypatch.setattr(flux, "safetensors_backend", lambda _path: "mmap")
    config = Main_Checkpoint_Flux2_Config.model_construct(
        path=str(checkpoint),
        name="klein-9b-int8",
        variant=Flux2VariantType.Klein9B,
        default_settings=MainModelDefaultSettings(fp8_storage=fp8_storage),
    )

    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda _device: False)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda _device, _logger: fp8_storage)
    run = prepare(SEAM, monkeypatch, state_dict=state_dict, metadata=header)
    if fp8_storage:
        # Simulate capability only; the native constructor and all tensor operations still run on CPU.
        run.loader._torch_device = torch.device("cuda:0")
    return run, config


def _load(monkeypatch, tmp_path, state_dict, header: dict | None = None):
    run, config = _driver(monkeypatch, tmp_path, state_dict, header)
    return run.load(config), run


def test_an_int8_checkpoint_stays_int8_resident(monkeypatch, tmp_path) -> None:
    """The point of the build: the file's size is the resident size.

    `Int8ConvrotLinear` holds the stored codes and dequantizes per forward, so the weights must
    still be int8 after the load -- on a path whose every other branch casts to bf16.
    """
    state_dict, _ = _checkpoint()

    model, _ = _load(monkeypatch, tmp_path, state_dict)

    swapped = [name for name, module in model.named_modules() if isinstance(module, Int8ConvrotLinear)]
    assert swapped, "no layer kept its int8 storage"
    assert all(model.get_submodule(name).weight.dtype is torch.int8 for name in swapped)
    # This repack declares no rotation, and inventing one would derotate a weight that was never
    # rotated -- which loads cleanly and generates noise.
    assert all(model.get_submodule(name).convrot is False for name in swapped)


def test_both_fusions_are_swapped_and_reconstruct_their_source(monkeypatch, tmp_path) -> None:
    """The fused layers are where a marker or a scale goes missing silently.

    Each projection is compared against its slice of the *original float* tensor, so a scale left
    on the fused path -- the failure that has no error attached to it -- fails here.
    """
    state_dict, originals = _checkpoint()

    model, _ = _load(monkeypatch, tmp_path, state_dict)

    for fused, parts in (
        ("double_blocks.0.img_attn.qkv", ("transformer_blocks.0.attn.to_q", "transformer_blocks.0.attn.to_k")),
        ("double_blocks.0.txt_attn.qkv", ("transformer_blocks.0.attn.add_q_proj",)),
    ):
        source = originals[fused]
        for index, path in enumerate(parts):
            layer = model.get_submodule(path)
            assert isinstance(layer, Int8ConvrotLinear), path
            reconstructed = layer._dequantized_weight(torch.device("cpu"), torch.float32)
            expected = source[index * H : (index + 1) * H]
            assert torch.allclose(reconstructed, expected, rtol=0.05, atol=0.05 * source.abs().max())


def test_the_reservation_charges_the_int8_payloads_one_byte(monkeypatch, tmp_path) -> None:
    """This path asked the cache for nothing at all before int8 arrived.

    The number matters in both directions: charging bf16's two bytes asks the cache to evict about
    twice what an 8.8 GiB file needs, and charging none lets the split's transient land on an
    unreserved cache.
    """
    state_dict, _ = _checkpoint()

    _, run = _load(monkeypatch, tmp_path, state_dict)

    assert run.reserved[-1] == _expected_reservation()


def test_the_fp8_storage_pass_is_not_offered_an_int8_model(monkeypatch, tmp_path) -> None:
    """FP8 Storage is documented as a no-op on an already-quantized checkpoint, and here it has to
    be made one: the cast walks `model.parameters()` and only converts the handful of layers this
    path left dense -- `Int8ConvrotLinear` holds buffers and is not a layer type it casts at all.
    So it would spend the walk for no saving on the 144 layers that matter, and it is skipped.
    """
    state_dict, _ = _checkpoint()
    calls: list[str] = []

    run, config = _driver(monkeypatch, tmp_path, state_dict)
    run.loader._apply_fp8_layerwise_casting = lambda model, *_args: calls.append("cast") or model

    # `_load_model`, not the seam's `_load_from_singlefile`: the FP8 Storage pass sits one level up.
    model = run.loader._load_model(config, SubModelType.Transformer)

    assert calls == []
    assert any(isinstance(module, Int8ConvrotLinear) for module in model.modules())


def test_a_dense_checkpoint_still_reaches_the_fp8_storage_pass(monkeypatch, tmp_path) -> None:
    # The other half: skipping for int8 must not skip for everything else, or the FP8 Storage
    # setting quietly stops working for ordinary FLUX.2 checkpoints.
    state_dict, originals = _checkpoint()
    for path in QUANTIZED:
        del state_dict[f"{path}.comfy_quant"]
        del state_dict[f"{path}.weight_scale"]
        state_dict[f"{path}.weight"] = originals[path].to(torch.bfloat16)
    calls: list[str] = []

    run, config = _driver(monkeypatch, tmp_path, state_dict)
    run.loader._apply_fp8_layerwise_casting = lambda model, *_args: calls.append("cast") or model

    # `_load_model`, not the seam's `_load_from_singlefile`: the FP8 Storage pass sits one level up.
    model = run.loader._load_model(config, SubModelType.Transformer)

    assert calls == ["cast"]
    assert not any(isinstance(module, Int8ConvrotLinear) for module in model.modules())


def test_a_repack_that_quantizes_a_skip_patterned_layer_is_dequantized(monkeypatch, tmp_path) -> None:
    """`Flux2Transformer2DModel` declares `('pos_embed', 'norm')`, and the final adaLN projection
    lands on `norm_out.linear` after the rename -- the one quantizable path those patterns match.

    A repack that claims it must still come back dense, and the reservation must charge it the
    width it is about to become rather than the one byte its marker implies.
    """
    state_dict, originals = _checkpoint()
    path = "final_layer.adaLN_modulation.1"
    weight = state_dict[f"{path}.weight"].float()
    originals[path] = weight
    state_dict[f"{path}.weight"], state_dict[f"{path}.weight_scale"] = _quantize_tensorwise(weight)
    state_dict[f"{path}.comfy_quant"] = comfy_quant_marker(MARKER)

    model, _ = _load(monkeypatch, tmp_path, state_dict)

    skipped = model.get_submodule("norm_out.linear")
    assert not isinstance(skipped, Int8ConvrotLinear)
    assert skipped.weight.dtype is torch.bfloat16
    # The block linears it was mixed with still keep their codes.
    assert isinstance(model.get_submodule("transformer_blocks.0.attn.to_q"), Int8ConvrotLinear)


def test_a_checkpoint_that_declares_int8_only_in_its_header_still_loads(monkeypatch, tmp_path) -> None:
    """Per-layer markers are one of the two forms ComfyUI writes, and not the one it writes here.

    Comfy-Org's own fp8 build of Klein 9B carries no `.comfy_quant` tensors at all and names every
    layer in the safetensors header instead. A repack from that tooling would otherwise be refused
    for a marker it never had to write -- and refused by the guard whose message says the file
    would generate noise, which is the wrong story to tell about a perfectly valid checkpoint.

    The header names layers in the BFL scheme, so it needs the same one-to-many rename as the
    scales: a fused `qkv` becomes three diffusers modules.
    """
    state_dict, _ = _checkpoint(marker=None)
    header = {
        "_quantization_metadata": json.dumps(
            {"format_version": "1.0", "layers": {path: {"format": "int8_tensorwise"} for path in QUANTIZED}}
        )
    }

    model, _ = _load(monkeypatch, tmp_path, state_dict, header=header)

    for path in (
        "transformer_blocks.0.attn.to_q",
        "transformer_blocks.0.attn.to_v",
        "single_transformer_blocks.0.attn.to_qkv_mlp_proj",
    ):
        assert isinstance(model.get_submodule(path), Int8ConvrotLinear), path


def test_a_per_layer_marker_wins_over_the_header(monkeypatch, tmp_path) -> None:
    # Only the per-layer marker can carry `convrot` and the group size, so where both are present
    # it is the one that decides how the weight is decoded.
    state_dict, _ = _checkpoint(marker={**MARKER, "convrot": False})
    header = {
        "_quantization_metadata": json.dumps(
            {"layers": {path: {"format": "int8_tensorwise", "convrot": True} for path in QUANTIZED}}
        )
    }

    model, _ = _load(monkeypatch, tmp_path, state_dict, header=header)

    assert model.get_submodule("transformer_blocks.0.attn.to_q").convrot is False


def test_a_stale_int8_header_entry_does_not_claim_a_dense_weight(monkeypatch, tmp_path) -> None:
    state_dict, _ = _checkpoint()
    expected = state_dict["img_in.weight"].to(torch.bfloat16)
    header = {"_quantization_metadata": json.dumps({"layers": {"img_in": MARKER}})}

    model, _ = _load(monkeypatch, tmp_path, state_dict, header)

    torch.testing.assert_close(model.x_embedder.weight, expected)
    assert isinstance(model.transformer_blocks[0].attn.to_q, Int8ConvrotLinear)


def test_an_int8_marker_without_an_int8_payload_is_refused(monkeypatch, tmp_path) -> None:
    shapes = DENSE | {f"{path}.weight": shape for path, shape in QUANTIZED.items()}
    state_dict = {key: torch.ones(shape) for key, shape in shapes.items()}
    state_dict["img_in.comfy_quant"] = comfy_quant_marker(MARKER)

    with pytest.raises(ValueError, match="'x_embedder' is marked int8_tensorwise but is missing its weight_scale"):
        _load(monkeypatch, tmp_path, state_dict)


def _scaled_fp8_checkpoint() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The other build this loader takes: ComfyUI scaled fp8, one scale per tensor."""
    state_dict, originals = _checkpoint(marker=None)
    for path in QUANTIZED:
        fp8 = quantize_scaled_fp8(originals[path])
        state_dict[f"{path}.weight"] = fp8.codes
        state_dict[f"{path}.weight_scale"] = fp8.scale
    return state_dict, originals


def test_nvfp4_is_refused_before_room_is_reserved(monkeypatch, tmp_path) -> None:
    state_dict, _ = _scaled_fp8_checkpoint()
    path = "double_blocks.0.img_attn.proj"
    tensors, _ = nvfp4_signed_tensors(path, torch.ones(QUANTIZED[path], dtype=torch.bool))
    state_dict.update(tensors)
    run, config = _driver(monkeypatch, tmp_path, state_dict)

    with pytest.raises(ValueError, match=r"FLUX\.2.*double_blocks\.0\.img_attn\.proj.*does not support nvfp4"):
        run.load(config)

    assert run.reserved == []


@pytest.mark.parametrize("prefix", ["", "model.diffusion_model."], ids=["bare", "wrapped"])
def test_nvfp4_in_a_bundled_encoder_does_not_prevent_loading_the_transformer(monkeypatch, tmp_path, prefix) -> None:
    state_dict, _ = _checkpoint()
    packed, _ = nvfp4_signed_tensors("text_encoders.t5xxl.block.0.attn.q", torch.ones((128, 128), dtype=torch.bool))

    model, run = _load(monkeypatch, tmp_path, {f"{prefix}{key}": value for key, value in state_dict.items()} | packed)

    assert isinstance(model.transformer_blocks[0].attn.to_q, Int8ConvrotLinear)
    assert run.reserved == [_expected_reservation()]


def test_a_scaled_fp8_checkpoint_still_folds_its_scales(monkeypatch, tmp_path) -> None:
    """The fp8 pipeline moved wholesale into the `else` branch, and nothing drove it end to end.

    Without the fp8 matmul the scales are folded into the weights, so what has to come out is a
    plain bf16 Linear whose values are the original ones -- a dropped scale is off by
    `1/weight_scale`, i.e. orders of magnitude, not a rounding difference.
    """
    state_dict, originals = _scaled_fp8_checkpoint()

    model, _ = _load(monkeypatch, tmp_path, state_dict)

    assert not any(isinstance(module, Int8ConvrotLinear) for module in model.modules())
    for path, source in (
        ("transformer_blocks.0.attn.to_q", originals["double_blocks.0.img_attn.qkv"][:H]),
        ("transformer_blocks.0.ff.linear_out", originals["double_blocks.0.img_mlp.2"]),
    ):
        layer = model.get_submodule(path)
        assert layer.weight.dtype is torch.bfloat16, path
        assert not hasattr(layer, "weight_scale"), path
        # fp8 keeps ~2 decimal digits, so this is a "the scale was applied" check, not a bit compare.
        assert torch.allclose(layer.weight.float(), source, rtol=0.1, atol=0.1 * source.abs().max())


def test_a_comfyui_prefixed_checkpoint_loads_the_same_as_a_bare_one(monkeypatch, tmp_path) -> None:
    """Not about int8 -- about the prefix strip this loader performs before it reads any side
    channel, which was eight lines inline here and which no test noticed. A redistribution wrapping
    every key in `model.diffusion_model.` passes the config probes and reaches this method; with the
    strip gone, the markers and scales are read from keys the model does not have. Asserted against
    the bare load, so the two cannot drift apart.
    """
    state_dict, _ = _checkpoint()
    prefixed = {f"model.diffusion_model.{key}": value for key, value in state_dict.items()}

    run, config = _driver(monkeypatch, tmp_path, prefixed)
    from_prefixed = run.loader._load_model(config, SubModelType.Transformer).state_dict()
    run, config = _driver(monkeypatch, tmp_path, state_dict)
    from_bare = run.loader._load_model(config, SubModelType.Transformer).state_dict()

    assert set(from_prefixed) == set(from_bare)
    for key, value in from_bare.items():
        assert torch.equal(from_prefixed[key].to(torch.float32), value.to(torch.float32)), key


def test_a_header_hint_reaches_every_projection_the_fused_qkv_became(monkeypatch, tmp_path) -> None:
    """`full_precision_matrix_mult` names a BFL layer; the modules it has to reach are the three a
    fused qkv becomes. Un-renamed it matches nothing and is ignored in silence -- the layer then runs
    on the fp8 tensor cores the producer measured as unsafe, with nothing logged.

    This is the fp8 half of the header re-key. Its int8 twin is covered two cells up; this one was
    the gap the mutation sweep found, and closing it costs one fixture that already existed.
    """
    from invokeai.backend.quantization import fp8_scaled

    state_dict, _ = _scaled_fp8_checkpoint()
    fused = next(path for path in QUANTIZED if path.endswith("img_attn.qkv"))
    header = {
        "_quantization_metadata": json.dumps(
            {
                "format_version": "1.0",
                "layers": {
                    path: {"format": "float8_e4m3fn", "full_precision_matrix_mult": path == fused} for path in QUANTIZED
                },
            }
        )
    }
    # Process-wide, so set through monkeypatch rather than the setter: the flag must not leak to
    # whichever test this worker runs next.
    monkeypatch.setattr(fp8_scaled, "_full_precision_hints_override", True)

    run, config = _driver(monkeypatch, tmp_path, state_dict, header, fp8_storage=True)
    assert state_dict[STORED_FP32].dtype is torch.float32
    model = run.load(config)

    assert model.x_embedder.weight.dtype is torch.bfloat16
    assert run.loader._get_cache_key(config, SubModelType.Transformer).endswith("storage=fp8-bfloat16-layerwise")
    for projection in ("to_q", "to_k", "to_v"):
        marked = model.get_submodule(f"transformer_blocks.0.attn.{projection}")
        assert marked._fp8_full_precision_matmul is True, projection
    assert model.get_submodule("transformer_blocks.0.attn.to_out.0")._fp8_full_precision_matmul is False


def test_a_mapped_bfloat16_checkpoint_has_no_cast_host_demand(monkeypatch, tmp_path) -> None:
    state_dict, originals = _checkpoint()
    for path in QUANTIZED:
        del state_dict[f"{path}.comfy_quant"]
        del state_dict[f"{path}.weight_scale"]
        state_dict[f"{path}.weight"] = originals[path].to(torch.bfloat16)
    state_dict = {
        key: value.to(torch.bfloat16) if value.is_floating_point() else value for key, value in state_dict.items()
    }

    run, config = _driver(monkeypatch, tmp_path, state_dict)
    host_bytes: list[int] = []
    original_make_room = run.loader._ram_cache.make_room

    def record_make_room(*args, **kwargs):
        host_bytes.append(kwargs.get("host_bytes_needed", 0))
        return original_make_room(*args, **kwargs)

    run.loader._ram_cache.make_room = record_make_room
    run.load(config)

    assert run.reservation_kwargs[-1]["source_tensors_mapped"] is True
    assert host_bytes == [0]


def test_a_file_mixing_int8_with_scaled_fp8_is_refused(monkeypatch, tmp_path) -> None:
    state_dict, _ = _checkpoint()
    fp8 = quantize_scaled_fp8(state_dict["final_layer.linear.weight"].float())
    state_dict["final_layer.linear.weight"] = fp8.codes
    state_dict["final_layer.linear.weight_scale"] = fp8.scale

    with pytest.raises(ValueError, match="mixing convrot layers with scaled fp8"):
        _load(monkeypatch, tmp_path, state_dict)


def test_the_fold_reserves_once_for_the_load_and_the_recovered_scales(monkeypatch, tmp_path) -> None:
    """One reservation covers the converted dict at the compute width, the Klein guidance zeros the loader adds, and
    the scales -- counted per destination, since the conversion copies a fused `qkv`'s scalar scale to each of the
    three projections it becomes before the extraction recovers them."""
    state_dict, _ = _scaled_fp8_checkpoint()
    run, config = _driver(monkeypatch, tmp_path, state_dict)

    run.load(config)

    destinations = len(QUANTIZED) + 2 * 2
    recovered = destinations * torch.float32.itemsize
    widened = sum(
        tensor.nelement() * torch.bfloat16.itemsize
        for key, tensor in state_dict.items()
        if not (key.endswith(".weight_scale") or key.endswith(".input_scale"))
    )
    guidance = (H * 256 + H * H) * torch.bfloat16.itemsize
    assert run.reserved == [widened + guidance + recovered]
