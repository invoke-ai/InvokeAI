"""Loader-level tests for the `int8_tensorwise` FLUX.1 path.

These drive `FluxCheckpointModel._load_from_singlefile` and assert the end state of the module:
which layers keep their codes, what weight they reconstruct, and what the cache was asked to free.

FLUX.1 is the simple shape of this scheme next to FLUX.2: no key conversion stands between a
marker and its module, and `qkv` stays one fused Linear. What it does have, and Klein 9B does not,
is the scheme's full form -- `convrot` at group size 256 with per-output-channel scales -- so a
loader that ignored the rotation would produce a weight that loads cleanly and generates noise.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import safetensors.torch
import torch

from invokeai.backend.flux.model import FluxParams
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_FLUX_Config
from invokeai.backend.model_manager.load.model_loaders import flux
from invokeai.backend.model_manager.load.model_loaders.flux import FluxCheckpointModel
from invokeai.backend.model_manager.taxonomy import FluxVariantType
from invokeai.backend.quantization import single_file_checkpoint
from invokeai.backend.quantization.block_scale_tiles import block_scale_grid
from invokeai.backend.quantization.fp8_scaled import FP8_DTYPE
from invokeai.backend.quantization.int8_convrot import (
    CONVROT_GROUP_SIZE,
    Int8ConvrotLinear,
)
from tests.fixtures.loader_seams import Seam, prepare
from tests.fixtures.quantized_payloads import comfy_quant_marker, nvfp4_signed_tensors, quantize_convrot
from tests.fixtures.safetensors_files import record_reads

# As the file carries it: rotated along the input dim, per-output-channel scales.
MARKER = {"format": "int8_tensorwise", "per_row": True, "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE}

# The released geometry scaled down: convrot works in groups of 256 along the input dim, so the
# hidden size cannot go below one group. One double and one single block is enough -- the file
# quantizes the same six layer kinds in every block.
TINY = FluxParams(
    in_channels=64,
    vec_in_dim=768,
    context_in_dim=4096,
    hidden_size=CONVROT_GROUP_SIZE,
    mlp_ratio=4.0,
    num_heads=2,
    depth=1,
    depth_single_blocks=1,
    axes_dim=[16, 56, 56],
    theta=10_000,
    qkv_bias=True,
    guidance_embed=True,
)

# What this repack quantizes: both `qkv`, both MLPs, every modulation `lin` -- and, notably, not
# `attn.proj`. `adaln`/embedders/final layer stay dense.
QUANTIZED = (
    "double_blocks.0.img_attn.qkv",
    "double_blocks.0.img_mlp.0",
    "double_blocks.0.img_mlp.2",
    "double_blocks.0.img_mod.lin",
    "double_blocks.0.txt_attn.qkv",
    "single_blocks.0.linear1",
    "single_blocks.0.linear2",
    "single_blocks.0.modulation.lin",
)


def _checkpoint(marker: dict | None = MARKER) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """A full state dict for the tiny geometry with `QUANTIZED` stored int8_tensorwise+convrot."""
    torch.manual_seed(0)
    with torch.device("cpu"):
        from invokeai.backend.flux.model import Flux

        reference = Flux(TINY)
    state_dict = {key: value.clone().to(torch.bfloat16) for key, value in reference.state_dict().items()}

    originals: dict[str, torch.Tensor] = {}
    for path in QUANTIZED:
        key = f"{path}.weight"
        weight = state_dict[key].float()
        originals[path] = weight
        payload = quantize_convrot(weight)
        state_dict[key], state_dict[f"{path}.weight_scale"] = payload.codes, payload.scale
        if marker is not None:
            state_dict[f"{path}.comfy_quant"] = comfy_quant_marker(marker)
    return state_dict, originals


SEAM = Seam(
    loader=FluxCheckpointModel,
    module=flux,
    compute_dtype=torch.bfloat16,
    # `_load_from_singlefile` never reaches the FP8 Storage pass, and the tests that do reach it
    # through `_load_model` install their own counter. Nothing here would read this stub, and a
    # stub nothing reads is one more thing to keep true.
    casts_fp8_storage=False,
)


def _driver(monkeypatch, tmp_path, state_dict: dict, header: dict | None = None, *, written: bool = False):
    """The loader over ``state_dict`` served in place of the file read, or with ``written`` over a real file."""
    checkpoint = tmp_path / "flux1-dev-int8-convrot.safetensors"
    if written:
        safetensors.torch.save_file(state_dict, str(checkpoint))
    else:
        # The seam serves the state dict below, but production still inspects the real safetensors header to
        # choose mmap versus pread. Keep that boundary exercised with a tiny valid file instead of a touch-only path.
        safetensors.torch.save_file(state_dict, str(checkpoint))
    config = Main_Checkpoint_FLUX_Config.model_construct(
        path=str(checkpoint), name="flux1-dev-int8", variant=FluxVariantType.Dev
    )

    def geometry(patch):
        patch.setattr(flux, "get_flux_transformers_params", lambda _variant: TINY)
        # Both spellings of the same decision: the module-level helper, and the loader method that
        # supersedes it once FP8 Storage counts as a consumer too. `raising=False` tolerates the
        # module symbol being gone.
        patch.setattr(flux, "should_keep_fp8_weights", lambda _device: False, raising=False)

    run = prepare(SEAM, monkeypatch, state_dict=None if written else state_dict, metadata=header, geometry=geometry)
    # An instance attribute shadows the method, which is what keeps this working either way.
    run.loader._keep_fp8_weights = lambda _config, _submodel=None: False
    return run, config


def _load(monkeypatch, tmp_path, state_dict, header: dict | None = None, *, written: bool = False):
    run, config = _driver(monkeypatch, tmp_path, state_dict, header, written=written)
    return run.load(config), run


def test_an_int8_checkpoint_stays_int8_and_un_rotates(monkeypatch, tmp_path) -> None:
    """The end state, not the decision.

    `Int8ConvrotLinear` holds the stored codes, which is the point -- the file's size is the
    resident size. The weight it reconstructs must also be the *un-rotated* one: a checkpoint sent
    down the fp8 path instead would be scaled but never derotated, which loads cleanly and
    generates noise.
    """
    state_dict, originals = _checkpoint()
    # One byte per code and the fp32 scale beside it; the markers are dropped; everything else at bf16. Charging the
    # codes two bytes evicts roughly twice what an 11.5 GiB file needs.
    pinned = {f"{path}.{suffix}" for path in QUANTIZED for suffix in ("weight", "weight_scale")}
    expected_reservation = sum(
        tensor.nelement() * (tensor.element_size() if key in pinned else torch.bfloat16.itemsize)
        for key, tensor in state_dict.items()
        if not key.endswith(".comfy_quant")
    )

    model, run = _load(monkeypatch, tmp_path, state_dict)

    assert run.reserved == [expected_reservation]
    for path in QUANTIZED:
        layer = model.get_submodule(path)
        assert isinstance(layer, Int8ConvrotLinear), path
        assert layer.weight.dtype is torch.int8, path
        assert layer.convrot is True, path
        # int8 keeps ~2 decimal digits, so this is "the rotation was undone", not a bit compare:
        # a weight left rotated is a different tensor entirely, not a rounder one.
        reconstructed = layer._dequantized_weight(torch.device("cpu"), torch.float32)
        original = originals[path]
        assert torch.allclose(reconstructed, original, rtol=0.05, atol=0.05 * original.abs().max()), path


def test_mxfp8_decode_is_refused_before_expanding_scales_when_host_room_is_exactly_short(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    state_dict, originals = _checkpoint(marker=None)
    for path in QUANTIZED:
        state_dict[f"{path}.weight"] = originals[path].bfloat16()
        del state_dict[f"{path}.weight_scale"]

    path = QUANTIZED[0]
    rows, columns = originals[path].shape
    state_dict[f"{path}.weight"] = torch.ones(rows, columns, dtype=FP8_DTYPE)
    state_dict[f"{path}.weight_scale"] = block_scale_grid(torch.full((rows, columns // 32), 127, dtype=torch.uint8))
    state_dict[f"{path}.comfy_quant"] = comfy_quant_marker({"format": "mxfp8"})
    run, config = _driver(monkeypatch, tmp_path, state_dict)
    decoded_bytes = (
        rows
        * (columns // 32)
        * (torch.float32.itemsize + torch.uint8.itemsize + 2 * torch.int32.itemsize + torch.float32.itemsize)
    )

    def make_room(_reserved: int, *, host_bytes_needed: int | None = None):
        return SimpleNamespace(ram_headroom_satisfied=host_bytes_needed != decoded_bytes)

    run.loader._ram_cache.make_room = MagicMock(side_effect=make_room)
    extracted = False
    original_extract = single_file_checkpoint.extract_fp8_scaled_layers

    def observe_extract(*args, **kwargs):
        nonlocal extracted
        extracted = True
        return original_extract(*args, **kwargs)

    monkeypatch.setattr(single_file_checkpoint, "extract_fp8_scaled_layers", observe_extract)

    with pytest.raises(MemoryError, match="Insufficient host memory"):
        run.load(config)

    assert extracted is False
    assert run.loader._ram_cache.make_room.call_args.kwargs == {"host_bytes_needed": decoded_bytes}


def test_the_biases_of_the_quantized_layers_survive(monkeypatch, tmp_path) -> None:
    """`qkv` and the modulation projections carry biases, and the swap has to keep them.

    `Int8ConvrotLinear` takes its bias from the checkpoint, so a swap that dropped it would leave
    every block's attention and modulation without its offset -- and still load.
    """
    state_dict, _ = _checkpoint()
    expected = {path: state_dict[f"{path}.bias"].clone() for path in QUANTIZED if f"{path}.bias" in state_dict}
    assert expected, "fixture carries no biases on the quantized layers"

    model, _ = _load(monkeypatch, tmp_path, state_dict)

    for path, bias in expected.items():
        assert torch.equal(model.get_submodule(path).bias.to(bias.dtype), bias), path


def test_a_checkpoint_that_declares_int8_only_in_its_header_still_loads(monkeypatch, tmp_path) -> None:
    """Per-layer markers are one of the two forms ComfyUI writes, and not the only one in the wild.

    A repack that declares its scheme in `_quantization_metadata` alone would otherwise be refused
    for a marker it never had to write.
    """
    state_dict, originals = _checkpoint(marker=None)
    header = {"_quantization_metadata": json.dumps({"layers": dict.fromkeys(QUANTIZED, MARKER)})}

    model, _ = _load(monkeypatch, tmp_path, state_dict, header=header)

    for path in QUANTIZED:
        layer = model.get_submodule(path)
        assert isinstance(layer, Int8ConvrotLinear), path
        # The marker *body* has to survive that route too, not just the layer name: a header that
        # arrived without `convrot` would build every layer unrotated, and an unrotated decode of a
        # rotated weight loads cleanly and generates noise.
        assert layer.convrot is True, path
        reconstructed = layer._dequantized_weight(torch.device("cpu"), torch.float32)
        original = originals[path]
        assert torch.allclose(reconstructed, original, rtol=0.05, atol=0.05 * original.abs().max()), path


def test_a_header_only_entry_without_convrot_loads_unrotated(monkeypatch, tmp_path) -> None:
    # FLUX predates the shared header rule, which refuses such an entry; here an absent `convrot` means unrotated.
    state_dict, originals = _checkpoint(marker=None)
    for path in QUANTIZED:
        weight = originals[path]
        scale = weight.abs().amax(dim=1, keepdim=True) / 127.0
        state_dict[f"{path}.weight"] = torch.clamp(torch.round(weight / scale), -128, 127).to(torch.int8)
        state_dict[f"{path}.weight_scale"] = scale.to(torch.float32)
    header = {"_quantization_metadata": json.dumps({"layers": dict.fromkeys(QUANTIZED, {"format": "int8_tensorwise"})})}

    model, _ = _load(monkeypatch, tmp_path, state_dict, header=header)

    for path in QUANTIZED:
        layer = model.get_submodule(path)
        assert isinstance(layer, Int8ConvrotLinear) and layer.convrot is False, path
        original = originals[path]
        reconstructed = layer._dequantized_weight(torch.device("cpu"), torch.float32)
        assert torch.allclose(reconstructed, original, rtol=0.05, atol=0.05 * original.abs().max()), path


def test_a_format_the_header_declares_is_named_in_the_refusal(monkeypatch, tmp_path) -> None:
    state_dict, _ = _checkpoint(marker=None)
    int4 = {"format": "int4_tensorwise", "convrot": True}
    header = {"_quantization_metadata": json.dumps({"layers": dict.fromkeys(QUANTIZED, int4)})}

    with pytest.raises(ValueError, match="marked 'int4_tensorwise', .* which FLUX does not load"):
        _load(monkeypatch, tmp_path, state_dict, header=header)


def test_a_per_layer_marker_wins_over_the_header(monkeypatch, tmp_path) -> None:
    # Only the per-layer marker can carry `convrot` and the group size, so where both are present it
    # decides how the weight is decoded. Deliberately the opposite of the fp8 hint merge beside it.
    state_dict, originals = _checkpoint(marker={**MARKER, "convrot": False})
    for path in QUANTIZED:
        weight = originals[path]
        scale = weight.abs().amax(dim=1, keepdim=True) / 127.0
        state_dict[f"{path}.weight"] = torch.clamp(torch.round(weight / scale), -128, 127).to(torch.int8)
        state_dict[f"{path}.weight_scale"] = scale.to(torch.float32)
    header = {"_quantization_metadata": json.dumps({"layers": dict.fromkeys(QUANTIZED, MARKER)})}

    model, _ = _load(monkeypatch, tmp_path, state_dict, header=header)

    assert model.get_submodule(QUANTIZED[0]).convrot is False


def test_a_header_that_names_a_layer_this_file_does_not_quantize_is_ignored(monkeypatch, tmp_path) -> None:
    """Stale metadata must not route a plain checkpoint into the int8 branch.

    A repack tool that left `_quantization_metadata` behind on a bf16 export would otherwise take
    the whole file down the int8 path and die at the swap, complaining about a missing
    `weight_scale` for a layer that was never quantized -- pointing at a header the user cannot see.
    """
    state_dict, originals = _checkpoint(marker=None)
    for path in QUANTIZED:
        del state_dict[f"{path}.weight_scale"]
        state_dict[f"{path}.weight"] = originals[path].to(torch.bfloat16)
    header = {"_quantization_metadata": json.dumps({"layers": dict.fromkeys(QUANTIZED, MARKER)})}

    model, _ = _load(monkeypatch, tmp_path, state_dict, header=header)

    assert not any(isinstance(module, Int8ConvrotLinear) for module in model.modules())


@pytest.mark.parametrize("packed", [False, True], ids=["unmarked_int8", "nvfp4"])
def test_a_quantized_weight_the_transformer_does_not_consume_is_tolerated(monkeypatch, tmp_path, packed) -> None:
    """A merged export bundles an encoder beside the transformer.

    Those keys are discarded by the non-strict load rather than cast, so they cannot become noise --
    the same reasoning `reject_foreign_quantization_scales` already applies to a foreign scale.
    Refusing the whole file for them would reject a checkpoint that loads correctly today.
    """
    state_dict, _ = _checkpoint()
    encoder_layer = "text_encoders.t5xxl.block.0.attn.q"
    if packed:
        payload, _ = nvfp4_signed_tensors(encoder_layer, torch.ones((128, 128), dtype=torch.bool))
        state_dict.update(payload)
    else:
        state_dict[f"{encoder_layer}.weight"] = torch.zeros(8, 8, dtype=torch.int8)

    model, _ = _load(monkeypatch, tmp_path, state_dict, written=True)

    assert isinstance(model.get_submodule(QUANTIZED[0]), Int8ConvrotLinear)


def test_nvfp4_in_the_transformer_is_refused_before_room_is_reserved(monkeypatch, tmp_path) -> None:
    state_dict, _ = _checkpoint()
    layer = "double_blocks.0.img_attn.qkv"
    packed, _ = nvfp4_signed_tensors(layer, torch.ones_like(state_dict[f"{layer}.weight"], dtype=torch.bool))
    state_dict.update(packed)
    run, config = _driver(monkeypatch, tmp_path, state_dict)

    with pytest.raises(ValueError, match=r"FLUX.*double_blocks\.0\.img_attn\.qkv.*does not support nvfp4"):
        run.load(config)

    assert run.reserved == []


def test_the_fp8_storage_pass_is_not_offered_an_int8_model(monkeypatch, tmp_path) -> None:
    """FP8 Storage is a per-model setting offered for every FLUX main model.

    On an int8 build the cast cannot reach the quantized weights at all, and what it *can* reach is
    the dense remainder the repack deliberately left bf16 -- the embedders and the final layer, 3.6%
    of the file. So it is skipped rather than allowed to spend e4m3 on the model's entry and exit.
    """
    from invokeai.backend.model_manager.taxonomy import SubModelType

    state_dict, _ = _checkpoint()
    calls: list[str] = []
    run, config = _driver(monkeypatch, tmp_path, state_dict)
    run.loader._apply_fp8_layerwise_casting = lambda model, *_args: calls.append("cast") or model

    # `_load_model`, not the seam's `_load_from_singlefile`: the FP8 Storage pass sits one level up.
    model = run.loader._load_model(config, SubModelType.Transformer)

    assert calls == []
    assert any(isinstance(module, Int8ConvrotLinear) for module in model.modules())


def test_a_dense_checkpoint_still_reaches_the_fp8_storage_pass(monkeypatch, tmp_path) -> None:
    # The other half: skipping for int8 must not skip for everything else, or the setting quietly
    # stops working for ordinary FLUX.1 checkpoints.
    from invokeai.backend.model_manager.taxonomy import SubModelType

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


def test_a_prefixed_checkpoint_is_refused_by_name_rather_than_loaded_without_its_hints(monkeypatch, tmp_path) -> None:
    """Why the header hints and the state dict cannot fall out of step on a checkpoint that loads.

    The hints are re-keyed into the stripped namespace unconditionally; the state dict is converted
    only when the bundle probe fires, and that probe looks for one key under `model.diffusion_model.`
    alone. So a `diffusion_model.`- or `net.`-prefixed file would keep its prefix while its hints
    lost theirs -- the header below names the prefixed layers, which is exactly the shape that would
    desync -- and every `full_precision_matrix_mult` would name nothing.

    It cannot bite, and the reason is upstream of this loader: `_validate_is_flux` admits a file only
    if `double_blocks.0.img_attn.norm.key_norm.scale` is present bare or under
    `model.diffusion_model.`, so a file in any other namespace never becomes a FLUX config at all.
    The loader's probe therefore cannot be narrower than what reaches it. Pinned here because the two
    refusals below are what a reader of this loader can see; the identification gate is not.
    """
    state_dict, _ = _checkpoint()
    prefixed = {f"diffusion_model.{key}": value for key, value in state_dict.items()}
    header = {"_quantization_metadata": json.dumps({"layers": {f"diffusion_model.{p}": MARKER for p in QUANTIZED}})}

    with pytest.raises(ValueError, match="keys need a conversion this loader did not apply"):
        _load(monkeypatch, tmp_path, prefixed, header=header)


def test_a_prefixed_dense_checkpoint_is_refused_for_want_of_every_parameter(monkeypatch, tmp_path) -> None:
    """The same file with no int8 install to catch it first. Either refusal alone is enough -- they
    are redundant, not each other's only line of defence -- and both are pinned because either is
    the kind of check a later change relaxes.

    What neither sees, and what would make the desync live, is a *new* state-dict prefix stripper on
    this path for a prefix `TRANSFORMER_KEY_PREFIXES` does not know.
    """
    state_dict, originals = _checkpoint(marker=None)
    for path in QUANTIZED:
        del state_dict[f"{path}.weight_scale"]
        state_dict[f"{path}.weight"] = originals[path].to(torch.bfloat16)
    prefixed = {f"diffusion_model.{key}": value for key, value in state_dict.items()}
    header = {
        "_quantization_metadata": json.dumps(
            {"layers": {f"diffusion_model.{p}": {"full_precision_matrix_mult": True} for p in QUANTIZED}}
        )
    }

    with pytest.raises(RuntimeError, match=r"missing \d+ parameter\(s\) that the model requires"):
        _load(monkeypatch, tmp_path, prefixed, header=header)


def test_the_components_bundled_beside_the_transformer_are_never_read(monkeypatch, tmp_path) -> None:
    """An all-in-one FLUX.1 file carries a VAE and text encoders under namespaces of their own. Read through ``pread``
    they would cost their size in process memory only to be dropped by the bundle conversion."""
    state_dict, _ = _checkpoint()
    transformer = {f"model.diffusion_model.{key}": value for key, value in state_dict.items()}
    bundled = {
        "vae.decoder.conv_in.weight": torch.ones(8, 8, dtype=torch.bfloat16),
        "text_encoders.clip_l.transformer.embeddings.weight": torch.ones(8, 8, dtype=torch.bfloat16),
    }
    log = record_reads(monkeypatch)

    model, _ = _load(monkeypatch, tmp_path, {**transformer, **bundled}, written=True)

    assert set(log.tensors) == set(transformer)
    assert isinstance(model.double_blocks[0].img_attn.qkv, Int8ConvrotLinear)
