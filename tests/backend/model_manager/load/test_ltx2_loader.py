"""The LTX-2 loaders over toy checkpoints in the official key layout.

The transformer tests build the real ``LTX2VideoTransformer3DModel`` at toy size, write its weights
out under the *official* names (the inverse of the renames the loader applies) and hand that to the
loader: what is pinned is the whole conversion chain landing every tensor, the packed formats staying
packed under renamed paths too, and cache room being reserved before any weight widens -- the
contract the loader-seam driver records as ``order`` (reservations made before each observed step)
and ``dtypes_at_make_room`` (the working dict's dtypes when room was first made).
"""

import builtins
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch

from invokeai.backend.ltx2 import component_configs as cc
from invokeai.backend.ltx2.nvfp4_attention import NVFP4LTX2PerturbedAttnProcessor
from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.gemma4_encoder import Gemma4Encoder_Gemma4Encoder_LTX2_Config
from invokeai.backend.model_manager.configs.ltx2_duration_head import LTX2DurationHead_Checkpoint_Config
from invokeai.backend.model_manager.configs.main import Main_Checkpoint_LTX2_Config, Main_Diffusers_LTX2_Config
from invokeai.backend.model_manager.load import load_default
from invokeai.backend.model_manager.load.model_cache.memory_manager import GB, MappedSafetensors
from invokeai.backend.model_manager.load.model_loaders import ltx2
from invokeai.backend.model_manager.load.model_loaders.ltx2 import (
    LTX2CheckpointModel,
    LTX2DurationHeadLoader,
    LTX2FolderModel,
    LTX2Gemma4EncoderModel,
    _LTX2ComponentLoading,
)
from invokeai.backend.model_manager.taxonomy import LTX2VariantType, SubModelType
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from tests.backend.model_manager.conftest import patch_integrated_cuda
from tests.backend.model_manager.load.ltx2_transformer_fixture import (
    K_QUANT_TRANSFORMER,
    PREFIX,
    TINY_TRANSFORMER,
    official_name,
    run_forward,
    tiny_transformer,
    tiny_transformer_checkpoint,
)
from tests.fixtures.loader_seams import Seam, admission_cache, logged_info, prepare
from tests.fixtures.quantized_payloads import comfy_quant_marker, nvfp4_signed_tensors, quantize_convrot

COMPUTE_DTYPE = torch.bfloat16


def _tiny_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cc, "LTX2_5_TRANSFORMER_CONFIG", TINY_TRANSFORMER)


def _transformer_seam() -> Seam:
    return Seam(
        loader=LTX2CheckpointModel,
        module=ltx2,
        load_file_host=safetensors.torch,
        compute_dtype=COMPUTE_DTYPE,
        patches_device=True,
    )


def _checkpoint_config(
    tmp_path: Path,
    sd: dict[str, torch.Tensor],
    name: str = "ltx-2.5-22b-dev_diffusion_model.safetensors",
    metadata: dict[str, str] | None = None,
):
    """The config for a checkpoint written to disk for real: the header readers open the path
    themselves, so a served state dict alone would leave them reading an empty file."""
    path = tmp_path / name
    safetensors.torch.save_file(sd, path, metadata=metadata)
    return Main_Checkpoint_LTX2_Config.model_construct(
        path=str(path), name=path.stem, variant=LTX2VariantType.Dev, generation="2.5", fp8_storage=None
    )


# Layers whose official and diffusers spellings differ: what the side channel has to follow.
INT8_LAYER = "proj_in"  # official: patchify_proj
NVFP4_LAYER = "time_embed.emb.timestep_embedder.linear_1"  # official: adaln_single.…
FP8_LAYER = "transformer_blocks.0.attn1.to_q"


def _int8_checkpoint() -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    sd = tiny_transformer_checkpoint()
    key = official_name(f"{INT8_LAYER}.weight")
    dense = sd[key]
    scale = dense.abs().amax(dim=1, keepdim=True) / 127.0
    sd[key] = torch.round(dense / scale).clamp(-127, 127).to(torch.int8)
    sd[official_name(f"{INT8_LAYER}.weight_scale")] = scale.float()
    sd[official_name(f"{INT8_LAYER}.comfy_quant")] = comfy_quant_marker({"format": "int8_tensorwise", "convrot": False})
    return sd, dense


def _generated_fp8_checkpoint_for(
    layer: str = FP8_LAYER,
    *,
    code: int | None = None,
    scale_override: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, str], torch.Tensor, torch.Tensor]:
    sd = tiny_transformer_checkpoint()
    key = official_name(f"{layer}.weight")
    dense = sd[key]
    scale = (
        scale_override
        if scale_override is not None
        else (dense.float().abs().amax() / torch.finfo(torch.float8_e4m3fn).max).float()
    )
    codes = (
        torch.full(dense.shape, code, dtype=torch.uint8).view(torch.float8_e4m3fn)
        if code is not None
        else (dense.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    )
    sd[key] = codes
    sd[official_name(f"{layer}.weight_scale")] = scale.float()
    path = key.removeprefix(PREFIX).removesuffix(".weight")
    metadata = {
        "_quantization_metadata": json.dumps(
            {"layers": {path: {"format": "float8_e4m3fn", "invokeai_generated": True}}}
        )
    }
    return sd, metadata, codes, scale


def _generated_fp8_checkpoint() -> tuple[dict[str, torch.Tensor], dict[str, str], torch.Tensor, torch.Tensor]:
    return _generated_fp8_checkpoint_for()


def _dense_bf16_checkpoint(geometry: dict = TINY_TRANSFORMER) -> dict[str, torch.Tensor]:
    return {
        official_name(key): tensor if "scale_shift_table" in key else tensor.bfloat16()
        for key, tensor in tiny_transformer(geometry).state_dict().items()
    }


@pytest.mark.parametrize("stray_scales", [False, True], ids=["dense", "dense_with_stray_scales"])
def test_a_dense_bf16_file_loads_every_tensor_reserving_before_the_cast(monkeypatch, tmp_path, stray_scales) -> None:
    sd = tiny_transformer_checkpoint()
    reserved_bytes = sum(tensor.numel() * COMPUTE_DTYPE.itemsize for tensor in sd.values())
    if stray_scales:
        sd[official_name(f"{INT8_LAYER}.weight_scale")] = torch.tensor(0.25)
        sd[official_name(f"{INT8_LAYER}.input_scale")] = torch.tensor(0.5)
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)
    model = run.load(_checkpoint_config(tmp_path, sd))

    assert run.reservation_kwargs[-1]["source_tensors_mapped"] is True

    assert not any(p.is_meta for p in model.parameters())
    assert {p.dtype for p in model.parameters()} == {COMPUTE_DTYPE}
    assert model.config.use_keyframes_abs_pos_embedding is True
    assert run.casting_calls == 1, "a dense file is what the FP8 Storage policy applies to"
    assert run.reserved == [reserved_bytes]
    # The working dict still held the on-disk dtype when room was made: reserved for what will
    # exist, not for what was already made.
    assert set(run.dtypes_at_make_room.values()) == {torch.float32}


@pytest.mark.parametrize(
    ("loader_type", "variant", "prefix"),
    [(LTX2CheckpointModel, LTX2VariantType.Dev, PREFIX), (LTX2FolderModel, LTX2VariantType.Distilled, "")],
)
@pytest.mark.parametrize(
    "unrelated_quantization_metadata", [False, True], ids=["transformer-only", "bundled-component"]
)
def test_nvfp4_storage_packs_only_eligible_bf16_transformer_blocks(
    monkeypatch, tmp_path, loader_type, variant, prefix, unrelated_quantization_metadata
) -> None:
    folder = loader_type is LTX2FolderModel
    geometry = K_QUANT_TRANSFORMER if folder else TINY_TRANSFORMER
    monkeypatch.setattr(cc, "LTX2_5_TRANSFORMER_CONFIG", geometry)
    sd = {
        official_name(key, prefix): tensor if "scale_shift_table" in key else tensor.bfloat16()
        for key, tensor in tiny_transformer(geometry, keyframe_embedding=not folder).state_dict().items()
    }
    sd[prefix + "video_embeddings_connector.learnable_registers"] = torch.ones(4, dtype=torch.int8)
    path = tmp_path / f"ltx-2.5-{variant.value}.safetensors"
    metadata = None
    if unrelated_quantization_metadata:
        metadata = {
            "_quantization_metadata": json.dumps(
                {"layers": {"video_embeddings_connector.output_proj": {"format": "nvfp4"}}}
            )
        }
    safetensors.torch.save_file(sd, path, metadata=metadata)
    settings = MainModelDefaultSettings(weight_storage="nvfp4")
    if folder:
        config = Main_Diffusers_LTX2_Config.model_construct(
            path=str(tmp_path),
            components={"transformer": path.name},
            variant=variant,
            generation="2.5",
            default_settings=settings,
        )
    else:
        config = Main_Checkpoint_LTX2_Config.model_construct(
            path=str(path), variant=variant, generation="2.5", default_settings=settings
        )
    # Exercise a full forward in float32. Some Windows CPUs cannot run bf16 GEMM.
    dtype = torch.float32 if folder else torch.bfloat16
    seam = Seam(loader=loader_type, module=ltx2, entry="_load_model", compute_dtype=dtype, patches_device=True)
    run = prepare(seam, monkeypatch)
    monkeypatch.setattr(safetensors.torch, "load_file", lambda _path: pytest.fail("mapped the full dense file"))
    model = run.load(config, SubModelType.Transformer)

    assert model.config.use_keyframes_abs_pos_embedding is not folder
    assert not any(t.is_meta for t in model.state_dict().values())
    block = model.transformer_blocks[0]
    assert isinstance(block.attn1.processor, NVFP4LTX2PerturbedAttnProcessor)
    torch.testing.assert_close(block.scale_shift_table, sd[prefix + "transformer_blocks.0.scale_shift_table"].to(dtype))
    for layer in (block.attn1.to_q, block.attn2.to_out[0], block.ff.net[0].proj, block.ff.net[2]):
        assert isinstance(layer, NVFP4Linear)
        assert layer.native_ineligibility_reason is None
    for name in (NVFP4_LAYER, "transformer_blocks.0.attn1.to_gate_logits"):
        layer = model.get_submodule(name)
        assert isinstance(layer, torch.nn.Linear)
        torch.testing.assert_close(layer.weight, sd[official_name(f"{name}.weight", prefix)].to(dtype))
    assert run.casting_calls == 0
    assert run.reservation_kwargs[-1]["source_tensors_mapped"] is False
    assert run.reserved[0] == sum(t.nbytes for t in model.state_dict().values())
    # Every packed layer was converted from a dense weight, and the line counts them (not zero, as when the count
    # is taken after the install has emptied the payloads).
    packed = sum(isinstance(module, NVFP4Linear) for module in model.modules())
    (line,) = [line for line in logged_info(run.loader._logger) if "marked nvfp4" in line]
    assert (
        f"kept {packed} of {packed} marked nvfp4 layer(s) packed ({packed} converted from dense weights); "
        f"decoded 0 to {str(dtype).removeprefix('torch.')}." in line
    )
    if folder:
        for layer in (block.audio_attn1.to_q, block.audio_ff.net[2], block.audio_to_video_attn.to_v):
            assert isinstance(layer, NVFP4Linear)
            assert layer.native_ineligibility_reason is None
        assert all(output.isfinite().all() for output in run_forward(model, geometry))
    else:
        # A 32-wide audio stream cannot fill NVFP4 tiles.
        torch.testing.assert_close(
            block.audio_attn1.to_q.weight, sd[prefix + "transformer_blocks.0.audio_attn1.to_q.weight"]
        )


def test_nvfp4_storage_does_not_pack_a_mixed_dtype_block_after_prefix_normalization(monkeypatch, tmp_path) -> None:
    sd = {k: v.bfloat16() for k, v in tiny_transformer_checkpoint().items()}
    key = "model.diffusion_model." + official_name("transformer_blocks.0.attn1.to_q.weight")
    sd[key] = sd.pop(official_name("transformer_blocks.0.attn1.to_q.weight")).half()
    config = _checkpoint_config(tmp_path, sd)
    config.default_settings = MainModelDefaultSettings(weight_storage="nvfp4")
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)

    model = run.load(config)

    layer = model.transformer_blocks[0].attn1.to_q
    assert isinstance(layer, torch.nn.Linear)
    assert layer.weight.dtype == COMPUTE_DTYPE


def test_scaled_fp8_storage_converts_only_unambiguous_bf16_transformer_blocks(monkeypatch, tmp_path) -> None:
    sd = _dense_bf16_checkpoint()
    config = _checkpoint_config(tmp_path, sd)
    config.default_settings = MainModelDefaultSettings(weight_storage="fp8_invokeai")
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: True)
    run = prepare(
        Seam(
            loader=LTX2CheckpointModel,
            module=ltx2,
            load_file_host=safetensors.torch,
            compute_dtype=COMPUTE_DTYPE,
            patches_device=True,
            casts_fp8_storage=False,
        ),
        monkeypatch,
        geometry=_tiny_geometry,
    )

    model = run.load(config)

    layer = model.get_submodule(FP8_LAYER)
    assert layer.weight.dtype is torch.float8_e4m3fn
    assert layer.weight_scale.dtype is torch.float32 and layer.weight_scale.numel() == 1
    assert layer._fp8_generated is True
    protected = model.get_submodule("transformer_blocks.0.attn1.to_gate_logits")
    assert isinstance(protected, torch.nn.Linear) and protected.weight.dtype is COMPUTE_DTYPE
    assert run.reservation_kwargs[-1]["source_tensors_mapped"] is False


@pytest.mark.parametrize("storage", ["default", "legacy-fp8", "int8", "nvfp4"])
def test_generated_scaled_fp8_copy_stays_scaled_without_a_second_cast(monkeypatch, tmp_path, storage) -> None:
    sd, metadata, _codes, _scale = _generated_fp8_checkpoint()
    settings = (
        MainModelDefaultSettings(fp8_storage=True)
        if storage == "legacy-fp8"
        else MainModelDefaultSettings(weight_storage=storage)
    )
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    config.default_settings = settings
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: True)
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda *_: pytest.fail("native matmul probe used"))
    run = prepare(
        Seam(
            loader=LTX2CheckpointModel,
            module=ltx2,
            load_file_host=safetensors.torch,
            compute_dtype=COMPUTE_DTYPE,
            patches_device=True,
            casts_fp8_storage=False,
        ),
        monkeypatch,
        state_dict=sd,
        geometry=_tiny_geometry,
    )

    model = run.load(config)

    layer = model.get_submodule(FP8_LAYER)
    assert layer.weight.dtype is torch.float8_e4m3fn
    assert layer._fp8_generated is True
    assert not layer._forward_pre_hooks
    assert run.loader._decision(config, SubModelType.Transformer).keep_checkpoint_fp8


@pytest.mark.parametrize("storage", ["default", "int8", "nvfp4"])
def test_generated_scaled_fp8_copy_folds_with_its_scale_when_storage_is_unsupported(
    monkeypatch, tmp_path, storage
) -> None:
    sd, metadata, codes, scale = _generated_fp8_checkpoint()
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    config.default_settings = MainModelDefaultSettings(weight_storage=storage)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: False)
    monkeypatch.setattr(load_default, "should_keep_fp8_weights", lambda *_: pytest.fail("native matmul probe used"))
    run = prepare(
        Seam(
            loader=LTX2CheckpointModel,
            module=ltx2,
            load_file_host=safetensors.torch,
            compute_dtype=COMPUTE_DTYPE,
            patches_device=True,
            casts_fp8_storage=False,
        ),
        monkeypatch,
        state_dict=sd,
        geometry=_tiny_geometry,
    )

    model = run.load(config)

    layer = model.get_submodule(FP8_LAYER)
    torch.testing.assert_close(layer.weight, (codes.float() * scale).to(COMPUTE_DTYPE))
    assert layer.weight.dtype is COMPUTE_DTYPE
    assert not hasattr(layer, "weight_scale")
    assert not run.loader._decision(config, SubModelType.Transformer).keep_checkpoint_fp8


@pytest.mark.parametrize("storage_supported", [False, True], ids=["folded", "retained"])
@pytest.mark.parametrize("code", [0x7F, 0xFF], ids=["positive_nan", "negative_nan"])
def test_generated_fp8_rejects_nan_codes_on_retained_and_folded_paths(
    monkeypatch, tmp_path, storage_supported, code
) -> None:
    sd, metadata, _codes, _scale = _generated_fp8_checkpoint_for(code=code)
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: storage_supported)
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)
    original_load_file = safetensors.torch.load_file
    observed_reservations: list[list[int]] = []

    def load_file(*args, **kwargs):
        observed_reservations.append(list(run.reserved))
        return original_load_file(*args, **kwargs)

    monkeypatch.setattr(safetensors.torch, "load_file", load_file)

    with pytest.raises(ValueError, match="E4M3FN NaN code"):
        run.load(config)

    assert observed_reservations and observed_reservations[0] == [0]


@pytest.mark.parametrize("storage_supported", [False, True], ids=["folded", "retained"])
def test_generated_fp8_rejects_nonfinite_decode_in_compute_dtype(monkeypatch, tmp_path, storage_supported) -> None:
    sd, metadata, _codes, _scale = _generated_fp8_checkpoint_for(
        code=0x7E, scale_override=torch.tensor(3.0e38, dtype=torch.float32)
    )
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: storage_supported)
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)

    with pytest.raises(ValueError, match="decodes to non-finite values in torch.bfloat16"):
        run.load(config)


@pytest.mark.parametrize("storage_supported", [False, True], ids=["folded", "retained"])
def test_generated_fp8_accepts_finite_value_near_compute_dtype_limit(monkeypatch, tmp_path, storage_supported) -> None:
    near_limit_scale = torch.tensor(3.38953e38 / 448, dtype=torch.float32)
    sd, metadata, codes, scale = _generated_fp8_checkpoint_for(code=0x7E, scale_override=near_limit_scale)
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: storage_supported)
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)

    model = run.load(config)

    layer = model.get_submodule(FP8_LAYER)
    if storage_supported:
        assert layer.weight.dtype is torch.float8_e4m3fn
        assert layer.weight_scale.dtype is torch.float32
    else:
        expected = (codes.float() * scale).to(COMPUTE_DTYPE)
        assert layer.weight.dtype is COMPUTE_DTYPE
        assert torch.isfinite(layer.weight).all()
        torch.testing.assert_close(layer.weight, expected)


@pytest.mark.parametrize(
    ("sidecar", "expected_error"),
    [
        ("alternate_scale", "unsupported or conflicting sidecar"),
        ("prefixed_scale_collision", "ambiguous normalized tensor key"),
        ("input_scale", "unsupported or conflicting sidecar"),
        ("weight_scale_2", "unsupported or conflicting sidecar"),
        ("weight_scale_inv", "unsupported or conflicting sidecar"),
        ("infix_scale_weight", "repeated or embedded tensor prefix"),
        ("infix_before_projection", "repeated or embedded tensor prefix"),
    ],
)
def test_generated_fp8_rejects_conflicting_or_unsupported_scale_sidecars_before_payload_read(
    monkeypatch, tmp_path, sidecar, expected_error
) -> None:
    sd, metadata, _codes, _scale = _generated_fp8_checkpoint()
    if sidecar == "alternate_scale":
        sd[official_name(f"{FP8_LAYER}.scale_weight")] = torch.tensor(123.0, dtype=torch.float16)
    elif sidecar == "prefixed_scale_collision":
        sd[f"{FP8_LAYER}.weight_scale"] = torch.tensor(456.0, dtype=torch.float32)
    elif sidecar == "input_scale":
        sd[official_name(f"{FP8_LAYER}.input_scale")] = torch.tensor(0.5, dtype=torch.float32)
    elif sidecar == "weight_scale_inv":
        sd[official_name(f"{FP8_LAYER}.weight_scale_inv")] = torch.tensor(0.5, dtype=torch.float32)
    elif sidecar == "infix_scale_weight":
        sd[f"{PREFIX}{PREFIX}{FP8_LAYER}.scale_weight"] = torch.tensor(123.0, dtype=torch.float16)
    elif sidecar == "infix_before_projection":
        key = f"transformer_blocks.0.attn1.{PREFIX}to_q.scale_weight"
        sd[official_name(key)] = torch.tensor(123.0, dtype=torch.float16)
    else:
        sd[official_name(f"{FP8_LAYER}.weight_scale_2")] = torch.tensor(0.5, dtype=torch.float32)
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)
    monkeypatch.setattr(
        safetensors.torch,
        "load_file",
        lambda *_args, **_kwargs: pytest.fail("invalid generated FP8 sidecar reached the tensor read"),
    )

    with pytest.raises(ValueError, match=expected_error):
        run.load(config)


@pytest.mark.parametrize("other_hint", [{}, {"full_precision_matrix_mult": True}, {"format": "int8_tensorwise"}])
@pytest.mark.parametrize("reverse", [False, True], ids=["generated_first", "other_first"])
def test_generated_fp8_rejects_metadata_alias_collisions_before_payload_read(
    monkeypatch, tmp_path, other_hint, reverse
) -> None:
    sd, _metadata, _codes, _scale = _generated_fp8_checkpoint()
    generated_path = f"{PREFIX}{FP8_LAYER}"
    entries = [
        (generated_path, {"format": "float8_e4m3fn", "invokeai_generated": True}),
        (FP8_LAYER, other_hint),
    ]
    if reverse:
        entries.reverse()
    metadata = {"_quantization_metadata": json.dumps({"layers": dict(entries)})}
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)
    monkeypatch.setattr(
        safetensors.torch,
        "load_file",
        lambda *_args, **_kwargs: pytest.fail("ambiguous generated FP8 metadata reached the tensor read"),
    )

    with pytest.raises(ValueError, match="ambiguous normalized quantization metadata paths"):
        run.load(config)


@pytest.mark.parametrize("storage_supported", [False, True], ids=["folded", "retained"])
@pytest.mark.parametrize("layer", [INT8_LAYER, "transformer_blocks.0.attn1.to_gate_logits"])
def test_generated_fp8_requires_the_dense_conversion_layer_policy(
    monkeypatch, tmp_path, storage_supported, layer
) -> None:
    sd, metadata, _codes, _scale = _generated_fp8_checkpoint_for(layer)
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: storage_supported)
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)
    monkeypatch.setattr(
        safetensors.torch,
        "load_file",
        lambda *_args, **_kwargs: pytest.fail("ineligible generated FP8 layer reached the tensor read"),
    )

    with pytest.raises(ValueError, match="outside eligible transformer blocks"):
        run.load(config)


def test_generated_fp8_ignores_sidecars_belonging_to_bundled_components(monkeypatch, tmp_path) -> None:
    sd, metadata, _codes, _scale = _generated_fp8_checkpoint()
    sd["model.diffusion_model.video_embeddings_connector.ignored.scale_weight"] = torch.tensor(
        123.0, dtype=torch.float16
    )
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: True)
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)

    model = run.load(config)

    assert model.get_submodule(FP8_LAYER).weight.dtype is torch.float8_e4m3fn


def test_dense_storage_skips_a_mixed_bf16_block(monkeypatch, tmp_path) -> None:
    sd = _dense_bf16_checkpoint()
    key = official_name(f"{FP8_LAYER}.weight")
    sd[key] = sd[key].half()
    config = _checkpoint_config(tmp_path, sd)
    config.default_settings = MainModelDefaultSettings(weight_storage="fp8_invokeai")
    monkeypatch.setattr(load_default, "_device_supports_fp8_storage", lambda *_: True)
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)

    model = run.load(config)

    assert isinstance(model.get_submodule(FP8_LAYER), torch.nn.Linear)
    assert model.get_submodule(FP8_LAYER).weight.dtype is COMPUTE_DTYPE


def test_malformed_generated_fp8_header_is_rejected_before_reading_weights(monkeypatch, tmp_path) -> None:
    sd, metadata, _codes, _scale = _generated_fp8_checkpoint()
    layers = json.loads(metadata["_quantization_metadata"])["layers"]
    path, hint = next(iter(layers.items()))
    hint["invokeai_generated"] = "true"
    metadata = {"_quantization_metadata": json.dumps({"layers": {path: hint}})}
    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)

    with pytest.raises(ValueError, match="malformed Invoke-generated FP8 metadata"):
        run.load(config)

    assert not run.reserved


def test_int8_storage_converts_bf16_transformer_blocks(monkeypatch, tmp_path) -> None:
    geometry = K_QUANT_TRANSFORMER
    monkeypatch.setattr(cc, "LTX2_5_TRANSFORMER_CONFIG", geometry)
    sd = _dense_bf16_checkpoint(geometry)
    config = _checkpoint_config(tmp_path, sd)
    config.default_settings = MainModelDefaultSettings(weight_storage="int8")
    run = prepare(_transformer_seam(), monkeypatch, geometry=lambda _m: None)

    model = run.load(config)

    assert isinstance(model.get_submodule(FP8_LAYER), Int8ConvrotLinear)
    protected = model.get_submodule("transformer_blocks.0.attn1.to_gate_logits")
    assert isinstance(protected, torch.nn.Linear) and protected.weight.dtype is COMPUTE_DTYPE
    assert run.casting_calls == 0


@pytest.mark.parametrize("source", ["int8", "nvfp4", "fp16", "precision_hint", "duplicate"])
def test_nvfp4_storage_preserves_other_releases_and_admits_the_mapped_read(monkeypatch, tmp_path, source) -> None:
    sd = {k: v.bfloat16() for k, v in tiny_transformer_checkpoint().items()}
    metadata = None
    if source == "int8":
        packed, _ = _int8_checkpoint()
        sd.update({k: v for k, v in packed.items() if "patchify_proj." in k})
    elif source == "nvfp4":
        key = official_name(NVFP4_LAYER)
        shape = sd.pop(key + ".weight").shape
        tensors, expected = nvfp4_signed_tensors(key, torch.randint(0, 2, shape, dtype=torch.bool))
        sd.update(tensors)
        metadata = {"_quantization_metadata": json.dumps({"layers": {key: {"format": "nvfp4"}}})}
    elif source == "fp16":
        sd = {k: v.half() for k, v in sd.items()}
    elif source == "duplicate":
        key = "transformer_blocks.0.attn1.to_q.weight"
        sd[key] = sd[official_name(key)].clone()
    else:
        metadata = {"full_precision_matrix_mult": "true"}

    config = _checkpoint_config(tmp_path, sd, metadata=metadata)
    config.default_settings = MainModelDefaultSettings(weight_storage="nvfp4")
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)
    load_file = safetensors.torch.load_file

    def load_after_admission(path):
        assert run.reserved == [path.stat().st_size]
        return load_file(path)

    monkeypatch.setattr(safetensors.torch, "load_file", load_after_admission)
    model = run.load(config)
    assert isinstance(model.transformer_blocks[0].attn1.to_q, torch.nn.Linear)
    if source == "int8":
        assert isinstance(model.proj_in, Int8ConvrotLinear)
    elif source == "nvfp4":
        layer = model.get_submodule(NVFP4_LAYER)
        assert isinstance(layer, NVFP4Linear)
        torch.testing.assert_close(layer._dequantized_weight(torch.device("cpu"), torch.float32), expected.float())


def test_an_int8_convrot_layer_stays_packed_under_its_renamed_path(monkeypatch, tmp_path) -> None:
    sd, dense = _int8_checkpoint()
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)
    model = run.load(_checkpoint_config(tmp_path, sd))

    layer = model.get_submodule(INT8_LAYER)
    assert isinstance(layer, Int8ConvrotLinear)
    assert layer.weight.dtype == torch.int8
    torch.testing.assert_close(
        layer._dequantized_weight(torch.device("cpu"), torch.float32), dense, atol=0.05, rtol=0.05
    )
    assert run.casting_calls == 0, "packed formats are never re-encoded by the FP8 Storage pass"
    # The shared int8 helper makes the reservation itself, before its own split and cast: what is
    # observable from outside is that the working dict still held the int8 codes when it did.
    assert run.reserved and torch.int8 in run.dtypes_at_make_room.values()


def test_a_header_named_nvfp4_layer_stays_packed_under_its_renamed_path(monkeypatch, tmp_path) -> None:
    sd = tiny_transformer_checkpoint()
    official = official_name(f"{NVFP4_LAYER}.weight")
    shape = tuple(sd.pop(official).shape)
    assert shape[0] % 128 == 0 and shape[1] % 64 == 0, "the toy layer must fit nvfp4's tiles"
    module_path = official[len("model.diffusion_model.") : -len(".weight")]
    tensors, expected = nvfp4_signed_tensors(module_path, torch.randint(0, 2, shape, dtype=torch.bool))
    sd.update({f"model.diffusion_model.{k}": v for k, v in tensors.items()})
    metadata = {"_quantization_metadata": json.dumps({"layers": {module_path: {"format": "nvfp4"}}})}
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)
    model = run.load(_checkpoint_config(tmp_path, sd, metadata=metadata))

    layer = model.get_submodule(NVFP4_LAYER)
    assert isinstance(layer, NVFP4Linear)
    torch.testing.assert_close(
        layer._dequantized_weight(torch.device("cpu"), torch.float32), expected.float(), atol=0.0, rtol=0.0
    )
    assert not any(p.is_meta for p in model.parameters())
    assert len(run.reserved) == 1


@pytest.mark.parametrize("reverse_metadata_order", [False, True], ids=["precision_alias_first", "plain_alias_first"])
def test_nvfp4_full_precision_alias_cannot_be_cleared_by_header_order(monkeypatch, tmp_path, reverse_metadata_order):
    sd = tiny_transformer_checkpoint()
    official = official_name(f"{NVFP4_LAYER}.weight")
    shape = tuple(sd.pop(official).shape)
    module_path = official[len("model.diffusion_model.") : -len(".weight")]
    tensors, _expected = nvfp4_signed_tensors(module_path, torch.randint(0, 2, shape, dtype=torch.bool))
    sd.update({f"model.diffusion_model.{key}": value for key, value in tensors.items()})
    entries = [
        (f"model.diffusion_model.{module_path}", {"format": "nvfp4", "full_precision_matrix_mult": True}),
        (module_path, {"format": "nvfp4"}),
    ]
    if reverse_metadata_order:
        entries.reverse()
    metadata = {"_quantization_metadata": json.dumps({"layers": dict(entries)})}
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)

    model = run.load(_checkpoint_config(tmp_path, sd, metadata=metadata))

    layer = model.get_submodule(NVFP4_LAYER)
    assert isinstance(layer, NVFP4Linear)
    assert layer.full_precision_matmul
    assert layer.native_ineligibility_reason == "static_hint"


@pytest.mark.parametrize(
    ("loader_type", "config_type"),
    [(LTX2CheckpointModel, Main_Checkpoint_LTX2_Config), (LTX2FolderModel, Main_Diffusers_LTX2_Config)],
)
def test_mapped_transformer_reserves_private_storage_for_layerwise_fp8(monkeypatch, tmp_path, loader_type, config_type):
    patch_integrated_cuda(monkeypatch, platform="win32")
    loader = object.__new__(loader_type)
    monkeypatch.setattr(loader, "get_size_fs", lambda *_: 18 * GB)
    monkeypatch.setattr(
        loader,
        "_decision",
        lambda config, *_: SimpleNamespace(layerwise_storage=config.default_settings.fp8_storage is True),
    )

    def estimate(fp8_storage, include_host=True):
        config = config_type.model_construct(
            path=str(tmp_path), default_settings=MainModelDefaultSettings(fp8_storage=fp8_storage)
        )
        return loader._get_load_size_estimates(config, tmp_path, SubModelType.Transformer, include_host=include_host)

    assert estimate(False) == (18 * GB, MappedSafetensors(18 * GB, GB))
    assert estimate(True) == (18 * GB, MappedSafetensors(18 * GB, 18 * GB))
    # The mapped read is reported without host admission too: every Windows device needs it for the commit check.
    assert estimate(False, include_host=False) == (18 * GB, MappedSafetensors(18 * GB, GB))


def test_transformer_does_not_reopen_the_file_while_its_weights_are_mapped(monkeypatch, tmp_path):
    config = _checkpoint_config(tmp_path, tiny_transformer_checkpoint())
    run = prepare(_transformer_seam(), monkeypatch, geometry=_tiny_geometry)
    read_weights = safetensors.torch.load_file

    def load_file(path):
        tensors = read_weights(path)
        monkeypatch.setattr(safetensors, "safe_open", lambda *_a, **_kw: pytest.fail("overlapping file mappings"))
        return tensors

    monkeypatch.setattr(safetensors.torch, "load_file", load_file)
    run.load(config)


def test_a_file_without_the_keyframe_embedding_builds_the_model_without_it(monkeypatch, tmp_path) -> None:
    sd = tiny_transformer_checkpoint(keyframe_embedding=False)
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)
    model = run.load(_checkpoint_config(tmp_path, sd))
    assert model.config.use_keyframes_abs_pos_embedding is False
    assert getattr(model, "keyframes_abs_pos_embedding", None) is None


def test_a_bare_key_file_loads_the_same_as_a_prefixed_one(monkeypatch, tmp_path) -> None:
    """Identification accepts both spellings, so the loader has to as well."""
    sd = tiny_transformer_checkpoint(prefix="")
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)
    model = run.load(_checkpoint_config(tmp_path, sd))
    assert not any(p.is_meta for p in model.parameters())


def test_bundled_component_tensors_are_ignored_not_refused(monkeypatch, tmp_path) -> None:
    sd = tiny_transformer_checkpoint()
    sd["vae.encoder.conv_in.conv.weight"] = torch.zeros(4, 4)
    sd["model.diffusion_model.video_embeddings_connector.learnable_registers"] = torch.zeros(4, 4)
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)
    model = run.load(_checkpoint_config(tmp_path, sd))
    assert not any(p.is_meta for p in model.parameters())
    assert any("ignoring 2 tensor" in str(call) for call in run.loader._logger.info.call_args_list)


def test_a_header_declared_unsupported_format_is_refused_before_the_tensor_read(monkeypatch, tmp_path) -> None:
    sd = tiny_transformer_checkpoint()
    header = {"_quantization_metadata": json.dumps({"layers": {"x": {"format": "fp8_scaled"}}})}
    config = _checkpoint_config(tmp_path, sd, metadata=header)
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)
    monkeypatch.setattr(safetensors.torch, "load_file", lambda _p: pytest.fail("the tensors were read"))
    with pytest.raises(ValueError, match="fp8_scaled"):
        run.load(config)
    assert run.reserved == []


def test_undeclared_float8_weights_are_refused_by_name(monkeypatch, tmp_path) -> None:
    sd = tiny_transformer_checkpoint()
    key = official_name("transformer_blocks.0.attn1.to_v.weight")
    sd[key] = sd[key].to(torch.float8_e4m3fn)
    run = prepare(_transformer_seam(), monkeypatch, state_dict=sd, geometry=_tiny_geometry)
    with pytest.raises(ValueError, match="float8"):
        run.load(_checkpoint_config(tmp_path, sd))
    assert run.reserved == []


# --- component folder ----------------------------------------------------------------------------


def _folder_loader(reserved: list[int] | None = None) -> LTX2FolderModel:
    loader = object.__new__(LTX2FolderModel)
    loader._ram_cache = admission_cache(
        make_room=lambda n, **_kwargs: reserved.append(n) if reserved is not None else None
    )
    loader._logger = SimpleNamespace(info=lambda *_a, **_k: None)
    loader._torch_device = torch.device("cpu")
    return loader


@pytest.mark.parametrize(
    ("loader_type", "source_dtype", "target_dtype", "expected_host_bytes"),
    [
        (LTX2FolderModel, torch.bfloat16, torch.float32, 12 * torch.float32.itemsize),
        (LTX2DurationHeadLoader, torch.bfloat16, torch.float32, 12 * torch.float32.itemsize),
        (LTX2FolderModel, torch.bfloat16, torch.bfloat16, 0),
    ],
    ids=["audio-components-fp32", "duration-head-fp32", "same-dtype-noop"],
)
def test_mapped_bf16_components_reserve_the_distinct_fp32_output(
    loader_type: type[_LTX2ComponentLoading],
    source_dtype: torch.dtype,
    target_dtype: torch.dtype,
    expected_host_bytes: int,
    tmp_path: Path,
) -> None:
    """Mapped BF16 sources remain file-backed while each dense component is widened to FP32."""
    from safetensors import safe_open

    path = tmp_path / "component.safetensors"
    safetensors.torch.save_file(
        {"first": torch.zeros(4, dtype=source_dtype), "second": torch.zeros(8, dtype=source_dtype)}, path
    )
    with safe_open(path, framework="pt", device="cpu") as file:
        sd = {key: file.get_tensor(key) for key in file.keys()}

    reservations: list[tuple[tuple[int, ...], dict[str, int]]] = []
    loader = object.__new__(loader_type)
    loader._ram_cache = admission_cache(make_room=lambda *args, **kwargs: reservations.append((args, kwargs)))
    loader._reserve_for_cast(sd, target_dtype)

    expected = 12 * target_dtype.itemsize
    assert reservations == [((expected,), {"host_bytes_needed": expected_host_bytes})]


@pytest.mark.parametrize(
    "header,declared_length",
    [
        (b'{"tensor": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}', None),
        (b'{"tensor": {"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}}', 1_000_000),
    ],
    ids=["truncated-json", "oversized-header"],
)
def test_connector_header_is_validated_before_filtered_payload_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, header: bytes, declared_length: int | None
) -> None:
    """Connector sizing must reject malformed headers before requesting their declared length."""
    path = tmp_path / "connectors.safetensors"
    path.write_bytes((declared_length or len(header)).to_bytes(8, "little") + header + b"\0" * 2)
    reads: list[int] = []
    original_open = builtins.open

    class _TrackedFile:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            self.file.__enter__()
            return self

        def __exit__(self, *args):
            return self.file.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.file, name)

        def read(self, size=-1):
            reads.append(size)
            return self.file.read(size)

    def tracked_open(*args, **kwargs):
        return _TrackedFile(original_open(*args, **kwargs))

    monkeypatch.setattr(builtins, "open", tracked_open)
    components = {
        "text_projection": path.name,
        "video_connector": path.name,
        "audio_connector": path.name,
    }
    config = Main_Diffusers_LTX2_Config.model_construct(path=str(tmp_path), components=components)

    with pytest.raises(ValueError, match="not a safetensors file"):
        _folder_loader().get_size_fs(config, tmp_path, SubModelType.Connectors)
    assert all(size <= len(header) for size in reads if size >= 0)


def _cpu(monkeypatch) -> None:
    monkeypatch.setattr(ltx2.TorchDevice, "choose_torch_device", staticmethod(lambda: torch.device("cpu")))
    monkeypatch.setattr(ltx2.TorchDevice, "choose_bfloat16_safe_dtype", staticmethod(lambda _d: torch.float32))


def test_a_components_only_folder_refuses_the_transformer_with_the_next_step(tmp_path) -> None:
    config = Main_Diffusers_LTX2_Config.model_construct(
        path=str(tmp_path),
        components={"video_vae": "v.safetensors", "audio_vae": "a.safetensors"},
        components_only=True,
    )
    with pytest.raises(ValueError, match="components-only"):
        _folder_loader()._load_model(config, SubModelType.Transformer)


def test_a_missing_component_names_what_to_install(tmp_path) -> None:
    config = Main_Diffusers_LTX2_Config.model_construct(path=str(tmp_path), components={"video_vae": "v.safetensors"})
    with pytest.raises(ValueError, match="vocoder"):
        _folder_loader()._load_model(config, SubModelType.Vocoder)


def test_a_component_file_deleted_after_install_is_named_not_tracebacked(tmp_path) -> None:
    config = Main_Diffusers_LTX2_Config.model_construct(path=str(tmp_path), components={"vocoder": "gone.safetensors"})
    with pytest.raises(ValueError, match="gone.safetensors"):
        _folder_loader()._load_model(config, SubModelType.Vocoder)


def test_the_text_encoder_is_not_the_folder_s_to_serve(tmp_path) -> None:
    config = Main_Diffusers_LTX2_Config.model_construct(path=str(tmp_path), components={})
    with pytest.raises(ValueError, match="Gemma-4"):
        _folder_loader()._load_model(config, SubModelType.TextEncoder)


@pytest.mark.parametrize(
    ("tensors", "match"),
    [
        ({"encoder.conv_in.conv.weight": torch.zeros(2, 2, dtype=torch.float8_e4m3fn)}, "float8"),
        (
            {
                "encoder.conv_in.conv.weight": torch.zeros(2, 2, dtype=torch.int8),
                "encoder.conv_in.conv.weight_scale": torch.ones(2, 1),
            },
            "int8",
        ),
    ],
)
def test_a_quantized_component_file_is_refused_before_any_room_is_made(monkeypatch, tmp_path, tensors, match) -> None:
    safetensors.torch.save_file(tensors, tmp_path / "v.safetensors")
    config = Main_Diffusers_LTX2_Config.model_construct(path=str(tmp_path), components={"video_vae": "v.safetensors"})
    _cpu(monkeypatch)
    reserved: list[int] = []
    with pytest.raises(ValueError, match=match):
        _folder_loader(reserved)._load_model(config, SubModelType.VAE)
    assert reserved == []


def test_the_folder_sizes_the_files_a_submodel_is_read_from(tmp_path) -> None:
    """`_load_and_cache` reserves `get_size_fs` before the read; a folder has no `<submodel>/` dir
    to size, so the read would otherwise land on an unreserved cache."""
    connector_files = {
        "p.safetensors": "text_embedding_projection.",
        "vc.safetensors": "video_embeddings_connector.",
        "ac.safetensors": "audio_embeddings_connector.",
    }
    expected_connector_bytes = 0
    for name, prefix in connector_files.items():
        matching = torch.zeros(5)
        unrelated = torch.zeros(100)
        safetensors.torch.save_file(
            {f"{prefix}matching": matching, "transformer_blocks.unrelated": unrelated}, tmp_path / name
        )
        expected_connector_bytes += matching.nelement() * matching.element_size()
    (tmp_path / "v.safetensors").write_bytes(b"\0" * 1000)
    config = Main_Diffusers_LTX2_Config.model_construct(
        path=str(tmp_path),
        components={
            "text_projection": "p.safetensors",
            "video_connector": "vc.safetensors",
            "audio_connector": "ac.safetensors",
            "video_vae": "v.safetensors",
        },
    )
    loader = _folder_loader()
    assert loader.get_size_fs(config, tmp_path, SubModelType.Connectors) == expected_connector_bytes
    assert loader.get_size_fs(config, tmp_path, SubModelType.VAE) == 1000
    assert loader.get_size_fs(config, tmp_path, SubModelType.Vocoder) == 0


def test_the_connectors_are_read_out_of_a_bundled_transformer_file_by_key(monkeypatch, tmp_path) -> None:
    """The official transformer files carry the two connectors beside the transformer; only the
    connector tensors are read, and the strict connector load never sees the rest."""
    from diffusers import LTX2TextConnectors

    tiny = {
        **cc.LTX2_5_CONNECTORS_CONFIG,
        "caption_channels": 4,
        "text_proj_in_factor": 2,
        "video_connector_num_attention_heads": 2,
        "video_connector_attention_head_dim": 4,
        "video_connector_num_layers": 1,
        "video_connector_num_learnable_registers": 2,
        "audio_connector_num_attention_heads": 2,
        "audio_connector_attention_head_dim": 2,
        "audio_connector_num_layers": 1,
        "audio_connector_num_learnable_registers": 2,
        "video_hidden_dim": 8,
        "audio_hidden_dim": 4,
    }
    monkeypatch.setattr(cc, "LTX2_5_CONNECTORS_CONFIG", tiny)
    torch.manual_seed(0)
    reference = LTX2TextConnectors(**tiny)
    official: dict[str, torch.Tensor] = {}
    for key, value in reference.state_dict().items():
        if key.startswith("video_text_proj_in."):
            official["text_embedding_projection.video_aggregate_embed." + key[len("video_text_proj_in.") :]] = value
        elif key.startswith("audio_text_proj_in."):
            official["text_embedding_projection.audio_aggregate_embed." + key[len("audio_text_proj_in.") :]] = value
        else:
            branch, rest = key.split(".", 1)
            rest = (
                rest.replace("transformer_blocks.", "transformer_1d_blocks.")
                .replace("norm_q", "q_norm")
                .replace("norm_k", "k_norm")
            )
            official[f"model.diffusion_model.{branch.replace('_connector', '_embeddings_connector')}.{rest}"] = value
    bundle = {**official, "model.diffusion_model.transformer_blocks.0.attn1.to_q.weight": torch.zeros(4, 4)}
    safetensors.torch.save_file(bundle, tmp_path / "bundle.safetensors")
    config = Main_Diffusers_LTX2_Config.model_construct(
        path=str(tmp_path),
        components={
            "transformer": "bundle.safetensors",
            "text_projection": "bundle.safetensors",
            "video_connector": "bundle.safetensors",
            "audio_connector": "bundle.safetensors",
        },
    )
    connector_bytes = sum(
        tensor.nelement() * tensor.element_size()
        for key, tensor in official.items()
        if ltx2.layout.strip_transformer_prefix(key).startswith(ltx2._CONNECTOR_KEY_PREFIXES)
    )
    assert _folder_loader().get_size_fs(config, tmp_path, SubModelType.Connectors) == connector_bytes
    _cpu(monkeypatch)
    read_paths: list[Path] = []
    read_checkpoint = ltx2.load_safetensors_checkpoint

    def count_checkpoint_reads(path, **kwargs):
        read_paths.append(Path(path))
        return read_checkpoint(path, **kwargs)

    monkeypatch.setattr(ltx2, "load_safetensors_checkpoint", count_checkpoint_reads)
    model = _folder_loader()._load_model(config, SubModelType.Connectors)
    torch.testing.assert_close(model.video_connector.learnable_registers, reference.video_connector.learnable_registers)
    assert read_paths == [tmp_path / "bundle.safetensors"]


def test_filtered_component_reads_owned_tensors_with_pread(monkeypatch, tmp_path) -> None:
    """A bundled connector read must not map the unrelated transformer payload."""
    from safetensors import safe_open as real_safe_open

    path = tmp_path / "bundle.safetensors"
    selected = "video_embeddings_connector.weight"
    unrelated = "transformer_blocks.0.weight"
    safetensors.torch.save_file({selected: torch.ones(2), unrelated: torch.ones(1024)}, path)
    backends: list[str | None] = []

    def tracked_safe_open(*args, **kwargs):
        backends.append(kwargs.get("backend"))
        return real_safe_open(*args, **kwargs)

    monkeypatch.setattr("safetensors.safe_open", tracked_safe_open)
    sd = ltx2._read_dense_component(
        path, "LTX-2 connector", SimpleNamespace(warning=lambda *_args: None), lambda key: key == selected
    )

    assert list(sd) == [selected]
    assert backends and set(backends) == {"pread"}


# --- Gemma-4 text tower --------------------------------------------------------------------------


def _tiny_gemma4_config():
    from transformers import Gemma4TextConfig

    return Gemma4TextConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        vocab_size=128,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=8,
        hidden_size_per_layer_input=0,
        vocab_size_per_layer_input=128,
        tie_word_embeddings=True,
    )


@pytest.fixture(params=["model.", "model.language_model."])
def gemma_folder(request, tmp_path: Path) -> SimpleNamespace:
    """The tower under either of the two prefixes the releases use, beside the tensors that are not
    the tower's (a vision tower, the tied head, a with-proj projection) and one int8 layer."""
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

    torch.manual_seed(0)
    config = _tiny_gemma4_config()
    config.intermediate_size = 256  # A rotated down projection eligible for INT8 compute without the hint.
    model = Gemma4TextModel(config)
    config_dict = {
        **config.to_dict(),
        "architectures": ["Gemma4UnifiedForCausalLM"],
        "model_type": "gemma4_unified_text",
    }
    (tmp_path / "config.json").write_text(json.dumps(config_dict))
    prefix = request.param
    sd = {f"{prefix}{k}": v.detach().clone() for k, v in model.state_dict().items()}
    layer = f"{prefix}layers.0.mlp.down_proj"
    payload = quantize_convrot(sd[f"{layer}.weight"])
    sd[f"{layer}.weight"], sd[f"{layer}.weight_scale"] = payload.codes, payload.scale
    sd[f"{layer}.comfy_quant"] = comfy_quant_marker(
        {"format": "int8_tensorwise", "convrot": True, "full_precision_matrix_mult": False}
    )
    header = {"layers": {layer: {"full_precision_matrix_mult": True}}}
    sd["hf_asset__video_aggregate_embed.weight"] = torch.zeros(4, 4)
    sd["model.vision_tower.patch_embedding.weight"] = torch.zeros(4, 4)
    sd["lm_head.weight"] = torch.zeros(128, 32)
    safetensors.torch.save_file(
        sd, tmp_path / "te.safetensors", metadata={"_quantization_metadata": json.dumps(header)}
    )
    return SimpleNamespace(root=tmp_path, reference=model)


def test_the_text_tower_loads_from_the_file_with_its_int8_layer_packed(monkeypatch, gemma_folder) -> None:
    _cpu(monkeypatch)
    loader = object.__new__(LTX2Gemma4EncoderModel)
    reserved: list[int] = []
    loader._ram_cache = admission_cache(make_room=lambda n, **_kwargs: reserved.append(n))
    loader._logger = SimpleNamespace(info=lambda *_a, **_k: None)
    config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(
        path=str(gemma_folder.root), subfolder="", weight_file="te.safetensors"
    )

    model = loader._load_model(config, SubModelType.TextEncoder)

    layer = model.layers[0].mlp.down_proj
    assert isinstance(layer, Int8ConvrotLinear) and layer.convrot
    assert layer.full_precision_matmul and not layer.int8_matmul_eligible
    assert not any(p.is_meta for p in model.parameters())
    assert reserved, "cache room is reserved for the tower"
    ids = torch.tensor([[2, 5, 9, 1]])
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True)
        ref = gemma_folder.reference(input_ids=ids, output_hidden_states=True)
    assert len(out.hidden_states) == 3, "every layer's hidden state, plus the embedding output"
    torch.testing.assert_close(out.hidden_states[-1], ref.hidden_states[-1], atol=0.2, rtol=0.05)


def _dense_gemma_file(root: Path, extra: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
    """A bf16 tower under the `model.` prefix, plus `extra`; returns the bare tower state dict as stored."""
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextModel

    torch.manual_seed(0)
    config = _tiny_gemma4_config()
    (root / "config.json").write_text(json.dumps(config.to_dict()))
    stored = {k: v.detach().to(torch.bfloat16) for k, v in Gemma4TextModel(config).state_dict().items()}
    safetensors.torch.save_file(
        {**{f"model.{k}": v for k, v in stored.items()}, **(extra or {})}, root / "te.safetensors"
    )
    return stored


def _load_gemma(monkeypatch, root: Path) -> tuple[torch.nn.Module, list[int]]:
    _cpu(monkeypatch)
    loader = object.__new__(LTX2Gemma4EncoderModel)
    reserved: list[int] = []
    loader._ram_cache = admission_cache(make_room=lambda n, **_kwargs: reserved.append(n))
    loader._logger = SimpleNamespace(info=lambda *_a, **_k: None)
    config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(
        path=str(root), subfolder="", weight_file="te.safetensors"
    )
    return loader._load_model(config, SubModelType.TextEncoder), reserved


def test_a_dense_text_tower_is_cast_to_the_compute_dtype_inside_one_reservation(monkeypatch, tmp_path) -> None:
    stored = _dense_gemma_file(tmp_path)

    model, reserved = _load_gemma(monkeypatch, tmp_path)

    assert {p.dtype for p in model.parameters()} == {torch.float32}
    for key, value in model.state_dict().items():
        if key in stored:
            assert torch.equal(value, stored[key].float()), key
    # The dict as it will be held: every tensor at the compute dtype, nothing else.
    assert reserved == [sum(t.nelement() * 4 for t in stored.values())]


def test_a_stray_weight_scale_beside_a_dense_tower_weight_is_refused_before_any_reservation(
    monkeypatch, tmp_path
) -> None:
    """The encoder decodes no fp8; a scale nothing consumes would leave its weight loaded unscaled."""
    _dense_gemma_file(tmp_path, {"model.layers.0.mlp.down_proj.weight_scale": torch.ones(())})

    with pytest.raises(ValueError, match="carries a quantization side channel"):
        _load_gemma(monkeypatch, tmp_path)


def test_the_tokenizer_comes_from_the_same_folder(monkeypatch, tmp_path) -> None:
    calls: list[Path] = []
    import transformers

    monkeypatch.setattr(
        transformers, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda p, **_k: calls.append(p) or "tok")
    )
    loader = object.__new__(LTX2Gemma4EncoderModel)
    config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(
        path=str(tmp_path), subfolder="gemma4-12b-ltx-v1", weight_file="te.safetensors"
    )
    assert loader._load_model(config, SubModelType.Tokenizer) == "tok"
    assert calls == [tmp_path / "gemma4-12b-ltx-v1"]


@pytest.fixture
def gemma4_tokenizer_folder(tmp_path: Path) -> Path:
    """A folder that draws transformers' Mistral-regex advice, as the released Gemma-4 encoder does on 5.10.

    Real transformers, no weights: no ``transformers_version``, so the heuristic cannot rule the folder
    out by version; a vocabulary over 100k with a pre-tokenizer, which is what gates the heuristic at
    all; and a Mistral ``model_type``, because transformers 5.24 skips a versionless local folder of
    any other type, the release's ``gemma4_unified_text`` included. Written here rather than mocked so
    the warnings are the ones transformers actually emits: a reworded message or a renamed kwarg has
    to fail a test instead of silently returning the advice.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers

    root = tmp_path / "gemma4-12b-ltx-v1"
    root.mkdir()
    tokenizer = Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(100_002)}, unk_token="t0"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "t0"})
    )
    (root / "config.json").write_text(
        json.dumps({"model_type": "mistral3", "architectures": ["Mistral3ForConditionalGeneration"]})
    )
    return root


@pytest.fixture
def transformers_warnings():
    """Every warning transformers emits, with its verbosity pinned so the capture cannot go empty."""
    import transformers

    logger = logging.getLogger("transformers")
    captured: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.levelno >= logging.WARNING:
                captured.append(record.getMessage())

    handler = Capture()
    previous = transformers.utils.logging.get_verbosity()
    transformers.utils.logging.set_verbosity_warning()
    logger.addHandler(handler)
    try:
        yield captured
    finally:
        logger.removeHandler(handler)
        transformers.utils.logging.set_verbosity(previous)


def test_the_release_s_mistral_regex_advice_is_declined(gemma4_tokenizer_folder, transformers_warnings):
    """The advice would mis-tokenize every prompt if taken. Loading the same folder directly is the
    baseline: it fires there, so an empty capture after the loader means it was answered, not that it
    never happens."""
    from transformers import AutoTokenizer

    direct = AutoTokenizer.from_pretrained(gemma4_tokenizer_folder, local_files_only=True)
    baseline = list(transformers_warnings)
    assert sum("fix_mistral_regex=True" in message for message in baseline) == 1

    transformers_warnings.clear()
    loader = object.__new__(LTX2Gemma4EncoderModel)
    config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(
        path=str(gemma4_tokenizer_folder.parent), subfolder="gemma4-12b-ltx-v1", weight_file="te.safetensors"
    )
    tokenizer = loader._load_model(config, SubModelType.Tokenizer)

    assert transformers_warnings == []
    # Declining the advice is not the same as taking it: the pre-tokenizer is the released one.
    assert str(tokenizer._tokenizer.pre_tokenizer) == str(direct._tokenizer.pre_tokenizer)


def test_the_encoder_sizes_its_weight_file_one_directory_down(tmp_path) -> None:
    nested = tmp_path / "gemma4-12b-ltx-v1"
    nested.mkdir()
    (nested / "te.safetensors").write_bytes(b"\0" * 5000)
    (nested / "tokenizer.json").write_bytes(b"\0" * 40)
    config = Gemma4Encoder_Gemma4Encoder_LTX2_Config.model_construct(
        path=str(tmp_path), subfolder="gemma4-12b-ltx-v1", weight_file="te.safetensors"
    )
    loader = object.__new__(LTX2Gemma4EncoderModel)
    assert loader.get_size_fs(config, tmp_path, SubModelType.TextEncoder) == 5000
    assert loader.get_size_fs(config, tmp_path, SubModelType.Tokenizer) == 40


def test_an_nvfp4_layer_missing_its_global_scale_is_refused_before_the_cache_is_evicted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The degraded half-state, at this seam rather than at the detector.

    A packed uint8 weight with a block-scale grid and no `weight_scale_2` is what a guard keyed on
    `weight_scale_2` -- the key the decode keys on -- lets straight through. `find_nvfp4_layers`
    refuses it and `test_nvfp4.py` pins that; what only a seam can answer is whether this loader
    reaches the detector before it asks the cache for room. Here a key conversion stands between the
    pop and the reservation, and nothing but their order keeps them that way round.
    """
    sd = tiny_transformer_checkpoint()
    target = official_name(f"{NVFP4_LAYER}.weight")[: -len(".weight")]
    rows, packed = sd[f"{target}.weight"].shape[0], sd[f"{target}.weight"].shape[1] // 2
    sd[f"{target}.weight"] = torch.zeros(rows, packed, dtype=torch.uint8)
    sd[f"{target}.weight_scale"] = torch.zeros(rows, packed // 8).to(torch.float8_e4m3fn)
    _tiny_geometry(monkeypatch)
    run = prepare(_transformer_seam(), monkeypatch)

    with pytest.raises(ValueError, match="with a weight_scale but no weight_scale_2"):
        run.load(_checkpoint_config(tmp_path, sd))

    assert run.reserved == []


def _duration_head_loader(reserved: list[int]) -> LTX2DurationHeadLoader:
    loader = object.__new__(LTX2DurationHeadLoader)
    loader._ram_cache = admission_cache(make_room=lambda n, **_kwargs: reserved.append(n))
    loader._logger = SimpleNamespace(info=lambda *_a, **_k: None, warning=lambda *_a, **_k: None)
    return loader


def test_the_duration_head_loads_widened_and_predicts_on_the_grid(monkeypatch, tmp_path) -> None:
    """A published (bf16) head loads in fp32 and answers through the exact calls the duration node makes.

    The node calls `forward` and `predict_num_frames` by keyword; driving an unstubbed head here is
    what catches diffusers renaming either, which the node's own tests (with a pinned regression)
    cannot.
    """
    from diffusers.pipelines.ltx2.duration_head import LTX2DurationHead

    torch.manual_seed(0)
    reference = LTX2DurationHead().eval()
    published = {key: value.to(torch.bfloat16).contiguous() for key, value in reference.state_dict().items()}
    safetensors.torch.save_file(published, tmp_path / "head.safetensors")
    _cpu(monkeypatch)
    reserved: list[int] = []
    config = LTX2DurationHead_Checkpoint_Config.model_construct(path=str(tmp_path / "head.safetensors"))

    head = _duration_head_loader(reserved)._load_model(config)

    assert all(p.dtype == torch.float32 and not p.is_meta for p in head.parameters())
    assert reserved, "cache room is reserved before the widening cast"
    video, audio = torch.randn(1, 16, 4096), torch.randn(1, 16, 2048, dtype=torch.bfloat16)
    reference.load_state_dict({key: value.float() for key, value in published.items()})
    with torch.no_grad():
        seconds = head(video_tokens=video, audio_tokens=audio)
        torch.testing.assert_close(seconds, reference(video_tokens=video, audio_tokens=audio))
        frames = head.predict_num_frames(
            video_tokens=video,
            audio_tokens=audio,
            frame_rate=24.0,
            temporal_compression_ratio=8,
            min_seconds=1.0,
            max_seconds=20.0,
        )
    assert (frames - 1) % 8 == 0 and 24 <= frames <= 481


def test_a_quantized_duration_head_is_refused_by_name(monkeypatch, tmp_path) -> None:
    """Same keys, float8 weights: upcast without their scales it would load and predict nonsense."""
    from diffusers.pipelines.ltx2.duration_head import LTX2DurationHead

    sd = {key: value.contiguous() for key, value in LTX2DurationHead().state_dict().items()}
    sd["video_input_proj.weight"] = sd["video_input_proj.weight"].to(torch.float8_e4m3fn)
    safetensors.torch.save_file(sd, tmp_path / "head.safetensors")
    _cpu(monkeypatch)
    reserved: list[int] = []
    config = LTX2DurationHead_Checkpoint_Config.model_construct(path=str(tmp_path / "head.safetensors"))

    with pytest.raises(ValueError, match="float8"):
        _duration_head_loader(reserved)._load_model(config)
    assert reserved == []
