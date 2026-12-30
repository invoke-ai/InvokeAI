"""LTX-2 LoRA conversion: does a published LoRA land on the modules it names?

The conversion's whole job is a rename, and a rename that goes wrong does not raise -- it produces
layer paths that resolve to nothing, and the LoRA silently applies zero layers. So the test that
matters crosses the seam: it converts the paths a real published LoRA carries and resolves every
one of them against a real ``LTX2VideoTransformer3DModel``.

The paths below are every distinct layer family of the 2.5 distilled accelerator
(``ltx-2.5-22b-distilled-lora-450``, 1660 layers over 48 blocks), with block indices collapsed to
one representative each. The weights themselves are not needed and are not downloaded: the model
is instantiated on the meta device and the tensors are zero-storage expansions.
"""

import pytest
import torch

from invokeai.backend.patches.lora_conversions.ltx2_lora_constants import (
    LTX2_LORA_TRANSFORMER_PREFIX,
    read_reference_downscale_factor,
)
from invokeai.backend.patches.lora_conversions.ltx2_lora_conversion_utils import (
    lora_model_from_ltx2_state_dict,
)

# (published path, rank, in_features, out_features) read from the released file.
PUBLISHED_LAYERS = (
    ("adaln_single.emb.timestep_embedder.linear_1", 256, 256, 4096),
    ("adaln_single.emb.timestep_embedder.linear_2", 450, 4096, 4096),
    ("adaln_single.linear", 450, 4096, 36864),
    ("audio_adaln_single.emb.timestep_embedder.linear_1", 256, 256, 2048),
    ("audio_adaln_single.emb.timestep_embedder.linear_2", 450, 2048, 2048),
    ("audio_adaln_single.linear", 450, 2048, 18432),
    ("audio_patchify_proj", 128, 128, 2048),
    ("audio_proj_out", 128, 2048, 128),
    ("audio_prompt_adaln_single.emb.timestep_embedder.linear_1", 256, 256, 2048),
    ("audio_prompt_adaln_single.emb.timestep_embedder.linear_2", 450, 2048, 2048),
    ("audio_prompt_adaln_single.linear", 450, 2048, 4096),
    ("av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1", 256, 256, 4096),
    ("av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2", 450, 4096, 4096),
    ("av_ca_a2v_gate_adaln_single.linear", 450, 4096, 4096),
    ("av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_1", 256, 256, 2048),
    ("av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2", 450, 2048, 2048),
    ("av_ca_audio_scale_shift_adaln_single.linear", 450, 2048, 8192),
    ("av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1", 256, 256, 2048),
    ("av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2", 450, 2048, 2048),
    ("av_ca_v2a_gate_adaln_single.linear", 450, 2048, 2048),
    ("av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1", 256, 256, 4096),
    ("av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2", 450, 4096, 4096),
    ("av_ca_video_scale_shift_adaln_single.linear", 450, 4096, 16384),
    ("patchify_proj", 128, 128, 4096),
    ("proj_out", 128, 4096, 128),
    ("prompt_adaln_single.emb.timestep_embedder.linear_1", 256, 256, 4096),
    ("prompt_adaln_single.emb.timestep_embedder.linear_2", 450, 4096, 4096),
    ("prompt_adaln_single.linear", 450, 4096, 8192),
    ("transformer_blocks.0.attn1.to_gate_logits", 32, 4096, 32),
    ("transformer_blocks.0.attn1.to_k", 450, 4096, 4096),
    ("transformer_blocks.0.attn1.to_out.0", 450, 4096, 4096),
    ("transformer_blocks.0.attn1.to_q", 450, 4096, 4096),
    ("transformer_blocks.0.attn1.to_v", 450, 4096, 4096),
    ("transformer_blocks.0.attn2.to_gate_logits", 32, 4096, 32),
    ("transformer_blocks.0.attn2.to_k", 450, 4096, 4096),
    ("transformer_blocks.0.attn2.to_out.0", 450, 4096, 4096),
    ("transformer_blocks.0.attn2.to_q", 450, 4096, 4096),
    ("transformer_blocks.0.attn2.to_v", 450, 4096, 4096),
    ("transformer_blocks.0.audio_attn1.to_gate_logits", 32, 2048, 32),
    ("transformer_blocks.0.audio_attn1.to_k", 450, 2048, 2048),
    ("transformer_blocks.0.audio_attn1.to_out.0", 450, 2048, 2048),
    ("transformer_blocks.0.audio_attn1.to_q", 450, 2048, 2048),
    ("transformer_blocks.0.audio_attn1.to_v", 450, 2048, 2048),
    ("transformer_blocks.0.audio_attn2.to_gate_logits", 32, 2048, 32),
    ("transformer_blocks.0.audio_attn2.to_k", 450, 2048, 2048),
    ("transformer_blocks.0.audio_attn2.to_out.0", 450, 2048, 2048),
    ("transformer_blocks.0.audio_attn2.to_q", 450, 2048, 2048),
    ("transformer_blocks.0.audio_attn2.to_v", 450, 2048, 2048),
    ("transformer_blocks.0.audio_ff.net.0.proj", 450, 2048, 8192),
    ("transformer_blocks.0.audio_ff.net.2", 450, 8192, 2048),
    ("transformer_blocks.0.audio_to_video_attn.to_gate_logits", 32, 4096, 32),
    ("transformer_blocks.0.audio_to_video_attn.to_k", 450, 2048, 2048),
    ("transformer_blocks.0.audio_to_video_attn.to_out.0", 450, 2048, 4096),
    ("transformer_blocks.0.audio_to_video_attn.to_q", 450, 4096, 2048),
    ("transformer_blocks.0.audio_to_video_attn.to_v", 450, 2048, 2048),
    ("transformer_blocks.0.ff.net.0.proj", 450, 4096, 16384),
    ("transformer_blocks.0.ff.net.2", 450, 16384, 4096),
    ("transformer_blocks.0.video_to_audio_attn.to_gate_logits", 32, 2048, 32),
    ("transformer_blocks.0.video_to_audio_attn.to_k", 450, 4096, 2048),
    ("transformer_blocks.0.video_to_audio_attn.to_out.0", 450, 2048, 2048),
    ("transformer_blocks.0.video_to_audio_attn.to_q", 450, 2048, 2048),
    ("transformer_blocks.0.video_to_audio_attn.to_v", 450, 4096, 2048),
)

PUBLISHED_LAYER_PATHS = tuple(path for path, _rank, _in, _out in PUBLISHED_LAYERS)


def _transformer_modules() -> dict[str, torch.nn.Module]:
    from diffusers import LTX2VideoTransformer3DModel

    from invokeai.backend.ltx2 import component_configs as cc

    with torch.device("meta"):
        model = LTX2VideoTransformer3DModel(**cc.LTX2_5_TRANSFORMER_CONFIG)
    return dict(model.named_modules())


def _z(*shape: int) -> torch.Tensor:
    """A zero-storage stand-in, so full-width LoRA shapes cost nothing to hold."""
    return torch.zeros(1, dtype=torch.float32).expand(shape)


def _published_state_dict(prefix: str = "diffusion_model.") -> dict[str, torch.Tensor]:
    """A LoRA shaped exactly like the published one, at the shapes read from the release."""
    state_dict: dict[str, torch.Tensor] = {}
    for path, rank, in_features, out_features in PUBLISHED_LAYERS:
        state_dict[f"{prefix}{path}.lora_A.weight"] = _z(rank, in_features)
        state_dict[f"{prefix}{path}.lora_B.weight"] = _z(out_features, rank)
    return state_dict


def test_every_published_layer_resolves_to_a_module_on_the_transformer() -> None:
    """The failure this exists for is silent: a path that resolves to nothing applies nothing."""
    modules = _transformer_modules()
    patch = lora_model_from_ltx2_state_dict(_published_state_dict())

    assert len(patch.layers) == len(PUBLISHED_LAYER_PATHS)
    for name, layer in patch.layers.items():
        assert name.startswith(LTX2_LORA_TRANSFORMER_PREFIX), name
        path = name[len(LTX2_LORA_TRANSFORMER_PREFIX) :]
        module = modules.get(path)
        assert isinstance(module, torch.nn.Linear), f"{path!r} is not a Linear on the transformer"
        # The patch has to be applicable, not merely addressable.
        assert layer.up.shape[0] == module.out_features, path
        assert layer.down.shape[1] == module.in_features, path


def test_the_official_names_the_2_0_map_misses_are_still_renamed() -> None:
    """Diffusers' own converter is written for LTX-2.0 and leaves the 2.5-only modulation heads
    alone; this repo's `finish_transformer_keys` completes them. Driving only the diffusers half
    would leave these pointing at modules that do not exist."""
    patch = lora_model_from_ltx2_state_dict(_published_state_dict())
    renamed = {name[len(LTX2_LORA_TRANSFORMER_PREFIX) :] for name in patch.layers}

    assert "audio_prompt_adaln.linear" in renamed
    assert "prompt_adaln.linear" in renamed
    # And the ones diffusers does handle, so a regression in either half is visible here.
    assert "time_embed.linear" in renamed
    assert "av_cross_attn_video_a2v_gate.linear" in renamed
    assert "proj_in" in renamed


@pytest.mark.parametrize(
    "prefix",
    ["", "diffusion_model.", "transformer.", "base_model.model.", "base_model.model.transformer."],
)
def test_the_peft_prefixes_seen_in_the_wild_all_strip(prefix: str) -> None:
    patch = lora_model_from_ltx2_state_dict(_published_state_dict(prefix=prefix))
    bare = lora_model_from_ltx2_state_dict(_published_state_dict(prefix=""))

    assert len(patch.layers) == len(PUBLISHED_LAYER_PATHS)
    # Stripped, not carried through: a left-over prefix would resolve onto no module.
    assert patch.layers.keys() == bare.layers.keys()


def test_an_unknown_layer_keeps_its_own_name_so_the_patcher_can_report_it() -> None:
    """A layer this architecture does not have must not be dropped and must not be renamed into
    something plausible: `LayerPatcher` logs the key it cannot resolve, and that log is only useful
    if the key is the one the file actually carried."""
    state_dict = _published_state_dict()
    state_dict["diffusion_model.transformer_blocks.0.invented_attn.to_q.lora_A.weight"] = _z(8, 4096)
    state_dict["diffusion_model.transformer_blocks.0.invented_attn.to_q.lora_B.weight"] = _z(4096, 8)

    patch = lora_model_from_ltx2_state_dict(state_dict)
    expected = f"{LTX2_LORA_TRANSFORMER_PREFIX}transformer_blocks.0.invented_attn.to_q"

    assert expected in patch.layers
    assert len(patch.layers) == len(PUBLISHED_LAYERS) + 1


def test_a_peft_lora_bias_file_converts_rather_than_being_refused() -> None:
    """PEFT's `lora_bias=True` emits a bias beside each pair. It is a real published shape, and the
    layer builder consumes it -- refusing it would reject a usable file at the point where the 22B
    transformer has already loaded."""
    state_dict = _published_state_dict()
    for path, _rank, _in, out_features in PUBLISHED_LAYERS[:3]:
        state_dict[f"diffusion_model.{path}.lora_B.bias"] = _z(out_features)

    patch = lora_model_from_ltx2_state_dict(state_dict)

    assert len(patch.layers) == len(PUBLISHED_LAYERS)


def test_half_a_low_rank_pair_is_named_rather_than_a_bare_keyerror() -> None:
    """A truncated or hand-edited file used to surface as `KeyError: 'lora_B.weight'` from deep in
    the patch build, with nothing saying which layer or why."""
    state_dict = _published_state_dict()
    victim = f"diffusion_model.{PUBLISHED_LAYERS[0][0]}.lora_B.weight"
    del state_dict[victim]

    with pytest.raises(ValueError, match="missing one half of its low-rank pair"):
        lora_model_from_ltx2_state_dict(state_dict)


def test_lycoris_variants_are_refused_by_name() -> None:
    state_dict = _published_state_dict()
    state_dict["diffusion_model.transformer_blocks.0.attn1.to_q.dora_scale"] = _z(4096)

    with pytest.raises(ValueError, match="LoKR/LoHA/DoRA"):
        lora_model_from_ltx2_state_dict(state_dict)


# (diffusers path, in_features, out_features) as a PEFT `PeftModel` around `LTX2VideoTransformer3DModel` names them.
DIFFUSERS_TOP_LEVEL_LAYERS = (
    ("time_embed.linear", 4096, 36864),
    ("audio_time_embed.linear", 2048, 18432),
    ("av_cross_attn_video_a2v_gate.linear", 4096, 4096),
    ("av_cross_attn_audio_v2a_gate.linear", 2048, 2048),
    ("av_cross_attn_video_scale_shift.linear", 4096, 16384),
    ("av_cross_attn_audio_scale_shift.linear", 2048, 8192),
    ("prompt_adaln.linear", 4096, 8192),
    ("audio_prompt_adaln.linear", 2048, 4096),
    ("proj_in", 128, 4096),
    ("audio_proj_in", 128, 2048),
)


@pytest.mark.parametrize("prefix", ["", "transformer.", "base_model.model.", "base_model.model.transformer."])
def test_diffusers_named_layers_keep_their_names_and_resolve(prefix: str) -> None:
    """Already the runtime names: the official -> diffusers rename must not touch them a second time."""
    modules = _transformer_modules()
    state_dict: dict[str, torch.Tensor] = {}
    for path, in_features, out_features in DIFFUSERS_TOP_LEVEL_LAYERS:
        state_dict[f"{prefix}{path}.lora_A.weight"] = _z(8, in_features)
        state_dict[f"{prefix}{path}.lora_B.weight"] = _z(out_features, 8)

    patch = lora_model_from_ltx2_state_dict(state_dict)

    paths = [name[len(LTX2_LORA_TRANSFORMER_PREFIX) :] for name in patch.layers]
    assert paths == [path for path, _in, _out in DIFFUSERS_TOP_LEVEL_LAYERS]
    for path, layer in zip(paths, patch.layers.values(), strict=True):
        module = modules.get(path)
        assert isinstance(module, torch.nn.Linear), f"{path!r} is not a Linear on the transformer"
        assert layer.up.shape[0] == module.out_features, path
        assert layer.down.shape[1] == module.in_features, path


def test_diffusers_named_layers_are_kept_out_of_the_rename(monkeypatch: pytest.MonkeyPatch) -> None:
    """The current rename tables happen to leave these names alone; the guard must not rely on that."""
    import diffusers.loaders.single_file_utils as single_file_utils

    def rename_everything(sd: dict[str, str]) -> dict[str, str]:
        return {f"renamed.{key}": value for key, value in sd.items()}

    monkeypatch.setattr(single_file_utils, "convert_ltx2_transformer_to_diffusers", rename_everything)
    official = "transformer_blocks.0.audio_attn1.to_q"
    state_dict: dict[str, torch.Tensor] = {}
    for path in (official, *(path for path, _in, _out in DIFFUSERS_TOP_LEVEL_LAYERS)):
        state_dict[f"base_model.model.{path}.lora_A.weight"] = _z(8, 16)
        state_dict[f"base_model.model.{path}.lora_B.weight"] = _z(16, 8)

    paths = [name[len(LTX2_LORA_TRANSFORMER_PREFIX) :] for name in lora_model_from_ltx2_state_dict(state_dict).layers]
    assert paths == [f"renamed.{official}", *(path for path, _in, _out in DIFFUSERS_TOP_LEVEL_LAYERS)]


@pytest.mark.parametrize(
    ("metadata", "factor"),
    [
        ({"model_version": "2.5", "reference_downscale_factor": "1"}, 1),
        ({"reference_downscale_factor": "2"}, 2),
        # The trainer's later name for it, and the whole float some tools write.
        ({"reference_spatial_scale_factor": "2.0", "reference_temporal_scale_factor": "1"}, 2),
        # musubi-tuner's name for it.
        ({"ss_reference_downscale_factor": "2"}, 2),
        # Not an IC-LoRA, or one published before the trainer recorded it.
        ({"model_version": "2.5"}, None),
    ],
)
def test_the_reference_scale_is_read_from_the_header(metadata: dict[str, str], factor: int | None) -> None:
    assert read_reference_downscale_factor(metadata, "ic-lora") == factor


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"reference_temporal_scale_factor": "2"}, "frame rate"),
        ({"reference_downscale_factor": "1.5"}, "whole number"),
        ({"reference_downscale_factor": "0"}, "whole number"),
        ({"reference_downscale_factor": "nan"}, "whole number"),
        ({"reference_downscale_factor": "inf"}, "whole number"),
        ({"reference_downscale_factor": "half"}, "whole number"),
    ],
)
def test_a_reference_scale_that_cannot_be_followed_is_refused(metadata: dict[str, str], message: str) -> None:
    """Guessing 1 would encode the reference at the wrong size and place it on the wrong part of the picture."""
    with pytest.raises(ValueError, match=message):
        read_reference_downscale_factor(metadata, "ic-lora")
