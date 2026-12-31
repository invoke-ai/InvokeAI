"""Compare installed records with the variant cases in webv2's isLoraCompatibleWithModel."""

import pytest

from invokeai.backend.model_manager.configs.factory import AnyModelConfig, ModelConfigFactory
from invokeai.backend.model_manager.taxonomy import ModelType, Qwen3VariantType
from invokeai.mcp.model_compatibility import is_local_model, model_compatibility
from tests.fixtures.model_roles import text_llm_qwen3_folder


def _record(kind: str, base: str, variant: str | None = None, format: str = "checkpoint", **fields) -> AnyModelConfig:
    if variant is not None:
        fields["variant"] = variant
    return ModelConfigFactory.from_dict(
        dict(
            type=kind,
            base=base,
            format=format,
            name="same name",
            path="private/file",
            hash="blake3:test",
            source="private/file",
            source_type="path",
            file_size=1024,
            **fields,
        )
    )


@pytest.mark.parametrize(
    ("base", "variant", "target", "expected"),
    [
        ("wan", "t2v_a14b", "a14b", "compatible"),
        ("wan", "i2v_a14b", "a14b", "compatible"),
        ("wan", "ti2v_5b", "a14b", "incompatible"),
        ("wan", "ti2v_5b", "5b", "compatible"),
        ("wan", "i2v_a14b", "5b", "incompatible"),
        ("wan", "ti2v_5b", None, "unknown"),
        ("flux2", "klein_4b", "klein_4b", "compatible"),
        ("flux2", "klein_9b", "klein_4b", "incompatible"),
        ("flux2", "klein_4b_base", "klein_4b", "incompatible"),
        ("flux2", "dev", None, "unknown"),
        ("sd-3", "sd3_large", "sd3_large", "compatible"),
        ("sd-3", "sd3_medium", "sd3_large", "incompatible"),
        ("sd-3", None, "sd3_medium", "unknown"),
        ("sd-3", "sd3_medium", None, "unknown"),
    ],
)
def test_lora_variant_match(base, variant, target, expected):
    status, reason = model_compatibility(_record("lora", base, target, "lycoris"), _record("main", base, variant))
    assert status == expected
    assert "variant" in reason.lower()


@pytest.mark.parametrize("kind", ["lora", "controlnet", "ip_adapter"])
def test_sd_components_match_the_selected_architecture(kind):
    main = _record("main", "sd-1", "normal", prediction_type="epsilon")
    fmt = "lycoris" if kind == "lora" else "checkpoint"
    assert model_compatibility(_record(kind, "sd-1", format=fmt), main)[0] == "compatible"
    assert model_compatibility(_record(kind, "sdxl", format=fmt), main)[0] == "incompatible"


def test_flux2_controlnet_only_fits_dev():
    control = _record("controlnet", "flux2")
    assert model_compatibility(control, _record("main", "flux2", "dev"))[0] == "compatible"
    assert model_compatibility(control, _record("main", "flux2", "klein_9b"))[0] == "incompatible"


def test_encoder_matches_an_additional_role_and_its_own_variant():
    main = _record("main", "flux2", "klein_4b_base")
    assert model_compatibility(text_llm_qwen3_folder("4b"), main)[0] == "compatible"
    assert model_compatibility(text_llm_qwen3_folder("8b", Qwen3VariantType.Qwen3_8B), main)[0] == "incompatible"
    assert model_compatibility(text_llm_qwen3_folder("no-role", None), main)[0] != "compatible"


def test_distinct_encoder_types_and_variant_requirements():
    wan = _record("main", "wan", "ti2v_5b")
    flux = _record("main", "flux", "dev")
    wan_t5 = _record("wan_t5_encoder", "any", format="wan_t5_encoder")
    assert model_compatibility(wan_t5, wan)[0] == "compatible"
    assert model_compatibility(wan_t5, flux)[0] == "incompatible"
    assert model_compatibility(_record("t5_encoder", "any"), wan)[0] == "incompatible"
    assert model_compatibility(_record("clip_embed", "any", "large"), flux)[0] == "compatible"
    assert model_compatibility(_record("clip_embed", "any", "gigantic"), flux)[0] == "incompatible"


def test_vae_matches_cross_family_and_variant_specific_latent_channels():
    wan = _record("main", "wan", "ti2v_5b")
    anima = _record("main", "anima", "anima_qwen3")
    vae16 = _record("vae", "wan", latent_channels=16)
    vae48 = _record("vae", "wan", latent_channels=48)
    assert model_compatibility(vae16, anima)[0] == "compatible"
    assert model_compatibility(vae48, anima)[0] == "incompatible"
    assert model_compatibility(vae16, wan)[0] == "incompatible"
    assert model_compatibility(vae48, wan)[0] == "compatible"


def test_requested_role_cannot_borrow_compatibility_from_a_different_role():
    main = _record("main", "flux2", "klein_4b")
    llm = text_llm_qwen3_folder("4b")
    assert model_compatibility(llm, main, ModelType.Qwen3Encoder)[0] == "compatible"
    assert model_compatibility(llm, main, ModelType.TextLLM)[0] != "compatible"
    assert model_compatibility(llm, main, ModelType.LoRA)[0] == "incompatible"


def test_video_encoders_distinguish_specialized_files_from_generic_ones():
    ltx = _record("main", "ltx-2", "ltx2_dev", generation="2.5")
    h3 = _record("main", "minimax-h3-image")
    assert model_compatibility(_record("gemma4_encoder", "ltx-2", format="gguf_quantized"), ltx)[0] == "compatible"
    assert model_compatibility(_record("qwen3_vl_encoder", "minimax-h3"), h3)[0] == "compatible"
    assert model_compatibility(_record("qwen3_vl_encoder", "any", "qwen3_vl_8b"), h3)[0] == "incompatible"


def test_ip_adapter_obeys_architecture_variant_restriction():
    adapter = _record("ip_adapter", "anima")
    assert model_compatibility(adapter, _record("main", "anima", "anima_qwen3"))[0] == "compatible"
    assert model_compatibility(adapter, _record("main", "anima", "anima_qwen35"))[0] == "incompatible"


def test_matching_base_alone_does_not_identify_another_main_as_a_component():
    main = _record("main", "sd-1", "normal", prediction_type="epsilon")
    assert model_compatibility(_record("main", "sd-1", "normal", prediction_type="epsilon"), main)[0] == "unknown"


def test_external_provider_is_excluded_from_local_components():
    external = _record(
        "external_image_generator",
        "external",
        format="external_api",
        provider_id="p",
        provider_model_id="m",
        capabilities={},
    )
    main = _record("main", "flux", "dev")
    assert is_local_model(main)
    assert not is_local_model(external)
    assert model_compatibility(external, main)[0] == "incompatible"


def test_unscoped_role_does_not_claim_any_target_architecture():
    candidate = _record("text_llm", "any", format="diffusers", roles=[{"type": "lora"}])
    main = _record("main", "sd-1", "normal", prediction_type="epsilon")
    assert model_compatibility(candidate, main, ModelType.LoRA)[0] == "unknown"
    assert model_compatibility(_record("t5_encoder", "any"), main)[0] == "unknown"


def test_component_source_cannot_anchor_discovery():
    source = _record("main", "minimax-h3-image", format="diffusers", components_only=True)
    assert model_compatibility(_record("qwen3_vl_encoder", "minimax-h3"), source)[0] == "incompatible"


def test_flux2_uses_distinct_encoder_families_by_variant():
    mistral = _record("mistral_encoder", "any", "mistral3_24b")
    dev = _record("main", "flux2", "dev")
    assert model_compatibility(mistral, dev)[0] == "compatible"
    assert model_compatibility(mistral, _record("main", "flux2", "klein_4b"))[0] == "incompatible"
    assert model_compatibility(_record("mistral_encoder", "any", "ministral3_3b"), dev)[0] == "incompatible"
    assert model_compatibility(text_llm_qwen3_folder("4b"), dev)[0] == "incompatible"


def test_control_lora_is_not_a_regular_lora():
    control = _record("control_lora", "flux", format="lycoris")
    main = _record("main", "flux", "dev")
    assert model_compatibility(control, main)[0] == "compatible"
    assert model_compatibility(control, main, ModelType.LoRA)[0] == "incompatible"


def test_minimax_h3_anchors_on_the_folder_even_when_it_needs_a_transformer_override():
    encoder = _record("qwen3_vl_encoder", "minimax-h3")
    folder = _record("main", "minimax-h3", "ref2va", "diffusers", components_only=True)
    transformer = _record("main", "minimax-h3", "ref2va", pruned=True)
    assert model_compatibility(encoder, folder)[0] == "compatible"
    assert model_compatibility(encoder, transformer)[0] == "incompatible"


def test_ideogram_unconditional_branch_cannot_anchor_discovery():
    encoder = _record("qwen3_vl_encoder", "any", "qwen3_vl_8b")
    conditional = _record("main", "ideogram-4", branch="conditional")
    unconditional = _record("main", "ideogram-4", format="gguf_quantized", branch="unconditional")
    assert model_compatibility(encoder, conditional)[0] == "compatible"
    assert model_compatibility(encoder, unconditional)[0] == "incompatible"


def test_plain_flux_diffusers_folder_cannot_anchor_discovery():
    encoder = _record("t5_encoder", "any")
    assert model_compatibility(encoder, _record("main", "flux", "dev", "diffusers"))[0] == "incompatible"
    assert model_compatibility(encoder, _record("main", "flux", "dev", "sdnq_quantized"))[0] == "compatible"


@pytest.mark.parametrize(
    ("base", "variant", "expected", "wrong"),
    [
        ("krea-2", "krea2_turbo", "qwen3_vl_4b", "qwen3_vl_8b"),
        ("qwen-image-2-1", "qwen_image_21_base", "qwen3_vl_8b", "qwen3_vl_4b"),
    ],
)
def test_vision_tower_depends_on_the_correct_size_and_a_gguf_encoder(base, variant, expected, wrong):
    main = _record("main", base, variant)
    tower = _record("qwen3_vl_vision_tower", "any", expected, "gguf_quantized")
    other_size = _record("qwen3_vl_vision_tower", "any", wrong, "gguf_quantized")
    assert model_compatibility(other_size, main)[0] == "incompatible"
    status, reason = model_compatibility(tower, main)
    assert status == "unknown"
    assert "GGUF" in reason
