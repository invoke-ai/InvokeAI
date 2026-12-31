"""Which generation features each architecture declares."""

import pytest

from invokeai.app.invocations.baseinvocation import InvocationRegistry
from invokeai.backend.architectures import generative_bases
from invokeai.backend.architectures.facets.features import (
    ControlKind,
    FeaturesFacet,
    InstructionEditFacet,
    NegativePrompt,
)
from invokeai.backend.architectures.facets.modality import ModalityFacet
from invokeai.backend.architectures.registry import get
from invokeai.backend.model_manager.taxonomy import BaseModelType

# The node that owns width/height for each architecture. Bases absent from this map drive their
# dimensions from the latent tensor rather than from fields on a node.
DENOISE_NODE = {
    BaseModelType.SenseNova: "sensenova_denoise",
    BaseModelType.StableDiffusion3: "sd3_denoise",
    BaseModelType.CogView4: "cogview4_denoise",
    BaseModelType.Flux: "flux_denoise",
    BaseModelType.Flux2: "flux2_denoise",
    BaseModelType.Flux3: "flux3_denoise",
    BaseModelType.ZImage: "z_image_denoise",
    BaseModelType.ErnieImage: "ernie_image_denoise",
    BaseModelType.Ideogram4: "ideogram4_denoise",
    BaseModelType.QwenImage: "qwen_image_denoise",
    BaseModelType.Anima: "anima_denoise",
    BaseModelType.Krea2: "krea2_denoise",
    BaseModelType.QwenImage21: "qwen_image_2_1_denoise",
    BaseModelType.Wan: "wan_denoise",
    BaseModelType.MiniMaxH3: "minimax_h3_denoise",
    BaseModelType.MiniMaxH3Image: "minimax_h3_image_denoise",
    BaseModelType.MossImage: "moss_image_denoise",
}

# They all denoise in `denoise_latents`, which has no width field, so DENOISE_NODE leaves them out.
SD_BASES = (BaseModelType.StableDiffusion1, BaseModelType.StableDiffusion2, BaseModelType.StableDiffusionXL)


def test_every_architecture_declares_its_features() -> None:
    undeclared = sorted(b.value for b in generative_bases() if get(b, FeaturesFacet) is None)
    assert undeclared == []


def test_the_dimension_grid_matches_the_node_that_enforces_it() -> None:
    """The declared grid and the node's `multiple_of` are the same number, or the UI offers
    dimensions the graph will reject.

    Two independent sources today: the node's field constraint, and the frontend's own `dimensions.grid`.
    They agree for all thirteen bases the frontend knows; this pins the declaration to the node, which is
    the one that actually enforces it.
    """
    widths = {
        cls.get_type(): cls.model_json_schema()["properties"]["width"]
        for cls in InvocationRegistry.get_invocation_classes()
        if "width" in cls.model_json_schema().get("properties", {})
    }
    mismatched = []
    for base, node_type in DENOISE_NODE.items():
        facet = get(base, FeaturesFacet)
        assert facet is not None, base.value
        node_grid = widths[node_type].get("multipleOf")
        if node_grid != facet.dimension_grid:
            mismatched.append(f"{base.value}: declared {facet.dimension_grid}, {node_type} says {node_grid}")
    assert mismatched == []


def test_the_sd_family_grid_is_the_vae_compression() -> None:
    """SD has no width field to constrain — its grid follows from the VAE's 8x downscale."""
    for base in SD_BASES:
        facet = get(base, FeaturesFacet)
        assert facet is not None and facet.dimension_grid == 8, base.value


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("controlnet", {"sd-1", "sdxl", "flux"}),
        ("t2i_adapter", {"sd-1", "sdxl"}),
        ("control_lora", {"flux", "krea-2"}),
        ("z_image_control", {"z-image"}),
        ("anima_lllite", {"anima"}),
        ("qwen_image_control", {"qwen-image"}),
        ("flux2_control", {"flux2"}),
    ],
)
def test_control_kinds_match_the_frontend_policy(kind: ControlKind, expected: set[str]) -> None:
    """Lifted from the frontend's `isControlKindSupportedForBase`, which is four nested conditionals."""
    declared = {
        b.value for b in generative_bases() if (f := get(b, FeaturesFacet)) is not None and kind in f.control_kinds
    }
    assert declared == expected


def test_reference_images_and_the_conditions_on_them() -> None:
    """Qwen-Image and Anima are the bases whose answer depends on the variant: Qwen-Image takes
    reference images only as `edit`, Anima only on the Qwen3-conditioned releases the IP-Adapter was
    trained on (not Anima-3.8B's Qwen3.5 variant). Qwen-Image-2.1 is the only one whose answer depends
    on the encoder carrying a vision tower."""
    supported = {
        b.value for b in generative_bases() if (f := get(b, FeaturesFacet)) is not None and f.supports_reference_images
    }
    assert supported == {
        "flux",
        "flux2",
        "flux3",
        "sd-1",
        "sdxl",
        "qwen-image",
        "krea-2",
        "anima",
        "qwen-image-2-1",
        "minimax-h3-image",
    }

    needs_tower = {
        b.value
        for b in generative_bases()
        if (f := get(b, FeaturesFacet)) is not None and f.reference_images_require_vision_tower
    }
    assert needs_tower == {"qwen-image-2-1"}

    conditional = {
        b.value: f.reference_images_require_variant
        for b in generative_bases()
        if (f := get(b, FeaturesFacet)) is not None and f.reference_images_require_variant is not None
    }
    assert conditional == {"qwen-image": "edit", "anima": "anima_qwen3"}

    # Up to four images, attended together by `anima_denoise` (experimental: the adapter was trained on one).
    anima = get(BaseModelType.Anima, FeaturesFacet)
    assert anima is not None and anima.max_reference_images == 4

    # MiniMax-H3-Image reads up to sixteen references through its own text encoder's vision tower, which is part of
    # every install, so no variant or encoder check applies.
    h3_image = get(BaseModelType.MiniMaxH3Image, FeaturesFacet)
    assert h3_image is not None and h3_image.max_reference_images == 16


def test_instruction_edit_is_declared_by_exactly_these_bases() -> None:
    """Instruction edit is what the Edit workspace offers; accepting reference images is not enough."""
    declared = {
        b.value: f.instruction_edit
        for b in generative_bases()
        if (f := get(b, FeaturesFacet)) is not None and f.instruction_edit is not None
    }
    assert declared == {
        "flux2": InstructionEditFacet(requires_variant=None, img2img_start=False),
        "flux3": InstructionEditFacet(requires_variant=None, img2img_start=False),
        "minimax-h3-image": InstructionEditFacet(requires_variant=None, img2img_start=False),
        "qwen-image": InstructionEditFacet(requires_variant="edit", img2img_start=False),
        "qwen-image-2-1": InstructionEditFacet(requires_variant=None, img2img_start=False),
    }


def test_instruction_edit_is_declared_exactly_where_the_edit_mode_is() -> None:
    """The modality and the feature facet say the same thing: `edit` mode iff instruction_edit."""
    for base in generative_bases():
        features, modality = get(base, FeaturesFacet), get(base, ModalityFacet)
        has_edit_mode = modality is not None and "edit" in modality.modes
        has_facet = features is not None and features.instruction_edit is not None
        assert has_edit_mode == has_facet, base.value


def test_instruction_edit_needs_a_reference_image_for_the_source() -> None:
    with pytest.raises(ValueError, match="reference image"):
        FeaturesFacet(
            negative_prompt=NegativePrompt(visible=False, usage="never"),
            dimension_grid=16,
            instruction_edit=InstructionEditFacet(),
        )


def test_regional_guidance_and_its_negative_subset() -> None:
    """Both are served, and the frontend builds its regional graph from them: `supports_regional_guidance`
    decides whether a region reaches the graph at all, `regional_negative` whether its negative
    prompt and auto-negative do. A wrong declaration here is a region silently applied globally.

    Regional negative prompts are a strict subset: SD, Krea-2, Z-Image and Anima mask both
    prompt polarities. FLUX / FLUX.2 mask positive conditioning only.
    MOSS-Image, Ideogram 4 and FLUX.3 mask nothing: their regions become boxes in a JSON layout
    prompt, structured caption or box table, which has no negative counterpart.
    """
    regional = {
        b.value for b in generative_bases() if (f := get(b, FeaturesFacet)) is not None and f.supports_regional_guidance
    }
    negative = {b.value for b in generative_bases() if (f := get(b, FeaturesFacet)) is not None and f.regional_negative}
    assert regional == {
        "sd-1",
        "sd-2",
        "sdxl",
        "flux",
        "flux2",
        "krea-2",
        "z-image",
        "anima",
        "moss-image",
        "ideogram-4",
        "flux3",
    }
    assert negative == {"sd-1", "sd-2", "sdxl", "krea-2", "z-image", "anima"}
    assert negative < regional, "a regional negative prompt without regional guidance is meaningless"


def test_the_negative_prompt_policy_follows_the_guidance_model() -> None:
    """`cfg-gated` uses a negative prompt above CFG 1; `never` does not accept one."""
    by_usage: dict[str, set[str]] = {}
    for base in generative_bases():
        facet = get(base, FeaturesFacet)
        assert facet is not None
        by_usage.setdefault(facet.negative_prompt.usage, set()).add(base.value)

    assert by_usage["never"] == {"flux", "flux2", "ideogram-4", "minimax-h3", "minimax-h3-image", "sensenova"}
    assert by_usage["cfg-gated"] == {
        "anima",
        "flux3",
        "krea-2",
        "qwen-image",
        "qwen-image-2-1",
        "z-image",
        "ernie-image",
        "ltx-2",
        "moss-image",
    }
    # Nothing declares a visible box it never uses, or an invisible one it does.
    for base in generative_bases():
        facet = get(base, FeaturesFacet)
        assert facet is not None
        assert facet.negative_prompt.visible == (facet.negative_prompt.usage != "never"), base.value


def test_the_flux_family_labels_its_slider_guidance() -> None:
    """Calling a distilled guidance embedding "CFG" has misled users into expecting CFG behaviour."""
    labelled = {
        b.value
        for b in generative_bases()
        if (f := get(b, FeaturesFacet)) is not None and f.guidance_label == "Guidance"
    }
    assert labelled == {"flux", "flux2", "ideogram-4", "wan", "minimax-h3"}


def test_clip_skip_is_an_sd_1_and_2_feature_only() -> None:
    """The frontend offers no clip skip setting for SDXL."""
    with_clip_skip = {
        b.value: (f := get(b, FeaturesFacet)) and f.clip_skip_max
        for b in generative_bases()
        if (f := get(b, FeaturesFacet)) is not None and f.clip_skip_max is not None
    }
    assert with_clip_skip == {"sd-1": 12, "sd-2": 24}


def test_an_architecture_that_cannot_do_cfg_declares_no_cfg() -> None:
    """Architectures without true CFG must not declare a non-unit CFG default."""
    from invokeai.backend.architectures import resolve_default_settings

    contradictory = []
    for base in generative_bases():
        features = get(base, FeaturesFacet)
        settings = resolve_default_settings(base)
        if features is None or settings is None or settings.cfg_scale is None:
            continue

        # SenseNova uses true CFG against a fixed empty unconditional prompt.
        # It does not expose a user-configurable negative prompt.
        if base == BaseModelType.SenseNova:
            continue

        if features.negative_prompt.usage == "never" and settings.cfg_scale != 1.0:
            contradictory.append(f"{base.value}: cfg_scale={settings.cfg_scale} but negative prompt is 'never'")
    assert contradictory == []


def test_sensenova_uses_cfg_without_a_user_negative_prompt() -> None:
    """SenseNova's reference sampler uses an empty unconditional prompt."""
    from invokeai.backend.architectures import resolve_default_settings

    features = get(BaseModelType.SenseNova, FeaturesFacet)
    settings = resolve_default_settings(BaseModelType.SenseNova)

    assert features is not None
    assert features.negative_prompt.visible is False
    assert features.negative_prompt.usage == "never"
    assert features.guidance_label == "CFG"

    assert settings is not None
    assert settings.cfg_scale == 4.0


def test_scheduler_applies_to_graph_matches_the_node() -> None:
    """The flag must agree with whether the denoise node actually takes a `scheduler` field.

    `scheduler_applies_to_graph` drives whether the UI offers a scheduler dropdown at all. Declaring
    it False for a node that reads one hides a control the graph honours and pins every generation
    to whatever the node defaults to; declaring it True for a node without the field offers a
    dropdown that reaches nothing.

    ERNIE-Image shipped the first of those: `ernie_image_denoise` builds its sampler from
    `ERNIE_IMAGE_SCHEDULER_MAP[self.scheduler]`, but the facet omitted the flag and it defaulted to
    False. Thirteen of the fourteen agreed; nothing compared them, so the one that did not was
    invisible.
    """
    schedulers = {
        cls.get_type(): "scheduler" in cls.model_json_schema()["properties"]
        for cls in InvocationRegistry.get_invocation_classes()
    }

    disagreements = []
    for base, node_type in sorted(DENOISE_NODE.items(), key=lambda item: item[0].value):
        features = get(base, FeaturesFacet)
        if features is None or node_type not in schedulers:
            continue
        if schedulers[node_type] != features.scheduler_applies_to_graph:
            disagreements.append(
                f"{base.value}: {node_type} has scheduler field = {schedulers[node_type]}, "
                f"facet declares scheduler_applies_to_graph = {features.scheduler_applies_to_graph}"
            )
    assert disagreements == []


def test_cfg_rescale_is_declared_where_the_denoise_node_reads_it() -> None:
    """Declaring it False for a node that reads `cfg_rescale_multiplier` hides a control the graph honours and
    makes webv2 reset it to 0; declaring it True for a node without the field offers a slider that reaches nothing.
    """
    reads_rescale = {
        cls.get_type(): "cfg_rescale_multiplier" in cls.model_json_schema()["properties"]
        for cls in InvocationRegistry.get_invocation_classes()
    }
    denoise_nodes = {
        **DENOISE_NODE,
        **dict.fromkeys(SD_BASES, "denoise_latents"),
        BaseModelType.LTX2: "ltx2_denoise",
    }
    # The refiner pass also runs `denoise_latents`, but from the refiner's own settings, which have no CFG rescale.
    exempt = {BaseModelType.StableDiffusionXLRefiner}
    assert set(denoise_nodes) | exempt == set(generative_bases()), "map a new base to its denoise node or exempt it"

    disagreements = []
    for base, node_type in sorted(denoise_nodes.items(), key=lambda item: item[0].value):
        features = get(base, FeaturesFacet)
        assert features is not None, base.value
        if reads_rescale[node_type] != features.supports_cfg_rescale:
            disagreements.append(
                f"{base.value}: {node_type} reads cfg_rescale_multiplier = {reads_rescale[node_type]}, "
                f"facet declares supports_cfg_rescale = {features.supports_cfg_rescale}"
            )
    assert disagreements == []


def test_max_dimension_fits_the_grids_and_the_declared_defaults() -> None:
    """The largest offered side is on every grid the architecture uses and holds its own default sizes."""
    from invokeai.backend.architectures.facets.default_settings import DefaultSettingsFacet

    violations = []
    for base in generative_bases():
        features = get(base, FeaturesFacet)
        defaults = get(base, DefaultSettingsFacet)
        assert features is not None, base.value
        for grid in (features.dimension_grid, *features.dimension_grid_by_variant.values()):
            if features.max_dimension % grid:
                violations.append(f"{base.value}: max_dimension {features.max_dimension} is off the grid {grid}")
        if defaults is None:
            continue
        for settings in defaults.by_variant.values():
            for side in (settings.width, settings.height):
                if side is not None and side > features.max_dimension:
                    violations.append(f"{base.value}: default side {side} exceeds max_dimension")
    assert violations == []


def test_max_dimension_matches_the_bound_on_the_denoise_node() -> None:
    """A node with an `le` on width/height is the authority, and the facet repeats it; a node without one
    accepts anything, so the facet must stay at the 4096 default until the node is bounded too."""
    nodes = {
        cls.get_type(): cls.model_json_schema()["properties"] for cls in InvocationRegistry.get_invocation_classes()
    }
    mismatched = []
    for base, node_type in sorted(DENOISE_NODE.items(), key=lambda item: item[0].value):
        features = get(base, FeaturesFacet)
        if features is None or node_type not in nodes:
            continue
        for field_name in ("width", "height"):
            bound = nodes[node_type].get(field_name, {}).get("maximum")
            expected = 4096 if bound is None else bound
            if features.max_dimension != expected:
                mismatched.append(
                    f"{base.value}: {node_type}.{field_name} bound is {bound}, facet max_dimension is {features.max_dimension}"
                )
    assert mismatched == []


def test_a_max_dimension_off_the_grid_is_rejected() -> None:
    from invokeai.backend.architectures.facets.features import NegativePrompt

    negative = NegativePrompt(visible=True, usage="always")
    with pytest.raises(ValueError, match="not a multiple"):
        FeaturesFacet(negative_prompt=negative, dimension_grid=16, max_dimension=4100)
    with pytest.raises(ValueError, match="positive"):
        FeaturesFacet(negative_prompt=negative, dimension_grid=16, max_dimension=0)
