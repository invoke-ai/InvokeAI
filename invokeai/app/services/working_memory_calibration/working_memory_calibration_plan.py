"""The cases a client runs to calibrate one model's working memory, and which other models that calibration moves.

Covered: the decode of main models whose decode node prices with one of the six AutoencoderKL estimators of
`backend/util/vae_working_memory.py` (`DECODE_LINES`), and standalone VAEs of those bases, calibrated by generating
with a compatible installed main model. Each case is a two-step text-to-image generation, which runs the whole
pipeline and ends in an untiled decode; image-to-image would add an encode, which v1 does not plan.
"""

import math
from collections.abc import Callable, Collection, Container, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Final, Optional

from invokeai.app.invocations.flux2.flux2_klein_model_loader import KLEIN_TO_QWEN3_VARIANT
from invokeai.app.invocations.model import is_self_contained_sdnq_flux1_pipeline, is_self_contained_sdnq_pipeline
from invokeai.app.services.working_memory_calibration.working_memory_calibration_common import (
    WorkingMemoryCalibrationCase,
    WorkingMemoryCalibrationDeviceClassRef,
    WorkingMemoryCalibrationPlan,
    WorkingMemoryCalibrationPlannedDecode,
    WorkingMemoryCalibrationRepetitions,
    WorkingMemoryCalibrationSharedModel,
)
from invokeai.backend.architectures import accepts_vae
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ClipVariantType,
    Flux2VariantType,
    FluxVariantType,
    MistralVariantType,
    ModelType,
    ModelVariantType,
    Qwen3VariantType,
)
from invokeai.backend.util.vae_working_memory import VAE_PRETILE_VRAM_FRACTION
from invokeai.backend.working_memory import user_fit
from invokeai.backend.working_memory.fingerprint import DeviceClass
from invokeai.backend.working_memory.fit import MIN_AREA_RATIO, EntryKey
from invokeai.backend.working_memory.platform import Platform
from invokeai.backend.working_memory.probe import calibration_reservation
from invokeai.backend.working_memory.spec import EstimatorSpec

ModelConfig = Any
"""An installed model's config. Read by attribute: `key`, `name`, `base`, `type`, and where present `variant` and
`cpu_only`."""

ReservationFunction = Callable[[str, int, int, str], int]
"""The reservation an untiled decode of (estimator, height, width, dtype) gets on the calibration device."""


@dataclass(frozen=True)
class DecodeLines:
    estimator: str
    dtypes: tuple[str, ...] = ()
    """The dtypes the decode runs in, where they are fixed. Where the node casts the VAE (`vaePrecision`), each is a
    case. Empty: the VAE's loader decides (`decode_dtypes`)."""
    precision_setting: bool = False
    strips_estimator: Optional[str] = None
    """The estimator the decode prices with instead on a GPU where the node runs it over row strips
    (`STRIPS_CONV_BACKENDS`)."""
    own_decoder_in_diffusers: bool = False
    """Whether a Diffusers pipeline decodes with an autoencoder of its own that never runs in strips, while no
    standalone VAE decodes it instead."""


@dataclass(frozen=True)
class VaeDtypes:
    """What the VAE loaders choose on the calibration device, with dtypes named as the lines are (`fp16`, `bf16`,
    `fp32`). The service reads them through the loaders' own rules, so the plan sizes the decode that runs."""

    standalone_flux: str
    """A standalone FLUX.1 or FLUX.2 VAE, and the FLUX.1 VAE Z-Image decodes with: the configured dtype, except fp16
    (`TorchDevice.dtype_avoiding_float16`). A configured fp32 stays fp32."""
    z_image_pipeline: str
    """The VAE of a Z-Image Diffusers or SDNQ pipeline, and the vendored autoencoder of a Diffusers Ideogram 4 pipeline
    (`Ideogram4DiffusersModel._load_vae`): `TorchDevice.choose_bfloat16_safe_dtype`."""
    sd_decode_dtype: Callable[[str], str]
    """The dtype an SD1/SDXL decode of the VAE with this model-config key runs in when its node is not asked for fp32,
    named as the lines are: `sd_vae_precision.sd_vae_run_dtype`, the rule the node, its estimate and the service's
    admission use (the server's `sd_vae_half_precision`, the float16-unsafe memo, the device). The node's "fp16" case
    runs in it, so the plan names and sizes it so."""


FLUX_PIPELINE_VAE_DTYPE: Final = "bf16"
"""The VAE a FLUX.2 pipeline (Diffusers or self-contained SDNQ) or a self-contained FLUX.1 SDNQ pipeline decodes with,
which the loaders give bf16 whatever the configured dtype: `Flux2DiffusersModel`, `Flux2SDNQCheckpointModel._load_vae`,
and `FluxSDNQDiffusersModel._load_vae` and `_load_sdnq_vae` (a plain or an SDNQ-quantized VAE folder). A FLUX.1
Diffusers pipeline decodes with a standalone VAE, never its own."""

_SD = DecodeLines("vae.sd", ("fp16", "fp32"), precision_setting=True)
_FLUX = DecodeLines("vae.flux")
_FLUX2 = DecodeLines("vae.flux2", strips_estimator="vae.strips")

DECODE_LINES: Final[Mapping[BaseModelType, DecodeLines]] = {
    BaseModelType.StableDiffusion1: _SD,
    BaseModelType.StableDiffusion2: _SD,
    BaseModelType.StableDiffusionXL: _SD,
    BaseModelType.StableDiffusionXLRefiner: _SD,
    # The SD3 VAE runs in the configured precision (`_sd3_dtype`).
    BaseModelType.StableDiffusion3: DecodeLines("vae.sd3"),
    # Z-Image decodes with a FLUX.1 VAE.
    BaseModelType.Flux: _FLUX,
    BaseModelType.ZImage: _FLUX,
    BaseModelType.Flux2: _FLUX2,
    # Decodes with the FLUX.2 VAE; shares its lines, but generates from structured prompts the plan does not write.
    # Its Diffusers pipelines decode with the vendored autoencoder, which runs the whole pass on every device, unless a
    # standalone FLUX.2 VAE is set (`decoder_key`); its single files and GGUFs always decode with one.
    BaseModelType.Ideogram4: DecodeLines("vae.flux2", strips_estimator="vae.strips", own_decoder_in_diffusers=True),
    # The CogView4 loader forces bf16.
    BaseModelType.CogView4: DecodeLines("vae.cogview4", ("bf16",)),
}
"""Per base, the estimator its decode node prices with and, where fixed, the dtypes it runs in."""

STRIPS_CONV_BACKENDS: Final = ("cudnn", "miopen")
"""The convolution backends of the CUDA and ROCm GPUs, where `runs_in_strips` can hold for a FLUX.2 VAE."""


class _EveryDecoder(Container[Optional[str]]):
    def __contains__(self, key: object) -> bool:
        return True


EVERY_DECODER: Final[Container[Optional[str]]] = _EveryDecoder()
"""The `whole_pass` of a server with the `vae_strips` setting off: every `decoder_key` runs the whole pass, None and
that of a model whose files are gone included."""


def decoder_key(model: ModelConfig, models: Sequence[ModelConfig]) -> Optional[str]:
    """The key of the model whose VAE decodes `model`'s generations: the one rule the plan, the summary and the sharing
    all read. A VAE decodes as itself. A main model decodes with, in this order: the VAE a calibration case picks
    (`_gpu_vae_pick`, only where Generate's own fill could land on a CPU VAE); its default VAE (`default_vae`); a
    pipeline's own VAE (`vae_source`); else the VAE Generate fills into the required `vae` slot, the first installed one
    the model accepts in `models`' order (`withFirstRequiredComponent` in `graphExport.ts`: `fitsSlot` reads the slot's
    model type and `isVaeAcceptedByBase`, which is `_accepts`; a CPU-only VAE qualifies, which is what `_gpu_vae_pick`
    guards). An Ideogram 4 model has a `vae` slot too (`baseGenerationPolicies.ts`) and applies its default VAE
    (`resolveModelDefaultVae`; the model loader node takes a picked VAE over a pipeline's own, `_resolve_vae`), so it
    takes its default VAE where that is an installed VAE it accepts. Else a non-Diffusers one, whose slot is required,
    takes the first VAE it accepts. None: no VAE is installed for it, or its graph sends none (a Diffusers Ideogram 4
    pipeline without a default VAE decodes with its own autoencoder).

    The same rule without a case's pick is what a generation decodes with (`_generated_decoder_key`). The two name
    different VAEs only where that one runs on the CPU (`generation_decodes_on_cpu`)."""
    if _is_vae(model):
        return model.key
    if pick := _gpu_vae_pick(model, models):
        return pick["vae"]
    return _generated_decoder_key(model, models)


def _generated_decoder_key(model: ModelConfig, models: Sequence[ModelConfig]) -> Optional[str]:
    """`decoder_key` without a calibration case's pick: the VAE Generate decodes `model`'s generations with, as it fills
    them in."""
    if _is_vae(model):
        return model.key
    if (vae := default_vae(model, models)) is not None:
        return vae.key
    if (source := vae_source(model, models)) is not None:
        return source.key
    if model.base == BaseModelType.Ideogram4:
        key = getattr(getattr(model, "default_settings", None), "vae", None)
        accepted = _accepted_vaes(model, models)
        if any(vae.key == key for vae in accepted):
            return key
        return accepted[0].key if accepted and not _is_diffusers(model) else None
    if model.base in VAE_SLOT_BASES and (accepted := _accepted_vaes(model, models)):
        return accepted[0].key
    return None


def decode_estimator(
    model: ModelConfig,
    platform: Optional[Platform],
    models: Sequence[ModelConfig],
    whole_pass: Container[Optional[str]],
) -> str:
    """The estimator the decode node prices `model`'s decode with on `platform`: the strips' where it runs over row
    strips, else the whole pass's, which is also the answer for no platform (`platform` None: no GPU to say).

    `whole_pass` holds the keys of the installed FLUX.2 VAEs and pipelines whose VAE does not run in strips
    (`vae_strips.layers_run_in_strips`, or another class than the FLUX.2 autoencoder), so their decode is the whole pass
    on every device. With the `vae_strips` setting off it is `EVERY_DECODER`. The VAE that decodes is
    `decoder_key`'s.

    A Diffusers Ideogram 4 pipeline decodes with its vendored autoencoder, which runs the whole pass on every device,
    unless `decoder_key` names a standalone FLUX.2 VAE for it (its default VAE). Its single files and GGUFs have no VAE
    of their own: the standalone VAE `decoder_key` names decodes, in strips on a GPU unless its layers are not run in
    strips (`whole_pass`). A VAE picked on the model loader node by hand, which the model's config does not show,
    decodes a pipeline in strips too.

    A decode by a VAE that runs on the CPU (`cpu_only`) is the whole pass."""
    lines = DECODE_LINES[model.base]
    key = decoder_key(model, models)
    if (
        lines.strips_estimator is not None
        and platform is not None
        and platform.conv_backend in STRIPS_CONV_BACKENDS
        and not (lines.own_decoder_in_diffusers and _is_diffusers(model) and key is None)
        and key not in whole_pass
        and not _runs_on_cpu(key, model, models)
    ):
        return lines.strips_estimator
    return lines.estimator


def generation_decodes_on_cpu(model: ModelConfig, models: Sequence[ModelConfig]) -> bool:
    """Whether `model`'s generations decode on the CPU: the VAE Generate decodes them with (`_generated_decoder_key`)
    is a standalone VAE set to run there (`cpu_only`). Such a decode prices with no GPU line, even where a calibration
    case of the model picks a GPU VAE in its place (`decoder_key`): that case measures the picked VAE's line, which the
    model's own generations do not use."""
    return _runs_on_cpu(_generated_decoder_key(model, models), model, models)


def _runs_on_cpu(key: Optional[str], model: ModelConfig, models: Sequence[ModelConfig]) -> bool:
    """Whether `key`, the VAE that decodes `model`, is a standalone VAE set to run on the CPU (`cpu_only`). The decode
    nodes run a VAE on its compute device. A pipeline's own VAE decodes on the GPU: a main model's `cpu_only` default
    setting moves only its text encoders (`ModelLoader._get_execution_device`)."""
    vae = model if key == model.key else next((other for other in models if other.key == key), None)
    return vae is not None and _is_vae(vae) and not _runs_on_gpu(vae)


FORCE_TILED_BASES: Final = frozenset(
    {
        BaseModelType.StableDiffusion1,
        BaseModelType.StableDiffusion2,
        BaseModelType.StableDiffusionXL,
        BaseModelType.StableDiffusionXLRefiner,
        BaseModelType.Flux,
        BaseModelType.ZImage,
        BaseModelType.Flux2,
    }
)
"""Bases whose decode node tiles every decode under `force_tiled_decode` (`latents_to_image`, `flux_vae_decode`,
`z_image_latents_to_image`, `flux2_vae_decode`). The SD3, CogView4 and Ideogram 4 nodes ignore the setting."""

PLANNABLE_BASES: Final = frozenset(
    {
        BaseModelType.StableDiffusion1,
        BaseModelType.StableDiffusion2,
        BaseModelType.StableDiffusionXL,
        BaseModelType.StableDiffusion3,
        BaseModelType.Flux,
        BaseModelType.Flux2,
        BaseModelType.ZImage,
        BaseModelType.CogView4,
    }
)
"""Bases whose main models a text-to-image case can calibrate. The SDXL refiner generates from no text, and Ideogram 4
from structured prompts only."""

VAE_SLOT_BASES: Final = frozenset(
    {BaseModelType.Flux, BaseModelType.Flux2, BaseModelType.StableDiffusion3, BaseModelType.ZImage}
)
"""Bases whose Generate widget has a `vae` component slot. The SD bases pick a VAE through a setting a case cannot
override, and CogView4 has none: their standalone VAEs are calibrated through a main model's own VAE, which may decode
in another dtype than the target's."""

NOT_TEXT_TO_IMAGE_VARIANTS: Final = frozenset(
    {ModelVariantType.Inpaint.value, ModelVariantType.Depth.value, FluxVariantType.DevFill.value}
)

CASE_STEPS: Final = 2
CASE_SEED: Final = 1
CASE_PROMPT: Final = "a mountain lake at dawn, detailed photograph"
REPETITIONS: Final = WorkingMemoryCalibrationRepetitions(warm_up=1, measured=2)

AREA_FRACTIONS: Final = (0.25, 0.5, 1.0)
SIDE_MULTIPLE: Final = 64
"""A multiple of every covered base's dimension grid (8, 16 or 32)."""
MAX_SIDE: Final = 4096
"""The largest width or height Generate accepts; no covered architecture declares a smaller limit."""
MAX_STRIPS_SIDE: Final = 2048
"""The largest side planned for a decode that runs in strips. Strips no longer bound the decode by memory, but each case
is a two-step text-to-image generation in front of it, three repetitions: at 14 MP the denoise takes minutes
(FLUX.2 [dev]) or does not fit. The strips' line is straight in the pixels, so three sizes up to this side decide it."""
MIN_LARGEST_SIDE: Final = 512
VAE_WEIGHTS_ALLOWANCE_BYTES: Final = 2**30
"""What the VAE's own weights take on the device while it decodes: under 1 GiB for every covered VAE."""

SECONDS_MODEL_LOAD: Final = 30
SECONDS_PER_RUN: Final = 3
SECONDS_PER_MEGAPIXEL_STEP: Final = 1.0
SECONDS_PER_MEGAPIXEL_DECODE: Final = 1.0

ENCODE_NOT_COVERED: Final = (
    "encode: text-to-image runs no encode, so image-to-image and inpainting encodes keep the shipped values"
)


def sd3_dtype(precision: str) -> str:
    """The dtype the SD3 VAE runs in under the `precision` setting: `auto` is fp16 on a GPU."""
    return {"bfloat16": "bf16", "float32": "fp32"}.get(precision, "fp16")


def is_sd_decode_vae(model: ModelConfig) -> bool:
    """Whether an SD1/SDXL decode node can load `model`'s VAE: a standalone one of those bases, or a main model's own."""
    lines = DECODE_LINES.get(model.base)
    return lines is not None and lines.precision_setting and (_is_main(model) or _is_vae(model))


def _value(field: object) -> str:
    return str(getattr(field, "value", field))


def ships_its_vae(model: ModelConfig) -> bool:
    """Whether a main model decodes with its own VAE while Generate's `vae` slot is empty, as its model loader node
    takes it: a Z-Image Diffusers or self-contained SDNQ pipeline (`is_self_contained_sdnq_pipeline`), a FLUX.2 one its
    own loader takes components from (`_is_flux2_source`), a self-contained FLUX.1 SDNQ pipeline
    (`is_self_contained_sdnq_flux1_pipeline`, which also needs the T5 pair), or an SD3 Diffusers pipeline. A FLUX.1
    Diffusers pipeline does not: Generate requires a standalone VAE for it, as for an SD3 GGUF, which holds the
    transformer alone."""
    if not _is_main(model):
        return False
    if model.base == BaseModelType.StableDiffusion3:
        return _is_diffusers(model)
    if model.base == BaseModelType.Flux:
        return is_self_contained_sdnq_flux1_pipeline(model)
    if model.base == BaseModelType.Flux2:
        return _is_flux2_source(model, model)
    if model.base == BaseModelType.ZImage:
        return _is_diffusers(model) or is_self_contained_sdnq_pipeline(model)
    return False


def _ignores_vae_pick(model: ModelConfig) -> bool:
    """Whether Generate drops a `vae` pick for the main model: a self-contained FLUX.1 SDNQ pipeline always decodes
    with its own VAE (`buildFluxGraph` sends none). The FLUX.2 and Z-Image model loader nodes take a picked VAE
    first."""
    return model.base == BaseModelType.Flux and ships_its_vae(model)


DEFAULT_VAE_BASES: Final = frozenset(
    {
        BaseModelType.StableDiffusion1,
        BaseModelType.StableDiffusion2,
        BaseModelType.StableDiffusionXL,
        BaseModelType.StableDiffusion3,
        BaseModelType.Flux,
        BaseModelType.Flux2,
        BaseModelType.ZImage,
    }
)
"""Plannable bases whose Generate graph decodes with the `vae` setting, which selecting a model fills with the VAE its
default settings name. The CogView4 graph sends no VAE."""


def default_vae(model: ModelConfig, models: Sequence[ModelConfig]) -> Optional[ModelConfig]:
    """The installed VAE a main model decodes with by its default settings (`default_settings.vae`), as Generate applies
    them when the model is selected (`getModelDefaultVae`): one the model accepts; a key naming no such VAE leaves the
    `vae` setting empty. It fills the `vae` slot, so the model loader nodes take it over a pipeline's own VAE. None
    where the graph sends no VAE (`DEFAULT_VAE_BASES`, `_ignores_vae_pick`)."""
    if not _is_main(model) or model.base not in DEFAULT_VAE_BASES or _ignores_vae_pick(model):
        return None
    key = getattr(getattr(model, "default_settings", None), "vae", None)
    if not key:
        return None
    return next((vae for vae in models if vae.key == key and _is_vae(vae) and _accepts(model, vae)), None)


_KLEIN_QWEN3: Final = {variant.value: encoder.value for variant, encoder in KLEIN_TO_QWEN3_VARIANT.items()}
"""The Qwen3 encoder variant each FLUX.2 Klein variant takes."""

_QWEN3_NAMES: Final = {Qwen3VariantType.Qwen3_4B.value: "Qwen3 4B", Qwen3VariantType.Qwen3_8B.value: "Qwen3 8B"}
"""How a reason names the Qwen3 encoder a Klein variant takes."""


def _is_dev(model: ModelConfig) -> bool:
    return _variant(model) == Flux2VariantType.Dev.value


def _is_flux2_source(main: ModelConfig, source: ModelConfig) -> bool:
    """Whether the model loader node of the FLUX.2 model `main` takes a VAE, and where it fits (`_fits_as_source`) a
    text encoder, from the FLUX.2 pipeline `source`, `main` itself included. The Klein loader
    (`flux2_klein_model_loader`) takes them from a Diffusers or a self-contained SDNQ pipeline; the [dev] loader
    (`flux2_dev_model_loader`) only from a Diffusers one, since the SDNQ FLUX.2 model loader loads a Qwen3 encoder only:
    no SDNQ pipeline serves a [dev] model, not even an SDNQ [dev] model itself."""
    if not _is_main(source) or source.base != BaseModelType.Flux2:
        return False
    return _is_diffusers(source) or (not _is_dev(main) and is_self_contained_sdnq_pipeline(source))


def _fits_as_source(main: ModelConfig, source: ModelConfig) -> bool:
    """Whether a component source of a FLUX.2 model (`_is_flux2_source`) gives it its text encoder as well as its VAE,
    the source Generate prefers: [dev] for [dev], else one whose Qwen3 encoder matches the Klein variant's
    (`KLEIN_TO_QWEN3_VARIANT`)."""
    if _is_dev(main):
        return _is_dev(source)
    required = _KLEIN_QWEN3.get(_variant(main) or "")
    return required is None or _KLEIN_QWEN3.get(_variant(source) or "") == required


def _flux2_sources(main: ModelConfig, models: Sequence[ModelConfig]) -> list[ModelConfig]:
    """The installed FLUX.2 pipelines Generate offers the FLUX.2 model `main` as component sources, those its model
    loader node takes components from (`_is_flux2_source`), in `models`' order."""
    return [model for model in models if _is_flux2_source(main, model)]


def _qwen3_encoder_variant(model: ModelConfig) -> Optional[str]:
    """The variant a model serves the Qwen3 encoder in, as filed or by a role (a Qwen3 folder installed as a Text LLM);
    None when it does not serve it or names no variant. `roles` is read leniently: the configs here are duck-typed."""
    if model.type == ModelType.Qwen3Encoder:
        return _variant(model)
    role = next((r for r in getattr(model, "roles", ()) if r.type == ModelType.Qwen3Encoder), None)
    return None if role is None or role.variant is None else _value(role.variant)


def _has_standalone_encoder(main: ModelConfig, models: Sequence[ModelConfig]) -> bool:
    """Whether a standalone text encoder Generate can fill in for a FLUX.2 main model is installed: a Mistral encoder
    other than the Ministral 3B for [dev] (`isFlux2MistralEncoder`), else a Qwen3 encoder other than the 0.6B, of the
    size the Klein variant takes where it names one (`isFlux2Qwen3EncoderForModel`)."""
    if _is_dev(main):
        return any(
            model.type == ModelType.MistralEncoder and _variant(model) != MistralVariantType.Ministral3B.value
            for model in models
        )
    required = _KLEIN_QWEN3.get(_variant(main) or "")
    qwen3_variants = (_qwen3_encoder_variant(model) for model in models)
    return any(
        variant is not None
        and variant != Qwen3VariantType.Qwen3_06B.value
        and (required is None or variant == required)
        for variant in qwen3_variants
    )


def _standalone_encoder_name(main: ModelConfig) -> str:
    """The standalone encoder `_has_standalone_encoder` looks for, as a reason names it."""
    if _is_dev(main):
        return "Mistral"
    return _QWEN3_NAMES.get(_KLEIN_QWEN3.get(_variant(main) or "", ""), "Qwen3")


def _lacks_flux2_text_encoder(main: ModelConfig, models: Sequence[ModelConfig]) -> bool:
    """Whether Generate cannot compile a FLUX.2 main model's graph for want of a text encoder: its loader takes none
    from the model itself, no installed component source fits it, and no standalone encoder for it is installed. A
    source that does not fit gives only its VAE: Generate keeps it only beside a standalone encoder, and the model
    loader node takes a source's encoder only from a fitting one."""
    if main.base != BaseModelType.Flux2 or not _is_main(main) or ships_its_vae(main):
        return False
    if any(_fits_as_source(main, source) for source in _flux2_sources(main, models)):
        return False
    return not _has_standalone_encoder(main, models)


_FLUX1_ENCODERS: Final[tuple[tuple[str, Callable[[ModelConfig], bool]], ...]] = (
    ("T5", lambda model: model.type == ModelType.T5Encoder),
    ("CLIP-L", lambda model: model.type == ModelType.CLIPEmbed and _variant(model) == ClipVariantType.L.value),
)
_SD3_ENCODERS: Final = (
    *_FLUX1_ENCODERS,
    ("CLIP-G", lambda model: model.type == ModelType.CLIPEmbed and _variant(model) == ClipVariantType.G.value),
)


def _main_model_blocker(main: ModelConfig, models: Sequence[ModelConfig]) -> Optional[str]:
    """Why a main model cannot compile or run a calibration graph."""
    if main.base == BaseModelType.Flux and _is_diffusers(main):
        # The graph can compile, but FluxModelLoaderInvocation rejects a plain Diffusers FLUX.1 config.
        return (
            f"{main.name} is a FLUX.1 Diffusers model, which the FLUX.1 model loader cannot run. "
            "Select a FLUX.1 checkpoint, GGUF, or SDNQ model for calibration."
        )
    if main.base in (BaseModelType.Flux, BaseModelType.StableDiffusion3) and not ships_its_vae(main):
        slots = _FLUX1_ENCODERS if main.base == BaseModelType.Flux else _SD3_ENCODERS
        missing = [f"a {name} encoder" for name, fits in slots if not any(fits(model) for model in models)]
        if not missing:
            return None
        install = missing[0] if len(missing) == 1 else f"{', '.join(missing[:-1])} and {missing[-1]}"
        if main.base == BaseModelType.Flux:
            return f"Generate cannot compile a calibration case for {main.name} (FLUX.1). Install {install}."
        return (
            f"{main.name} holds only the SD3 transformer, so no case compiles without standalone text encoders: "
            "Generate needs a T5, a CLIP-L and a CLIP-G encoder for it, and only an SD3 Diffusers pipeline brings its "
            f"own. Install {install}."
        )
    if main.base == BaseModelType.ZImage:
        # Generate fills required encoder slots from the catalog, but only picks a Z-Image source by default settings.
        if ships_its_vae(main) or default_component_source(main, models) is not None:
            return None
        if any(_qwen3_encoder_variant(model) == Qwen3VariantType.Qwen3_4B.value for model in models):
            return None
        return (
            "Install a Qwen3 4B encoder or set a bundled Z-Image pipeline as the default component source "
            f"for {main.name}."
        )
    if not _lacks_flux2_text_encoder(main, models):
        return None
    encoder = _standalone_encoder_name(main)
    pipeline = "a Diffusers FLUX.2 [dev] pipeline" if _is_dev(main) else "a fitting FLUX.2 pipeline"
    return (
        f"{main.name} has no text encoder Generate can use, so no case compiles: Generate takes it from a FLUX.2 "
        f"pipeline whose encoder fits the model or from a standalone {encoder} encoder, and a pipeline that does "
        f"not fit gives only its VAE. Install a {encoder} encoder or {pipeline}."
    )


def default_component_source(model: ModelConfig, models: Sequence[ModelConfig]) -> Optional[ModelConfig]:
    """The Z-Image pipeline a main model's default components name as its `component_source`, which Generate fills the
    slot with when the model is selected (`getModelDefaultComponents`): an installed pipeline that brings its own VAE
    (`ships_its_vae`). A self-contained pipeline is offered the slot too, and the model loader node takes a source's
    VAE over its own. FLUX.2 picks its source on its own (`vae_source`), so a stored one is not read."""
    if not _is_main(model) or model.base != BaseModelType.ZImage:
        return None
    key = getattr(getattr(model, "default_settings", None), "components", None)
    key = key.get("component_source") if isinstance(key, Mapping) else None
    if not key:
        return None
    return next(
        (source for source in models if source.key == key and source.base == model.base and ships_its_vae(source)), None
    )


def vae_source(model: ModelConfig, models: Sequence[ModelConfig]) -> Optional[ModelConfig]:
    """The pipeline whose own VAE decodes a main model's generations while its `vae` slot is empty: the model itself
    (`ships_its_vae`), the Z-Image pipeline its default components name (`default_component_source`), or for another
    FLUX.2 model the component source Generate then picks on its own and its graph
    keeps, whose VAE the FLUX.2 model loader node takes: among the installed pipelines that loader takes components
    from (`_flux2_sources`), the first fitting one, else the first one (`getAutoFlux2ComponentSourceModel`), which the
    graph keeps only beside a standalone text encoder. Generate lists the models in the order the server does, which is
    `models`' order. None: a standalone VAE decodes, the model's default one included (`default_vae`), or, for a model
    with missing prerequisites, no case can run (`_main_model_blocker`, `_needs_gpu_vae`)."""
    if default_vae(model, models) is not None:
        return None
    if (source := default_component_source(model, models)) is not None:
        return source
    if ships_its_vae(model):
        return model
    if not _is_main(model) or model.base != BaseModelType.Flux2:
        return None
    sources = _flux2_sources(model, models)
    fitting = next((source for source in sources if _fits_as_source(model, source)), None)
    if fitting is not None:
        return fitting
    return sources[0] if sources and _has_standalone_encoder(model, models) else None


def own_vae_dtype(pipeline: ModelConfig, vae: VaeDtypes) -> str:
    """The dtype a pipeline's own VAE loads in (`vae_source`), as its loader yields it. Never asked for an SD3
    pipeline: its decode runs in the `precision` setting's dtype (`decode_dtypes`) whichever VAE decodes."""
    return vae.z_image_pipeline if pipeline.base == BaseModelType.ZImage else FLUX_PIPELINE_VAE_DTYPE


def decoding_vae_key(model: ModelConfig, models: Sequence[ModelConfig]) -> str:
    """The key of the VAE an SD1/SDXL decode of `model` loads, which the float16-unsafe memo is keyed by: a main model's
    default VAE (`default_vae`) or its own, and a standalone VAE itself. SD cases pick no VAE (`VAE_SLOT_BASES`), so a
    case of an SD VAE target decodes with its main model's VAE, not the target: the plan asks about that main model."""
    return model.key if _is_vae(model) else (default_vae(model, models) or model).key


def decode_dtypes(
    model: ModelConfig,
    precision: str,
    vae: VaeDtypes,
    models: Sequence[ModelConfig],
    vae_key: Optional[str] = None,
) -> tuple[str, ...]:
    """The dtypes the decode of `model` (a main model or a VAE of a covered base, among the installed `models`) runs
    in: fixed per base, the `precision` setting for SD3, else the dtype the VAE that decodes loads in, a standalone one
    or a pipeline's own (`vae_source`)."""
    lines = DECODE_LINES[model.base]
    if lines.dtypes:
        # The node's fp16 case runs in the half precision of the VAE that decodes, which a flagged VAE takes from the
        # fallback. Without bf16 the half precision is fp32 too: one case, not two with one id.
        half = "fp16"
        if lines.precision_setting:
            half = vae.sd_decode_dtype(vae_key if vae_key is not None else decoding_vae_key(model, models))
        return tuple(
            dict.fromkeys(half if lines.precision_setting and dtype == "fp16" else dtype for dtype in lines.dtypes)
        )
    if model.base == BaseModelType.StableDiffusion3:
        return (sd3_dtype(precision),)
    if lines.own_decoder_in_diffusers and _is_diffusers(model) and decoder_key(model, models) is None:
        # The vendored autoencoder loads in `choose_bfloat16_safe_dtype`; a standalone VAE keeps the configured dtype.
        return (vae.z_image_pipeline,)
    source = vae_source(model, models)
    return (vae.standalone_flux if source is None else own_vae_dtype(source, vae),)


def _variant(config: ModelConfig) -> Optional[str]:
    variant = getattr(config, "variant", None)
    return None if variant is None else _value(variant)


def _runs_on_gpu(vae: ModelConfig) -> bool:
    return getattr(vae, "cpu_only", None) is not True


def _accepts(main: ModelConfig, vae: ModelConfig) -> bool:
    """Whether the main model can decode with the VAE, by the rule its model loader node and Generate's VAE picker
    read (`accepts_vae`): base, latent channels where they matter, and the main model's variant."""
    return accepts_vae(main.base, vae.base, getattr(vae, "latent_channels", None), getattr(main, "variant", None))


def _is_diffusers(config: ModelConfig) -> bool:
    return _value(getattr(config, "format", None)) == "diffusers"


def _is_main(config: ModelConfig) -> bool:
    return bool(config.type == ModelType.Main)


def _is_vae(config: ModelConfig) -> bool:
    return bool(config.type == ModelType.VAE)


def _plannable_main(config: ModelConfig) -> bool:
    return _is_main(config) and config.base in PLANNABLE_BASES and _variant(config) not in NOT_TEXT_TO_IMAGE_VARIANTS


def decode_budget(device_class: DeviceClass, capacity_bytes: Optional[int]) -> int:
    """The largest calibration reservation a case may take: within the share of the card a decode may claim before the
    node tiles it up front (`VAE_PRETILE_VRAM_FRACTION`), and within `capacity_bytes`, what the model cache can give on
    the device; each less the VAE's own weights, which must stay fully resident beside it. Nothing else does: a
    calibration lock first moves every other unlocked model out (`LoadedModelWithoutConfig.model_on_device`). Past the
    capacity the cache loads the VAE partly (`partial_residency`), and such a window fits no line. On a device that
    shares system memory (MPS, an integrated XPU) the capacity follows the RAM the host has available, which can be far
    below the share of the device's total. `capacity_bytes` None: no reading, and the share of the card alone bounds
    it."""
    ceiling = int(VAE_PRETILE_VRAM_FRACTION * device_class.total_mib * 2**20)
    if capacity_bytes is not None:
        ceiling = min(ceiling, capacity_bytes)
    return ceiling - VAE_WEIGHTS_ALLOWANCE_BYTES


def fits_decode_budget(reservation_bytes: int, budget_bytes: int, floor_bytes: int = 0) -> bool:
    """Whether a decode that reserves `reservation_bytes` is within what a calibration allows a case: its calibration
    reservation (the estimate plus calibration headroom, `probe.calibration_reservation`, and never below `floor_bytes`,
    `device_working_mem_gb`, as the lock reserves it) is within `budget_bytes` (`decode_budget`)."""
    return max(calibration_reservation(reservation_bytes), floor_bytes) <= budget_bytes


def case_sides(
    reservation: Callable[[int], int], budget_bytes: int, floor_bytes: int = 0, max_side: int = MAX_SIDE
) -> list[int]:
    """The square sides of the three cases: about `AREA_FRACTIONS` of the largest area that decodes untiled here.

    The largest area is the largest square, in steps of `SIDE_MULTIPLE` and at most `max_side`, whose decode
    `fits_decode_budget`. A larger decode would be tiled or partly loaded, and neither fits a line. Each fraction of
    that area is rounded down to a square side that is a multiple of `SIDE_MULTIPLE`; repeated sides are dropped.
    Returns no sides when the largest is below `MIN_LARGEST_SIDE` or the sides do not span two sizes `MIN_AREA_RATIO`
    apart.
    """
    largest = 0
    for side in range(SIDE_MULTIPLE, max_side + 1, SIDE_MULTIPLE):
        if not fits_decode_budget(reservation(side), budget_bytes, floor_bytes):
            break
        largest = side
    if largest < MIN_LARGEST_SIDE:
        return []
    sides: list[int] = []
    for fraction in AREA_FRACTIONS:
        side = max(SIDE_MULTIPLE, int(math.sqrt(fraction) * largest) // SIDE_MULTIPLE * SIDE_MULTIPLE)
        if side not in sides:
            sides.append(side)
    if sides[-1] ** 2 < MIN_AREA_RATIO * sides[0] ** 2:
        return []
    return sides


def _square(reservation: ReservationFunction, estimator: str, dtype: str, side: int) -> int:
    return reservation(estimator, side, side, dtype)


def decode_lines_of(
    model: ModelConfig,
    precision: str,
    vae: VaeDtypes,
    models: Sequence[ModelConfig],
    platform: Optional[Platform],
    whole_pass: Container[Optional[str]],
) -> list[tuple[str, str]]:
    """The (estimator, ``decode_<dtype>``) lines a model's decode prices on `platform`: a main model or a VAE of a base
    in `DECODE_LINES`; none for any other model, nor where its generations decode on the CPU
    (`generation_decodes_on_cpu`)."""
    if getattr(model, "base", None) not in DECODE_LINES:
        return []
    if not (_is_main(model) or _is_vae(model)) or generation_decodes_on_cpu(model, models):
        return []
    estimator = decode_estimator(model, platform, models, whole_pass)
    return [(estimator, f"decode_{dtype}") for dtype in decode_dtypes(model, precision, vae, models)]


def estimated_seconds(cases: Sequence[WorkingMemoryCalibrationCase]) -> int:
    """A rough order of magnitude: one model load, then per run a fixed cost and a cost per megapixel for each step
    and for the decode. Not measured; real times vary several-fold with the GPU and the model."""
    runs = REPETITIONS.warm_up + REPETITIONS.measured
    seconds: float = SECONDS_MODEL_LOAD
    for case in cases:
        megapixels = case.width * case.height / 1e6
        per_run = SECONDS_PER_RUN + megapixels * (
            case.steps * SECONDS_PER_MEGAPIXEL_STEP + SECONDS_PER_MEGAPIXEL_DECODE
        )
        seconds += runs * per_run
    return math.ceil(seconds)


def _carrier(
    model: ModelConfig,
    models: Sequence[ModelConfig],
    platform: Platform,
    specs: Mapping[str, EstimatorSpec],
    whole_pass: Container[Optional[str]],
) -> Optional[EntryKey]:
    """The shipped entry that carries the values a model's decode prices with on `platform`."""
    estimator = decode_estimator(model, platform, models, whole_pass)
    spec = specs.get(estimator)
    return user_fit.carrier_key(estimator, spec.version, platform) if spec is not None else None


def _lines(
    model: ModelConfig,
    precision: str,
    vae: VaeDtypes,
    models: Sequence[ModelConfig],
    platform: Platform,
    specs: Mapping[str, EstimatorSpec],
    whole_pass: Container[Optional[str]],
) -> set[tuple[EntryKey, str]]:
    """The lines a model's decode prices with on `platform`."""
    carrier = _carrier(model, models, platform, specs, whole_pass)
    if carrier is None:
        return set()
    return {(carrier, f"decode_{dtype}") for dtype in decode_dtypes(model, precision, vae, models)}


def shared_with(
    target: ModelConfig,
    measured_lines: Collection[str],
    models: Sequence[ModelConfig],
    precision: str,
    vae: VaeDtypes,
    platform: Platform,
    specs: Mapping[str, EstimatorSpec],
    whole_pass: Container[Optional[str]],
) -> list[WorkingMemoryCalibrationSharedModel]:
    """The other installed main models and VAEs of a covered base whose generations decode on the GPU
    (`generation_decodes_on_cpu`) and price with a line the plan's cases measure (`measured_lines`, `decode_<dtype>`),
    on this platform: a line is the shipped entry that carries the values (one estimator may borrow another's) and the
    operation and dtype. The target's own lines do not decide it: a standalone SD VAE is measured through a main model's
    VAE, which may run another dtype."""
    carrier = _carrier(target, models, platform, specs, whole_pass)
    mine = {(carrier, line) for line in measured_lines} if carrier is not None else set()
    shared = []
    for model in models:
        if model.key == target.key or model.base not in DECODE_LINES:
            continue
        if not (_is_main(model) or _is_vae(model)) or generation_decodes_on_cpu(model, models):
            continue
        common = sorted(
            suffix for _, suffix in mine & _lines(model, precision, vae, models, platform, specs, whole_pass)
        )
        if common:
            shared.append(
                WorkingMemoryCalibrationSharedModel(
                    key=model.key, name=model.name, base=_value(model.base), type=_value(model.type), lines=common
                )
            )
    return sorted(shared, key=lambda model: (model.name, model.key))


_STANDALONE_VAE_BASES: Final = frozenset(
    {BaseModelType.Flux, BaseModelType.Flux2, BaseModelType.StableDiffusion3, BaseModelType.ZImage}
)
"""Bases whose Generate requires a `vae` pick, and fills one, unless a pipeline's own VAE decodes (`vae_source`)."""


def _accepted_vaes(main: ModelConfig, models: Sequence[ModelConfig]) -> list[ModelConfig]:
    return [model for model in models if _is_vae(model) and _accepts(main, model)]


def _needs_gpu_vae(main: ModelConfig, models: Sequence[ModelConfig]) -> bool:
    """Whether a main model decodes with a standalone VAE Generate fills in, and none it accepts runs on the GPU: a
    decode on the CPU opens no calibration window, and without any VAE the graph does not compile."""
    if main.base not in _STANDALONE_VAE_BASES or vae_source(main, models) is not None:
        return False
    return not any(_runs_on_gpu(vae) for vae in _accepted_vaes(main, models))


def _cpu_default_vae(main: ModelConfig, models: Sequence[ModelConfig]) -> Optional[ModelConfig]:
    """The main model's default VAE (`default_vae`), where it runs on the CPU."""
    vae = default_vae(main, models)
    return vae if vae is not None and not _runs_on_gpu(vae) else None


def _can_pick_gpu_vae(main: ModelConfig, models: Sequence[ModelConfig]) -> bool:
    """Whether a case can pick a VAE for the main model that runs on the GPU: its base has a `vae` slot, and a VAE it
    accepts runs on the GPU."""
    return main.base in VAE_SLOT_BASES and any(_runs_on_gpu(vae) for vae in _accepted_vaes(main, models))


def _decodes_on_the_gpu(main: ModelConfig, models: Sequence[ModelConfig]) -> bool:
    """Whether a case of the main model can decode on the GPU as far as its default VAE goes: it has none on the CPU, or
    a case can pick one on the GPU instead (`_gpu_vae_pick`)."""
    return _cpu_default_vae(main, models) is None or _can_pick_gpu_vae(main, models)


def _gpu_vae_pick(main: ModelConfig, models: Sequence[ModelConfig]) -> dict[str, str]:
    """A `vae` pick where the main model's default VAE runs on the CPU, or where Generate's own fill could land on a VAE
    that does: the first GPU VAE the main model accepts, in `models`' order, the one Generate fills from (`decoder_key`).
    Where Generate's own fill runs on the GPU, that is the fill, so a case decodes with the VAE the model's generations
    do. None needed where the default VAE runs on the GPU, where every accepted VAE does, where the base has no VAE
    slot, or where a pipeline's own VAE decodes (`vae_source`), so Generate fills none."""
    if main.base not in VAE_SLOT_BASES or vae_source(main, models) is not None:
        return {}
    default = default_vae(main, models)
    accepted = _accepted_vaes(main, models)
    if default is not None:
        if _runs_on_gpu(default):
            return {}
    elif all(_runs_on_gpu(vae) for vae in accepted):
        return {}
    return next(({"vae": vae.key} for vae in accepted if _runs_on_gpu(vae)), {})


def _unsupported(
    target: ModelConfig, reason: str, device: Optional[DeviceClass], estimators: list[str]
) -> WorkingMemoryCalibrationPlan:
    return WorkingMemoryCalibrationPlan(
        model_key=target.key,
        supported=False,
        reason=reason,
        device_class=WorkingMemoryCalibrationDeviceClassRef(id=device.id, name=device.name) if device else None,
        calibrated_through=None,
        estimators=estimators,
        cases=[],
        repetitions=REPETITIONS,
        estimated_seconds=None,
        shared_with=[],
        not_covered=[ENCODE_NOT_COVERED] if estimators else [],
    )


def build_plan(
    target: ModelConfig,
    models: Sequence[ModelConfig],
    *,
    device_class: Optional[DeviceClass],
    unavailable: Optional[str],
    platform: Optional[Platform],
    precision: str,
    vae_dtypes: VaeDtypes,
    reservation: ReservationFunction,
    specs: Mapping[str, EstimatorSpec],
    capacity_bytes: Optional[int] = None,
    working_memory_floor_bytes: int = 0,
    force_tiled_decode: bool = False,
    whole_pass: Container[Optional[str]],
) -> WorkingMemoryCalibrationPlan:
    """The plan for calibrating `target`, among the installed `models`, on the GPU of `device_class`.

    `unavailable` says why this machine cannot calibrate (no GPU, several generation devices); `device_class` and
    `platform` are then None. `reservation` prices an untiled decode on the calibration device; `precision` is the
    `precision` setting; `vae_dtypes` are the dtypes the VAE loaders choose on the device, so each case sizes the
    decode in the dtype it runs in; `capacity_bytes` is what the cache can give on the device (`decode_budget`), and
    `working_memory_floor_bytes` the least working memory a lock reserves there (`device_working_mem_gb`);
    `force_tiled_decode` is the setting, under which the decode nodes of `FORCE_TILED_BASES` run no untiled decode;
    `whole_pass` the decoders the strips do not run (`decode_estimator`).
    """
    covered = target.base in DECODE_LINES and (_is_main(target) or _is_vae(target))
    estimators = [decode_estimator(target, platform, models, whole_pass)] if covered else []
    if not covered:
        kind = f"{_value(target.base)} {_value(target.type)}"
        return _unsupported(
            target,
            f"Calibration covers the decode of SD1, SD2, SDXL, SD3, FLUX.1, FLUX.2, Z-Image and CogView4 main models "
            f"and their VAEs; this is a {kind} model.",
            device_class,
            estimators,
        )

    main = target
    if _is_vae(target):
        if not _runs_on_gpu(target):
            return _unsupported(
                target,
                "This VAE runs on the CPU (cpu_only); calibration measures GPU memory.",
                device_class,
                estimators,
            )
        candidates = sorted(
            (
                model
                for model in models
                if _plannable_main(model) and _accepts(model, target) and not _ignores_vae_pick(model)
            ),
            key=lambda model: (model.name, model.key),
        )
        if not candidates:
            return _unsupported(
                target,
                "A VAE is calibrated by generating with a main model that decodes with it, and no compatible main "
                "model that takes a VAE pick is installed.",
                device_class,
                estimators,
            )
        # Prefer a runnable graph that decodes on the GPU, and among those one whose VAE decodes in the dtypes the target
        # does (an SD case decodes with the main model's VAE, not the target). Otherwise the first candidate supplies
        # the reason.
        runnable = [
            model
            for model in candidates
            if _main_model_blocker(model, models) is None and _decodes_on_the_gpu(model, models)
        ]
        wanted = set(decode_dtypes(target, precision, vae_dtypes, models))
        main = next(
            (
                model
                for model in runnable
                if wanted <= set(decode_dtypes(target, precision, vae_dtypes, models, decoding_vae_key(model, models)))
            ),
            runnable[0] if runnable else candidates[0],
        )
    elif target.base not in PLANNABLE_BASES:
        return _unsupported(
            target,
            "This model shares its decode with others but cannot generate from a plain text prompt; calibrate one of "
            "the models listed as sharing it.",
            device_class,
            estimators,
        )
    elif _variant(target) in NOT_TEXT_TO_IMAGE_VARIANTS:
        return _unsupported(
            target, f"The {_variant(target)} variant does not generate from text alone.", device_class, estimators
        )

    if unavailable is not None or device_class is None or platform is None:
        return _unsupported(target, unavailable or "This machine has no GPU to calibrate.", None, estimators)

    if force_tiled_decode and main.base in FORCE_TILED_BASES:
        # Running the cases untiled would override the setting for these items only, and measure decodes none of this
        # server's generations runs: no estimate would read the fit.
        return _unsupported(
            target,
            "force_tiled_decode is on, so every decode of this model runs tiled: a calibration measures no untiled "
            "decode, and no estimate would read one. Set force_tiled_decode: false in invokeai.yaml and restart "
            "InvokeAI to calibrate.",
            device_class,
            estimators,
        )
    if (reason := _main_model_blocker(main, models)) is not None:
        return _unsupported(target, reason, device_class, estimators)
    if not _decodes_on_the_gpu(main, models):
        cpu_vae = _cpu_default_vae(main, models)
        assert cpu_vae is not None
        instead = (
            "no compatible VAE that runs on the GPU is installed to pick instead"
            if main.base in VAE_SLOT_BASES
            else "a calibration cannot pick another VAE for this model"
        )
        return _unsupported(
            target,
            f"{main.name} decodes with its default VAE, {cpu_vae.name}, which runs on the CPU (cpu_only): a decode on "
            f"the CPU measures no GPU memory, and {instead}. Clear cpu_only on {cpu_vae.name}, or set another default "
            f"VAE for {main.name}.",
            device_class,
            estimators,
        )
    if not _is_vae(target) and _needs_gpu_vae(main, models):
        return _unsupported(
            target,
            f"{main.name} decodes with a standalone VAE, and no compatible VAE that runs on the GPU is installed: a "
            "decode on the CPU measures no GPU memory. Install a compatible VAE, or clear cpu_only on one.",
            device_class,
            estimators,
        )

    if _is_vae(target) and main.base in VAE_SLOT_BASES:
        components = {"vae": target.key}
    else:
        components = _gpu_vae_pick(main, models)

    lines = DECODE_LINES[target.base]
    estimator = decode_estimator(target, platform, models, whole_pass)
    budget = decode_budget(device_class, capacity_bytes)
    cases: list[WorkingMemoryCalibrationCase] = []
    # A standalone VAE target decodes as itself; a main model with a pipeline's own VAE, or what fills its slot.
    decoding = target if _is_vae(target) else main
    # The dtype each case runs in follows the VAE its graph decodes with: the main model's default VAE, else its own
    # (SD cases pick none).
    vae_key = decoding_vae_key(main, models)
    for dtype in decode_dtypes(decoding, precision, vae_dtypes, models, vae_key):
        sides = case_sides(
            partial(_square, reservation, estimator, dtype),
            budget,
            working_memory_floor_bytes,
            MAX_STRIPS_SIDE if estimator == lines.strips_estimator else MAX_SIDE,
        )
        for side in sides:
            cases.append(
                WorkingMemoryCalibrationCase(
                    id=f"{estimator}-decode-{dtype}-{side}x{side}",
                    model_key=main.key,
                    components=components,
                    width=side,
                    height=side,
                    steps=CASE_STEPS,
                    seed=CASE_SEED,
                    positive_prompt=CASE_PROMPT,
                    negative_prompt="",
                    settings={"vaePrecision": "fp32" if dtype == "fp32" else "fp16"} if lines.precision_setting else {},
                    estimator=estimator,
                    line=f"decode_{dtype}",
                    planned_decode=(
                        WorkingMemoryCalibrationPlannedDecode(vae_key=vae_key, dtype=dtype)
                        if lines.precision_setting
                        else None
                    ),
                )
            )
    if not cases:
        return _unsupported(
            target,
            f"{device_class.name} cannot hold an untiled decode of {MIN_LARGEST_SIDE}x{MIN_LARGEST_SIDE} with "
            "calibration headroom and the VAE fully loaded, in the memory free on it now.",
            device_class,
            estimators,
        )

    measured = list(dict.fromkeys(case.line for case in cases))
    wanted_dtypes = decode_dtypes(target, precision, vae_dtypes, models)
    if not any(f"decode_{dtype}" in measured for dtype in wanted_dtypes):
        # Only an SD VAE measured through another VAE gets here, and no run would move an estimate of it: its fp32 decode
        # fits no size, and the main model's VAE runs another half precision than it does.
        half = wanted_dtypes[0]
        through = f"{main.name}, through which it would be measured, decodes in {measured[0].removeprefix('decode_')} with another VAE"
        if half == "fp32":
            reason = (
                f"{target.name} decodes in fp32 only, which does not fit the memory free on the GPU now, and {through}."
            )
        elif case_sides(partial(_square, reservation, lines.estimator, half), budget, working_memory_floor_bytes):
            reason = (
                f"{target.name} decodes in {half} or fp32. fp32 does not fit the memory free on the GPU now, and "
                f"{through}. To measure its {half} decode, set {target.name} as the default VAE of {main.name}."
            )
        else:
            reason = (
                f"{target.name} decodes in {half} or fp32, and neither fits the memory free on the GPU now. {through}."
            )
        return _unsupported(target, reason, device_class, estimators)
    # What the target decodes in, which the cases miss where they measure through another VAE's dtype (a standalone SD
    # VAE), or where no size of a dtype fits the card.
    uncovered = [
        f"decode_{dtype}: {target.name} decodes in {dtype}, and this calibration does not measure it "
        f"({', '.join(measured)}: measured" + (f" through {main.name}" if main is not target else "") + ")"
        for dtype in wanted_dtypes
        if f"decode_{dtype}" not in measured
    ]
    return WorkingMemoryCalibrationPlan(
        model_key=target.key,
        supported=True,
        reason=None,
        device_class=WorkingMemoryCalibrationDeviceClassRef(id=device_class.id, name=device_class.name),
        calibrated_through=main.key if main is not target else None,
        estimators=estimators,
        cases=cases,
        repetitions=REPETITIONS,
        estimated_seconds=estimated_seconds(cases),
        shared_with=shared_with(target, measured, models, precision, vae_dtypes, platform, specs, whole_pass),
        not_covered=[ENCODE_NOT_COVERED, *uncovered],
    )
