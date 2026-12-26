"""The calibration plan: which cases calibrate a model on this GPU, which models share its lines, and when it cannot."""

import importlib
import inspect
import json
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psutil
import pytest
import torch
from diffusers import AutoencoderKL, AutoencoderKLFlux2

from invokeai.app.services.config import get_config
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_records.missing_models import is_model_missing
from invokeai.app.services.working_memory_calibration.working_memory_calibration_default import _vae_dtypes
from invokeai.app.services.working_memory_calibration.working_memory_calibration_plan import (
    DECODE_LINES,
    FLUX_PIPELINE_VAE_DTYPE,
    FORCE_TILED_BASES,
    VAE_WEIGHTS_ALLOWANCE_BYTES,
    VaeDtypes,
    build_plan,
    case_sides,
    vae_source,
)
from invokeai.backend.model_manager.configs.base import ModelRole
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.load.model_loaders.flux import (
    Flux2DiffusersModel,
    Flux2SDNQCheckpointModel,
    FluxSDNQDiffusersModel,
)
from invokeai.backend.model_manager.load.model_loaders.z_image import ZImageSDNQCheckpointModel
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ClipVariantType,
    Flux2VariantType,
    FluxVariantType,
    MistralVariantType,
    ModelFormat,
    ModelType,
    ModelVariantType,
    Qwen3VariantType,
    SubModelType,
)
from invokeai.backend.util import devices, sd_vae_precision, vae_working_memory
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.vae_working_memory import dtype_name
from invokeai.backend.working_memory import counters
from invokeai.backend.working_memory import platform as platform_module
from invokeai.backend.working_memory.fingerprint import DeviceClass
from invokeai.backend.working_memory.platform import Platform
from invokeai.backend.working_memory.probe import calibration_reservation
from invokeai.backend.working_memory.spec import import_estimator_modules
from tests.fixtures.working_memory_calibration import GPU, GPU_VAE_DTYPES, calibration_service, sd_fp16

GIB = 2**30
MIB = 2**20
CARD = DeviceClass(vendor="nvidia", name="Test GPU 24GB", total_mib=24 * 1024, backend="cuda", arch="sm_89")
CUDNN = Platform("cudnn", "native", "linux")
BYTES_PER_PIXEL = {"fp16": 1000, "bf16": 1000, "fp32": 2000}


def _model(key: str, base: BaseModelType, type: ModelType = ModelType.Main, **fields) -> SimpleNamespace:
    return SimpleNamespace(key=key, name=key.upper(), base=base, type=type, **fields)


def _reservation(estimator: str, height: int, width: int, dtype: str) -> int:
    return BYTES_PER_PIXEL[dtype] * height * width


QWEN3_8B = _model("qwen3-8b", BaseModelType.Any, ModelType.Qwen3Encoder, variant=Qwen3VariantType.Qwen3_8B)
"""The standalone text encoder Generate fills in for a FLUX.2 Klein 9B model, or one without a variant, that is no
pipeline: without one, or a pipeline whose encoder fits, its graph does not compile."""

QWEN3_4B = _model("qwen3-4b", BaseModelType.Any, ModelType.Qwen3Encoder, variant=Qwen3VariantType.Qwen3_4B)

T5 = _model("t5", BaseModelType.Any, ModelType.T5Encoder)
CLIP_L = _model("clip-l", BaseModelType.Any, ModelType.CLIPEmbed, variant=ClipVariantType.L)
CLIP_G = _model("clip-g", BaseModelType.Any, ModelType.CLIPEmbed, variant=ClipVariantType.G)
FLUX1_ENCODERS = [T5, CLIP_L]
SD3_ENCODERS = [*FLUX1_ENCODERS, CLIP_G]
"""The standalone encoders Generate fills in for an SD3 model that is no Diffusers pipeline: without all three its
graph does not compile."""


def _plan(
    target,
    models=(),
    *,
    device_class=CARD,
    unavailable=None,
    precision="auto",
    vae_dtypes=GPU_VAE_DTYPES,
    reservation=_reservation,
    capacity_bytes=None,
):
    return build_plan(
        target,
        [target, *models],
        device_class=device_class if unavailable is None else None,
        unavailable=unavailable,
        platform=CUDNN if unavailable is None else None,
        precision=precision,
        vae_dtypes=vae_dtypes,
        reservation=reservation,
        specs=import_estimator_modules(),
        capacity_bytes=capacity_bytes,
    )


def _sd_dtypes(*, half: str = "fp16", flagged: Iterable[str] = (), fallback: str = "bf16") -> VaeDtypes:
    """The GPU's VAE dtypes with an SD decode rule: `half` unless the VAE's key is `flagged`, then `fallback`."""
    flagged = frozenset(flagged)
    return replace(GPU_VAE_DTYPES, sd_decode_dtype=lambda key: fallback if key in flagged else half)


def test_an_sdxl_decode_runs_the_servers_half_precision_in_the_nodes_fp16_case() -> None:
    """With `sd_vae_half_precision: bfloat16` the node's "fp16" VAE precision runs in bf16: the plan sizes and names
    that line, and still asks the node for its fp16 precision."""
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)

    plan = _plan(sdxl, vae_dtypes=_sd_dtypes(half="bf16"))

    assert {(case.line, case.settings["vaePrecision"]) for case in plan.cases} == {
        ("decode_bf16", "fp16"),
        ("decode_fp32", "fp32"),
    }


def test_a_device_without_bf16_plans_one_fp32_case_set_for_both_precisions() -> None:
    """Under `sd_vae_half_precision: bfloat16` without bf16, the half precision is fp32: the node's fp16 and fp32 cases
    are the same run, and their ids must not collide."""
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)

    plan = _plan(sdxl, vae_dtypes=_sd_dtypes(half="fp32"))

    assert {case.line for case in plan.cases} == {"decode_fp32"}
    assert len({case.id for case in plan.cases}) == len(plan.cases)


def test_the_plan_reads_the_sd_half_precision_the_nodes_run_in(monkeypatch) -> None:
    config = InvokeAIAppConfig(sd_vae_half_precision="bfloat16")
    monkeypatch.setattr(sd_vae_precision, "get_config", lambda: config)
    monkeypatch.setattr(sd_vae_precision, "float16_fallback_dtype", lambda device: torch.bfloat16)
    monkeypatch.setattr(TorchDevice, "dtype_avoiding_float16", classmethod(lambda cls, dtype, device: dtype))
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", classmethod(lambda cls, device: torch.bfloat16))

    assert _vae_dtypes(GPU).sd_decode_dtype("any-vae") == "bf16"


def test_an_sdxl_model_runs_three_sizes_per_vae_precision() -> None:
    """24 GiB: a decode may claim 90% less 1 GiB for the VAE, 22119081574 bytes, and the calibration lock reserves
    1.5x the estimate. At 1000 B/px (fp16) the largest square is 3840px (3904px would need 22.9e9 bytes); a quarter and
    a half of its area are 1920px and 2715px, rounded down to 2688px. At 2000 B/px (fp32) the largest is 2688px."""
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)

    plan = _plan(sdxl)

    assert plan.supported and plan.reason is None
    assert plan.device_class is not None and plan.device_class.id == CARD.id
    assert plan.estimators == ["vae.sd"]
    assert [(case.line, case.width, case.height, case.settings) for case in plan.cases] == [
        ("decode_fp16", 1920, 1920, {"vaePrecision": "fp16"}),
        ("decode_fp16", 2688, 2688, {"vaePrecision": "fp16"}),
        ("decode_fp16", 3840, 3840, {"vaePrecision": "fp16"}),
        ("decode_fp32", 1344, 1344, {"vaePrecision": "fp32"}),
        ("decode_fp32", 1856, 1856, {"vaePrecision": "fp32"}),
        ("decode_fp32", 2688, 2688, {"vaePrecision": "fp32"}),
    ]
    assert {(case.mode, case.model_key, case.steps, case.estimator) for case in plan.cases} == {
        ("txt2img", "sdxl", 2, "vae.sd")
    }
    assert len({case.id for case in plan.cases}) == 6
    assert (plan.repetitions.warm_up, plan.repetitions.measured) == (1, 2)
    assert plan.estimated_seconds is not None and plan.estimated_seconds > 0
    assert any("encode" in note for note in plan.not_covered)


@pytest.mark.parametrize(
    "base, precision, estimator, lines",
    [
        (BaseModelType.StableDiffusion1, "auto", "vae.sd", ["decode_fp16", "decode_fp32"]),
        (BaseModelType.StableDiffusion3, "auto", "vae.sd3", ["decode_fp16"]),
        (BaseModelType.StableDiffusion3, "bfloat16", "vae.sd3", ["decode_bf16"]),
        (BaseModelType.Flux, "auto", "vae.flux", ["decode_bf16"]),
        (BaseModelType.ZImage, "auto", "vae.flux", ["decode_bf16"]),
        (BaseModelType.Flux2, "auto", "vae.flux2", ["decode_bf16"]),
        (BaseModelType.CogView4, "auto", "vae.cogview4", ["decode_bf16"]),
    ],
)
def test_each_covered_base_plans_the_lines_its_decode_runs(base, precision, estimator, lines) -> None:
    vae_base = BaseModelType.Flux if base == BaseModelType.ZImage else base
    models = [_model("vae", vae_base, ModelType.VAE), QWEN3_4B, QWEN3_8B, *SD3_ENCODERS]
    plan = _plan(_model("main", base), models, precision=precision)

    assert plan.supported and plan.estimators == [estimator]
    assert sorted({case.line for case in plan.cases}) == lines
    # Only the SD nodes cast the VAE; elsewhere the loader decides the dtype.
    assert all(bool(case.settings) == (base == BaseModelType.StableDiffusion1) for case in plan.cases)


FP32_VAES = VaeDtypes(standalone_flux="fp32", z_image_pipeline="bf16", sd_decode_dtype=sd_fp16)
"""`precision: float32`: the standalone FLUX VAE loaders keep it; a Z-Image pipeline's own VAE still loads in bf16."""


def _shipped_untiled_decode(estimator: str, height: int, width: int, dtype: str) -> int:
    return vae_working_memory.estimate_untiled_vae_decode(estimator, height, width, dtype, GPU).reservation_bytes


@pytest.mark.parametrize(
    "target, models",
    [
        (
            _model("flux", BaseModelType.Flux),
            [_model("ae", BaseModelType.Flux, ModelType.VAE), *FLUX1_ENCODERS],
        ),
        (
            _model("flux2-vae", BaseModelType.Flux2, ModelType.VAE),
            [_model("klein", BaseModelType.Flux2, format="diffusers")],
        ),
    ],
    ids=["flux-main", "flux2-vae"],
)
def test_a_flux_vae_kept_in_fp32_plans_the_fp32_line_at_the_sizes_fp32_decodes_untiled(target, models) -> None:
    """With the shipped cuDNN/native values (no materialized attention scores) on a 24 GiB card, the largest untiled
    bf16 decode is 1792px and the fp32 one 1344px. A configured float32 loads a standalone FLUX VAE in fp32, so the plan
    must size for that: planned at bf16, its 1792px case would cross the pre-tiling threshold and measure nothing."""
    with patch.object(vae_working_memory, "sdpa_score_matrix_bytes", return_value=0):
        at_bf16 = _plan(target, models, reservation=_shipped_untiled_decode)
        at_fp32 = _plan(target, models, vae_dtypes=FP32_VAES, reservation=_shipped_untiled_decode)

    assert [(case.line, case.width) for case in at_bf16.cases] == [
        ("decode_bf16", 896),
        ("decode_bf16", 1216),
        ("decode_bf16", 1792),
    ]
    assert [(case.line, case.width) for case in at_fp32.cases] == [
        ("decode_fp32", 640),
        ("decode_fp32", 896),
        ("decode_fp32", 1344),
    ]


def test_a_configured_fp32_leaves_a_z_image_pipeline_decoding_in_its_own_vaes_dtype() -> None:
    z_image = _model("z-image", BaseModelType.ZImage, format="diffusers")
    flux_vae = _model("ae", BaseModelType.Flux, ModelType.VAE)

    assert {case.line for case in _plan(z_image, [flux_vae], vae_dtypes=FP32_VAES).cases} == {"decode_bf16"}
    # Its standalone VAE, calibrated through it, keeps the configured fp32.
    assert {case.line for case in _plan(flux_vae, [z_image], vae_dtypes=FP32_VAES).cases} == {"decode_fp32"}


_PIPELINE_SUBMODELS = {
    SubModelType.Transformer: None,
    SubModelType.VAE: None,
    SubModelType.TextEncoder: None,
    SubModelType.Tokenizer: None,
}
_FLUX1_PIPELINE_SUBMODELS = _PIPELINE_SUBMODELS | {SubModelType.TextEncoder2: None, SubModelType.Tokenizer2: None}


def _sdnq_pipeline(key: str, base: BaseModelType, **fields) -> SimpleNamespace:
    submodels = _FLUX1_PIPELINE_SUBMODELS if base == BaseModelType.Flux else _PIPELINE_SUBMODELS
    return _model(key, base, format=ModelFormat.SDNQQuantized, submodels=submodels, **fields)


def _lines_of(plan) -> set[tuple[str, tuple[tuple[str, str], ...]]]:
    return {(case.line, tuple(case.components.items())) for case in plan.cases}


@pytest.mark.parametrize(
    "pipeline, line",
    [
        (_model("klein", BaseModelType.Flux2, format="diffusers"), "decode_bf16"),
        (_model("z-image", BaseModelType.ZImage, format="diffusers"), "decode_fp16"),
        (_sdnq_pipeline("klein-sdnq", BaseModelType.Flux2), "decode_bf16"),
        (_sdnq_pipeline("z-image-sdnq", BaseModelType.ZImage), "decode_fp16"),
        (_sdnq_pipeline("flux-sdnq", BaseModelType.Flux), "decode_bf16"),
    ],
    ids=["flux2-diffusers", "z-image-diffusers", "flux2-sdnq", "z-image-sdnq", "flux-sdnq"],
)
def test_a_pipeline_decodes_in_the_dtype_its_own_vae_loads_in(pipeline, line) -> None:
    """With an empty `vae` slot a FLUX.2 or Z-Image Diffusers pipeline and a self-contained SDNQ pipeline decode with
    their own VAE: bf16 for every FLUX.1 and FLUX.2 pipeline, the device's bf16-safe dtype for Z-Image (here fp16). A CPU
    VAE installed beside them is no reason to pick one: Generate fills no `vae` slot for a pipeline."""
    vae_base = BaseModelType.Flux2 if pipeline.base == BaseModelType.Flux2 else BaseModelType.Flux
    standalone = [
        _model("a-cpu-vae", vae_base, ModelType.VAE, cpu_only=True),
        _model("b-gpu-vae", vae_base, ModelType.VAE, cpu_only=False),
    ]
    vaes = VaeDtypes(standalone_flux="fp32", z_image_pipeline="fp16", sd_decode_dtype=sd_fp16)

    assert _lines_of(_plan(pipeline, standalone, vae_dtypes=vaes)) == {(line, ())}


def test_a_flux_sdnq_pipeline_without_the_t5_pair_decodes_with_a_standalone_vae() -> None:
    """Generate requires FLUX.1's `vae` slot unless the SDNQ pipeline ships every component, T5 included."""
    partial = _model("flux-sdnq", BaseModelType.Flux, format=ModelFormat.SDNQQuantized, submodels=_PIPELINE_SUBMODELS)
    models = [_model("ae", BaseModelType.Flux, ModelType.VAE), *FLUX1_ENCODERS]

    assert {case.line for case in _plan(partial, models, vae_dtypes=FP32_VAES).cases} == {"decode_fp32"}
    assert {case.line for case in _plan(partial, models).cases} == {"decode_bf16"}


GGUF_KLEIN_9B = _model("klein-9b-gguf", BaseModelType.Flux2, format="gguf_quantized", variant=Flux2VariantType.Klein9B)


@pytest.mark.parametrize(
    "sources, line",
    [
        # The first installed pipeline whose Qwen3 encoder fits the 9B transformer, wherever it is listed.
        (
            [
                _sdnq_pipeline("a-sdnq-4b", BaseModelType.Flux2, variant=Flux2VariantType.Klein4B),
                _model("b-diffusers-9b", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein9B),
            ],
            "decode_bf16",
        ),
        # Without a fitting one, the first pipeline at all, which gives the VAE beside the standalone encoder.
        ([_sdnq_pipeline("a-sdnq-4b", BaseModelType.Flux2, variant=Flux2VariantType.Klein4B)], "decode_bf16"),
        # Without a pipeline, Generate fills the slot with a standalone VAE.
        ([_model("flux2-vae", BaseModelType.Flux2, ModelType.VAE)], "decode_fp16"),
    ],
    ids=["fitting-diffusers-source", "only-an-sdnq-source", "no-source"],
)
def test_a_flux2_model_without_its_own_vae_decodes_with_its_component_source_vae(sources, line) -> None:
    """Generate gives a GGUF or checkpoint FLUX.2 model an installed FLUX.2 pipeline as its component source
    (`getAutoFlux2ComponentSourceModel`), and the FLUX.2 model loader node decodes with that pipeline's VAE. A standalone
    Qwen3 8B encoder is installed, as one that fits no pipeline needs."""
    vaes = VaeDtypes(standalone_flux="fp16", z_image_pipeline="bf16", sd_decode_dtype=sd_fp16)

    assert _lines_of(_plan(GGUF_KLEIN_9B, [*sources, QWEN3_8B], vae_dtypes=vaes)) == {(line, ())}


def test_the_component_source_is_the_first_pipeline_whose_qwen3_encoder_fits() -> None:
    """Every FLUX.2 pipeline's own VAE decodes in bf16, so the lines above do not tell which one was picked."""
    sdnq_4b = _sdnq_pipeline("a-sdnq-4b", BaseModelType.Flux2, variant=Flux2VariantType.Klein4B)
    diffusers_9b = _model("b-diffusers-9b", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein9B)

    assert vae_source(GGUF_KLEIN_9B, [sdnq_4b, diffusers_9b, QWEN3_8B]) is diffusers_9b
    assert vae_source(GGUF_KLEIN_9B, [sdnq_4b, QWEN3_8B]) is sdnq_4b


KLEIN_4B_SDNQ = _sdnq_pipeline("klein-4b-sdnq", BaseModelType.Flux2, variant=Flux2VariantType.Klein4B)
FLUX2_VAE = _model("flux2-vae", BaseModelType.Flux2, ModelType.VAE)
GGUF_DEV = _model("dev-gguf", BaseModelType.Flux2, format="gguf_quantized", variant=Flux2VariantType.Dev)
SDNQ_DEV = _sdnq_pipeline("dev-sdnq", BaseModelType.Flux2, variant=Flux2VariantType.Dev)
MISTRAL = _model("mistral", BaseModelType.Any, ModelType.MistralEncoder, variant=MistralVariantType.Mistral24B)
FP16_VAES = VaeDtypes(standalone_flux="fp16", z_image_pipeline="bf16", sd_decode_dtype=sd_fp16)
"""A standalone FLUX.2 VAE decodes in fp16, apart from a pipeline's own bf16."""


@pytest.mark.parametrize(
    "target, line",
    [(GGUF_KLEIN_9B, f"decode_{FLUX_PIPELINE_VAE_DTYPE}"), (GGUF_DEV, "decode_fp16")],
    ids=["klein-takes-the-sdnq-pipelines-vae", "dev-decodes-with-the-standalone-vae"],
)
def test_an_sdnq_flux2_pipeline_is_a_component_source_for_klein_only(target, line) -> None:
    """The Klein model loader node takes a VAE from a self-contained SDNQ pipeline; the [dev] one takes components only
    from a Diffusers pipeline, so beside the same installed models a [dev] model decodes with the standalone VAE."""
    models = [KLEIN_4B_SDNQ, FLUX2_VAE, MISTRAL, QWEN3_8B]

    assert _lines_of(_plan(target, models, vae_dtypes=FP16_VAES)) == {(line, ())}


def test_a_dev_model_beside_only_an_sdnq_pipeline_and_no_vae_cannot_be_calibrated() -> None:
    """Issue #10010: a [dev] GGUF model with a standalone Mistral encoder and only an SDNQ Klein pipeline has no source
    its loader takes a VAE from, so without a standalone VAE no graph compiles."""
    plan = _plan(GGUF_DEV, [KLEIN_4B_SDNQ, MISTRAL])

    assert not plan.supported and plan.cases == [] and "standalone VAE" in (plan.reason or "")


def test_a_diffusers_klein_pipeline_gives_a_dev_model_its_vae_beside_a_mistral_encoder() -> None:
    """The [dev] loader takes the VAE of any Diffusers FLUX.2 pipeline, passing over an SDNQ one listed first: it
    decodes with the pipeline's own VAE (bf16), not the standalone one (fp16 here)."""
    klein = _model("klein-diffusers", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein4B)
    models = [KLEIN_4B_SDNQ, klein, FLUX2_VAE, MISTRAL]

    plan = _plan(GGUF_DEV, models, vae_dtypes=FP16_VAES)

    assert vae_source(GGUF_DEV, models) is klein
    assert _lines_of(plan) == {(f"decode_{FLUX_PIPELINE_VAE_DTYPE}", ())}


def test_an_sdnq_dev_model_decodes_with_a_standalone_vae_not_its_own() -> None:
    """The [dev] loader takes no components from an SDNQ pipeline, the [dev] model itself included: it decodes with the
    standalone VAE, or with a Diffusers [dev] pipeline's where one is installed."""
    dev = _model("dev-diffusers", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Dev)

    assert _lines_of(_plan(SDNQ_DEV, [FLUX2_VAE, MISTRAL], vae_dtypes=FP16_VAES)) == {("decode_fp16", ())}
    assert _lines_of(_plan(SDNQ_DEV, [dev], vae_dtypes=FP16_VAES)) == {(f"decode_{FLUX_PIPELINE_VAE_DTYPE}", ())}


@pytest.mark.parametrize(
    "target, models, encoder",
    [
        (GGUF_KLEIN_9B, [KLEIN_4B_SDNQ], "Qwen3 8B"),
        (GGUF_KLEIN_9B, [KLEIN_4B_SDNQ, FLUX2_VAE], "Qwen3 8B"),
        (GGUF_KLEIN_9B, [FLUX2_VAE], "Qwen3 8B"),
        # The 4B encoder fits the 4B transformer only.
        (GGUF_KLEIN_9B, [KLEIN_4B_SDNQ, QWEN3_4B], "Qwen3 8B"),
        (GGUF_DEV, [KLEIN_4B_SDNQ, FLUX2_VAE, QWEN3_8B], "Mistral"),
        # The [dev] loader takes no encoder from an SDNQ [dev] model itself.
        (SDNQ_DEV, [FLUX2_VAE], "Mistral"),
        # A VAE goes through the only main model that takes its pick, which cannot generate.
        (FLUX2_VAE, [GGUF_KLEIN_9B], "Qwen3 8B"),
    ],
    ids=[
        "unfitting-source",
        "unfitting-source-and-vae",
        "vae-alone",
        "encoder-of-another-size",
        "dev",
        "sdnq-dev",
        "vae-target",
    ],
)
def test_a_flux2_model_without_a_text_encoder_generate_can_use_cannot_be_calibrated(target, models, encoder) -> None:
    """A FLUX.2 model that is no pipeline compiles only with a text encoder: a fitting pipeline's, or a standalone one of
    its size. A pipeline that does not fit gives only its VAE, so beside it alone, or beside a standalone VAE, no case
    compiles: `pnpm graphs:export` rejects each with "Generate needs a Qwen3 Encoder" ("a Mistral Encoder" for [dev])."""
    plan = _plan(target, models)

    assert not plan.supported and plan.cases == [] and plan.device_class is not None
    assert "text encoder" in (plan.reason or "") and f"{encoder} encoder" in (plan.reason or "")


def _text_llm_serving_qwen3(key: str, variant: Qwen3VariantType) -> SimpleNamespace:
    role = ModelRole(type=ModelType.Qwen3Encoder, format=ModelFormat.Qwen3Encoder, variant=variant)
    return _model(key, BaseModelType.Any, ModelType.TextLLM, roles=[role])


def test_a_text_llm_serving_as_the_klein_qwen3_encoder_is_a_standalone_encoder() -> None:
    """Generate offers such a folder in the Qwen3 Encoder picker, and the loader node asks for it in that role."""
    right_size = _text_llm_serving_qwen3("llm-8b", Qwen3VariantType.Qwen3_8B)
    wrong_size = _text_llm_serving_qwen3("llm-4b", Qwen3VariantType.Qwen3_4B)

    assert _plan(GGUF_KLEIN_9B, [FLUX2_VAE, right_size]).supported
    plan = _plan(GGUF_KLEIN_9B, [FLUX2_VAE, wrong_size])
    assert not plan.supported and "Qwen3 8B encoder" in (plan.reason or "")
    assert not _plan(GGUF_KLEIN_9B, [FLUX2_VAE, _model("llm", BaseModelType.Any, ModelType.TextLLM)]).supported


def test_a_flux2_vae_is_calibrated_through_a_main_model_whose_graph_compiles() -> None:
    """The GGUF model sorts first but has no encoder; the 4B pipeline brings its own and takes the `vae` pick."""
    gguf = _model("a-klein-9b-gguf", BaseModelType.Flux2, format="gguf_quantized", variant=Flux2VariantType.Klein9B)
    pipeline = _sdnq_pipeline("b-klein-4b-sdnq", BaseModelType.Flux2, variant=Flux2VariantType.Klein4B)

    plan = _plan(FLUX2_VAE, [gguf, pipeline])

    assert (plan.supported, plan.calibrated_through) == (True, "b-klein-4b-sdnq")
    assert _lines_of(plan) == {("decode_bf16", (("vae", "flux2-vae"),))}


def test_a_flux2_model_decoding_with_its_component_source_picks_no_vae_beside_a_cpu_one() -> None:
    """Generate fills no `vae` slot while a component source supplies the VAE, so a CPU-only VAE is no reason to pin
    another: the pin would decode with a standalone VAE instead of the source's."""
    models = [
        _model("klein-9b-diffusers", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein9B),
        _model("a-cpu-vae", BaseModelType.Flux2, ModelType.VAE, cpu_only=True),
        _model("b-gpu-vae", BaseModelType.Flux2, ModelType.VAE, cpu_only=False),
    ]

    assert _lines_of(_plan(GGUF_KLEIN_9B, models, vae_dtypes=FP32_VAES)) == {("decode_bf16", ())}


def test_a_standalone_flux_vae_is_not_calibrated_through_an_sdnq_pipeline_that_drops_the_pick() -> None:
    """Generate sends no VAE for a self-contained FLUX.1 SDNQ pipeline, which decodes with its own, so a VAE target goes
    through another main model, here one that sorts after it; without one it cannot be calibrated."""
    flux_vae = _model("ae", BaseModelType.Flux, ModelType.VAE)
    sdnq = _sdnq_pipeline("a-flux-sdnq", BaseModelType.Flux)
    flux = _model("b-flux", BaseModelType.Flux)

    plan = _plan(flux_vae, [sdnq, flux, *FLUX1_ENCODERS], vae_dtypes=FP32_VAES)
    alone = _plan(flux_vae, [sdnq])

    assert (plan.calibrated_through, _lines_of(plan)) == ("b-flux", {("decode_fp32", (("vae", "ae"),))})
    assert not alone.supported and "takes a VAE pick" in (alone.reason or "") and alone.cases == []


CARD_16GB = DeviceClass(vendor="amd", name="AMD Radeon RX 9060 XT", total_mib=16304, backend="hip", arch="gfx1200")
OUTSIDE_MIB = 2628
"""What a 16 GB card measured in use besides the torch allocator while its calibration decoded (driver less torch's
reserve, RX 9060 XT on Windows)."""
# About what the shipped SD estimates price a decode at there: 9058 MiB at 2112px fp16, 8521 MiB at 1216px fp32.
SD_16GB_PER_PIXEL = {"fp16": 2100, "fp32": 6000}


def _sd_16gb(estimator: str, height: int, width: int, dtype: str) -> int:
    return SD_16GB_PER_PIXEL[dtype] * height * width


def test_on_a_16gb_card_the_largest_size_leaves_the_vae_fully_resident_beside_its_reservation() -> None:
    """The cache can give 16304 - 2628 = 13676 MiB, below the 14673 MiB the pretile share allows; less 1 GiB for the
    VAE, the reservation (1.5x the estimate) may take 12652 MiB, 13266583552 bytes. fp16 at 2100 B/px: 2048px needs
    13212057600, 2112px 14050713600. fp32 at 6000 B/px: 1152px needs 11943936000, 1216px 13307904000. The share of the
    card alone would have allowed 2112px and 1216px, the sizes that ran partly resident."""
    plan = _plan(
        _model("sdxl", BaseModelType.StableDiffusionXL),
        device_class=CARD_16GB,
        reservation=_sd_16gb,
        capacity_bytes=(CARD_16GB.total_mib - OUTSIDE_MIB) * 2**20,
    )

    assert [(case.line, case.width) for case in plan.cases] == [
        ("decode_fp16", 1024),
        ("decode_fp16", 1408),
        ("decode_fp16", 2048),
        ("decode_fp32", 576),
        ("decode_fp32", 768),
        ("decode_fp32", 1152),
    ]


def _cache(device: str, *, reserve_gb: float = 0.0, cap_gb: float | None = None, floor_gb: float = 1.0) -> ModelCache:
    """A model cache whose execution device is `device`, built on the CPU: every memory query is patched out."""
    cache = ModelCache(
        execution_device_working_mem_gb=floor_gb,
        enable_partial_loading=True,
        keep_ram_copy_of_weights=True,
        max_vram_cache_size_gb=cap_gb,
        reserve_vram_gb=reserve_gb,
        execution_device="cpu",
        storage_device="cpu",
        logger=MagicMock(),
    )
    cache._execution_device = torch.device(device)
    return cache


def _plan_with_cache(tmp_path: Path, mock_invoker: Invoker, device: torch.device, device_class: DeviceClass, cache):
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)
    model_manager = MagicMock()
    model_manager.store.get_model.return_value = sdxl
    model_manager.store.all_models.return_value = [sdxl]
    model_manager.load.ram_caches = {str(device): cache}
    mock_invoker.services.model_manager = model_manager
    service = calibration_service(
        tmp_path,
        devices=lambda: [device],
        device_class=device_class,
        untiled_decode_reservation=lambda estimator, height, width, dtype, device: _sd_16gb(
            estimator, height, width, dtype
        ),
        device_memory=None,
    )
    service.start(mock_invoker)
    try:
        return service.get_plan("sdxl")
    finally:
        service.stop(mock_invoker)


@pytest.mark.parametrize(
    "process_mib, reserve_gb, cap_gb",
    [(16304 - OUTSIDE_MIB, 0.0, None), (16304, OUTSIDE_MIB / 1024, None), (16304, 0.0, (16304 - OUTSIDE_MIB) / 1024)],
    ids=["outside-use", "reserve-vram", "cache-cap"],
)
def test_the_plan_sizes_for_what_the_cache_gives_a_calibration_lock(
    tmp_path: Path, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch, process_mib: int, reserve_gb, cap_gb
) -> None:
    """A dedicated card: the calibration's offload moves every other model out, so what they hold counts; the cache's
    reserve and cap apply."""
    # The simulated card has dedicated VRAM even on a host with integrated CUDA.
    monkeypatch.setattr(devices, "device_is_integrated", lambda device: False)
    monkeypatch.setattr(
        TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, device: ((process_mib - 2048) * MIB, 16304 * MIB))
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 2048 * MIB)
    cache = _cache("cuda:0", reserve_gb=reserve_gb, cap_gb=cap_gb)

    plan = _plan_with_cache(tmp_path, mock_invoker, GPU, CARD_16GB, cache)

    assert max(case.width for case in plan.cases if case.line == "decode_fp16") == 2048
    assert max(case.width for case in plan.cases if case.line == "decode_fp32") == 1152


@pytest.mark.parametrize(
    "worker_floor, global_floor, supported", [(15.0, 15.0, False), (15.0, 1.0, False), (1.0, 15.0, True)]
)
def test_the_plan_uses_the_calibration_devices_working_memory_floor(
    tmp_path: Path, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch, worker_floor, global_floor, supported
) -> None:
    """A 15 GiB floor on this worker leaves too little room for a fully resident VAE, even on the smallest case.
    Changes to the global configuration after the cache was built must not alter the plan."""
    monkeypatch.setattr(devices, "device_is_integrated", lambda device: False)
    monkeypatch.setattr(TorchDevice, "cuda_mem_get_info", classmethod(lambda cls, device: (14256 * MIB, 16304 * MIB)))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 2048 * MIB)
    monkeypatch.setattr(mock_invoker.services.configuration, "device_working_mem_gb", global_floor)

    device = torch.device("cuda:1")
    plan = _plan_with_cache(tmp_path, mock_invoker, device, CARD_16GB, _cache(str(device), floor_gb=worker_floor))

    assert bool(plan.cases) is supported
    assert plan.supported is supported


@pytest.mark.parametrize("device", ["mps", "xpu:0"], ids=["mps", "integrated-xpu"])
def test_a_device_that_shares_system_memory_sizes_for_the_ram_the_host_has_available(
    tmp_path: Path, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """32 GiB of unified memory: the host has 10 GiB available, the backend holds 2 GiB for this process, and models
    and tensors take 3 GiB of that now. The calibration's offload moves nothing on such a device, so the lock gets 9
    GiB, as the cache counts it, and a case may take 8 GiB beside the VAE's 1 GiB: at 2100 B/px (fp16) the largest
    square is 1600px, at 6000 B/px (fp32) 960px. Without the live allocations taken off: 1920px and 1088px; with 90%
    of the total, what the plan read first: 3072px and 1792px."""
    gpu = torch.device(device)
    shared = DeviceClass(vendor="test", name="Unified 32GB", total_mib=32 * 1024, backend=gpu.type, arch=None)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total=32 * GIB, available=10 * GIB))
    monkeypatch.setattr(torch.mps, "driver_allocated_memory", lambda: 2 * GIB)
    monkeypatch.setattr(torch.mps, "current_allocated_memory", lambda: 3 * GIB)
    monkeypatch.setattr(torch.xpu, "memory_reserved", lambda device=None: 2 * GIB, raising=False)
    monkeypatch.setattr(torch.xpu, "memory_allocated", lambda device=None: 3 * GIB, raising=False)
    monkeypatch.setattr(torch.xpu, "memory_stats", lambda device=None: {}, raising=False)
    monkeypatch.setattr(counters, "xpu_memory_info", lambda device: None)
    monkeypatch.setattr(devices, "xpu_device_is_integrated", lambda device: True)
    cache = _cache(device)

    plan = _plan_with_cache(tmp_path, mock_invoker, gpu, shared, cache)

    assert cache.calibration_capacity() == 9 * GIB
    assert max(case.width for case in plan.cases if case.line == "decode_fp16") == 1600
    assert max(case.width for case in plan.cases if case.line == "decode_fp32") == 960
    # Beside each case's working memory the lock still has room for the VAE, as the cache budgets it.
    for case in plan.cases:
        reservation = calibration_reservation(_sd_16gb(case.estimator, case.height, case.width, case.line[7:]))
        assert cache.memory_manager._get_vram_available(reservation) >= VAE_WEIGHTS_ALLOWANCE_BYTES


def test_the_largest_size_is_capped_at_what_generate_accepts() -> None:
    assert case_sides(lambda side: side * side, 10**15) == [2048, 2880, 4096]


def test_a_card_that_cannot_hold_a_small_decode_with_headroom_is_unsupported() -> None:
    small = DeviceClass(vendor="nvidia", name="Test GPU 2GB", total_mib=2048, backend="cuda", arch="sm_75")

    plan = _plan(
        _model("flux", BaseModelType.Flux),
        [_model("ae", BaseModelType.Flux, ModelType.VAE), *FLUX1_ENCODERS],
        device_class=small,
    )

    assert not plan.supported and "Test GPU 2GB cannot hold" in (plan.reason or "") and plan.cases == []


def test_shared_with_lists_the_models_whose_decode_prices_with_the_same_lines() -> None:
    """On cuDNN the SD, SD3 and FLUX.1 estimators all price with the SD3 entry's values: an SDXL calibration (fp16 and
    fp32) moves SD1 models and an SD3 model running fp16, but not FLUX.1, which decodes in bf16."""
    target = _model("sdxl", BaseModelType.StableDiffusionXL)
    models = [
        _model("sd1", BaseModelType.StableDiffusion1),
        _model("sd3", BaseModelType.StableDiffusion3),
        _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE),
        _model("sdxl-vae-cpu", BaseModelType.StableDiffusionXL, ModelType.VAE, cpu_only=True),
        _model("flux", BaseModelType.Flux),
        _model("lora", BaseModelType.StableDiffusionXL, ModelType.LoRA),
        _model("wan", BaseModelType.Wan),
    ]

    plan = _plan(target, models)

    assert [(shared.key, shared.lines) for shared in plan.shared_with] == [
        ("sd1", ["decode_fp16", "decode_fp32"]),
        ("sd3", ["decode_fp16"]),
        ("sdxl-vae", ["decode_fp16", "decode_fp32"]),
    ]


def _shared(plan) -> list[tuple[str, list[str]]]:
    return [(shared.key, shared.lines) for shared in plan.shared_with]


def test_a_flagged_standalone_vae_is_not_calibrated_through_a_main_model_whose_vae_runs_fp16() -> None:
    """Only the target is flagged: it decodes in bf16 and fp32, and the only main model decodes with its own unflagged
    VAE in fp16 and fp32. The plan reports the bf16 line as not measured, and lists what the cases do measure: the SD3
    model running fp16 is moved, nothing is claimed for bf16."""
    target = _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    models = [_model("sdxl", BaseModelType.StableDiffusionXL), _model("sd3", BaseModelType.StableDiffusion3)]

    plan = _plan(target, models, vae_dtypes=_sd_dtypes(flagged={"sdxl-vae"}))

    assert {case.line for case in plan.cases} == {"decode_fp16", "decode_fp32"}
    assert _shared(plan) == [("sd3", ["decode_fp16"]), ("sdxl", ["decode_fp16", "decode_fp32"])]
    assert [note for note in plan.not_covered if note.startswith("decode_bf16")] != []
    assert not any(note.startswith(("decode_fp16", "decode_fp32")) for note in plan.not_covered)


def test_a_flagged_standalone_vae_is_calibrated_through_a_main_model_that_decodes_with_it() -> None:
    """A main model whose default VAE is the flagged target measures the target's own dtypes, so it is preferred over
    one that sorts first."""
    target = _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    plain = _model("a-plain", BaseModelType.StableDiffusionXL)
    with_target = _with_default_vae(_model("z-with-vae", BaseModelType.StableDiffusionXL), "sdxl-vae")

    plan = _plan(target, [plain, with_target], vae_dtypes=_sd_dtypes(flagged={"sdxl-vae"}))

    assert plan.calibrated_through == "z-with-vae"
    assert {case.line for case in plan.cases} == {"decode_bf16", "decode_fp32"}
    assert plan.not_covered == [next(note for note in plan.not_covered if note.startswith("encode"))]


def test_an_unflagged_standalone_vae_through_a_flagged_main_model_claims_only_the_lines_measured() -> None:
    """Only the main model is flagged: the cases measure bf16 and fp32, the target decodes in fp16 and fp32. The fp16
    line is reported as not measured, and the SD3 model running fp16 is not listed as moved by this calibration."""
    target = _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    models = [
        _model("sdxl", BaseModelType.StableDiffusionXL),
        _model("sd1", BaseModelType.StableDiffusion1),
        _model("sd3", BaseModelType.StableDiffusion3),
    ]

    plan = _plan(target, models, vae_dtypes=_sd_dtypes(flagged={"sdxl"}))

    assert plan.calibrated_through == "sdxl"
    assert {case.line for case in plan.cases} == {"decode_bf16", "decode_fp32"}
    assert _shared(plan) == [("sd1", ["decode_fp32"]), ("sdxl", ["decode_bf16", "decode_fp32"])]
    assert [note for note in plan.not_covered if note.startswith("decode_fp16")] != []


def test_a_main_model_whose_fp32_decode_fits_no_size_reports_the_line_as_not_measured(miopen_windows) -> None:
    """With 3 GiB for the cache an fp16 decode fits a few sizes and an fp32 one none (the fp32 reservation is more than
    twice the fp16 one): the plan measures fp16 only, and says so for fp32 rather than leaving it silent."""
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)

    plan = _plan(sdxl, device_class=CARD_16, reservation=_shipped_untiled_decode, capacity_bytes=3 * GIB)

    assert {case.line for case in plan.cases} == {"decode_fp16"}
    assert [note.split(":")[0] for note in plan.not_covered] == ["encode", "decode_fp32"]
    assert "this calibration does not measure it" in plan.not_covered[1]


def test_a_plan_that_measures_none_of_the_targets_dtypes_is_unsupported(miopen_windows) -> None:
    """Only the standalone VAE is flagged: it decodes in bf16 and fp32, neither of which fits the 3 GiB, and the main
    model's own VAE would measure fp16 alone, which no estimate of the target reads."""
    target = _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    main = _model("sdxl", BaseModelType.StableDiffusionXL)

    plan = _plan(
        target,
        [main],
        device_class=CARD_16,
        reservation=_shipped_untiled_decode,
        capacity_bytes=3 * GIB,
        vae_dtypes=_sd_dtypes(flagged={"sdxl-vae"}),
    )

    assert not plan.supported and plan.cases == [] and plan.shared_with == []
    assert "neither fits the memory free on the GPU now" in (plan.reason or "")
    assert "default VAE" not in (plan.reason or "")


@pytest.mark.parametrize("flagged, target_half, main_half", [("sdxl-vae", "bf16", "fp16"), ("sdxl", "fp16", "bf16")])
def test_an_unsupported_vae_plan_names_the_fp32_size_and_the_other_vae_and_its_way_out_works(
    flagged: str, target_half: str, main_half: str
) -> None:
    """A card where an fp16 and a bf16 decode cost the same and an fp32 one fits no size: the standalone VAE's half
    decode would fit, but the only main model decodes with its own VAE in the other half precision. Making the VAE that
    model's default VAE, as the reason says, measures it."""
    target = _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    main = _model("sdxl", BaseModelType.StableDiffusionXL)
    dtypes = _sd_dtypes(flagged={flagged})

    def reservation(estimator: str, height: int, width: int, dtype: str) -> int:
        return (100_000 if dtype == "fp32" else 1000) * height * width

    plan = _plan(target, [main], reservation=reservation, vae_dtypes=dtypes)

    assert not plan.supported
    assert f"decodes in {target_half} or fp32. fp32 does not fit" in (plan.reason or "")
    assert f"SDXL, through which it would be measured, decodes in {main_half} with another VAE" in plan.reason
    assert "set SDXL-VAE as the default VAE of SDXL" in plan.reason

    advised = _plan(target, [_with_default_vae(main, "sdxl-vae")], reservation=reservation, vae_dtypes=dtypes)

    assert advised.supported and {case.line for case in advised.cases} == {f"decode_{target_half}"}


def test_a_standalone_vae_is_calibrated_through_a_compatible_main_model() -> None:
    flux_vae = _model("ae", BaseModelType.Flux, ModelType.VAE)
    z_image = _model("z-image", BaseModelType.ZImage)
    sdxl_vae = _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)

    flux_plan = _plan(flux_vae, [z_image, sdxl, QWEN3_4B])
    sd_plan = _plan(sdxl_vae, [z_image, sdxl])

    # Z-Image decodes with a FLUX.1 VAE, through its `vae` slot.
    assert (flux_plan.supported, flux_plan.calibrated_through, flux_plan.estimators) == (True, "z-image", ["vae.flux"])
    assert {(case.model_key, tuple(case.components.items())) for case in flux_plan.cases} == {
        ("z-image", (("vae", "ae"),))
    }
    # The SD bases pick a VAE through a setting a case cannot set: the main model's own VAE runs the same lines.
    assert (sd_plan.supported, sd_plan.calibrated_through) == (True, "sdxl")
    assert {(case.model_key, tuple(case.components.items())) for case in sd_plan.cases} == {("sdxl", ())}


def test_a_main_model_picks_a_gpu_vae_where_generate_could_fill_in_one_on_the_cpu() -> None:
    flux = _model("flux", BaseModelType.Flux)
    cpu = _model("a-cpu-vae", BaseModelType.Flux, ModelType.VAE, cpu_only=True)
    gpu = _model("b-gpu-vae", BaseModelType.Flux, ModelType.VAE, cpu_only=False)

    assert {tuple(case.components.items()) for case in _plan(flux, [cpu, gpu, *FLUX1_ENCODERS]).cases} == {
        (("vae", "b-gpu-vae"),)
    }
    assert {tuple(case.components.items()) for case in _plan(flux, [gpu, *FLUX1_ENCODERS]).cases} == {()}


def _with_default_vae(model: SimpleNamespace, vae_key: str) -> SimpleNamespace:
    return SimpleNamespace(**{**vars(model), "default_settings": SimpleNamespace(vae=vae_key)})


SDXL_CPU_VAE = _model("sdxl-cpu-vae", BaseModelType.StableDiffusionXL, ModelType.VAE, cpu_only=True)


def test_an_sd_model_whose_default_vae_runs_on_the_cpu_cannot_be_calibrated() -> None:
    """Selecting the model applies its default VAE (`getModelDefaultVae`), and the SD graph decodes with it; an SD case
    has no `vae` slot to pick another. A default the model does not accept is not applied, so its own VAE decodes."""
    sdxl = _with_default_vae(_model("sdxl", BaseModelType.StableDiffusionXL), "sdxl-cpu-vae")
    gpu_vae = _model("sdxl-gpu-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    sd1_cpu_vae = _model("sd1-cpu-vae", BaseModelType.StableDiffusion1, ModelType.VAE, cpu_only=True)

    plan = _plan(sdxl, [SDXL_CPU_VAE, gpu_vae])

    assert not plan.supported and plan.cases == []
    assert "default VAE, SDXL-CPU-VAE, which runs on the CPU" in (plan.reason or "")
    assert _plan(_with_default_vae(sdxl, "sdxl-gpu-vae"), [SDXL_CPU_VAE, gpu_vae]).supported
    assert _plan(_with_default_vae(sdxl, "sd1-cpu-vae"), [sd1_cpu_vae]).supported


def test_an_sd_vae_is_calibrated_through_a_main_model_whose_default_vae_runs_on_the_gpu() -> None:
    sdxl_vae = _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    on_the_cpu = _with_default_vae(_model("a-sdxl", BaseModelType.StableDiffusionXL), "sdxl-cpu-vae")
    own_vae = _model("b-sdxl", BaseModelType.StableDiffusionXL)

    plan = _plan(sdxl_vae, [on_the_cpu, own_vae, SDXL_CPU_VAE])
    alone = _plan(sdxl_vae, [on_the_cpu, SDXL_CPU_VAE])

    assert (plan.supported, plan.calibrated_through) == (True, "b-sdxl")
    assert not alone.supported and "A-SDXL decodes with its default VAE" in (alone.reason or "")


def test_a_model_with_a_vae_slot_picks_a_gpu_vae_over_its_default_one_on_the_cpu() -> None:
    sd3 = _with_default_vae(_model("sd3", BaseModelType.StableDiffusion3, format="diffusers"), "a-cpu-vae")
    cpu = _model("a-cpu-vae", BaseModelType.StableDiffusion3, ModelType.VAE, cpu_only=True)
    gpu = _model("b-gpu-vae", BaseModelType.StableDiffusion3, ModelType.VAE)

    assert {tuple(case.components.items()) for case in _plan(sd3, [cpu, gpu]).cases} == {(("vae", "b-gpu-vae"),)}
    alone = _plan(sd3, [cpu])
    assert not alone.supported and "no compatible VAE that runs on the GPU" in (alone.reason or "")


@pytest.mark.parametrize(
    "pipeline, vae_base",
    [
        (_model("klein", BaseModelType.Flux2, format="diffusers"), BaseModelType.Flux2),
        (_model("z-image", BaseModelType.ZImage, format="diffusers"), BaseModelType.Flux),
    ],
    ids=["flux2-diffusers", "z-image-diffusers"],
)
def test_a_pipeline_with_a_default_vae_decodes_with_it_in_the_standalone_vaes_dtype(pipeline, vae_base) -> None:
    """The FLUX.2 and Z-Image model loader nodes take the `vae` setting over the pipeline's own VAE. Under `precision:
    float32` a standalone FLUX VAE stays fp32 where both pipelines' own VAEs load in bf16; one on the CPU gives way to
    a pick on the GPU."""
    cpu = _model("a-cpu-vae", vae_base, ModelType.VAE, cpu_only=True)
    gpu = _model("b-gpu-vae", vae_base, ModelType.VAE)

    assert _lines_of(_plan(pipeline, [cpu, gpu], vae_dtypes=FP32_VAES)) == {("decode_bf16", ())}
    assert _lines_of(_plan(_with_default_vae(pipeline, "b-gpu-vae"), [cpu, gpu], vae_dtypes=FP32_VAES)) == {
        ("decode_fp32", ())
    }
    assert _lines_of(_plan(_with_default_vae(pipeline, "a-cpu-vae"), [cpu, gpu], vae_dtypes=FP32_VAES)) == {
        ("decode_fp32", (("vae", "b-gpu-vae"),))
    }


def test_a_flux_sdnq_pipeline_decodes_with_its_own_vae_whatever_its_default_vae() -> None:
    """Generate sends no VAE for a self-contained FLUX.1 SDNQ pipeline, its default one included: a default on the CPU
    neither refuses the plan nor moves it to the standalone VAE's dtype."""
    cpu = _model("a-cpu-vae", BaseModelType.Flux, ModelType.VAE, cpu_only=True)
    sdnq = _with_default_vae(_sdnq_pipeline("flux-sdnq", BaseModelType.Flux), "a-cpu-vae")

    plan = _plan(sdnq, [cpu], vae_dtypes=FP32_VAES)

    assert plan.supported and _lines_of(plan) == {(f"decode_{FLUX_PIPELINE_VAE_DTYPE}", ())}
    assert _lines_of(_plan(sdnq, [cpu])) == {(f"decode_{FLUX_PIPELINE_VAE_DTYPE}", ())}


@pytest.mark.parametrize(
    "target, models, reason",
    [
        (_model("ae", BaseModelType.Flux, ModelType.VAE, cpu_only=True), [_model("f", BaseModelType.Flux)], "CPU"),
        (
            _model("ae", BaseModelType.Flux, ModelType.VAE),
            [_model("s", BaseModelType.StableDiffusionXL)],
            "no compatible",
        ),
        (_model("lora", BaseModelType.Flux, ModelType.LoRA), [], "this is a flux lora model"),
        (_model("qwen", BaseModelType.QwenImage), [], "this is a qwen-image main model"),
        (_model("refiner", BaseModelType.StableDiffusionXLRefiner), [], "plain text prompt"),
        (_model("ideogram", BaseModelType.Ideogram4), [], "plain text prompt"),
        (_model("fill", BaseModelType.Flux, variant=FluxVariantType.DevFill), [], "dev_fill variant"),
        (_model("inpaint", BaseModelType.StableDiffusion1, variant=ModelVariantType.Inpaint), [], "inpaint variant"),
    ],
    ids=["cpu-only-vae", "vae-without-main", "lora", "uncovered-base", "refiner", "ideogram", "fill", "inpaint"],
)
def test_models_a_text_to_image_decode_cannot_calibrate_say_why(target, models, reason) -> None:
    plan = _plan(target, models)

    assert not plan.supported and reason in (plan.reason or "")
    assert plan.cases == [] and plan.shared_with == [] and plan.estimated_seconds is None


_DECODE_NODES = {
    BaseModelType.StableDiffusion1: "latents_to_image",
    BaseModelType.StableDiffusion2: "latents_to_image",
    BaseModelType.StableDiffusionXL: "latents_to_image",
    BaseModelType.StableDiffusionXLRefiner: "latents_to_image",
    BaseModelType.StableDiffusion3: "sd3_latents_to_image",
    BaseModelType.Flux: "flux_vae_decode",
    BaseModelType.ZImage: "z_image_latents_to_image",
    BaseModelType.Flux2: "flux2_vae_decode",
    BaseModelType.Ideogram4: "ideogram4_latents_to_image",
    BaseModelType.CogView4: "cogview4_latents_to_image",
}
"""The node each base's text-to-image graph decodes with (`invokeai/app/invocations/vae/`)."""


@pytest.mark.parametrize("base", sorted(DECODE_LINES, key=str))
def test_each_base_plans_the_estimator_its_decode_node_prices_with(base: BaseModelType) -> None:
    """`DECODE_LINES` restates what the decode nodes do; a node that switches its estimator must fail here."""
    assert set(DECODE_LINES) == set(_DECODE_NODES)
    node = importlib.import_module(f"invokeai.app.invocations.vae.{_DECODE_NODES[base]}")
    [estimate] = [
        value
        for name, value in vars(node).items()
        if name.startswith("estimate_vae_working_memory_") and value is getattr(vae_working_memory, name, None)
    ]
    defaults = {"tile_size": None, "fp32": False, "run_dtype": torch.float16, "device": GPU}
    kwargs = {name: defaults[name] for name in inspect.signature(estimate).parameters if name in defaults}
    vae = torch.nn.Linear(1, 1).to(torch.bfloat16)

    with patch.object(vae_working_memory, "sdpa_score_matrix_bytes", return_value=0):
        priced = estimate("decode", torch.zeros(1, 16, 64, 64), vae, **kwargs)

    assert priced.estimator == DECODE_LINES[base].estimator


def test_the_sd_decode_precisions_are_the_dtypes_the_sd_nodes_cast_to() -> None:
    names = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
    cast = {names[sd_vae_precision.sd_vae_run_dtype("decode", fp32, GPU)] for fp32 in (False, True)}
    assert set(DECODE_LINES[BaseModelType.StableDiffusionXL].dtypes) == cast


@pytest.mark.parametrize(
    "devices, reason",
    [([GPU, torch.device("cuda:1")], "single generation device"), ([torch.device("cpu")], "GPU memory")],
    ids=["two-gpus", "no-gpu"],
)
def test_a_machine_that_cannot_calibrate_says_why_in_the_plan(
    tmp_path: Path, mock_invoker: Invoker, devices, reason
) -> None:
    flux = _model("flux", BaseModelType.Flux)
    model_manager = MagicMock()
    model_manager.store.get_model.return_value = flux
    model_manager.store.all_models.return_value = [flux]
    mock_invoker.services.model_manager = model_manager
    service = calibration_service(tmp_path, devices=lambda: devices)
    service.start(mock_invoker)
    try:
        plan = service.get_plan("flux")
    finally:
        service.stop(mock_invoker)

    assert not plan.supported and reason in (plan.reason or "")
    assert plan.device_class is None and plan.estimators == ["vae.flux"] and plan.cases == []


# `force_tiled_decode` and a decode with no VAE on the GPU: runs that would measure no decode line.


def _service_plan(tmp_path: Path, mock_invoker: Invoker, target, models=(), **config):
    model_manager = MagicMock()
    model_manager.store.get_model.return_value = target
    model_manager.store.all_models.return_value = [target, *models]
    mock_invoker.services.model_manager = model_manager
    for name, value in config.items():
        setattr(mock_invoker.services.configuration, name, value)
    service = calibration_service(
        tmp_path, untiled_decode_reservation=lambda estimator, h, w, dtype, device: 1000 * h * w
    )
    service.start(mock_invoker)
    try:
        return service.get_plan(target.key)
    finally:
        service.stop(mock_invoker)


@pytest.mark.parametrize(
    "target, models",
    [
        (_model("sdxl", BaseModelType.StableDiffusionXL), []),
        (_model("flux", BaseModelType.Flux), [_model("ae", BaseModelType.Flux, ModelType.VAE)]),
        (_model("z-image", BaseModelType.ZImage, format="diffusers"), []),
        (_model("klein", BaseModelType.Flux2, format="diffusers"), []),
        (_model("ae", BaseModelType.Flux, ModelType.VAE), [_model("flux", BaseModelType.Flux)]),
    ],
    ids=["sdxl", "flux", "z-image", "flux2", "flux-vae"],
)
def test_force_tiled_decode_leaves_nothing_to_calibrate_and_says_how_to_change_that(
    tmp_path: Path, mock_invoker: Invoker, target, models
) -> None:
    """With `force_tiled_decode` every generation decodes tiled, so a case measures no untiled line, and no estimate
    would read one."""
    plan = _service_plan(tmp_path, mock_invoker, target, models, force_tiled_decode=True)

    assert not plan.supported and plan.cases == [] and plan.device_class is not None
    assert "force_tiled_decode" in (plan.reason or "")


@pytest.mark.parametrize(
    "target",
    [
        _model("sd3", BaseModelType.StableDiffusion3, format="diffusers"),
        _model("cogview4", BaseModelType.CogView4),
    ],
)
def test_force_tiled_decode_leaves_the_decodes_that_ignore_it_calibratable(
    tmp_path: Path, mock_invoker: Invoker, target
) -> None:
    assert _service_plan(tmp_path, mock_invoker, target, force_tiled_decode=True).supported


@pytest.mark.parametrize("base", sorted(DECODE_LINES, key=str))
def test_the_bases_force_tiled_decode_stops_are_those_whose_decode_node_reads_it(base: BaseModelType) -> None:
    node = importlib.import_module(f"invokeai.app.invocations.vae.{_DECODE_NODES[base]}")
    assert ("force_tiled_decode" in inspect.getsource(node)) == (base in FORCE_TILED_BASES)


@pytest.mark.parametrize(
    "main, vae_base",
    [
        (_model("flux", BaseModelType.Flux), BaseModelType.Flux),
        (_model("z-image-gguf", BaseModelType.ZImage, format="gguf_quantized"), BaseModelType.Flux),
        (_model("klein-gguf", BaseModelType.Flux2, format="gguf_quantized"), BaseModelType.Flux2),
    ],
    ids=["flux", "z-image", "flux2"],
)
def test_a_model_that_needs_a_standalone_vae_and_has_none_on_the_gpu_cannot_be_calibrated(main, vae_base) -> None:
    """The decode would run on the CPU, where no calibration window opens; without any VAE the graph cannot compile.
    (The FLUX.2 model takes its text encoder from the standalone one.)"""
    cpu_vae = _model("cpu-vae", vae_base, ModelType.VAE, cpu_only=True)

    for models in ([cpu_vae], []):
        plan = _plan(main, [*models, QWEN3_8B, QWEN3_4B, *FLUX1_ENCODERS])
        assert not plan.supported and plan.cases == [] and "GPU" in (plan.reason or "")
    assert _plan(
        main, [cpu_vae, _model("gpu-vae", vae_base, ModelType.VAE), QWEN3_8B, QWEN3_4B, *FLUX1_ENCODERS]
    ).supported


def test_a_pipeline_with_its_own_vae_needs_no_gpu_vae_beside_it() -> None:
    cpu_vae = _model("cpu-vae", BaseModelType.Flux2, ModelType.VAE, cpu_only=True)
    klein_9b = _model("klein-9b", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein9B)

    assert _plan(_model("klein", BaseModelType.Flux2, format="diffusers"), [cpu_vae]).supported
    # Nor does a FLUX.2 model decoding with its component source's VAE.
    assert _plan(GGUF_KLEIN_9B, [cpu_vae, klein_9b]).supported


SD3_GGUF = _model("a-sd3-gguf", BaseModelType.StableDiffusion3, format="gguf_quantized")
SD3_DIFFUSERS = _model("b-sd3-diffusers", BaseModelType.StableDiffusion3, format="diffusers")
SD3_VAE = _model("sd3-vae", BaseModelType.StableDiffusion3, ModelType.VAE)


@pytest.mark.parametrize(
    "encoders, install",
    [
        ([], "Install a T5 encoder, a CLIP-L encoder and a CLIP-G encoder."),
        ([T5, CLIP_L], "Install a CLIP-G encoder."),
        # A CLIP-L does not fill the CLIP-G slot, nor a CLIP-G the CLIP-L one.
        ([T5, CLIP_G], "Install a CLIP-L encoder."),
        ([CLIP_L, CLIP_G], "Install a T5 encoder."),
    ],
    ids=["none", "no-clip-g", "no-clip-l", "no-t5"],
)
def test_an_sd3_gguf_without_its_standalone_encoders_cannot_be_calibrated(encoders, install) -> None:
    """An SD3 GGUF holds the transformer alone: Generate requires a T5, a CLIP-L and a CLIP-G encoder beside it, and
    `pnpm graphs:export` rejects each case without one ("Generate needs a CLIP G encoder for non-Diffusers SD3
    models")."""
    plan = _plan(SD3_GGUF, [SD3_VAE, *encoders])

    assert not plan.supported and plan.cases == [] and plan.device_class is not None
    assert "A-SD3-GGUF holds only the SD3 transformer" in (plan.reason or "")
    assert (plan.reason or "").endswith(install)


def test_an_sd3_vae_is_calibrated_through_a_main_model_whose_graph_compiles() -> None:
    """The GGUF sorts first but has no encoders; the Diffusers pipeline brings its own and takes the `vae` pick. With
    the encoders installed the GGUF compiles, and as the first by name it calibrates the VAE."""
    plan = _plan(SD3_VAE, [SD3_GGUF, SD3_DIFFUSERS])
    with_encoders = _plan(SD3_VAE, [SD3_GGUF, SD3_DIFFUSERS, *SD3_ENCODERS])

    assert (plan.supported, plan.calibrated_through) == (True, "b-sd3-diffusers")
    assert _lines_of(plan) == {("decode_fp16", (("vae", "sd3-vae"),))}
    assert (with_encoders.supported, with_encoders.calibrated_through) == (True, "a-sd3-gguf")


def test_an_sd3_vae_whose_only_main_model_is_a_gguf_without_encoders_cannot_be_calibrated() -> None:
    plan = _plan(SD3_VAE, [SD3_GGUF, T5])

    assert not plan.supported and plan.cases == []
    assert "A-SD3-GGUF holds only the SD3 transformer" in (plan.reason or "")


def test_an_sd3_gguf_whose_only_vae_runs_on_the_cpu_cannot_be_calibrated() -> None:
    """Generate fills the GGUF's required `vae` slot with the CPU VAE, whose decode measures no GPU memory; a Diffusers
    pipeline decodes with its own VAE and picks none."""
    cpu_vae = _model("cpu-vae", BaseModelType.StableDiffusion3, ModelType.VAE, cpu_only=True)

    gguf = _plan(SD3_GGUF, [cpu_vae, *SD3_ENCODERS])
    diffusers = _plan(SD3_DIFFUSERS, [cpu_vae])

    assert not gguf.supported and gguf.cases == []
    assert "no compatible VAE that runs on the GPU" in (gguf.reason or "")
    assert diffusers.supported and _lines_of(diffusers) == {("decode_fp16", ())}
    # Beside a GPU VAE the GGUF pins it, so Generate's fill cannot land on the CPU one listed first; with GPU VAEs
    # alone Generate's fill is fine and the GGUF picks none.
    assert _lines_of(_plan(SD3_GGUF, [cpu_vae, SD3_VAE, *SD3_ENCODERS])) == {("decode_fp16", (("vae", "sd3-vae"),))}
    assert _lines_of(_plan(SD3_GGUF, [SD3_VAE, *SD3_ENCODERS])) == {("decode_fp16", ())}


# The pipeline VAE dtypes the plan restates, held to what their loaders yield (`own_vae_dtype`).


def _save_tiny_vae(folder: Path, vae_class: type, dtype: torch.dtype) -> None:
    vae = vae_class(
        block_out_channels=(32,),
        down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",),
        norm_num_groups=8,
        latent_channels=4,
        layers_per_block=1,
    )
    vae.to(dtype).save_pretrained(folder)


def _dtype_of(model: torch.nn.Module) -> str:
    return dtype_name(next(model.parameters()).dtype)


@pytest.mark.parametrize("on_disk", [torch.bfloat16, torch.float32], ids=["bf16-on-disk", "fp32-on-disk"])
@pytest.mark.parametrize(
    "vae_class", [AutoencoderKLFlux2, AutoencoderKL], ids=["flux2-autoencoder", "generic-autoencoder-fallback"]
)
def test_a_flux2_sdnq_pipelines_own_vae_loads_in_the_dtype_the_plan_sizes_for(tmp_path: Path, vae_class, on_disk):
    _save_tiny_vae(tmp_path / "vae", vae_class, on_disk)
    loader = Flux2SDNQCheckpointModel.__new__(Flux2SDNQCheckpointModel)

    vae = loader._load_vae(SimpleNamespace(path=str(tmp_path), submodels=None))

    assert _dtype_of(vae) == FLUX_PIPELINE_VAE_DTYPE


@pytest.mark.parametrize("safe_dtype", [torch.bfloat16, torch.float16], ids=["bf16-safe", "no-bf16"])
def test_a_z_image_sdnq_pipelines_own_vae_loads_in_the_bf16_safe_dtype_the_plan_sizes_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, safe_dtype
):
    _save_tiny_vae(tmp_path / "vae", AutoencoderKL, torch.bfloat16)
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", classmethod(lambda cls, device=None: safe_dtype))
    loader = ZImageSDNQCheckpointModel.__new__(ZImageSDNQCheckpointModel)

    vae = loader._load_vae(SimpleNamespace(path=str(tmp_path), submodels=None))

    assert _dtype_of(vae) == _vae_dtypes(torch.device("cpu")).z_image_pipeline == dtype_name(safe_dtype)


def test_a_flux_sdnq_pipelines_plain_vae_loads_in_the_dtype_the_plan_sizes_for(tmp_path: Path):
    _save_tiny_vae(tmp_path / "vae", AutoencoderKL, torch.float32)
    loader = FluxSDNQDiffusersModel.__new__(FluxSDNQDiffusersModel)

    assert _dtype_of(loader._load_vae(tmp_path / "vae")) == FLUX_PIPELINE_VAE_DTYPE


def test_a_flux2_diffusers_pipelines_own_vae_loads_in_the_dtype_the_plan_sizes_for(tmp_path: Path):
    _save_tiny_vae(tmp_path / "vae", AutoencoderKLFlux2, torch.float32)
    (tmp_path / "model_index.json").write_text(json.dumps({"vae": ["diffusers", "AutoencoderKLFlux2"]}))
    loader = Flux2DiffusersModel.__new__(Flux2DiffusersModel)
    loader._torch_device = torch.device("cpu")
    loader._torch_dtype = torch.float32
    loader._apply_fp8_layerwise_casting = lambda model, config, submodel_type: model

    vae = loader._load_model(SimpleNamespace(path=str(tmp_path), repo_variant=None), SubModelType.VAE)

    assert _dtype_of(vae) == FLUX_PIPELINE_VAE_DTYPE


@pytest.mark.parametrize("precision, expected", [("float32", "fp32"), ("bfloat16", "bf16"), ("auto", "bf16")])
def test_the_service_reads_a_standalone_flux_vaes_dtype_from_the_precision_setting(
    monkeypatch: pytest.MonkeyPatch, precision: str, expected: str
):
    """On a CUDA card `auto` is fp16, which the FLUX loaders turn into bf16 where the card has it."""
    monkeypatch.setattr(get_config(), "precision", precision)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device=None: "NVIDIA GeForce RTX 4090")
    empty = torch.empty
    # The bf16 probe on a card that has it; no CUDA device is needed for the answer.
    monkeypatch.setattr(torch, "empty", lambda *args, dtype, device: empty(0, dtype=dtype))

    assert _vae_dtypes(GPU).standalone_flux == expected


def _with_default_components(model: SimpleNamespace, **components: str) -> SimpleNamespace:
    return SimpleNamespace(**{**vars(model), "default_settings": SimpleNamespace(vae=None, components=components)})


@pytest.mark.parametrize(
    "target, encoders, install",
    [
        (_model("flux", BaseModelType.Flux, format="checkpoint"), [], "a T5 encoder and a CLIP-L encoder"),
        (_model("flux", BaseModelType.Flux, format="gguf_quantized"), [CLIP_L], "a T5 encoder"),
        (
            _model("flux", BaseModelType.Flux, format=ModelFormat.SDNQQuantized, submodels=_PIPELINE_SUBMODELS),
            [T5, CLIP_G],
            "a CLIP-L encoder",
        ),
    ],
    ids=["missing-both", "missing-t5", "partial-sdnq-with-wrong-clip"],
)
def test_a_flux1_model_without_its_standalone_encoders_cannot_be_calibrated(target, encoders, install) -> None:
    vae = _model("ae", BaseModelType.Flux, ModelType.VAE)
    plan = _plan(target, [vae, *encoders])

    assert not plan.supported and plan.cases == []
    assert (plan.reason or "").endswith(f"Install {install}.")
    assert _plan(target, [vae, *FLUX1_ENCODERS]).supported


@pytest.mark.parametrize(
    "source_key, encoders",
    [
        (None, []),
        ("missing", [QWEN3_8B]),
        ("partial", [_text_llm_serving_qwen3("llm-06b", Qwen3VariantType.Qwen3_06B)]),
        ("wrong-base", [_model("llm", BaseModelType.Any, ModelType.TextLLM, variant=Qwen3VariantType.Qwen3_4B)]),
    ],
    ids=["unselected-source", "stale-source-and-qwen3-8b", "partial-source-and-role-06b", "wrong-base-and-no-role"],
)
def test_a_split_z_image_model_needs_a_default_bundled_source_or_qwen3_4b(source_key, encoders) -> None:
    target = _model("z-image-gguf", BaseModelType.ZImage, format="gguf_quantized")
    if source_key is not None:
        target = _with_default_components(target, component_source=source_key)
    models = [
        _model("ae", BaseModelType.Flux, ModelType.VAE),
        _model("bundled", BaseModelType.ZImage, format="diffusers"),
        _model("partial", BaseModelType.ZImage, format=ModelFormat.SDNQQuantized, submodels={SubModelType.VAE: None}),
        _model("wrong-base", BaseModelType.Flux2, format="diffusers"),
        *encoders,
    ]
    plan = _plan(target, models)

    assert not plan.supported and plan.cases == []
    assert "Install a Qwen3 4B encoder" in (plan.reason or "")


def test_a_plain_flux1_diffusers_main_cannot_be_calibrated_even_with_its_standalone_components() -> None:
    diffusers = _model("flux-diffusers", BaseModelType.Flux, format=ModelFormat.Diffusers, variant=FluxVariantType.Dev)
    vae = _model("ae", BaseModelType.Flux, ModelType.VAE)

    plan = _plan(diffusers, [vae, *FLUX1_ENCODERS])

    assert not plan.supported and plan.cases == []
    assert "FLUX.1 Diffusers" in (plan.reason or "") and "loader" in (plan.reason or "")


def test_a_flux_vae_skips_a_plain_flux1_diffusers_main() -> None:
    vae = _model("ae", BaseModelType.Flux, ModelType.VAE)
    # Both graphs have their required components. The Diffusers main sorts first but its invocation fails.
    diffusers = _model("a-diffusers", BaseModelType.Flux, format=ModelFormat.Diffusers, variant=FluxVariantType.Dev)
    checkpoint = _model("b-checkpoint", BaseModelType.Flux, format=ModelFormat.Checkpoint, variant=FluxVariantType.Dev)

    plan = _plan(vae, [diffusers, checkpoint, *FLUX1_ENCODERS], vae_dtypes=FP32_VAES)
    assert (plan.supported, plan.calibrated_through) == (True, checkpoint.key)
    assert {(case.model_key, case.line, tuple(case.components.items())) for case in plan.cases} == {
        (checkpoint.key, "decode_fp32", (("vae", vae.key),))
    }

    blocked = _plan(vae, [diffusers, *FLUX1_ENCODERS])
    assert not blocked.supported and blocked.cases == [] and "FLUX.1 Diffusers" in (blocked.reason or "")


def test_a_qwen3_4b_role_satisfies_z_image_calibration() -> None:
    target = _model("z-image", BaseModelType.ZImage, format="checkpoint")
    llm = _text_llm_serving_qwen3("llm-4b", Qwen3VariantType.Qwen3_4B)
    target = _with_default_components(target, qwen3_encoder=llm.key)
    vae = _model("ae", BaseModelType.Flux, ModelType.VAE)

    assert _lines_of(_plan(target, [vae, llm])) == {("decode_bf16", ())}


@pytest.mark.parametrize("base, encoder", [(BaseModelType.Flux, "T5"), (BaseModelType.ZImage, "Qwen3 4B")])
def test_a_flux_vae_skips_a_main_model_without_its_encoders(base, encoder) -> None:
    vae = _model("ae", BaseModelType.Flux, ModelType.VAE)
    split = _model("a-split", base, format="gguf_quantized")
    bundled = _model("b-z-image", BaseModelType.ZImage, format="diffusers")

    plan = _plan(vae, [split, bundled], vae_dtypes=FP32_VAES)
    assert (plan.supported, plan.calibrated_through) == (True, bundled.key)
    assert {(case.model_key, case.line, tuple(case.components.items())) for case in plan.cases} == {
        (bundled.key, "decode_fp32", (("vae", vae.key),))
    }

    blocked = _plan(vae, [split])
    assert not blocked.supported and blocked.cases == []
    assert f"Install a {encoder} encoder" in (blocked.reason or "")


@pytest.mark.parametrize(
    "pipeline, bundled_line",
    [
        (_model("z-image", BaseModelType.ZImage, format="diffusers"), "decode_bf16"),
        (_sdnq_pipeline("z-image", BaseModelType.ZImage), "decode_bf16"),
    ],
    ids=["diffusers", "sdnq"],
)
def test_a_z_image_model_decodes_with_the_vae_of_its_default_component_source(pipeline, bundled_line) -> None:
    """Selecting the model fills its `component_source` slot (a Z-Image Diffusers or SDNQ pipeline), whose own VAE the
    model loader node then takes where no VAE is set: under `precision: float32` the pipeline's VAE loads in bf16 where a
    standalone FLUX VAE stays fp32, and the case needs no VAE pick."""
    gguf = _model("z-image-gguf", BaseModelType.ZImage, format="gguf_quantized")
    flux_vae = _model("ae", BaseModelType.Flux, ModelType.VAE)
    with_source = _with_default_components(gguf, component_source="z-image")

    assert _lines_of(_plan(with_source, [pipeline, flux_vae], vae_dtypes=FP32_VAES)) == {(bundled_line, ())}
    # A default VAE is set beside the source and wins, as the loader takes a picked VAE first.
    with_vae = SimpleNamespace(
        **{
            **vars(with_source),
            "default_settings": SimpleNamespace(vae="ae", components={"component_source": "z-image"}),
        }
    )
    assert _lines_of(_plan(with_vae, [pipeline, flux_vae], vae_dtypes=FP32_VAES)) == {("decode_fp32", ())}


def test_a_z_image_default_source_whose_files_are_gone_sizes_no_case(tmp_path: Path, mock_invoker: Invoker) -> None:
    """Generate skips a registered model whose files moved, so the graph decodes with the VAE it would without it."""
    models_dir = tmp_path / "models"
    (models_dir / "z-image").mkdir(parents=True)
    (models_dir / "z-image-gguf.gguf").touch()
    (models_dir / "ae.safetensors").touch()
    (models_dir / "qwen3.safetensors").touch()
    gguf = _with_default_components(
        _model("z-image-gguf", BaseModelType.ZImage, format="gguf_quantized", path="z-image-gguf.gguf"),
        component_source="z-image",
    )
    pipeline = _model("z-image", BaseModelType.ZImage, format="diffusers", path="z-image")
    flux_vae = _model("ae", BaseModelType.Flux, ModelType.VAE, format="checkpoint", path="ae.safetensors")

    qwen3 = _model(
        "qwen3-4b",
        BaseModelType.Any,
        ModelType.Qwen3Encoder,
        variant=Qwen3VariantType.Qwen3_4B,
        format=ModelFormat.Qwen3Encoder,
        path="qwen3.safetensors",
    )

    def get_plan(models: list):
        model_manager = MagicMock()
        model_manager.store.get_model.return_value = gguf
        model_manager.store.all_models.return_value = [gguf, *models]
        mock_invoker.services.model_manager = model_manager
        mock_invoker.services.configuration.models_dir = models_dir
        service = calibration_service(
            tmp_path,
            untiled_decode_reservation=lambda estimator, h, w, dtype, device: 1000 * h * w,
            vae_dtypes=FP32_VAES,
            is_model_missing=is_model_missing,
        )
        service.start(mock_invoker)
        try:
            return service.get_plan(gguf.key)
        finally:
            service.stop(mock_invoker)

    assert _lines_of(get_plan([pipeline, flux_vae])) == {("decode_bf16", ())}
    (models_dir / "z-image").rmdir()

    plan = get_plan([pipeline, flux_vae])
    assert not plan.supported and plan.cases == []
    assert "Install a Qwen3 4B encoder" in (plan.reason or "")
    # With a standalone encoder, the standalone FLUX VAE the model falls back to stays fp32.
    assert _lines_of(get_plan([pipeline, flux_vae, qwen3])) == {("decode_fp32", ())}


MIOPEN_WINDOWS = Platform("miopen", "expandable", "windows")
CARD_16 = DeviceClass(vendor="amd", name="Test GPU 16GB", total_mib=16 * 1024, backend="hip", arch="gfx1200")


@pytest.fixture
def miopen_windows(monkeypatch: pytest.MonkeyPatch):
    """Price the decodes on the shipped coefficients of MIOpen with expandable segments under Windows, where bf16
    reserves about three times what fp16 does."""
    monkeypatch.setattr(torch.version, "hip", "7.2.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setattr(platform_module, "_host_os", lambda: MIOPEN_WINDOWS.os)
    with patch.object(vae_working_memory, "sdpa_score_matrix_bytes", return_value=0):
        yield


def _decode_plan(unsafe: frozenset[str]):
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)
    return _plan(
        sdxl,
        device_class=CARD_16,
        vae_dtypes=_sd_dtypes(flagged=unsafe),
        reservation=_shipped_untiled_decode,
        capacity_bytes=12 * GIB,
    )


def test_a_vae_already_flagged_in_fp16_is_planned_in_the_fallback_at_the_sizes_it_decodes_untiled(
    miopen_windows,
) -> None:
    """16 GiB, 12 GiB for the cache: an fp16 decode fits at 1856px, a bf16 one only to 1024px (the fallback of a VAE
    that overflowed in fp16). Planned at fp16, the flagged VAE's 1856px case would reserve about three times its fp16
    reservation, past the budget, and page."""
    fine, flagged = _decode_plan(frozenset()), _decode_plan(frozenset({"sdxl"}))

    assert [(case.line, case.width) for case in fine.cases if case.line != "decode_fp32"] == [
        ("decode_fp16", 896),
        ("decode_fp16", 1280),
        ("decode_fp16", 1856),
    ]
    assert [(case.line, case.width) for case in flagged.cases if case.line != "decode_fp32"] == [
        ("decode_bf16", 512),
        ("decode_bf16", 704),
        ("decode_bf16", 1024),
    ]
    assert {case.settings["vaePrecision"] for case in flagged.cases if case.line == "decode_bf16"} == {"fp16"}


def test_only_the_flagged_vae_is_planned_in_the_fallback(miopen_windows) -> None:
    """The memo is keyed by the VAE the graph decodes with: a main model's default VAE, else the main model."""
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL, default_settings=SimpleNamespace(vae="custom-vae"))
    custom = _model("custom-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)

    def lines(unsafe: set[str]) -> set[str]:
        plan = _plan(sdxl, [custom], vae_dtypes=_sd_dtypes(flagged=unsafe))
        return {case.line for case in plan.cases}

    assert lines({"sdxl"}) == {"decode_fp16", "decode_fp32"}
    assert lines({"custom-vae"}) == {"decode_bf16", "decode_fp32"}


def test_an_sd_vae_target_is_planned_by_the_vae_its_cases_decode_with_not_by_itself(miopen_windows) -> None:
    """SD cases pick no VAE: a standalone SD VAE is calibrated through a main model that decodes with its own. The
    dtype follows that VAE, and each case records it."""
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)
    target = _model("target-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)

    def plan(unsafe: set[str]):
        return _plan(target, [sdxl], vae_dtypes=_sd_dtypes(flagged=unsafe))

    assert {case.line for case in plan({"target-vae"}).cases} == {"decode_fp16", "decode_fp32"}
    flagged = plan({"sdxl"})
    assert {case.line for case in flagged.cases} == {"decode_bf16", "decode_fp32"}
    assert {(case.line, case.planned_decode.vae_key, case.planned_decode.dtype) for case in flagged.cases} == {
        ("decode_bf16", "sdxl", "bf16"),
        ("decode_fp32", "sdxl", "fp32"),
    }


def test_the_service_plans_a_flagged_sd_vae_in_the_fallback_through_its_own_dtype_reading(
    tmp_path: Path, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The service reads the float16-unsafe memo itself (no injected `vae_dtypes`): a VAE flagged since the last plan
    is sized and labelled in the fallback, and the case records what it was sized for."""
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)
    model_manager = MagicMock()
    model_manager.store.get_model.return_value = sdxl
    model_manager.store.all_models.return_value = [sdxl]
    mock_invoker.services.model_manager = model_manager
    monkeypatch.setattr(sd_vae_precision, "_float16_unsafe", set())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (8, 9))
    # What the loaders' dtype rules read from a CUDA device, which this machine need not have.
    monkeypatch.setattr(TorchDevice, "choose_torch_dtype", classmethod(lambda cls, device=None: torch.float16))
    monkeypatch.setattr(
        TorchDevice,
        "dtype_avoiding_float16",
        classmethod(lambda cls, dtype, device: torch.bfloat16 if dtype == torch.float16 else dtype),
    )
    monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", classmethod(lambda cls, device=None: torch.bfloat16))
    service = calibration_service(
        tmp_path,
        untiled_decode_reservation=lambda estimator, height, width, dtype, device: 1000 * height * width,
        vae_dtypes=None,
    )
    service.start(mock_invoker)
    try:
        before = service.get_plan("sdxl")
        sd_vae_precision._float16_unsafe.add("sdxl")
        after = service.get_plan("sdxl")
    finally:
        service.stop(mock_invoker)

    assert {case.line for case in before.cases} == {"decode_fp16", "decode_fp32"}
    assert {case.line for case in after.cases} == {"decode_bf16", "decode_fp32"}
    assert {case.planned_decode.dtype for case in after.cases if case.line == "decode_bf16"} == {"bf16"}


def test_the_sd_decode_rule_of_the_vae_dtypes_is_required() -> None:
    """No default: a caller that forgets it would silently plan every SD VAE in fp16."""
    with pytest.raises(TypeError):
        VaeDtypes(standalone_flux="bf16", z_image_pipeline="bf16")  # type: ignore[call-arg]
