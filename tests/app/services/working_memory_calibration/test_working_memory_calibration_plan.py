"""The calibration plan: which cases calibrate a model on this GPU, which models share its lines, and when it cannot."""

import importlib
import inspect
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psutil
import pytest
import torch
from diffusers import AutoencoderKL, AutoencoderKLFlux2, AutoencoderTiny
from diffusers.configuration_utils import FrozenDict
from safetensors.torch import save_file

from invokeai.app.services.config import get_config
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_records import ModelRecordServiceSQL
from invokeai.app.services.model_records.missing_models import is_model_missing
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.working_memory_calibration.working_memory_calibration_default import (
    _vae_dtypes,
    _vae_runs_whole_pass,
)
from invokeai.app.services.working_memory_calibration.working_memory_calibration_plan import (
    DECODE_LINES,
    FLUX_PIPELINE_VAE_DTYPE,
    FORCE_TILED_BASES,
    MAX_SIDE,
    MAX_STRIPS_SIDE,
    OWN_VAE_BASES,
    VAE_WEIGHTS_ALLOWANCE_BYTES,
    VaeDtypes,
    build_plan,
    case_sides,
    decode_estimator,
    decode_lines_of,
    vae_source,
)
from invokeai.backend.model_manager.configs.base import ModelRole
from invokeai.backend.model_manager.configs.default_settings import MainModelDefaultSettings
from invokeai.backend.model_manager.configs.main import Main_GGUF_Flux2_Config, Main_GGUF_ZImage_Config
from invokeai.backend.model_manager.configs.qwen3_encoder import Qwen3Encoder_Qwen3Encoder_Config
from invokeai.backend.model_manager.configs.vae import (
    VAE_Checkpoint_Flux2_Config,
    VAE_Checkpoint_FLUX_Config,
    VAE_Diffusers_Flux2_Config,
    VAE_Diffusers_FLUX_Config,
)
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
    ModelSourceType,
    ModelType,
    ModelVariantType,
    Qwen3VariantType,
    SubModelType,
    ZImageVariantType,
)
from invokeai.backend.util import devices, vae_working_memory
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.vae_strips import layers_run_in_strips
from invokeai.backend.util.vae_working_memory import dtype_name
from invokeai.backend.working_memory import counters
from invokeai.backend.working_memory.fingerprint import DeviceClass
from invokeai.backend.working_memory.platform import Platform, platform_for
from invokeai.backend.working_memory.probe import calibration_reservation
from invokeai.backend.working_memory.spec import import_estimator_modules
from tests.fixtures.working_memory_calibration import GPU, GPU_VAE_DTYPES, calibration_service

GIB = 2**30
MIB = 2**20
CARD = DeviceClass(vendor="nvidia", name="Test GPU 24GB", total_mib=24 * 1024, backend="cuda", arch="sm_89")
CUDNN = Platform("cudnn", "native", "linux")
BYTES_PER_PIXEL = {"fp16": 1000, "bf16": 1000, "fp32": 2000}


def _model(key: str, base: BaseModelType, type: ModelType = ModelType.Main, **fields) -> SimpleNamespace:
    return SimpleNamespace(key=key, name=key.upper(), base=base, type=type, **{"path": key, **fields})


def _reservation(estimator: str, height: int, width: int, dtype: str) -> int:
    return BYTES_PER_PIXEL[dtype] * height * width


def _tight_reservation(estimator: str, height: int, width: int, dtype: str) -> int:
    """Four times as much, so that the card's memory bounds the cases below `MAX_STRIPS_SIDE`."""
    return 4 * _reservation(estimator, height, width, dtype)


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
    platform=CUDNN,
    whole_pass=frozenset(),
):
    return build_plan(
        target,
        [target, *models],
        device_class=device_class if unavailable is None else None,
        unavailable=unavailable,
        platform=platform if unavailable is None else None,
        precision=precision,
        vae_dtypes=vae_dtypes,
        reservation=reservation,
        specs=import_estimator_modules(),
        capacity_bytes=capacity_bytes,
        whole_pass=whole_pass,
    )


def test_an_sdxl_model_runs_three_sizes_per_vae_precision() -> None:
    """24 GiB: a decode may claim 90% less 1 GiB for the VAE, 22119081574 bytes, and the calibration lock reserves
    1.5x the estimate. At 4000 B/px (fp16) the largest square is 1920px (1984px would need 23.6e9 bytes); a quarter and
    a half of its area are 960px and 1357px, rounded down to 1344px. At 8000 B/px (fp32) the largest is 1344px."""
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)

    plan = _plan(sdxl, reservation=_tight_reservation)

    assert plan.supported and plan.reason is None
    assert plan.device_class is not None and plan.device_class.id == CARD.id
    assert plan.estimators == ["vae.strips"]
    assert [(case.line, case.width, case.height, case.settings) for case in plan.cases] == [
        ("decode_fp16", 960, 960, {"vaePrecision": "fp16"}),
        ("decode_fp16", 1344, 1344, {"vaePrecision": "fp16"}),
        ("decode_fp16", 1920, 1920, {"vaePrecision": "fp16"}),
        ("decode_fp32", 640, 640, {"vaePrecision": "fp32"}),
        ("decode_fp32", 896, 896, {"vaePrecision": "fp32"}),
        ("decode_fp32", 1344, 1344, {"vaePrecision": "fp32"}),
    ]
    assert {(case.mode, case.model_key, case.steps, case.estimator) for case in plan.cases} == {
        ("txt2img", "sdxl", 2, "vae.strips")
    }
    assert len({case.id for case in plan.cases}) == 6
    assert (plan.repetitions.warm_up, plan.repetitions.measured) == (1, 2)
    assert plan.estimated_seconds is not None and plan.estimated_seconds > 0
    assert any("encode" in note for note in plan.not_covered)


@pytest.mark.parametrize(
    "base, precision, estimator, lines",
    [
        (BaseModelType.StableDiffusion1, "auto", "vae.strips", ["decode_fp16", "decode_fp32"]),
        (BaseModelType.StableDiffusion3, "auto", "vae.strips", ["decode_fp16"]),
        (BaseModelType.StableDiffusion3, "bfloat16", "vae.strips", ["decode_bf16"]),
        (BaseModelType.Flux, "auto", "vae.strips", ["decode_bf16"]),
        (BaseModelType.ZImage, "auto", "vae.strips", ["decode_bf16"]),
        (BaseModelType.Flux2, "auto", "vae.strips", ["decode_bf16"]),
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


@pytest.mark.parametrize(
    "platform, in_strips",
    [
        (Platform("cudnn", "native", "linux"), True),
        (Platform("cudnn", "cudaMallocAsync", "windows"), True),
        (Platform("miopen", "expandable", "windows"), True),
        (Platform("mps", "native", "other"), False),
        (Platform("xpu", "native", "windows"), False),
    ],
    ids=str,
)
@pytest.mark.parametrize(
    "base, format, whole_pass",
    [
        (BaseModelType.StableDiffusionXL, "diffusers", "vae.sd"),
        (BaseModelType.StableDiffusion3, "diffusers", "vae.sd3"),
        (BaseModelType.Flux, "checkpoint", "vae.flux"),
        (BaseModelType.Flux2, "diffusers", "vae.flux2"),
    ],
)
def test_a_decode_is_planned_and_listed_on_the_estimator_it_prices_with_on_the_platform(
    base, format, whole_pass, platform, in_strips
) -> None:
    """The decode nodes run the VAE in strips, and price them on `vae.strips`, on CUDA and ROCm only."""
    vae, main = _model("vae", base, ModelType.VAE), _model("main", base, format=format)
    estimator = "vae.strips" if in_strips else whole_pass

    plan = _plan(main, [vae, QWEN3_4B, QWEN3_8B, *SD3_ENCODERS], platform=platform)
    listed = decode_lines_of(main, "auto", GPU_VAE_DTYPES, [main, vae], platform, frozenset())

    assert plan.supported and plan.estimators == [estimator]
    assert {case.estimator for case in plan.cases} == {estimator}
    assert all(case.id.startswith(f"{estimator}-decode-") for case in plan.cases)
    assert {listed_estimator for listed_estimator, _ in listed} == {estimator}


def test_the_whole_pass_bounds_the_flux2_cases_where_strips_do_not_run() -> None:
    """On MPS the decode runs whole: the budget of the whole pass's line bounds the cases, not `MAX_STRIPS_SIDE`."""
    klein = _model("klein", BaseModelType.Flux2, format="diffusers")
    vae = _model("vae", BaseModelType.Flux2, ModelType.VAE)
    with patch.object(vae_working_memory, "sdpa_score_matrix_bytes", return_value=0):
        on_mps = _plan(
            klein,
            [vae, QWEN3_4B, QWEN3_8B],
            reservation=_shipped_untiled_decode,
            platform=Platform("mps", "native", "other"),
        )
        on_cuda = _plan(klein, [vae, QWEN3_4B, QWEN3_8B], reservation=_shipped_untiled_decode)

    assert [case.width for case in on_mps.cases] == [896, 1216, 1792]
    assert [case.width for case in on_cuda.cases] == [1024, 1408, MAX_STRIPS_SIDE]


def test_a_flux2_vae_of_layers_the_strips_do_not_run_plans_the_whole_pass_on_a_cudnn_gpu() -> None:
    """The VAE decodes the whole pass whatever the device: its cases measure `vae.flux2`, are capped at `MAX_SIDE` and
    sized by the whole pass's estimate, where a stock VAE's are `vae.strips`, capped at `MAX_STRIPS_SIDE`."""
    klein = _model("klein", BaseModelType.Flux2, format="diffusers")
    stock = _model("stock", BaseModelType.Flux2, ModelType.VAE)
    gelu = _model("gelu", BaseModelType.Flux2, ModelType.VAE)
    models = [klein, stock, gelu, QWEN3_4B, QWEN3_8B]

    def sides(vae, bytes_per_pixel: dict[str, int]) -> list[int]:
        def reservation(estimator: str, height: int, width: int, dtype: str) -> int:
            return bytes_per_pixel[estimator] * height * width

        plan = _plan(vae, models, reservation=reservation, whole_pass=frozenset({"gelu"}))
        assert {case.estimator for case in plan.cases} == set(plan.estimators)
        return sorted({case.width for case in plan.cases})

    cheap = {"vae.flux2": 100, "vae.strips": 100}
    assert max(sides(stock, cheap)) == MAX_STRIPS_SIDE
    assert max(sides(gelu, cheap)) == MAX_SIDE
    assert _plan(stock, models, whole_pass=frozenset({"gelu"})).estimators == ["vae.strips"]
    assert _plan(gelu, models, whole_pass=frozenset({"gelu"})).estimators == ["vae.flux2"]

    # The whole pass takes 40 times the strips' memory: the budget, not a cap, ends the GELU VAE's sizes, at the largest
    # one the whole pass's estimate fits; the strips' estimate would allow the cap.
    expensive = {"vae.flux2": 4000, "vae.strips": 100}
    gelu_sides, stock_sides = sides(gelu, expensive), sides(stock, expensive)
    assert gelu_sides[-1] < MAX_STRIPS_SIDE == stock_sides[-1]


def test_a_flux2_vae_of_other_layers_shares_no_strips_line_with_a_stock_one() -> None:
    stock = _model("stock", BaseModelType.Flux2, ModelType.VAE)
    gelu = _model("gelu", BaseModelType.Flux2, ModelType.VAE)
    other_gelu = _model("other-gelu", BaseModelType.Flux2, ModelType.VAE)
    klein = _model("klein", BaseModelType.Flux2, format="diffusers")
    models = [klein, stock, gelu, other_gelu, QWEN3_4B, QWEN3_8B]
    whole_pass = frozenset({"gelu", "other-gelu"})

    shared = {
        target.key: {model.key for model in _plan(target, models, whole_pass=whole_pass).shared_with}
        for target in (stock, gelu)
    }

    assert shared["stock"] == {"klein"}
    assert shared["gelu"] == {"other-gelu"}


def test_a_flux2_pipeline_with_a_vae_of_other_layers_lists_the_whole_pass_line() -> None:
    gelu_pipeline = _model("gelu-pipeline", BaseModelType.Flux2, format="diffusers")
    klein = _model("klein", BaseModelType.Flux2, format="diffusers")
    models = [gelu_pipeline, klein]

    whole = frozenset({"gelu-pipeline"})
    assert decode_lines_of(gelu_pipeline, "auto", GPU_VAE_DTYPES, models, CUDNN, whole) == [
        ("vae.flux2", "decode_bf16")
    ]
    assert decode_lines_of(klein, "auto", GPU_VAE_DTYPES, models, CUDNN, whole) == [("vae.strips", "decode_bf16")]


def test_the_models_that_share_a_decode_line_are_those_that_price_on_the_same_estimator() -> None:
    """A Diffusers Ideogram 4 pipeline decodes with the vendored autoencoder, which runs the whole pass: on a GPU its
    decode shares no line with FLUX.2's. Its single files decode with a standalone FLUX.2 VAE, in strips."""
    pipeline = _model("pipeline", BaseModelType.Ideogram4, format="diffusers")
    single_file = _model("single", BaseModelType.Ideogram4, format="checkpoint")
    klein = _model("klein", BaseModelType.Flux2, format="diffusers")
    models = [pipeline, single_file, klein]

    assert decode_lines_of(pipeline, "auto", GPU_VAE_DTYPES, models, CUDNN, frozenset()) == [
        ("vae.flux2", "decode_bf16")
    ]
    assert decode_lines_of(single_file, "auto", GPU_VAE_DTYPES, models, CUDNN, frozenset()) == [
        ("vae.strips", "decode_bf16")
    ]
    assert decode_lines_of(klein, "auto", GPU_VAE_DTYPES, models, CUDNN, frozenset()) == [("vae.strips", "decode_bf16")]


@pytest.mark.parametrize("base", [BaseModelType.Flux, BaseModelType.Flux2])
@pytest.mark.parametrize(
    "platform, sharing",
    [
        (CUDNN, ["flux", "klein", "single"]),
        (Platform("mps", "native", "other"), ["flux", "klein", "pipeline", "single"]),
    ],
    ids=["strips", "whole"],
)
def test_a_plan_lists_the_models_whose_decode_shares_its_line(base, platform, sharing) -> None:
    """In strips FLUX.1, FLUX.2 and an Ideogram 4 single file price on one line; an Ideogram 4 pipeline decodes whole,
    on the line all of them share where no strips run."""
    targets = {
        BaseModelType.Flux: _model("flux", BaseModelType.Flux, format="checkpoint"),
        BaseModelType.Flux2: _model("klein", BaseModelType.Flux2, format="diffusers"),
    }
    models = [
        *targets.values(),
        _model("pipeline", BaseModelType.Ideogram4, format="diffusers"),
        _model("single", BaseModelType.Ideogram4, format="checkpoint"),
        _model("ae", BaseModelType.Flux, ModelType.VAE),
        *FLUX1_ENCODERS,
        QWEN3_4B,
        QWEN3_8B,
    ]
    target = targets[base]

    plan = _plan(target, [model for model in models if model is not target], platform=platform)

    mains = {model.key for model in plan.shared_with if model.type == ModelType.Main}
    assert sorted(mains | {target.key}) == sharing


FP32_VAES = VaeDtypes(standalone_flux="fp32", z_image_pipeline="bf16")
"""`precision: float32`: the standalone FLUX VAE loaders keep it; a Z-Image pipeline's own VAE still loads in bf16."""


def _ideogram_pipeline(key: str, default_vae: str | None = None) -> SimpleNamespace:
    return _model(
        key,
        BaseModelType.Ideogram4,
        format="diffusers",
        default_settings=SimpleNamespace(vae=default_vae, components=None),
    )


IDEOGRAM_VAES = [
    _model("stock", BaseModelType.Flux2, ModelType.VAE),
    _model("gelu", BaseModelType.Flux2, ModelType.VAE),
    _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE),
]
IDEOGRAM_WHOLE_PASS = frozenset({"gelu"})


@pytest.mark.parametrize(
    ("default_vae", "line"),
    [
        ("stock", "vae.strips"),
        ("gelu", "vae.flux2"),
        (None, "vae.flux2"),
        ("", "vae.flux2"),
        ("not-installed", "vae.flux2"),
        ("sdxl-vae", "vae.flux2"),
    ],
    ids=["stock-vae", "gelu-vae", "no-default", "empty-default", "not-installed", "not-accepted"],
)
def test_a_diffusers_ideogram_pipeline_decodes_with_its_default_vae_where_it_has_one(
    default_vae: str | None, line: str
) -> None:
    """Generate applies `default_settings.vae` to a Diffusers pipeline too, and the model loader node takes the picked
    VAE over the bundled autoencoder: a stock one runs in strips on a GPU, one whose layers are not run in strips and
    the bundled autoencoder run the whole pass."""
    pipeline = _ideogram_pipeline("pipeline", default_vae)
    models = [pipeline, *IDEOGRAM_VAES]

    assert decode_lines_of(pipeline, "auto", GPU_VAE_DTYPES, models, CUDNN, IDEOGRAM_WHOLE_PASS) == [
        (line, "decode_bf16")
    ]


def test_a_diffusers_ideogram_pipeline_with_a_default_vae_shares_the_line_of_the_models_that_decode_alike() -> None:
    klein = _model("klein", BaseModelType.Flux2, format="diffusers")
    gelu_klein = _model("gelu-klein", BaseModelType.Flux2, format="diffusers")
    pipelines = [
        _ideogram_pipeline("with-stock", "stock"),
        _ideogram_pipeline("with-gelu", "gelu"),
        _ideogram_pipeline("without"),
    ]
    models = [*pipelines, *IDEOGRAM_VAES]
    whole_pass = IDEOGRAM_WHOLE_PASS | {"gelu-klein"}

    def sharing_ideogram(target) -> set[str]:
        plan = _plan(target, models, whole_pass=whole_pass)
        return {model.key for model in plan.shared_with if model.base == "ideogram-4"}

    assert sharing_ideogram(klein) == {"with-stock"}
    assert sharing_ideogram(gelu_klein) == {"with-gelu", "without"}


def test_a_diffusers_ideogram_pipeline_decodes_in_the_dtype_of_the_vae_that_decodes() -> None:
    """A standalone FLUX.2 VAE keeps the configured dtype; the vendored autoencoder is loaded in bfloat16-safe one."""
    models = [_ideogram_pipeline("with-stock", "stock"), _ideogram_pipeline("without"), *IDEOGRAM_VAES]

    def dtypes(model) -> list[tuple[str, str]]:
        return decode_lines_of(model, "auto", FP32_VAES, models, CUDNN, frozenset())

    assert dtypes(models[0]) == [("vae.strips", "decode_fp32")]
    assert dtypes(models[1]) == [("vae.flux2", "decode_bf16")]


@pytest.mark.parametrize(
    ("model", "vae_base", "target", "on_the_gpu"),
    [
        (
            _ideogram_pipeline("model", "vae"),
            BaseModelType.Flux2,
            _model("klein", BaseModelType.Flux2, format="diffusers"),
            "vae.strips",
        ),
        # Generate fills the slot of an Ideogram 4 GGUF with the first VAE it accepts.
        (
            _model("model", BaseModelType.Ideogram4, format="gguf_quantized"),
            BaseModelType.Flux2,
            _model("klein", BaseModelType.Flux2, format="diffusers"),
            "vae.strips",
        ),
        # An SDXL model takes no case's VAE pick, so its default VAE decodes.
        (
            _model(
                "model", BaseModelType.StableDiffusionXL, default_settings=SimpleNamespace(vae="vae", components=None)
            ),
            BaseModelType.StableDiffusionXL,
            _model("sdxl", BaseModelType.StableDiffusionXL),
            "vae.strips",
        ),
    ],
    ids=["ideogram-pipeline-default-vae", "ideogram-gguf", "sdxl-default-vae"],
)
def test_a_model_whose_vae_runs_on_the_cpu_prices_with_no_gpu_line_and_shares_none(
    model, vae_base, target, on_the_gpu: str
) -> None:
    """The decode nodes run a VAE on its compute device, so a `cpu_only` VAE decodes on the CPU for every model it
    decodes: that decode is the whole pass, prices with no GPU line, and a GPU calibration moves none of it. On the GPU
    the same VAE shares the target's line."""

    def decode(cpu_only: bool) -> tuple[str, bool, bool]:
        models = [model, _model("vae", vae_base, ModelType.VAE, cpu_only=cpu_only)]
        estimator = decode_estimator(model, CUDNN, models, frozenset())
        priced = bool(decode_lines_of(model, "auto", GPU_VAE_DTYPES, models, CUDNN, frozenset()))
        shared = model.key in {shared.key for shared in _plan(target, models).shared_with}
        return estimator, priced, shared

    assert decode(cpu_only=False) == (on_the_gpu, True, True)
    assert decode(cpu_only=True) == (DECODE_LINES[model.base].estimator, False, False)


@pytest.mark.parametrize(
    ("main", "vae_base", "encoders", "estimator"),
    [
        (
            _model("main", BaseModelType.Flux2, format="gguf_quantized", variant=Flux2VariantType.Klein4B),
            BaseModelType.Flux2,
            [QWEN3_4B],
            "vae.strips",
        ),
        (_model("main", BaseModelType.Flux, format="checkpoint"), BaseModelType.Flux, FLUX1_ENCODERS, "vae.strips"),
        (_model("main", BaseModelType.ZImage, format="gguf_quantized"), BaseModelType.Flux, [QWEN3_4B], "vae.strips"),
        (
            _model("main", BaseModelType.StableDiffusion3, format="gguf_quantized"),
            BaseModelType.StableDiffusion3,
            SD3_ENCODERS,
            "vae.strips",
        ),
    ],
    ids=["flux2", "flux1", "z-image", "sd3"],
)
@pytest.mark.parametrize("default", ["a-cpu-vae", None], ids=["cpu-default-vae", "cpu-fill"])
def test_a_model_whose_generations_decode_on_a_cpu_vae_is_calibrated_through_a_gpu_vae_whose_line_it_does_not_use(
    main, vae_base, encoders, estimator: str, default: str | None
) -> None:
    """A case picks a GPU VAE in place of the CPU one that Generate decodes the model with, its default VAE or the first
    one it fills in: the plan measures the picked VAE's line and lists the VAE as sharing it. The model's own
    generations decode on the CPU: they price with no GPU line, and no other model's plan lists the model as sharing
    one."""
    main = SimpleNamespace(**{**vars(main), "default_settings": SimpleNamespace(vae=default, components=None)})
    # A model of the same base that decodes with the GPU VAE.
    other = SimpleNamespace(**{**vars(main), "key": "other", "default_settings": SimpleNamespace(vae="b-gpu-vae")})
    # The CPU VAE comes first, so Generate fills it in where the model has no default VAE.
    vaes = [
        _model("a-cpu-vae", vae_base, ModelType.VAE, cpu_only=True),
        _model("b-gpu-vae", vae_base, ModelType.VAE),
    ]
    models = [main, *vaes, *encoders]

    plan = _plan(main, models[1:])
    sharing_with_other = {model.key for model in _plan(other, models).shared_with}

    assert (plan.supported, plan.estimators) == (True, [estimator])
    assert {tuple(case.components.items()) for case in plan.cases} == {(("vae", "b-gpu-vae"),)}
    assert "b-gpu-vae" in {model.key for model in plan.shared_with}
    assert decode_lines_of(main, "auto", GPU_VAE_DTYPES, models, CUDNN, frozenset()) == []
    assert "b-gpu-vae" in sharing_with_other and "main" not in sharing_with_other


def test_a_case_picks_the_gpu_vae_generate_fills_in_so_it_measures_the_line_the_generations_price_with() -> None:
    """Where an accepted VAE runs on the CPU, a case of a model without a default VAE picks one on the GPU. While the
    VAE Generate fills in runs on the GPU, the case picks that one: here it runs the whole pass where the VAE first by
    name runs in strips, and the plan, the model's own lines and the other models' sharing all read the whole pass."""
    main = _model("main", BaseModelType.Flux2, format="gguf_quantized", variant=Flux2VariantType.Klein4B)
    # Generate fills in the first VAE the model accepts in `models`' order, the GELU one; by name the stock one is first.
    vaes = [
        _model("z-gelu", BaseModelType.Flux2, ModelType.VAE),
        _model("a-stock", BaseModelType.Flux2, ModelType.VAE),
        _model("cpu", BaseModelType.Flux2, ModelType.VAE, cpu_only=True),
    ]
    models = [main, *vaes, QWEN3_4B]
    whole_pass = frozenset({"z-gelu"})

    def sharing(default_vae: str) -> set[str]:
        # A model of the same base whose cases decode with `default_vae`.
        other = SimpleNamespace(**{**vars(main), "key": "other", "default_settings": SimpleNamespace(vae=default_vae)})
        return {model.key for model in _plan(other, models, whole_pass=whole_pass).shared_with}

    plan = _plan(main, models[1:], whole_pass=whole_pass)

    assert (plan.supported, plan.estimators) == (True, ["vae.flux2"])
    assert {tuple(case.components.items()) for case in plan.cases} == {(("vae", "z-gelu"),)}
    assert decode_lines_of(main, "auto", GPU_VAE_DTYPES, models, CUDNN, whole_pass) == [("vae.flux2", "decode_bf16")]
    assert "main" in sharing("z-gelu") and "main" not in sharing("a-stock")


def _shipped_untiled_decode(estimator: str, height: int, width: int, dtype: str) -> int:
    return vae_working_memory.estimate_untiled_vae_decode(estimator, height, width, dtype, GPU).reservation_bytes


@pytest.mark.parametrize(
    "target, models",
    [
        (_model("flux", BaseModelType.Flux), [_model("ae", BaseModelType.Flux, ModelType.VAE), *FLUX1_ENCODERS]),
        (
            _model("flux2-vae", BaseModelType.Flux2, ModelType.VAE),
            [_model("klein", BaseModelType.Flux2, format="diffusers")],
        ),
    ],
    ids=["flux-main", "flux2-vae"],
)
def test_a_flux_vae_kept_in_fp32_plans_the_fp32_line_at_the_sizes_fp32_decodes_untiled(target, models) -> None:
    """With the shipped cuDNN/native values (no materialized attention scores) the largest fp32 decode that stays
    untiled on a 10 GiB card is 1664px, while the bf16 cases end at `MAX_STRIPS_SIDE`. A configured float32 loads a
    standalone FLUX VAE in fp32, so the plan must size for that: planned at bf16, its largest case would cross the
    pre-tiling threshold and measure nothing."""
    card = CARD.model_copy(update={"name": "Test GPU 10GB", "total_mib": 10 * 1024})
    with patch.object(vae_working_memory, "sdpa_score_matrix_bytes", return_value=0):
        at_bf16 = _plan(target, models, device_class=card, reservation=_shipped_untiled_decode)
        at_fp32 = _plan(target, models, device_class=card, vae_dtypes=FP32_VAES, reservation=_shipped_untiled_decode)

    assert [(case.line, case.width) for case in at_bf16.cases] == [("decode_bf16", s) for s in (1024, 1408, 2048)]
    assert [(case.line, case.width) for case in at_fp32.cases] == [("decode_fp32", s) for s in (832, 1152, 1664)]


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
    vaes = VaeDtypes(standalone_flux="fp32", z_image_pipeline="fp16")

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
    vaes = VaeDtypes(standalone_flux="fp16", z_image_pipeline="bf16")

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
FP16_VAES = VaeDtypes(standalone_flux="fp16", z_image_pipeline="bf16")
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
    model_manager.store.search_by_attr.return_value = [sdxl]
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


def test_a_standalone_vae_is_calibrated_through_a_compatible_main_model() -> None:
    flux_vae = _model("ae", BaseModelType.Flux, ModelType.VAE)
    z_image = _model("z-image", BaseModelType.ZImage)
    sdxl_vae = _model("sdxl-vae", BaseModelType.StableDiffusionXL, ModelType.VAE)
    sdxl = _model("sdxl", BaseModelType.StableDiffusionXL)

    flux_plan = _plan(flux_vae, [z_image, sdxl, QWEN3_4B])
    sd_plan = _plan(sdxl_vae, [z_image, sdxl])

    # Z-Image decodes with a FLUX.1 VAE, through its `vae` slot.
    assert (flux_plan.supported, flux_plan.calibrated_through) == (True, "z-image")
    assert flux_plan.estimators == ["vae.strips"]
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


def _stock_vae(cls: type = AutoencoderKL, **layers: object) -> MagicMock:
    """What `runs_in_strips` recognizes: a diffusers autoencoder of the stock geometry, with the config entries of
    `layers` replaced."""
    vae = MagicMock(spec=cls)
    vae.parameters.side_effect = lambda: iter([torch.zeros(1, dtype=torch.bfloat16)])
    vae.config = FrozenDict(
        {
            "latent_channels": 32 if cls is AutoencoderKLFlux2 else 16,
            "block_out_channels": (128, 256, 512, 512),
            "act_fn": "silu",
            "down_block_types": ("DownEncoderBlock2D",) * 4,
            "up_block_types": ("UpDecoderBlock2D",) * 4,
            **layers,
        }
    )
    vae.tile_overlap_factor = 0.25
    return vae


_GELU = {"act_fn": "gelu"}
_ATTENTION = {"up_block_types": ("UpDecoderBlock2D",) * 3 + ("AttnUpDecoderBlock2D",)}


def _decode_node_cases() -> list:
    """(base, config of a model of it, the VAE its decode node is handed): FLUX.2 decodes with `AutoencoderKLFlux2`, the
    other bases with `AutoencoderKL`; a Diffusers Ideogram 4 pipeline with its vendored autoencoder, and its single files
    with a standalone FLUX.2 VAE."""
    cases = []
    for base in sorted(DECODE_LINES, key=str):
        if base == BaseModelType.Ideogram4:
            cases.append(
                pytest.param(
                    base, _model("pipeline", base, format="diffusers"), torch.nn.Linear(1, 1), id="ideogram4-pipeline"
                )
            )
            cases.append(
                pytest.param(
                    base,
                    _model("single", base, format="checkpoint"),
                    _stock_vae(AutoencoderKLFlux2),
                    id="ideogram4-single-file",
                )
            )
        else:
            vae = _stock_vae(AutoencoderKLFlux2 if base == BaseModelType.Flux2 else AutoencoderKL)
            cases.append(pytest.param(base, _model("main", base, format="diffusers"), vae, id=str(base.value)))
    # A VAE whose class or config names layers the strips do not run decodes the whole pass: standalone, or as the own
    # VAE of a Diffusers pipeline (FLUX.1 pipelines have none of their own: they decode with a standalone VAE).
    own_vae_bases = {BaseModelType.Flux2, *OWN_VAE_BASES, BaseModelType.StableDiffusion3, BaseModelType.ZImage}
    for base in sorted({*own_vae_bases, BaseModelType.Flux}, key=str):
        vae_class = AutoencoderKLFlux2 if base == BaseModelType.Flux2 else AutoencoderKL
        unstripped = {"gelu": _stock_vae(vae_class, **_GELU), "attention": _stock_vae(vae_class, **_ATTENTION)}
        if base in OWN_VAE_BASES:
            unstripped["tiny"] = _stock_vae(AutoencoderTiny)
        for name, vae in unstripped.items():
            if base != BaseModelType.ZImage:
                cases.append(pytest.param(base, _model("vae", base, ModelType.VAE), vae, id=f"{base.value}-{name}-vae"))
            if base in own_vae_bases:
                cases.append(
                    pytest.param(
                        base, _model("main", base, format="diffusers"), vae, id=f"{base.value}-{name}-pipeline"
                    )
                )
    return cases


def _decode_node_estimate(base: BaseModelType):
    """The working-memory estimator the decode node of `base` calls."""
    assert set(DECODE_LINES) == set(_DECODE_NODES)
    node = importlib.import_module(f"invokeai.app.invocations.vae.{_DECODE_NODES[base]}")
    [estimate] = [
        value
        for name, value in vars(node).items()
        if name.startswith("estimate_vae_working_memory_") and value is getattr(vae_working_memory, name, None)
    ]
    return estimate


@pytest.mark.parametrize(
    "device_name, hip",
    [("cuda", None), ("cuda", "7.2.0"), ("mps", None), ("cpu", None)],
    ids=["cuda", "rocm", "mps", "cpu"],
)
@pytest.mark.parametrize("base, model, vae", _decode_node_cases())
def test_each_base_plans_the_estimator_its_decode_node_prices_with(
    monkeypatch: pytest.MonkeyPatch, base: BaseModelType, model, vae, device_name: str, hip: str | None
) -> None:
    """`DECODE_LINES` and `decode_estimator` restate what the decode nodes do, on CUDA, ROCm, MPS and the CPU; a node
    that switches its estimator, or a decode that stops running in strips, must fail here."""
    estimate = _decode_node_estimate(base)
    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    device = torch.device(device_name)
    defaults = {"tile_size": None, "fp32": False, "device": device}
    kwargs = {name: defaults[name] for name in inspect.signature(estimate).parameters if name in defaults}

    with patch.object(vae_working_memory, "sdpa_score_matrix_bytes", return_value=0):
        priced = estimate("decode", torch.zeros(1, 16, 64, 64), vae, **kwargs)

    # The VAE the node is handed names the class and layers: the plan is told what the service reads from its files.
    is_strips_class = isinstance(vae, (AutoencoderKL, AutoencoderKLFlux2))
    unstripped = isinstance(vae, AutoencoderTiny) or (
        is_strips_class and not layers_run_in_strips(vae.config, vae.__class__)
    )
    whole_pass = frozenset({model.key}) if unstripped else frozenset()
    assert priced.estimator == decode_estimator(model, platform_for(device), [model], whole_pass)


def test_the_sd_decode_precisions_are_the_dtypes_the_sd_nodes_cast_to() -> None:
    names = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}
    cast = {names[vae_working_memory.sd_vae_run_dtype("decode", fp32, GPU)] for fp32 in (False, True)}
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
    model_manager.store.search_by_attr.return_value = [flux]
    mock_invoker.services.model_manager = model_manager
    service = calibration_service(tmp_path, devices=lambda: devices)
    service.start(mock_invoker)
    try:
        plan = service.get_plan("flux")
    finally:
        service.stop(mock_invoker)

    assert not plan.supported and reason in (plan.reason or "")
    assert plan.device_class is None and plan.estimators == ["vae.flux"] and plan.cases == []


def _write_json(root: Path, relative: str, content: object) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content))


_AE = "AutoencoderKLFlux2"


def _model_index(vae_class: str = _AE) -> dict[str, object]:
    return {"_class_name": "Flux2KleinPipeline", "vae": ["diffusers", vae_class]}


def _flux2_vae_service(tmp_path: Path, mock_invoker: Invoker, models: list, **fields):
    """A started service over `models`, with the models folder `tmp_path / "models"`."""
    model_manager = MagicMock()
    model_manager.store.get_model.side_effect = lambda key: next(model for model in models if model.key == key)
    model_manager.store.search_by_attr.return_value = models
    mock_invoker.services.model_manager = model_manager
    mock_invoker.services.configuration.models_dir = tmp_path / "models"
    service = calibration_service(
        tmp_path, untiled_decode_reservation=lambda estimator, h, w, dtype, device: 1000 * h * w, **fields
    )
    service.start(mock_invoker)
    return service


def _checkpoint_widths(
    final_norm: str, *, encoder: tuple[int, int], decoder: tuple[int, int]
) -> dict[str, torch.Tensor]:
    """The tensors of a FLUX.2 VAE checkpoint that carry its widths, as (first, last) of each side: `final_norm` names
    the final norm in diffusers (`conv_norm_out`) or BFL (`norm_out`) style."""
    return {
        "encoder.conv_in.weight": torch.zeros(encoder[0], 1),
        f"encoder.{final_norm}.weight": torch.zeros(encoder[1]),
        f"decoder.{final_norm}.weight": torch.zeros(decoder[0]),
        "decoder.conv_in.weight": torch.zeros(decoder[1], 1),
    }


_KL_WIDTHS = {"block_out_channels": [128, 256, 512, 512]}
"""What a stock `AutoencoderKL` config.json names; `AutoencoderKL.__init__` defaults to one level."""


def _flux2_vae_layouts(models_dir: Path) -> list[SimpleNamespace]:
    """Installed FLUX.2 VAEs and pipelines, each with the files its loader reads, and what that loader builds in the
    name: `gelu`, `attention` and `class` run the whole pass (`WHOLE_PASS`); `stock` ones run strips (or fail to
    load)."""
    diffusers = ModelFormat.Diffusers
    vaes = {
        "vae-gelu": {"act_fn": "gelu"},
        "vae-wider-decoder": {"decoder_block_out_channels": [192, 384, 512, 512]},
        "vae-wider-encoder": {"block_out_channels": [192, 384, 512, 512]},
        "vae-widening-decoder": {"decoder_block_out_channels": [128, 256, 128, 512]},
        "vae-small-decoder": {"decoder_block_out_channels": [96, 192, 384, 384]},
        "vae-attention": {"up_block_types": ["UpDecoderBlock2D"] * 3 + ["AttnUpDecoderBlock2D"]},
        # The standalone loader builds AutoencoderKLFlux2 whatever the file's `_class_name` says.
        "vae-stock-whatever-class": {"_class_name": "AutoencoderKL"},
        # Files the loader fails on count as the stock VAE; none of these may raise.
        "vae-null-layers": {"down_block_types": None},
        "vae-nested-layers": {"up_block_types": [["UpDecoderBlock2D"]]},
    }
    for name, layers in vaes.items():
        _write_json(models_dir, f"{name}/config.json", {"_class_name": _AE, **layers})
    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoints = {
        "ckpt-stock": _checkpoint_widths("conv_norm_out", encoder=(128, 512), decoder=(128, 512)),
        "ckpt-small-decoder": _checkpoint_widths("conv_norm_out", encoder=(128, 512), decoder=(96, 384)),
        "ckpt-bfl-small-decoder": _checkpoint_widths("norm_out", encoder=(128, 512), decoder=(96, 384)),
        "ckpt-wider-decoder": _checkpoint_widths("conv_norm_out", encoder=(128, 512), decoder=(192, 512)),
        "ckpt-bfl-wider-decoder": _checkpoint_widths("norm_out", encoder=(128, 512), decoder=(192, 512)),
        "ckpt-wider-encoder": _checkpoint_widths("conv_norm_out", encoder=(192, 512), decoder=(128, 512)),
        "ckpt-without-the-tensors": {"decoder.post_quant_conv.weight": torch.zeros(1)},
    }
    for name, tensors in checkpoints.items():
        save_file(tensors, str(models_dir / f"{name}.safetensors"))
    # Files the loader fails on count as the stock VAE; none of these may raise.
    (models_dir / "ckpt-not-safetensors.safetensors").write_bytes(b"not a safetensors file")
    # JSON reads `1e999` as infinity, which no width converts to.
    header = (
        b'{"encoder.conv_in.weight": {"dtype": "F32", "shape": [1e999, 1], "data_offsets": [0, 4]}, '
        b'"encoder.conv_norm_out.weight": {"dtype": "F32", "shape": [512], "data_offsets": [0, 4]}}'
    )
    (models_dir / "ckpt-infinite-width.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(4))
    # Valid JSON nested past what Python's parser follows.
    nested = "[" * 100_000 + "]" * 100_000
    (models_dir / "ckpt-nested-header.safetensors").write_bytes(len(nested).to_bytes(8, "little") + nested.encode())
    models = [
        _model(name, BaseModelType.Flux2, ModelType.VAE, format=ModelFormat.Checkpoint, path=f"{name}.safetensors")
        for name in (*checkpoints, "ckpt-not-safetensors", "ckpt-infinite-width", "ckpt-nested-header")
    ]
    _write_json(models_dir, "vae-nested-json/config.json", nested)
    _write_json(models_dir, "vae-broken/config.json", "{")
    _write_json(models_dir, "vae-not-an-object/config.json", "[1]")
    models += [
        _model(name, BaseModelType.Flux2, ModelType.VAE, format=diffusers)
        for name in (*vaes, "vae-broken", "vae-not-an-object", "vae-nested-json")
    ]

    klein = {"variant": Flux2VariantType.Klein4B}
    # A Diffusers pipeline: the class is `model_index.json`'s, the folder always `vae`, recorded submodels ignored.
    pipelines = {
        "pipe-stock": (_model_index(), {}),
        "pipe-gelu": (_model_index(), {"act_fn": "gelu"}),
        "pipe-class": (_model_index("AutoencoderTiny"), {}),
        # AutoencoderKL runs in strips as well, with the stock layers of its config: one level unless it names four.
        "pipe-kl-class": (_model_index("AutoencoderKL"), _KL_WIDTHS),
        "pipe-kl-class-no-widths": (_model_index("AutoencoderKL"), {}),
        "pipe-kl-class-wider": (_model_index("AutoencoderKL"), {"block_out_channels": [192, 384, 512, 512]}),
        "pipe-no-index": (None, {"act_fn": "gelu"}),
        "pipe-bad-index": ({"vae": "AutoencoderKL"}, {}),
        "pipe-nested-index": (nested, {"act_fn": "gelu"}),
    }
    for name, (index, layers) in pipelines.items():
        if index is not None:
            _write_json(models_dir, f"{name}/model_index.json", index)
        _write_json(models_dir, f"{name}/vae/config.json", {"_class_name": _AE, **layers})
        models.append(_model(name, BaseModelType.Flux2, format=diffusers, **klein))
    _write_json(models_dir, "pipe-ignores-submodels/model_index.json", _model_index())
    _write_json(models_dir, "pipe-ignores-submodels/vae/config.json", {"_class_name": _AE})
    _write_json(models_dir, "pipe-ignores-submodels/other/config.json", {"_class_name": _AE, "act_fn": "gelu"})
    models.append(
        _model(
            "pipe-ignores-submodels",
            BaseModelType.Flux2,
            format=diffusers,
            submodels={SubModelType.VAE: SimpleNamespace(path_or_prefix="other")},
            **klein,
        )
    )

    # A self-contained SDNQ pipeline: its loader builds AutoencoderKLFlux2, or AutoencoderKL for any other class name or
    # none, and both run in strips: only the folder's layers and widths decide, where AutoencoderKL has one level of
    # 64 channels unless the file names four.
    sdnq = {
        "sdnq-stock": {"_class_name": _AE},
        "sdnq-gelu": {"_class_name": _AE, "act_fn": "gelu"},
        "sdnq-wider": {"_class_name": _AE, "block_out_channels": [192, 384, 512, 512]},
        "sdnq-no-class": _KL_WIDTHS,
        "sdnq-no-class-no-widths": {},
        "sdnq-class": {"_class_name": "AutoencoderKL", **_KL_WIDTHS},
        "sdnq-class-no-widths": {"_class_name": "AutoencoderKL"},
        "sdnq-other-class": {"_class_name": "AutoencoderTiny", **_KL_WIDTHS},
        "sdnq-gelu-other-class": {"_class_name": "AutoencoderTiny", "act_fn": "gelu"},
    }
    for name, config in sdnq.items():
        _write_json(models_dir, f"{name}/vae/config.json", config)
        models.append(_sdnq_pipeline(name, BaseModelType.Flux2, **klein))
    _write_json(models_dir, "sdnq-nested/vae/config.json", nested)
    models.append(_sdnq_pipeline("sdnq-nested", BaseModelType.Flux2, **klein))
    _write_json(models_dir, "sdnq-broken/vae/config.json", "{")
    models.append(_sdnq_pipeline("sdnq-broken", BaseModelType.Flux2, **klein))
    # Identification can record another folder for the component; the loader follows it.
    _write_json(models_dir, "sdnq-recorded/vae/config.json", {"_class_name": _AE, "act_fn": "gelu"})
    _write_json(models_dir, "sdnq-recorded/elsewhere/config.json", {"_class_name": _AE})
    models.append(
        _model(
            "sdnq-recorded",
            BaseModelType.Flux2,
            format=ModelFormat.SDNQQuantized,
            submodels={**_PIPELINE_SUBMODELS, SubModelType.VAE: SimpleNamespace(path_or_prefix="elsewhere")},
            **klein,
        )
    )
    # Records written before the relative-path convention hold the absolute path of the staging folder the model was
    # moved out of: the model's own `vae` folder wins where it exists, which only an absolute model path can find.
    staging = models_dir.parent / "staging" / "vae"
    _write_json(staging.parent, "vae/config.json", {"_class_name": _AE, "act_fn": "gelu"})
    _write_json(models_dir, "sdnq-staging/vae/config.json", {"_class_name": _AE})
    models.append(
        _model(
            "sdnq-staging",
            BaseModelType.Flux2,
            format=ModelFormat.SDNQQuantized,
            submodels={**_PIPELINE_SUBMODELS, SubModelType.VAE: SimpleNamespace(path_or_prefix=str(staging))},
            **klein,
        )
    )
    return models


WHOLE_PASS = {
    "vae-wider-decoder",
    "vae-wider-encoder",
    "vae-widening-decoder",
    "pipe-kl-class-no-widths",
    "pipe-kl-class-wider",
    "sdnq-wider",
    "sdnq-no-class-no-widths",
    "sdnq-class-no-widths",
    "ckpt-wider-decoder",
    "ckpt-bfl-wider-decoder",
    "ckpt-wider-encoder",
    "vae-gelu",
    "vae-attention",
    "pipe-gelu",
    "pipe-class",
    "sdnq-gelu",
    "sdnq-gelu-other-class",
}
"""The layouts of `_flux2_vae_layouts` whose loader builds a VAE that runs the whole pass."""


def _strips_base_vae_layouts(models_dir: Path) -> tuple[list[SimpleNamespace], set[str]]:
    """Installed VAEs and pipelines of the other bases the strips cover (SD1, SDXL, SD3, FLUX.1, Z-Image), each with the
    files its loader reads, and the keys whose loader builds a VAE the strips do not run: `AutoencoderTiny` or another
    class, or layers they do not run. The name says which loader reads which files."""
    sd1, sdxl, sd3 = BaseModelType.StableDiffusion1, BaseModelType.StableDiffusionXL, BaseModelType.StableDiffusion3
    flux, zimage = BaseModelType.Flux, BaseModelType.ZImage
    diffusers, checkpoint = ModelFormat.Diffusers, ModelFormat.Checkpoint
    kl, tiny = {"_class_name": "AutoencoderKL", **_KL_WIDTHS}, {"_class_name": "AutoencoderTiny"}
    # Where the loader builds AutoencoderKL whatever the class says, the widths decide, not the tiny one's name.
    forced_kl = {**tiny, **_KL_WIDTHS}
    gelu = {**kl, "act_fn": "gelu"}
    models: list[SimpleNamespace] = []
    whole: set[str] = set()

    def install(model: SimpleNamespace, runs_whole_pass: bool) -> None:
        models.append(model)
        if runs_whole_pass:
            whole.add(model.key)

    # A standalone Diffusers VAE folder: the class is `config.json`'s (the generic loader), but an SDNQ folder
    # (`quantization_config.json`) and a FLUX.1 VAE are always AutoencoderKL.
    folders = {
        "sdxl-vae-kl": (sdxl, kl, False),
        "sdxl-vae-tiny": (sdxl, tiny, True),
        "sdxl-vae-gelu": (sdxl, gelu, True),
        # Widths: wider than the stock VAE's, a decoder that widens toward the image, and none (one level of 64).
        "sdxl-vae-wider": (sdxl, {**kl, "block_out_channels": [192, 384, 512, 512]}, True),
        "sdxl-vae-widening": (sdxl, {**kl, "block_out_channels": [128, 256, 128, 512]}, True),
        "sdxl-vae-narrower": (sdxl, {**kl, "block_out_channels": [96, 192, 384, 384]}, False),
        "sdxl-vae-no-widths": (sdxl, {"_class_name": "AutoencoderKL"}, True),
        "sdxl-vae-malformed-widths": (sdxl, {**kl, "block_out_channels": "128"}, True),
        # A decoder key an AutoencoderKL has no parameter for is dropped by `from_config`.
        "sdxl-vae-flux2-key": (sdxl, {**kl, "decoder_block_out_channels": [192, 384, 512, 512]}, False),
        "sdxl-vae-attention": (
            sdxl,
            {**kl, "up_block_types": ["UpDecoderBlock2D"] * 3 + ["AttnUpDecoderBlock2D"]},
            True,
        ),
        "sd1-vae-asymmetric": (sd1, {"_class_name": "AsymmetricAutoencoderKL"}, True),
        # No class the generic loader can resolve: the load fails, which no decode runs on.
        "sdxl-vae-unknown-class": (sdxl, {"_class_name": "NoSuchAutoencoder"}, False),
        "sdxl-vae-no-class": (sdxl, {"act_fn": "gelu"}, False),
        # Malformed files: the loader fails on them, so they count as stock and nothing may raise.
        "sdxl-vae-list-class": (sdxl, {"_class_name": ["AutoencoderTiny"]}, False),
        "sdxl-vae-dict-class": (sdxl, {"_class_name": {"AutoencoderTiny": 1}}, False),
        "sd3-vae-tiny": (sd3, tiny, True),
        "sd3-vae-gelu": (sd3, gelu, True),
        "flux-vae-stock": (flux, kl, False),
        "flux-vae-gelu": (flux, gelu, True),
        "flux-vae-tiny-class": (flux, forced_kl, False),
    }
    for name, (base, config, runs_whole_pass) in folders.items():
        _write_json(models_dir, f"{name}/config.json", config)
        install(_model(name, base, ModelType.VAE, format=diffusers), runs_whole_pass)
    sdnq_folders = {"sdxl-vae-sdnq-tiny": (forced_kl, False), "sdxl-vae-sdnq-gelu": (gelu, True)}
    for name, (config, runs_whole_pass) in sdnq_folders.items():
        _write_json(models_dir, f"{name}/config.json", config)
        _write_json(models_dir, f"{name}/quantization_config.json", {"quant_method": "sdnq"})
        install(_model(name, sdxl, ModelType.VAE, format=diffusers), runs_whole_pass)
    # A marker file the SDNQ check cannot read makes the loader fail on the folder: JSON that is no object, no JSON.
    for name, marker in (("sdxl-vae-sdnq-marker-list", b"[]"), ("sdxl-vae-sdnq-marker-binary", b"\xff\xfe\x00")):
        _write_json(models_dir, f"{name}/config.json", tiny)
        (models_dir / name / "quantization_config.json").write_bytes(marker)
        install(_model(name, sdxl, ModelType.VAE, format=diffusers), False)
    # A single-file VAE builds the stock layers.
    for name, base in (("sdxl-vae-file", sdxl), ("sd3-vae-file", sd3), ("flux-vae-file", flux)):
        _write_json(models_dir, name, "weights")
        install(_model(name, base, ModelType.VAE, format=checkpoint), False)

    # A Diffusers pipeline: the class is `model_index.json`'s; the folder is `<path>/vae`, except for Z-Image, which
    # follows the folder identification recorded.
    pipelines = {
        "sdxl-pipe-stock": (sdxl, "AutoencoderKL", {}),
        "sdxl-pipe-tiny": (sdxl, "AutoencoderTiny", {}),
        "sdxl-pipe-gelu": (sdxl, "AutoencoderKL", {"act_fn": "gelu"}),
        "sd1-pipe-tiny": (sd1, "AutoencoderTiny", {}),
        "sd3-pipe-stock": (sd3, "AutoencoderKL", {}),
        "sd3-pipe-gelu": (sd3, "AutoencoderKL", {"act_fn": "gelu"}),
        "zimage-pipe-stock": (zimage, "AutoencoderKL", {}),
        "zimage-pipe-tiny": (zimage, "AutoencoderTiny", {}),
    }
    for name, (base, vae_class, layers) in pipelines.items():
        config = {"_class_name": vae_class, **(_KL_WIDTHS if vae_class == "AutoencoderKL" else {}), **layers}
        _write_json(models_dir, f"{name}/model_index.json", {"vae": ["diffusers", vae_class]})
        _write_json(models_dir, f"{name}/vae/config.json", config)
        install(_model(name, base, format=diffusers), vae_class != "AutoencoderKL" or bool(layers))
    # An AutoencoderKL config.json that names no widths builds one level of 64 channels: the whole pass.
    _write_json(models_dir, "sdxl-pipe-no-widths/model_index.json", {"vae": ["diffusers", "AutoencoderKL"]})
    _write_json(models_dir, "sdxl-pipe-no-widths/vae/config.json", {"_class_name": "AutoencoderKL"})
    install(_model("sdxl-pipe-no-widths", sdxl, format=diffusers), True)
    # Only Z-Image follows the recorded folder: the SD loader reads `vae`, whatever submodel paths say.
    for name, base, whole_pass in (("sdxl-pipe-recorded", sdxl, False), ("zimage-pipe-recorded", zimage, True)):
        _write_json(models_dir, f"{name}/model_index.json", {"vae": ["diffusers", "AutoencoderKL"]})
        _write_json(models_dir, f"{name}/vae/config.json", kl)
        _write_json(models_dir, f"{name}/elsewhere/config.json", gelu)
        recorded = {SubModelType.VAE: SimpleNamespace(path_or_prefix="elsewhere")}
        install(_model(name, base, format=diffusers, submodels=recorded), whole_pass)
    # A FLUX.1 pipeline never decodes with its own VAE, so the loader's files are not read for it.
    _write_json(models_dir, "flux-pipe-gelu/model_index.json", {"vae": ["diffusers", "AutoencoderKL"]})
    _write_json(models_dir, "flux-pipe-gelu/vae/config.json", gelu)
    install(_model("flux-pipe-gelu", flux, format=diffusers), False)
    # SD checkpoints carry the stock layers.
    _write_json(models_dir, "sdxl-checkpoint", "weights")
    install(_model("sdxl-checkpoint", sdxl, format=checkpoint), False)

    # Self-contained SDNQ pipelines: AutoencoderKL whatever `_class_name` says (also where it names the tiny one), from
    # the folder `resolve_submodel_path` names.
    for name, base, config, runs_whole_pass in (
        ("flux-sdnq-stock", flux, kl, False),
        ("flux-sdnq-gelu", flux, gelu, True),
        ("flux-sdnq-tiny-class", flux, forced_kl, False),
        ("zimage-sdnq-stock", zimage, kl, False),
        ("zimage-sdnq-gelu", zimage, gelu, True),
        ("zimage-sdnq-tiny-class", zimage, forced_kl, False),
    ):
        _write_json(models_dir, f"{name}/vae/config.json", config)
        install(_sdnq_pipeline(name, base), runs_whole_pass)

    # A model decodes with its default VAE, before the pipeline's own: an SDXL pipeline with a stock VAE of its own and
    # a tiny default, and the other way round; and a FLUX.1 model, which has none of its own.
    for name, default, own_class in (
        ("sdxl-default-tiny", "sdxl-vae-tiny", "AutoencoderKL"),
        ("sdxl-default-kl", "sdxl-vae-kl", "AutoencoderTiny"),
    ):
        _write_json(models_dir, f"{name}/model_index.json", {"vae": ["diffusers", own_class]})
        _write_json(models_dir, f"{name}/vae/config.json", {"_class_name": own_class})
        defaults = SimpleNamespace(vae=default, components=None)
        install(_model(name, sdxl, format=diffusers, default_settings=defaults), default in whole)
    for name, default in (("flux-default-gelu", "flux-vae-gelu"), ("flux-default-stock", "flux-vae-stock")):
        _write_json(models_dir, name, "weights")
        defaults = SimpleNamespace(vae=default, components=None)
        install(_model(name, flux, format=checkpoint, default_settings=defaults), default in whole)
    return models, whole


def test_the_plan_prices_the_pass_the_loader_built_vae_runs_whatever_files_the_models_have(
    tmp_path: Path, mock_invoker: Invoker
) -> None:
    """The service reads each installed VAE and each Diffusers or SDNQ pipeline's own VAE of the bases the strips cover
    the way its loader does (`_vae_runs_whole_pass`): a VAE whose class or layers the strips do not run plans its
    base's whole-pass estimator, the others `vae.strips`, and no file, however malformed, makes the plan fail."""
    other, other_whole = _strips_base_vae_layouts(tmp_path / "models")
    models = [*_flux2_vae_layouts(tmp_path / "models"), *other, QWEN3_4B, QWEN3_8B]
    whole_pass = WHOLE_PASS | other_whole
    service = _flux2_vae_service(tmp_path, mock_invoker, models)
    try:
        estimators = {
            model.key: service.get_plan(model.key).estimators
            for model in models
            if model.base in DECODE_LINES and DECODE_LINES[model.base].strips_estimator
        }
    finally:
        service.stop(mock_invoker)

    expected = {
        model.key: [DECODE_LINES[model.base].estimator if model.key in whole_pass else "vae.strips"]
        for model in models
        if model.key in estimators
    }
    assert {key: estimators[key] for key in sorted(estimators)} == {key: expected[key] for key in sorted(expected)}
    own = [model for model in models if not hasattr(model, "default_settings")]
    assert {model.key for model in own if _vae_runs_whole_pass(model, tmp_path / "models")} == whole_pass & {
        model.key for model in own
    }
    assert whole_pass < set(estimators) and {"vae.sd", "vae.sd3", "vae.flux", "vae.flux2"} == {
        estimator for [estimator] in estimators.values() if estimator != "vae.strips"
    }


def test_a_target_shares_its_line_with_the_models_whose_vae_runs_the_same_pass_whatever_their_base(
    tmp_path: Path, mock_invoker: Invoker
) -> None:
    """The strips' line serves every base, and the whole pass's untiled decode lines are one entry's (`vae.sd` and
    `vae.flux`, `vae.flux2` borrow SD3's values), so a decode shares its line with every model of any base whose VAE
    runs the same pass in the same dtype, and with none that runs the other."""
    other, other_whole = _strips_base_vae_layouts(tmp_path / "models")
    models = [*_flux2_vae_layouts(tmp_path / "models"), *other]
    whole_pass = WHOLE_PASS | other_whole
    mock_invoker.services.configuration.precision = "bfloat16"
    service = _flux2_vae_service(tmp_path, mock_invoker, models)
    try:
        shared = {
            key: {model.key for model in service.get_plan(key).shared_with}
            for key in ("sd3-pipe-stock", "sd3-pipe-gelu", "sdxl-vae-tiny", "sdxl-vae-kl")
        }
    finally:
        service.stop(mock_invoker)

    # bf16 decodes: SD3 with the `precision` setting, FLUX.1, FLUX.2 and Z-Image.
    assert {"flux-vae-stock", "vae-stock-whatever-class", "zimage-pipe-stock", "sd3-vae-file"} <= shared[
        "sd3-pipe-stock"
    ]
    assert not shared["sd3-pipe-stock"] & whole_pass
    assert {"flux-vae-gelu", "vae-gelu", "pipe-gelu", "sd3-vae-gelu", "zimage-pipe-tiny"} <= shared["sd3-pipe-gelu"]
    assert shared["sd3-pipe-gelu"] <= whole_pass
    # SD1, SD2 and SDXL decode in fp16 or fp32: they share with each other, never with the bf16 decodes of the others.
    assert {"sd1-vae-asymmetric", "sdxl-pipe-tiny", "sdxl-vae-gelu"} <= shared["sdxl-vae-tiny"]
    assert shared["sdxl-vae-tiny"] <= whole_pass and not shared["sdxl-vae-tiny"] & shared["sd3-pipe-gelu"]
    assert {"sdxl-vae-file", "sdxl-pipe-stock", "sdxl-checkpoint"} <= shared["sdxl-vae-kl"]
    assert not shared["sdxl-vae-kl"] & whole_pass


def test_with_vae_strips_off_sd3_and_flux2_share_the_line_of_the_whole_pass(
    tmp_path: Path, mock_invoker: Invoker
) -> None:
    """The whole-pass FLUX.2 line borrows SD3's entry: a calibration of either prices the other."""
    models = [
        _model("klein", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein4B),
        _model("sd3", BaseModelType.StableDiffusion3, format="diffusers"),
    ]
    mock_invoker.services.configuration.precision = "bfloat16"
    mock_invoker.services.configuration.vae_strips = False
    service = _flux2_vae_service(tmp_path, mock_invoker, models)
    try:
        shared = {key: [model.key for model in service.get_plan(key).shared_with] for key in ("klein", "sd3")}
    finally:
        service.stop(mock_invoker)

    assert shared == {"klein": ["sd3"], "sd3": ["klein"]}


@pytest.mark.parametrize(
    "layers",
    [{}, {"act_fn": "gelu"}, {"up_block_types": ["UpDecoderBlock2D"] * 3 + ["AttnUpDecoderBlock2D"]}],
    ids=["stock", "gelu", "attention"],
)
def test_the_planned_estimator_is_the_one_the_node_prices_the_vae_built_from_the_same_folder_with(
    tmp_path: Path, mock_invoker: Invoker, monkeypatch: pytest.MonkeyPatch, layers: dict[str, object]
) -> None:
    """Independent of `layers_run_in_strips`: a tiny VAE is built from the `config.json` the service plans from, and
    the decode estimate the node asks for names the estimator the plan says its cases measure."""
    tiny = {"block_out_channels": [32, 32, 32, 32], "layers_per_block": 1, "latent_channels": 32}
    vae_dir = tmp_path / "models" / "tiny-vae"
    _write_json(tmp_path / "models", "tiny-vae/config.json", {"_class_name": _AE, **tiny, **layers})
    config = json.loads((vae_dir / "config.json").read_text())
    vae = AutoencoderKLFlux2.from_config({key: value for key, value in config.items() if not key.startswith("_")})
    models = [
        _model("tiny-vae", BaseModelType.Flux2, ModelType.VAE, format=ModelFormat.Diffusers),
        _model("klein", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein4B),
    ]
    service = _flux2_vae_service(tmp_path, mock_invoker, models)
    try:
        planned = service.get_plan("tiny-vae").estimators
    finally:
        service.stop(mock_invoker)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")

    with patch.object(vae_working_memory, "sdpa_score_matrix_bytes", return_value=0):
        priced = vae_working_memory.estimate_vae_working_memory_flux2(
            "decode", torch.zeros(1, 32, 8, 8), vae, tile_size=None, device=torch.device("cuda")
        )

    assert planned == [priced.estimator]
    assert priced.estimator == ("vae.strips" if not layers else "vae.flux2")


_FOUR_LEVELS = {"down_block_types": ["DownEncoderBlock2D"] * 4, "up_block_types": ["UpDecoderBlock2D"] * 4}
_STOCK_KL = {**_KL_WIDTHS, **_FOUR_LEVELS}


@pytest.mark.parametrize(
    "base, built, layers, estimator",
    [
        (BaseModelType.StableDiffusionXL, "AutoencoderKL", _STOCK_KL, "vae.strips"),
        (BaseModelType.StableDiffusionXL, "AutoencoderKL", {**_STOCK_KL, "act_fn": "gelu"}, "vae.sd"),
        (
            BaseModelType.StableDiffusionXL,
            "AutoencoderKL",
            {**_STOCK_KL, "block_out_channels": [96, 192, 384, 384]},
            "vae.strips",
        ),
        (
            BaseModelType.StableDiffusionXL,
            "AutoencoderKL",
            {**_STOCK_KL, "block_out_channels": [192, 384, 512, 512]},
            "vae.sd",
        ),
        (
            BaseModelType.StableDiffusionXL,
            "AutoencoderKL",
            {**_STOCK_KL, "block_out_channels": [128, 256, 128, 512]},
            "vae.sd",
        ),
        # No widths: diffusers builds one level of 64 channels.
        (BaseModelType.StableDiffusionXL, "AutoencoderKL", {}, "vae.sd"),
        (BaseModelType.StableDiffusionXL, "AutoencoderTiny", {}, "vae.sd"),
        (BaseModelType.StableDiffusion3, "AutoencoderKL", _STOCK_KL, "vae.strips"),
        (BaseModelType.StableDiffusion3, "AutoencoderKL", {**_STOCK_KL, "act_fn": "gelu"}, "vae.sd3"),
        (
            BaseModelType.StableDiffusion3,
            "AutoencoderKL",
            {**_STOCK_KL, "block_out_channels": [192, 384, 512, 512]},
            "vae.sd3",
        ),
        (BaseModelType.Flux, "AutoencoderKL", _STOCK_KL, "vae.strips"),
        (BaseModelType.Flux, "AutoencoderKL", {**_STOCK_KL, "act_fn": "gelu"}, "vae.flux"),
        (BaseModelType.Flux, "AutoencoderKL", {**_STOCK_KL, "block_out_channels": [192, 384, 512, 512]}, "vae.flux"),
    ],
    ids=[
        "sdxl-stock",
        "sdxl-gelu",
        "sdxl-narrower",
        "sdxl-wider",
        "sdxl-widening",
        "sdxl-no-widths",
        "sdxl-tiny",
        "sd3-stock",
        "sd3-gelu",
        "sd3-wider",
        "flux-stock",
        "flux-gelu",
        "flux-wider",
    ],
)
def test_the_planned_estimator_is_the_one_the_node_prices_the_vae_built_from_a_folder_of_any_base_with(
    tmp_path: Path,
    mock_invoker: Invoker,
    monkeypatch: pytest.MonkeyPatch,
    base: BaseModelType,
    built: str,
    layers: dict[str, object],
    estimator: str,
) -> None:
    """Independent of the service's own rule: the VAE a loader builds from the folder's `config.json` is built by
    diffusers (`from_config` of the class it names; FLUX.1's loader forces AutoencoderKL), and the decode estimate its
    node asks for names the estimator the plan says its cases measure."""
    config = {"_class_name": built, **layers}
    _write_json(tmp_path / "models", "vae/config.json", config)
    loaded = built if base != BaseModelType.Flux else "AutoencoderKL"
    vae = {"AutoencoderKL": AutoencoderKL, "AutoencoderTiny": AutoencoderTiny}[loaded].from_config(layers)
    models = [_model("vae", base, ModelType.VAE, format=ModelFormat.Diffusers)]
    service = _flux2_vae_service(tmp_path, mock_invoker, models)
    try:
        planned = service.get_plan("vae").estimators
    finally:
        service.stop(mock_invoker)
    estimate = _decode_node_estimate(base)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_allocator_backend", lambda: "native")
    defaults = {"tile_size": None, "fp32": False, "device": torch.device("cuda")}
    kwargs = {name: defaults[name] for name in inspect.signature(estimate).parameters if name in defaults}

    with patch.object(vae_working_memory, "sdpa_score_matrix_bytes", return_value=0):
        priced = estimate("decode", torch.zeros(1, vae.config.latent_channels, 8, 8), vae, **kwargs)

    assert planned == [priced.estimator] == [estimator]


def test_an_sd_vae_is_calibrated_only_through_a_model_whose_decode_runs_the_same_pass() -> None:
    """A case cannot pick a VAE for an SD model: the model's own or default VAE decodes. A VAE target takes a main model
    that prices on its estimator, and where none does, says so instead of measuring another line."""
    tiny = _model("tiny", BaseModelType.StableDiffusionXL, ModelType.VAE)
    stock = _model("stock", BaseModelType.StableDiffusionXL, ModelType.VAE)
    own_tiny = _model("b-own-tiny", BaseModelType.StableDiffusionXL, format="diffusers")
    own_stock = _model("a-own-stock", BaseModelType.StableDiffusionXL, format="diffusers")
    whole = frozenset({"tiny", "b-own-tiny"})

    # The stock pipeline sorts first and decodes in strips, which is not the line of a whole-pass VAE.
    plan = _plan(tiny, [own_stock, own_tiny], whole_pass=whole)
    assert plan.supported and plan.estimators == ["vae.sd"] and plan.calibrated_through == "b-own-tiny"
    assert {case.estimator for case in plan.cases} == {"vae.sd"}
    plan = _plan(stock, [own_tiny, own_stock], whole_pass=whole)
    assert plan.supported and plan.estimators == ["vae.strips"] and plan.calibrated_through == "a-own-stock"
    assert {case.estimator for case in plan.cases} == {"vae.strips"}

    # Only a stock model installed for a whole-pass VAE, and the other way round.
    for target, main, estimator in ((tiny, own_stock, "vae.sd"), (stock, own_tiny, "vae.strips")):
        plan = _plan(target, [main], whole_pass=whole)
        assert not plan.supported and plan.cases == [] and plan.estimators == [estimator]
        assert "cannot pick a VAE" in (plan.reason or "")
    # A model whose default VAE is the target decodes with it, whatever its own is.
    defaulted = _model(
        "defaulted",
        BaseModelType.StableDiffusionXL,
        format="diffusers",
        default_settings=SimpleNamespace(vae="tiny", components=None),
    )
    plan = _plan(tiny, [own_stock, defaulted], whole_pass=whole)
    assert plan.supported and plan.calibrated_through == "defaulted"
    # Without a GPU both sides are the whole pass's estimator: the plan says there is no GPU, not that no model matches.
    plan = _plan(stock, [own_tiny], unavailable="This machine has no GPU to calibrate.", whole_pass=whole)
    assert not plan.supported and "no GPU" in (plan.reason or "")
    # A base with a `vae` slot picks the VAE per case: any main model will do.
    flux_vae = _model("flux-vae", BaseModelType.Flux, ModelType.VAE)
    plan = _plan(flux_vae, [_model("flux", BaseModelType.Flux), *FLUX1_ENCODERS], whole_pass=frozenset({"flux-vae"}))
    assert plan.supported and plan.estimators == ["vae.flux"]


def test_the_vae_that_decodes_a_model_is_the_one_every_reader_of_the_plan_names() -> None:
    """One rule picks it (`decoder_key`): a calibration case's pick, else the default VAE, else a pipeline's own, else
    the first VAE Generate fills in. Plan, summary lines and sharing all follow it. A case picks a VAE only in place of
    a CPU one, which still decodes the model's generations: they price with no GPU line."""
    gguf = _model("klein-gguf", BaseModelType.Flux2, format="gguf_quantized", variant=Flux2VariantType.Klein4B)
    cpu_stock = _model("a-cpu-stock", BaseModelType.Flux2, ModelType.VAE, cpu_only=True)
    first = _model("a-first", BaseModelType.Flux2, ModelType.VAE)
    gelu = _model("b-gelu", BaseModelType.Flux2, ModelType.VAE)
    whole = frozenset({"a-first", "b-gelu"})

    def estimator(main, vaes, whole_pass=whole):
        models = [main, *vaes, QWEN3_4B, QWEN3_8B]
        plan = _plan(main, models[1:], whole_pass=whole_pass)
        [line] = decode_lines_of(main, "auto", GPU_VAE_DTYPES, models, CUDNN, whole_pass)
        assert plan.estimators == [line[0]]
        return plan.estimators[0], {tuple(case.components.items()) for case in plan.cases}

    # Generate fills the first VAE the model accepts: here a whole-pass one, ahead of a stock one.
    assert estimator(gguf, [first, _model("c-stock", BaseModelType.Flux2, ModelType.VAE)]) == ("vae.flux2", {()})
    assert estimator(gguf, [_model("a-stock", BaseModelType.Flux2, ModelType.VAE), first]) == ("vae.strips", {()})
    # Where the fill could land on a CPU VAE, a case picks the first GPU one: here the whole-pass `b-gelu`.
    models = [gguf, cpu_stock, gelu, QWEN3_4B, QWEN3_8B]
    picked = _plan(gguf, models[1:], whole_pass=whole)
    assert (picked.estimators, {tuple(case.components.items()) for case in picked.cases}) == (
        ["vae.flux2"],
        {(("vae", "b-gelu"),)},
    )
    assert decode_lines_of(gguf, "auto", GPU_VAE_DTYPES, models, CUDNN, whole) == []
    # The default VAE decodes before any fill.
    with_default = _model(
        "klein-default",
        BaseModelType.Flux2,
        format="gguf_quantized",
        variant=Flux2VariantType.Klein4B,
        default_settings=SimpleNamespace(vae="b-gelu", components=None),
    )
    assert estimator(with_default, [_model("a-stock", BaseModelType.Flux2, ModelType.VAE), gelu]) == (
        "vae.flux2",
        {()},
    )
    # A pipeline's own VAE decodes before any fill.
    pipeline = _model("pipe", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein4B)
    assert estimator(pipeline, [first], frozenset({"a-first"}))[0] == "vae.strips"
    assert estimator(pipeline, [first], frozenset({"pipe"}))[0] == "vae.flux2"
    # A non-Diffusers Ideogram 4 model has a required `vae` slot as well: its default VAE, else the first it accepts.
    ideogram = _model("ideogram-gguf", BaseModelType.Ideogram4, format="gguf_quantized")
    ideogram_default = _model(
        "ideogram-default",
        BaseModelType.Ideogram4,
        format="gguf_quantized",
        default_settings=SimpleNamespace(vae="c-stock", components=None),
    )
    stock = _model("c-stock", BaseModelType.Flux2, ModelType.VAE)

    def ideogram_line(main, vaes):
        return decode_lines_of(main, "auto", GPU_VAE_DTYPES, [main, *vaes], CUDNN, whole)

    assert ideogram_line(ideogram, [first, stock]) == [("vae.flux2", "decode_bf16")]
    assert ideogram_line(ideogram, [stock, first]) == [("vae.strips", "decode_bf16")]
    assert ideogram_line(ideogram_default, [first, stock]) == [("vae.strips", "decode_bf16")]
    # Sharing reads the same VAE: the model filled with a whole-pass VAE shares no line with one filled with a stock.
    models = [gguf, first, _model("z-stock", BaseModelType.Flux2, ModelType.VAE), QWEN3_4B, QWEN3_8B]
    stock_main = _model("stock-main", BaseModelType.Flux2, format="gguf_quantized", variant=Flux2VariantType.Klein4B)
    stock_main.default_settings = SimpleNamespace(vae="z-stock", components=None)
    shared = {
        model.key for model in _plan(gguf, [*models[1:], stock_main], whole_pass=frozenset({"a-first"})).shared_with
    }
    assert "stock-main" not in shared


# Two VAEs of one name: Generate fills the `vae` slot with the first of `GET /api/v2/models/`, whose default order is
# by name, then key.


@pytest.mark.parametrize(
    "stock_key, gelu_key, gelu_cpu_only, decodes_with, estimator",
    [
        ("z-stock", "a-gelu", False, "a-gelu", "vae.flux2"),
        ("a-stock", "z-gelu", False, "a-stock", "vae.strips"),
        ("z-stock", "a-gelu", True, "z-stock", "vae.strips"),
    ],
    ids=["gelu-listed-first", "stock-listed-first", "cpu-only-gelu-listed-first"],
)
def test_vaes_of_one_name_are_taken_in_the_order_generate_lists_them(
    tmp_path: Path,
    mock_invoker: Invoker,
    mock_sqlite_database: Database,
    stock_key: str,
    gelu_key: str,
    gelu_cpu_only: bool,
    decodes_with: str,
    estimator: str,
) -> None:
    """A stock VAE checkpoint and a GELU Diffusers VAE, whose decode is the whole pass, both named `AE`. The plan and
    the lines it shares go by the VAE listed first, or, where that one runs on the CPU, by the GPU VAE a case picks."""
    models_dir = tmp_path / "models"
    _write_json(models_dir, f"{gelu_key}/config.json", {"_class_name": "AutoencoderKLFlux2", "act_fn": "gelu"})
    (models_dir / "qwen3").mkdir()
    for file in (f"{stock_key}.safetensors", "klein.gguf", "gelu-main.gguf", "stock-main.gguf"):
        (models_dir / file).touch()

    def record(config_class, key: str, path: str, **fields):
        return config_class(
            key=key,
            path=path,
            hash=key,
            file_size=1,
            source=path,
            source_type=ModelSourceType.Path,
            **{"name": key, **fields},
        )

    def main(key: str, default_vae: str | None = None):
        return record(
            Main_GGUF_Flux2_Config,
            key,
            f"{key}.gguf",
            variant=Flux2VariantType.Klein4B,
            default_settings=MainModelDefaultSettings(vae=default_vae),
        )

    store = ModelRecordServiceSQL(mock_sqlite_database, logging.getLogger())
    for config in (
        main("klein"),
        main("gelu-main", default_vae=gelu_key),
        main("stock-main", default_vae=stock_key),
        record(VAE_Checkpoint_Flux2_Config, stock_key, f"{stock_key}.safetensors", name="AE"),
        record(VAE_Diffusers_Flux2_Config, gelu_key, gelu_key, name="AE", cpu_only=gelu_cpu_only),
        record(Qwen3Encoder_Qwen3Encoder_Config, "qwen3", "qwen3", variant=Qwen3VariantType.Qwen3_4B),
    ):
        store.add_model(config)
    mock_invoker.services.model_manager = SimpleNamespace(store=store)
    mock_invoker.services.configuration.models_dir = models_dir
    service = calibration_service(
        tmp_path,
        untiled_decode_reservation=lambda estimator, h, w, dtype, device: 1000 * h * w,
        is_model_missing=is_model_missing,
    )
    service.start(mock_invoker)
    try:
        plan = service.get_plan("klein")
        sharing_main = "gelu-main" if decodes_with == gelu_key else "stock-main"
        main_plan = service.get_plan(sharing_main)
    finally:
        service.stop(mock_invoker)

    assert plan.supported
    # A case names a VAE only where Generate's own fill would run on the CPU.
    assert {(case.estimator, case.components.get("vae")) for case in plan.cases} == {
        (estimator, decodes_with if gelu_cpu_only else None)
    }
    assert {model.key for model in plan.shared_with} == {sharing_main, decodes_with}
    # Where Generate fills the CPU VAE, the model's own generations price with no GPU line: it shares none back.
    assert ("klein" in {model.key for model in main_plan.shared_with}) is not gelu_cpu_only


@pytest.mark.parametrize(
    "stock_key, narrow_key, narrow_cpu_only, decodes_with, estimator",
    [
        ("z-stock", "a-narrow", False, "a-narrow", "vae.flux"),
        ("a-stock", "z-narrow", False, "a-stock", "vae.strips"),
        ("z-stock", "a-narrow", True, "z-stock", "vae.strips"),
    ],
    ids=["narrow-listed-first", "stock-listed-first", "cpu-only-narrow-listed-first"],
)
def test_flux1_vaes_of_one_name_are_taken_in_the_order_generate_lists_them(
    tmp_path: Path,
    mock_invoker: Invoker,
    mock_sqlite_database: Database,
    stock_key: str,
    narrow_key: str,
    narrow_cpu_only: bool,
    decodes_with: str,
    estimator: str,
) -> None:
    """A stock FLUX.1 VAE checkpoint and a Diffusers one of two levels, which the strips do not run, both named `AE`: a
    Z-Image model's plan and the lines it shares go by the VAE listed first, or, where that one runs on the CPU, by the
    GPU VAE a case picks."""
    models_dir = tmp_path / "models"
    config = {"_class_name": "AutoencoderKL", "block_out_channels": [128, 256]}
    _write_json(models_dir, f"{narrow_key}/config.json", config)
    (models_dir / "qwen3").mkdir()
    for file in (f"{stock_key}.safetensors", "turbo.gguf", "narrow-main.gguf", "stock-main.gguf"):
        (models_dir / file).touch()

    def record(config_class, key: str, path: str, **fields):
        return config_class(
            key=key,
            path=path,
            hash=key,
            file_size=1,
            source=path,
            source_type=ModelSourceType.Path,
            **{"name": key, **fields},
        )

    def main(key: str, default_vae: str | None = None):
        return record(
            Main_GGUF_ZImage_Config,
            key,
            f"{key}.gguf",
            variant=ZImageVariantType.Turbo,
            default_settings=MainModelDefaultSettings(vae=default_vae),
        )

    store = ModelRecordServiceSQL(mock_sqlite_database, logging.getLogger())
    for config in (
        main("turbo"),
        main("narrow-main", default_vae=narrow_key),
        main("stock-main", default_vae=stock_key),
        record(VAE_Checkpoint_FLUX_Config, stock_key, f"{stock_key}.safetensors", name="AE"),
        record(VAE_Diffusers_FLUX_Config, narrow_key, narrow_key, name="AE", cpu_only=narrow_cpu_only),
        record(Qwen3Encoder_Qwen3Encoder_Config, "qwen3", "qwen3", variant=Qwen3VariantType.Qwen3_4B),
    ):
        store.add_model(config)
    mock_invoker.services.model_manager = SimpleNamespace(store=store)
    mock_invoker.services.configuration.models_dir = models_dir
    service = calibration_service(
        tmp_path,
        untiled_decode_reservation=lambda estimator, h, w, dtype, device: 1000 * h * w,
        is_model_missing=is_model_missing,
    )
    service.start(mock_invoker)
    try:
        plan = service.get_plan("turbo")
        sharing_main = "narrow-main" if decodes_with == narrow_key else "stock-main"
        main_plan = service.get_plan(sharing_main)
    finally:
        service.stop(mock_invoker)

    assert plan.supported
    # A case names a VAE only where Generate's own fill would run on the CPU.
    assert {(case.estimator, case.components.get("vae")) for case in plan.cases} == {
        (estimator, decodes_with if narrow_cpu_only else None)
    }
    assert {model.key for model in plan.shared_with} == {sharing_main, decodes_with}
    # Where Generate fills the CPU VAE, the model's own generations price with no GPU line: it shares none back.
    assert ("turbo" in {model.key for model in main_plan.shared_with}) is not narrow_cpu_only


# `force_tiled_decode` and a decode with no VAE on the GPU: runs that would measure no decode line.


def _service_plan(tmp_path: Path, mock_invoker: Invoker, target, models=(), **config):
    model_manager = MagicMock()
    model_manager.store.get_model.return_value = target
    model_manager.store.search_by_attr.return_value = [target, *models]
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


_KLEIN_GGUF = _model("klein", BaseModelType.Flux2, format="gguf_quantized", variant=Flux2VariantType.Klein4B)
_FLUX2_AE = _model("ae", BaseModelType.Flux2, ModelType.VAE)


@pytest.mark.parametrize(
    "target, models, estimator",
    [
        (_KLEIN_GGUF, [], "vae.flux2"),
        (_KLEIN_GGUF, [_FLUX2_AE], "vae.flux2"),
        (_FLUX2_AE, [_KLEIN_GGUF], "vae.flux2"),
        (
            _model("klein-pipe", BaseModelType.Flux2, format="diffusers", variant=Flux2VariantType.Klein4B),
            [],
            "vae.flux2",
        ),
        (_model("ideogram", BaseModelType.Ideogram4, format="checkpoint"), [_FLUX2_AE], "vae.flux2"),
        (_model("sdxl", BaseModelType.StableDiffusionXL), [], "vae.sd"),
        (_model("sd3", BaseModelType.StableDiffusion3, format="diffusers"), [], "vae.sd3"),
        (_model("flux", BaseModelType.Flux), [_model("ae", BaseModelType.Flux, ModelType.VAE)], "vae.flux"),
        (_model("flux", BaseModelType.Flux), [], "vae.flux"),
        (_model("z-image", BaseModelType.ZImage, format="diffusers"), [], "vae.flux"),
    ],
    ids=[
        "no-vae-installed",
        "standalone-vae",
        "vae",
        "pipeline",
        "ideogram4-with-flux2-vae",
        "sdxl",
        "sd3",
        "flux",
        "flux-no-vae-installed",
        "z-image",
    ],
)
def test_with_vae_strips_off_a_decode_is_planned_as_the_whole_pass(
    tmp_path: Path, mock_invoker: Invoker, target, models, estimator
) -> None:
    plan = _service_plan(tmp_path, mock_invoker, target, [*models, QWEN3_4B], vae_strips=False)

    assert plan.estimators == [estimator]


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
        model_manager.store.search_by_attr.return_value = [gguf, *models]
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
