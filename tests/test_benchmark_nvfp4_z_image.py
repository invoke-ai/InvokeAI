"""CPU checks for the real-weight RTX 50 benchmark driver."""

import json
import platform
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from math import ceil
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4_tuning as tuning
from invokeai.backend.quantization import torch_builds
from invokeai.backend.quantization.nvfp4_capability import _CapabilityKey
from invokeai.backend.quantization.nvfp4_tuning import ProjectionShape, StackFingerprint
from scripts import benchmark_nvfp4_z_image as benchmark

_GROUP = "z-image-2048-joint-text512-w1-w3"
_IMAGE = "z-image-2048-image-refiner-w1-w3"
_SINGLE = "z-image-2048-joint-text512-ff-in"


def _row(stage, route, calls):
    counts = {"reference_hits": calls}
    if route == "triton":
        chunks = [ceil(shape.rows / shape.chunk_rows) for shape in stage[1]]
        counts = {
            "triton_hits": calls,
            "triton_shape_hits": calls,
            "scale_checks": calls,
            "status_reads": calls,
            "guarded_pack_launches": calls * chunks[0],
            "triton_matmul_launches": calls * sum(chunks),
        }
    return {"stage": stage, "resident": (True,) * len(stage[1]), "route": route, "calls": calls, "counts": counts}


def _report(stages):
    return {
        "stages": stages,
        "native_projections": sum(row["calls"] * len(row["stage"][1]) for row in stages),
        "decoded_projections": 0,
        "health_fallback_counts": {},
    }


@pytest.mark.parametrize(
    "fault",
    [
        "missed-case",
        "too-few-calls",
        "partial",
        "missing-scale-check",
        "missing-status-read",
        "unexpected-case",
        "decoded",
        "health-fallback",
        "retry",
        "miss",
        "nonresident",
    ],
)
def test_dispatch_requires_the_expected_published_routes(fault):
    stage = benchmark.STAGES[_GROUP]
    hit = _row(stage, "triton", 16)
    report = _report([hit])
    expected = {_GROUP: 16}
    if fault == "missed-case":
        report["stages"] = [_row(stage, "reference_fused", 16)]
    elif fault == "too-few-calls":
        report["stages"] = [_row(stage, "triton", 15)]
    elif fault == "partial":
        hit["counts"]["triton_matmul_launches"] -= 1
    elif fault == "missing-scale-check":
        hit["counts"]["scale_checks"] -= 1
    elif fault == "missing-status-read":
        hit["counts"]["status_reads"] -= 1
    elif fault == "unexpected-case":
        expected = {}
    elif fault == "decoded":
        report["decoded_projections"] = 1
    elif fault == "health-fallback":
        report["health_fallback_counts"] = {"fused_packing": 1}
    elif fault in ("retry", "miss"):
        hit["counts"].update({"triton_retries" if fault == "retry" else "reference_misses": 1})
    else:
        hit["resident"] = (False, True)
    with pytest.raises(RuntimeError, match="candidate"):
        benchmark._validate_dispatch(report, "candidate", expected)


@pytest.mark.parametrize(
    ("index", "value", "message"),
    [(1, -0.0, "bitwise.*step 2"), (8, 1.0, "bitwise.*final latent"), (8, float("nan"), "non-finite.*final latent")],
    ids=["signed-zero", "changed-final", "non-finite"],
)
def test_parity_checks_every_prediction_and_final_latent(index, value, message):
    baseline = tuple(torch.zeros(2, dtype=torch.bfloat16) for _ in range(9))
    reference = benchmark._check_outputs(baseline, None, "baseline")
    candidate = list(baseline)
    candidate[index] = torch.full_like(candidate[index], value)
    with pytest.raises(RuntimeError, match=message):
        benchmark._check_outputs(tuple(candidate), reference, "candidate")


@pytest.mark.parametrize(
    ("calibrated", "tokens", "cases"),
    [
        (True, 128, {"trace-001": 240, "trace-002": 240}),
        (False, 512, {"z-image-1024-joint-text512-w1-w3": 240}),
    ],
    ids=["calibrated", "dense"],
)
def test_1024_selects_profiles_for_checkpoint_format(calibrated, tokens, cases):
    assert benchmark._workload(1024, calibrated=calibrated, joint_blocks=30, image_blocks=2) == (
        tokens,
        {"candidate": cases},
    )


@pytest.mark.parametrize("visible", [0, 2])
def test_cli_rejects_missing_or_multiple_gpus_before_loading(monkeypatch, capsys, tmp_path, visible):
    checkpoint = tmp_path / "checkpoint.safetensors"
    checkpoint.touch()
    output = tmp_path / "report.json"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    monkeypatch.setattr(benchmark, "require_stack", lambda device: pytest.fail("stack probe ran"))
    monkeypatch.setattr(benchmark, "resident_transformer", lambda *args, **kwargs: pytest.fail("model loaded"))
    with pytest.raises(SystemExit) as stopped:
        benchmark.main(["--checkpoint", str(checkpoint), "--output", str(output)])
    assert stopped.value.code == 2
    assert "exactly one visible NVIDIA CUDA device" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize("fault", [None, "missing-group-shape", "single-failed"], ids=["release", "missed", "error"])
def test_dense_2048_cli_uses_release_dispatch(monkeypatch, tmp_path, request, fault):
    checkpoint = tmp_path / "private-checkpoint.safetensors"
    checkpoint.touch()
    output = tmp_path / "report.json"
    cuda = torch.device("cuda:0")
    stack = StackFingerprint(
        "Linux",
        "x86_64",
        "NVIDIA GeForce RTX 5070",
        (12, 0),
        "620.70.06",
        "13.0",
        "2.14.1+cu130",
        "5c4886908584029761b579af026dcfb627c84070",
        "triton",
        "3.8.0",
        1,
    )
    monkeypatch.setattr(platform, "system", lambda: stack.system)
    monkeypatch.setattr(platform, "machine", lambda: stack.machine)
    monkeypatch.setattr(platform, "release", lambda: "6.8.0-generic")
    monkeypatch.setattr(torch_builds, "_has_wsl_gpu_bridge", lambda: False)
    monkeypatch.setattr(torch, "__version__", stack.torch_build)
    monkeypatch.setattr(torch.version, "cuda", stack.cuda)
    monkeypatch.setattr(torch.version, "git_version", stack.torch_commit)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(tuning, "version", {stack.triton_distribution: stack.triton_build}.__getitem__)
    release = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", release)
    monkeypatch.setattr(tuning, "_PROFILES", release)
    request.addfinalizer(tuning.stack_fingerprint.cache_clear)
    context = _CapabilityKey(
        stack.torch_build,
        cuda,
        torch.bfloat16,
        "single-device default stream",
        stack.cuda,
        (stack.gpu, "RTX-benchmark-test"),
        stack.capability,
        stack.driver,
    )
    joint = ProjectionShape(16896, 10240, 3840, 4128, False, False)
    refiner_rows = 16383 if fault == "missing-group-shape" else 16384
    refiner = ProjectionShape(refiner_rows, 10240, 3840, 4128, False, False)
    counts = defaultdict(int)
    loaded = False
    trace_active = False
    stages = []

    def require_stack(device):
        assert not loaded and device == cuda
        assert torch.is_inference_mode_enabled()
        assert benchmark.nvfp4_matmul.is_nvfp4_compute_enabled()
        return stack

    @contextmanager
    def load(path, device, *, size):
        nonlocal loaded
        assert path == checkpoint and device == cuda and size == 2048
        loaded = True
        yield SimpleNamespace(layers=[None], noise_refiner=[None]), False

    def make_denoiser(model, device, *, size, tokens, seed):
        assert (device, size, tokens, seed) == (cuda, 2048, 512, 10728)

        def forward():
            assert torch.is_inference_mode_enabled()
            force_reference = benchmark.nvfp4_matmul._force_reference.get()
            if force_reference:
                active = "baseline"
                assert tuning._PROFILES is release
            elif "group" in tuning._PROFILES:
                active = "candidate"
                assert tuning._PROFILES is release
            else:
                active = "single_only"
                assert tuning._PROFILES["single"] is release["single"]
                if fault == "single-failed":
                    raise ValueError("single diagnostic failed")
            counts[active, trace_active] += 1
            stages.clear()
            for shape in (joint, refiner):
                if not force_reference and tuning.select_triton_tiles(context, "group", (shape,) * 2):
                    stages.append(_row(("group", (shape,) * 2, ()), "triton", 8))
                else:
                    single = ("single", (shape,), ())
                    triton = not force_reference and tuning.select_triton_tiles(context, "single", (shape,))
                    stages.append(_row(single, "triton" if triton else "reference_fused", 16))
            return tuple(torch.tensor([float(step)]) for step in range(9))

        return forward

    @contextmanager
    def trace(device):
        nonlocal trace_active
        assert device == cuda
        trace_active = True
        yield SimpleNamespace(report=lambda: _report(stages))
        trace_active = False

    monkeypatch.setattr(benchmark, "require_stack", require_stack)
    monkeypatch.setattr(benchmark, "resident_transformer", load)
    monkeypatch.setattr(benchmark, "make_denoiser", make_denoiser)
    monkeypatch.setattr(benchmark, "trace_nvfp4", trace)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialized during an isolated test"))
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda device: None)
    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda device: 100)
    args = ["--checkpoint", str(checkpoint), "--output", str(output), "--size", "2048", "--pairs", "2"]
    if fault:
        if fault == "single-failed":
            with pytest.raises(ValueError, match="single diagnostic failed"):
                benchmark.main(args)
        else:
            with pytest.raises(RuntimeError, match="candidate published unexpected Triton dispatches"):
                benchmark.main(args)
        assert tuning._PROFILES is release
        assert not output.exists()
        return
    benchmark.main(args)
    assert tuning._PROFILES is release

    contents = output.read_text(encoding="utf-8")
    assert str(checkpoint) not in contents
    assert str(output) not in contents
    report = json.loads(contents)
    assert report["stack"]["gpu"] == stack.gpu
    assert report["correctness"] == {"finite": True, "bitwise_equal": True, "step_predictions": 8, "final_latent": True}
    assert report["dispatch"]["baseline"]["cases"] == {}
    assert report["dispatch"]["candidate"]["cases"][_GROUP]["calls"] == 8
    assert report["dispatch"]["candidate"]["cases"][_IMAGE]["calls"] == 8
    assert report["dispatch"]["single_only"]["cases"][_SINGLE]["calls"] == 16
    assert counts == {
        ("baseline", False): 6,
        ("candidate", False): 4,
        ("single_only", False): 4,
        ("baseline", True): 1,
        ("candidate", True): 1,
        ("single_only", True): 1,
    }
    for arm in ("candidate", "single_only"):
        first, second = report["comparisons"][arm]["warm_pairs"]
        assert first["order"] == ["baseline", arm]
        assert second["order"] == [arm, "baseline"]
        assert first[arm]["peak_allocated_bytes"] == 100

    with pytest.raises(SystemExit):
        benchmark.main(args)
    assert output.read_text(encoding="utf-8") == contents
