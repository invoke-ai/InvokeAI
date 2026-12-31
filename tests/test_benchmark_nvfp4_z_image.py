"""CPU checks for the real-weight RTX 50 benchmark driver."""

import json
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from math import ceil
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization.nvfp4_tuning import StackFingerprint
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


def test_dense_2048_cli_reports_separate_dispatch_and_alternating_pairs(monkeypatch, tmp_path):
    checkpoint = tmp_path / "private-checkpoint.safetensors"
    checkpoint.touch()
    output = tmp_path / "report.json"
    cuda = torch.device("cuda:0")
    stack = StackFingerprint(
        "Linux", "x86_64", "RTX 5080", (12, 0), "driver", "cuda", "torch", "commit", "triton", "v", 1
    )
    counts = defaultdict(int)
    active = "baseline"
    loaded = False
    trace_active = False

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

    @contextmanager
    def profiles(selected_stack, *, single_only):
        nonlocal active
        assert loaded and selected_stack == stack and active == "baseline"
        active = "single_only" if single_only else "candidate"
        try:
            yield
        finally:
            active = "baseline"

    def make_denoiser(model, device, *, size, tokens, seed):
        assert (device, size, tokens, seed) == (cuda, 2048, 512, 10728)

        def forward():
            assert torch.is_inference_mode_enabled()
            counts[active, trace_active] += 1
            return tuple(torch.tensor([float(step)]) for step in range(9))

        return forward

    @contextmanager
    def trace(device):
        nonlocal trace_active
        assert device == cuda
        trace_active = True
        stages = []
        for case in (_GROUP, _IMAGE):
            stage = benchmark.STAGES[case]
            if active == "candidate":
                stages.append(_row(stage, "triton", 8))
            elif active == "single_only" and case == _GROUP:
                stages.append(_row(benchmark.STAGES[_SINGLE], "triton", 16))
            else:
                stages.append(_row(("single", stage[1][:1], ()), "reference_fused", 16))
        yield SimpleNamespace(report=lambda: _report(stages))
        trace_active = False

    monkeypatch.setattr(benchmark, "require_stack", require_stack)
    monkeypatch.setattr(benchmark, "resident_transformer", load)
    monkeypatch.setattr(benchmark, "candidate_profiles", profiles)
    monkeypatch.setattr(benchmark, "make_denoiser", make_denoiser)
    monkeypatch.setattr(benchmark, "trace_nvfp4", trace)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    for name in ("synchronize", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda device: None)
    for name in ("memory_allocated", "memory_reserved", "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, name, lambda device: 100)
    args = ["--checkpoint", str(checkpoint), "--output", str(output), "--size", "2048", "--pairs", "2"]
    benchmark.main(args)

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
