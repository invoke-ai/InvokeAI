"""Offline benchmark selection, native smoke checks and bias controls."""

import importlib.util
import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend import quantization
from scripts import benchmark_nvfp4 as bench

_TILE = (16, 64, 64, 4, 2)


@pytest.fixture
def admitted_cuda(monkeypatch):
    fingerprint = bench.tuning._GB10_STACK
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bench.TorchDevice, "normalize", lambda _: torch.device("cpu"))
    monkeypatch.setattr(bench.matmul, "set_nvfp4_compute_enabled", lambda _: None)
    monkeypatch.setattr(bench.matmul, "_qualified_context", lambda *_: object())
    monkeypatch.setattr(bench.tuning, "stack_fingerprint", lambda _: fingerprint)


@pytest.fixture
def benchmark_cli(monkeypatch, admitted_cuda):
    seen = []

    def case_record(stage, _fingerprint, args, rng, _device, previous, *, bias_rng):
        assert rng.initial_seed() == args.seed
        if args.bias_control:
            assert bias_rng.initial_seed() == args.seed + 1_000_003
        seen.append(previous)
        return {"stage": stage, "stages": [{"timings": {"qualified": False, "median_ratio": 1.1}}]}

    monkeypatch.setattr(bench, "_case_record", case_record)
    return seen


@pytest.mark.parametrize(
    ("option", "legacy_report"),
    [("--model-presets", False), ("--model-presets", True), ("--shared-presets", False)],
)
def test_preset_cases_exclude_smoke_and_recheck_saved_labels(
    monkeypatch, tmp_path, benchmark_cli, option, legacy_report
):
    candidate = tmp_path / "candidate.json"
    monkeypatch.setattr(sys, "argv", ["benchmark_nvfp4", option, "--bias-control", "--output", str(candidate)])
    bench.main()
    first = json.loads(candidate.read_text(encoding="utf-8"))
    if option == "--model-presets":
        assert len(first["cases"]) == 49
        assert set(first["cases"]) == set(bench._cases()) - {"smoke", "smoke-group", "smoke-cross"}
        qwen = {
            "qwen3-8b-prefill512-ff-in": [512, 12288, 4096, 512, False, False],
            "qwen-image-4096-attention": [4096, 3072, 3072, 2144, True, True],
            "qwen-image-4096-ff-in": [4096, 12288, 3072, 3856, True, True],
        }
        assert list(first["cases"])[-3:] == list(qwen)
        assert {label: first["cases"][label]["stage"] for label in qwen} == {
            label: ["single", [shape], []] for label, shape in qwen.items()
        }
    else:
        # Expected geometries from the protected model dispatches, with the actual shared projection arities.
        z_image = (
            ("1024-joint-text512", 4608, 2960, 4128),
            ("2048-joint-text512", 16896, 2960, 4128),
            ("1024-image-refiner", 4096, 2960, 4096),
            ("2048-image-refiner", 16384, 2960, 4128),
            ("context-refiner-text512", 512, 512, 512),
        )
        expected = {}
        for suffix, rows, qkv_chunk, ff_chunk in z_image:
            expected[f"z-image-{suffix}-qkv"] = [[rows, 3840, 3840, qkv_chunk, False, False]] * 3
            expected[f"z-image-{suffix}-w1-w3"] = [[rows, 10240, 3840, ff_chunk, False, False]] * 2
        expected["krea2-1024-joint-text512-kv"] = [[4608, 1536, 6144, 1584, False, False]] * 2
        expected["krea2-1024-joint-text512-gate-up"] = [[4608, 16384, 6144, 2560, False, False]] * 2
        assert {label: case["stage"] for label, case in first["cases"].items()} == {
            label: ["group", shapes, []] for label, shapes in expected.items()
        }
    assert benchmark_cli == [None] * len(first["cases"])
    assert first["bias_control"]["seed"] == 1_000_003

    if legacy_report:
        first["cases"] = dict(list(first["cases"].items())[:46])
        candidate.write_text(json.dumps(first), encoding="utf-8")

    second_path = tmp_path / "recheck.json"
    benchmark_cli.clear()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "benchmark_nvfp4",
            "--recheck",
            str(candidate),
            "--bias-control",
            "--seed",
            "10728",
            "--output",
            str(second_path),
        ],
    )
    bench.main()
    second = json.loads(second_path.read_text(encoding="utf-8"))
    assert benchmark_cli == list(first["cases"].values())
    assert second["cases"] == first["cases"]


def test_trace_replay_preserves_stage_and_projection_order_on_recheck(monkeypatch, tmp_path, benchmark_cli):
    trace = tmp_path / "trace.json"
    biased = bench.ProjectionShape(19, 256, 128, 19, True, False)
    unbiased = biased._replace(bias=False)
    single = biased._replace(calibrated=True)
    query = bench.ProjectionShape(7, 128, 64, 7, False, False)
    stages = {
        "trace-003": ("single", (single,), ()),
        "trace-002": ("group", (unbiased, biased), ()),
        "trace-001": ("cross", (query, biased, unbiased), (2, 0, 1)),
    }
    bench.write_trace_shapes(trace, stages)
    candidate = tmp_path / "candidate.json"
    replay = ["benchmark_nvfp4", "--trace-shapes", str(trace)]
    monkeypatch.setattr(sys, "argv", replay + ["--output", str(candidate)])
    bench.main()
    first = json.loads(candidate.read_text(encoding="utf-8"))["cases"]
    assert list(first) == list(stages)
    assert [v["stage"] for v in first.values()] == json.loads(json.dumps(list(stages.values())))

    benchmark_cli.clear()
    recheck = tmp_path / "recheck.json"
    monkeypatch.setattr(
        sys, "argv", replay + ["--recheck", str(candidate), "--seed", "10728", "--output", str(recheck)]
    )
    bench.main()
    assert benchmark_cli == list(first.values())
    assert json.loads(recheck.read_text(encoding="utf-8"))["cases"] == first


@pytest.fixture
def completed_reference(monkeypatch, admitted_cuda):
    monkeypatch.setattr(bench, "_fixture", lambda *_: None)
    monkeypatch.setattr(bench, "_first_fixture_sweep", lambda *_: ((), 0.001))
    monkeypatch.setattr(bench, "_verify_warm_route", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(bench, "_prepack", lambda stage, _: {shape: [] for shape in stage[1]})
    monkeypatch.setattr(bench, "_preparation_timings", lambda *_: {})
    monkeypatch.setattr(bench, "_tiles", lambda _: (_TILE,))


def test_no_fully_timed_stage_saves_preflight_diagnostics_before_exiting(monkeypatch, capsys, completed_reference):
    monkeypatch.setattr(
        bench,
        "_rank_tiles",
        lambda *_: [{"tile": _TILE, "byte_parity": True, "prepacked_multiply": {"candidate": [{"us": 1}]}}],
    )
    monkeypatch.setattr(
        bench, "_stage_record", lambda *_: {"tiles": (_TILE,), "rejected": "full projection stage differs"}
    )
    monkeypatch.setattr(sys, "argv", ["benchmark_nvfp4"])
    with pytest.raises(SystemExit) as stopped:
        bench.main()
    assert stopped.value.code == 1
    out = capsys.readouterr()
    record = json.loads(out.out)["cases"]["smoke"]
    assert record["rejected"] == "no guarded stage passed full projection preflight and timing"
    assert record["stages"][0]["rejected"] == "full projection stage differs"
    assert record["prepacked"][0]["results"][0]["byte_parity"] is True
    assert '"timed_plans": 0' in out.err
    assert "No guarded projection stages were timed" in out.err


def test_mixed_suite_times_slow_candidate_and_reports_unsupported_recheck(
    monkeypatch, capsys, tmp_path, completed_reference
):
    def rank(_packed, args, _device, choices):
        assert args.host_control
        if args.seed == 0:
            return [
                {"tile": tile, "byte_parity": True, "prepacked_multiply": {"candidate": [{"us": 1}]}}
                for tile in choices
            ]
        return [{"tile": tile, "rejected": "specialization unavailable"} for tile in choices]

    def time_stage(stage, *_):
        if stage[0] == "group":
            return {"tiles": (_TILE,) * 3, "rejected": "shared projection declined"}
        return {"tiles": (_TILE,), "timings": {"qualified": False, "median_ratio": 1.1}}

    def bias_control(_packed, choices, rng, results):
        assert choices == (_TILE,)
        results[(32, 128, 64)] = {"seed": rng.initial_seed()}

    monkeypatch.setattr(bench, "_rank_tiles", rank)
    monkeypatch.setattr(bench, "_stage_record", time_stage)
    monkeypatch.setattr(bench, "_bias_control", bias_control)
    first = tmp_path / "first.json"
    common = [
        "benchmark_nvfp4",
        "--single",
        "19",
        "128",
        "64",
        "--case",
        "smoke-group",
        "--bias-control",
        "--host-control",
    ]
    monkeypatch.setattr(sys, "argv", common + ["--output", str(first)])
    bench.main()
    first_cases = json.loads(first.read_text(encoding="utf-8"))["cases"]
    assert first_cases["custom-single"]["stages"][0]["timings"]["qualified"] is False
    assert "selected" not in first_cases["custom-single"]
    assert first_cases["smoke-group"]["stages"][0]["rejected"] == "shared projection declined"
    assert '"case": "custom-single", "timed_plans": 1' in capsys.readouterr().err

    second = tmp_path / "second.json"
    monkeypatch.setattr(sys, "argv", common + ["--recheck", str(first), "--seed", "1", "--output", str(second)])
    with pytest.raises(SystemExit) as stopped:
        bench.main()
    assert stopped.value.code == 1
    cases = json.loads(second.read_text(encoding="utf-8"))["cases"]
    assert cases["custom-single"]["rejected"] == "no complete guarded stage passed prepacked preflight"
    assert cases["custom-single"]["prepacked"][0]["results"][0]["rejected"] == "specialization unavailable"
    assert cases["custom-single"]["bias_control"] == [{"seed": 1_000_004}]
    assert cases["smoke-group"]["rejected"] == "previous report contains no timed guarded stage to recheck"
    assert "No guarded projection stages were timed" in capsys.readouterr().err


def test_cli_requires_cuda_before_creating_a_report(monkeypatch, capsys, tmp_path):
    output = tmp_path / "benchmark.json"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(sys, "argv", ["benchmark_nvfp4", "--output", str(output)])
    with pytest.raises(SystemExit) as stopped:
        bench.main()
    assert stopped.value.code == 2
    assert "qualification requires a supported CUDA device" in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b" " * (256 * 1024 + 1), "exceeds 262144 bytes"),
        (b"[]", "expected 1 to 512 trace stages"),
        (
            b'[{"label":"trace-001","kind":"single","projections":[[19,128,64,16,false,false]],"order":[]}]',
            "chunk rows do not match",
        ),
        (
            b'[{"label":"trace-001","kind":"group","projections":[[19,128,64,19,false,false],'
            b'[19,256,64,19,false,false]],"order":[]}]',
            "shared projections must have the same",
        ),
        (
            b'[{"label":"trace-001","kind":"single","projections":[[19,128,64,19,1,false]],"order":[]}]',
            "flags must be booleans",
        ),
        (
            b'[{"label":"trace-001","kind":"single","projections":[[65536,16384,6144,2560,false,false]],"order":[]}]',
            "size limit",
        ),
    ],
    ids=(
        "trace-byte-limit",
        "empty-trace",
        "wrong-chunk",
        "mixed-group-shapes",
        "nonboolean-bias",
        "fixture-size-limit",
    ),
)
def test_trace_rejects_invalid_or_unbounded_metadata_before_cuda(monkeypatch, tmp_path, capsys, payload, message):
    trace = tmp_path / "trace.json"
    trace.write_bytes(payload)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("invalid metadata reached CUDA"))
    monkeypatch.setattr(sys, "argv", ["benchmark_nvfp4", "--trace-shapes", str(trace)])
    with pytest.raises(SystemExit) as stopped:
        bench.main()
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


class _Unsupported(RuntimeError):
    pass


def _patch_triton(monkeypatch, run):
    monkeypatch.setitem(
        sys.modules,
        "invokeai.backend.quantization.nvfp4_triton_matmul",
        SimpleNamespace(UnsupportedTritonNVFP4Error=_Unsupported, triton_matmul=run),
    )


def test_group_preflight_checks_shared_packed_bytes_and_reuses_them_for_each_multiply(monkeypatch):
    first = bench.ProjectionShape(19, 128, 64, 16, False, False)
    second = first._replace(bias=True)
    stage = ("group", (first, second), ())
    fixture = bench._fixture(stage, torch.device("cpu"), torch.Generator().manual_seed(9))
    scale = torch.tensor(0.01)
    checks = []
    packs = []
    multiplies = []

    def guard(_minimum, _maximum, factors):
        checks.append(factors)
        return scale, torch.zeros((), dtype=torch.int32)

    def pack(x, _g, *, source_checked):
        assert source_checked
        packs.append(len(x))
        return x.abs().to(torch.uint8), x[:, :1].abs().to(torch.uint8), scale

    corrupt_pack = False

    def guarded_pack(x, _g, _status):
        activation = x.abs().to(torch.uint8)
        if corrupt_pack:
            activation[0, 0] ^= 1
        return activation, x[:, :1].abs().to(torch.uint8)

    def multiply(packed, grid, g, weight, _weight_scale, factor, _bias, dtype):
        multiplies.append((packed, grid, g, weight))
        return factor.to(dtype).expand(len(packed), weight.shape[0])

    kernels = SimpleNamespace(
        group_global_scale_and_check_device=guard,
        group_global_scale_and_check=lambda *args: (guard(*args)[0], 0),
        fused_activation=pack,
        guarded_pack_activation=guarded_pack,
    )
    monkeypatch.setattr(quantization, "nvfp4_matmul_kernels", kernels, raising=False)
    monkeypatch.setattr(bench.matmul, "_scaled_mm", multiply)
    packed = bench._prepack(stage, (fixture,))
    assert packs == [16, 3]
    assert len(checks) == 2
    for factors in checks:
        assert len(factors) == 2
        assert all(factor is module.weight_scale_2 for factor, module in zip(factors, fixture.modules, strict=True))
    assert len(multiplies) == 4
    for i, (left, right) in enumerate(zip(packed[first], packed[second], strict=True)):
        assert left.rows == right.rows == packs[i]
        assert left.activation is right.activation
        assert all(t is used for t, used in zip(left.activation, multiplies[i * 2][:3], strict=True))
        assert all(t is used for t, used in zip(right.activation, multiplies[i * 2 + 1][:3], strict=True))
        assert multiplies[i * 2][3] is fixture.modules[0].weight
        assert multiplies[i * 2 + 1][3] is fixture.modules[1].weight

    corrupt_pack = True
    with pytest.raises(bench._Rejected, match="pack bytes differ"):
        bench._prepack(stage, (fixture,))


@pytest.mark.slow
def test_smoke_presets_time_native_candidates_with_unmeasured_bias_rounding(monkeypatch, tmp_path):
    if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
        pytest.skip("requires the qualified CUDA and Triton stack")
    monkeypatch.setattr(bench.matmul, "_nvfp4_compute_override", True)
    monkeypatch.setattr(bench.tuning, "_N1X_BIAS_ROUNDING", {})
    device = bench.TorchDevice.normalize(torch.device("cuda"))
    probe = torch.empty((1, 64), dtype=torch.bfloat16, device=device)
    context = bench.matmul._qualified_context(probe, 64)
    if context is None or bench.tuning.stack_fingerprint(context) is None:
        pytest.skip("requires a qualified NVFP4 runtime")
    if bench.matmul._select_fused_kernels(probe, None) is None:
        pytest.skip("requires the qualified fused NVFP4 packer")

    labels = ("smoke", "smoke-group", "smoke-cross")
    output = tmp_path / "smoke.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["benchmark_nvfp4", "--fixtures", "2", "--iterations", "1", "--top", "1", "--output", str(output)]
        + [arg for label in labels for arg in ("--case", label)],
    )
    bench.main()
    cases = json.loads(output.read_text(encoding="utf-8"))["cases"]
    for label in labels:
        case = cases[label]
        assert case["prepacked"] and all(
            any(row.get("native_ptx") and row.get("byte_parity") for row in projection["results"])
            for projection in case["prepacked"]
        ), case
        assert case["packing_byte_parity"], case
        measured = [row for row in case["stages"] if row.get("timings")]
        assert measured, case
        for row in measured:
            counts = row["warm_counts_per_fixture_sweep"]
            reference, candidate = counts["reference"], counts["candidate"]
            projections, groups = {"smoke": (1, 1), "smoke-group": (3, 1), "smoke-cross": (3, 2)}[label]
            assert reference["_scaled_mm"] == candidate["triton_matmul"] == 2 * projections
            assert reference["fused_activation"] == candidate["guarded_pack_activation"] == 2 * groups
            assert reference["scale_guard_launches"] == candidate["scale_guard_launches"] == 2 * groups
            assert reference["status_reads"] == 2 * groups and candidate["status_reads"] == 2


def _packed_samples():
    weight = (torch.zeros(2, 32, dtype=torch.uint8), torch.empty(0), torch.ones(()), torch.zeros(2))
    return [
        bench._Packed(
            (torch.zeros(padded, 32, dtype=torch.uint8), torch.empty(0), torch.ones(())),
            weight,
            (),
            torch.zeros((), dtype=torch.int32),
            rows,
            torch.empty((rows, 2), dtype=torch.bfloat16),
        )
        for rows, padded in ((29, 32), (5, 16))
    ]


def test_bias_control_compares_real_bits_and_shares_a_rounding_bias_across_tails(monkeypatch):
    unsupported_tile = (32, 64, 128, 4, 2)
    original_gate = bench.tuning.separate_bias_rounding
    biases = []
    unbiased_calls = []

    def reference(packed, _grid, _g, weight, _weight_grid, _factor, bias, _dtype):
        biases.append(bias)
        return torch.zeros((packed.shape[0], weight.shape[0]), dtype=torch.bfloat16)

    def triton(packed, _grid, _g, weight, _weight_grid, _factor, bias, _status, *, rows, tile):
        assert bias is biases[-1]
        if bias is None:
            assert bench.tuning.separate_bias_rounding is original_gate
            unbiased_calls.append((packed, weight, tile))
            return torch.ones((rows, weight.shape[0]), dtype=torch.bfloat16)
        separate = bench.tuning.separate_bias_rounding(packed.shape[0], weight.shape[0], packed.shape[1] * 2)
        if tile == unsupported_tile or rows == 5 and separate:
            raise _Unsupported("test specialization unavailable")
        output = torch.zeros((rows, len(bias)), dtype=torch.bfloat16)
        if not separate:
            output[0, 0] = -0.0
        return output

    monkeypatch.setattr(bench.matmul, "_scaled_mm", reference)
    _patch_triton(monkeypatch, triton)
    observed = {}
    samples = _packed_samples()
    bench._bias_control(samples, (unsupported_tile, _TILE), torch.Generator().manual_seed(121), observed)
    assert bench.tuning.separate_bias_rounding is original_gate
    assert biases[0] is biases[2] and biases[1] is biases[3] is None
    for (packed, weight, tile), sample in zip(unbiased_calls, samples, strict=True):
        assert packed is sample.activation[0] and weight is sample.weight[0] and tile == _TILE
    expected = torch.randn(2, generator=torch.Generator().manual_seed(121)).mul_(math.sqrt(64)).to(torch.bfloat16)
    assert torch.equal(biases[0], expected)
    full, tail = observed[(32, 2, 64)], observed[(16, 2, 64)]
    assert full["logical_rows"] == [29] and tail["logical_rows"] == [5]
    assert full["tiles"] == tail["tiles"] == [_TILE]
    assert full["comparisons"] == {
        "fused": {"chunks": 1, "elements": 58, "mismatched_chunks": 1, "mismatched_elements": 1},
        "separate": {"chunks": 1, "elements": 58, "mismatched_chunks": 0, "mismatched_elements": 0},
        "no_bias": {"chunks": 1, "elements": 58, "mismatched_chunks": 1, "mismatched_elements": 58},
    }
    assert tail["comparisons"] == {
        "fused": {"chunks": 1, "elements": 10, "mismatched_chunks": 1, "mismatched_elements": 1},
        "no_bias": {"chunks": 1, "elements": 10, "mismatched_chunks": 1, "mismatched_elements": 10},
    }
    assert tail["unsupported"] == {"separate": {"test specialization unavailable": 1}}


def test_bias_control_reports_no_bias_when_both_biased_methods_are_unsupported(monkeypatch):
    monkeypatch.setattr(bench.matmul, "_scaled_mm", lambda *_: torch.zeros((32, 2), dtype=torch.bfloat16))

    def triton(*operands, rows, tile):
        if operands[-2] is not None:
            raise _Unsupported("biased specialization unavailable")
        return torch.zeros((rows, 2), dtype=torch.bfloat16)

    _patch_triton(monkeypatch, triton)
    observed = {}
    bench._bias_control(_packed_samples()[:1], (_TILE,), torch.Generator(), observed)
    full = observed[(32, 2, 64)]
    assert full["comparisons"] == {
        "no_bias": {"chunks": 1, "elements": 58, "mismatched_chunks": 0, "mismatched_elements": 0},
    }
    assert full["unsupported"] == {
        "fused": {"biased specialization unavailable": 1},
        "separate": {"biased specialization unavailable": 1},
    }


def test_bias_control_never_hides_fatal_launch_errors(monkeypatch):
    original_gate = bench.tuning.separate_bias_rounding
    monkeypatch.setattr(bench.matmul, "_scaled_mm", lambda *_: torch.zeros((32, 2), dtype=torch.bfloat16))

    def triton(*_args, **_kwargs):
        raise torch.OutOfMemoryError("probe OOM")

    _patch_triton(monkeypatch, triton)
    with pytest.raises(torch.OutOfMemoryError, match="probe OOM"):
        bench._bias_control(_packed_samples(), (_TILE,), torch.Generator(), {})
    assert bench.tuning.separate_bias_rounding is original_gate
