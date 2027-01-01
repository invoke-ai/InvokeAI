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
_ALTERNATE_TILE = (16, 64, 128, 4, 2)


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

    def case_record(stage, _fingerprint, args, rng, _device, previous, *, bias_rng, targets):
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
        "trace-002": ("group", (unbiased._replace(calibrated=True), single), ()),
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


def test_custom_calibrated_group_preserves_each_projection_flag(capsys, benchmark_cli):
    bench.main(["--group", "19", "128", "64", "2", "--no-bias", "--calibrated"])
    record = json.loads(capsys.readouterr().out)["cases"]["custom-group"]
    assert record["stage"] == ["group", [[19, 128, 64, 19, False, True]] * 2, []]


@pytest.mark.parametrize(
    "failure",
    [None, "reference", "prepacked", "stage", "recheck-stage"],
    ids=["complete", "reference", "prepacked", "stage", "recheck-stage"],
)
def test_rtx50_sweep_reports_every_ordered_plan_for_both_seeds(monkeypatch, tmp_path, capsys, admitted_cuda, failure):
    first_label = "ltx-9-video-text-cross"
    alternate_label = "ltx-9-video-text-cross-perturbed"
    first_shape = bench._cases()[first_label]
    alternate_shape = bench._cases()[alternate_label]
    primary = ((64, 128, 128, 4, 3),) * 3
    alternate = ((64, 128, 128, 4, 2), *primary[1:])
    calls = []
    bias_calls = []

    def prepack(stage, _fixtures):
        if stage == first_shape and failure == "reference":
            raise bench._Rejected("protected reference rejected")
        return {shape: [] for shape in stage[1]}

    def rank(_packed, args, _device, choices):
        return [
            {"tile": tile, "rejected": "native specialization unavailable"}
            if args.seed == 0 and tile == alternate[0] and failure == "prepacked"
            else {"tile": tile, "byte_parity": True, "prepacked_multiply": {"candidate": [{"us": i + 1}]}}
            for i, tile in enumerate(choices)
        ]

    def time_stage(stage, fixtures, plan, _reference, _counts, _stack, args, _device):
        assert len(fixtures) == 3 and args.iterations == 4
        calls.append((args.seed, stage, plan))
        if (
            stage == alternate_shape
            and plan == alternate
            and (args.seed, failure)
            in (
                (0, "stage"),
                (10728, "recheck-stage"),
            )
        ):
            return {"tiles": plan, "rejected": "guarded route failed"}
        return {"tiles": plan, "timings": {"qualified": False, "median_ratio": 1.1}}

    def bias_control(_packed, choices, rng, _totals):
        assert choices
        bias_calls.append(rng.initial_seed())

    monkeypatch.setattr(bench, "_fixture", lambda *_: None)
    monkeypatch.setattr(bench, "_first_fixture_sweep", lambda *_: ((), 0.001))
    monkeypatch.setattr(bench, "_verify_warm_route", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(bench, "_prepack", prepack)
    monkeypatch.setattr(bench, "_preparation_timings", lambda *_: {})
    monkeypatch.setattr(bench, "_rank_tiles", rank)
    monkeypatch.setattr(bench, "_stage_record", time_stage)
    monkeypatch.setattr(bench, "_bias_control", bias_control)
    monkeypatch.setattr(bench, "_tile_plans", lambda *_: pytest.fail("preset generated tile combinations"))
    output = tmp_path / "first.json"
    command = [
        "--rtx50-targets",
        "--bias-control",
        "--fixtures",
        "3",
        "--iterations",
        "4",
        "--seed",
        "0",
        "--recheck-seed",
        "10728",
        "--output",
        str(output),
    ]
    if failure:
        with pytest.raises(SystemExit) as stopped:
            bench.main(command)
        assert stopped.value.code == 1
        assert "incomplete" in capsys.readouterr().err
    else:
        bench.main(command)
        assert [seed for seed, _, _ in calls] == [0] * 29 + [10728] * 29
        assert [(stage, plan) for seed, stage, plan in calls if seed == 0] == [
            (stage, plan) for seed, stage, plan in calls if seed == 10728
        ]
    first = json.loads(output.read_text(encoding="utf-8"))
    second = json.loads((tmp_path / "first-rechecked.json").read_text(encoding="utf-8"))
    assert (first["seed"], second["seed"], second["recheck_seed"]) == (0, 10728, 0)
    assert set(bias_calls) == {1_000_003, 1_010_731}

    def plans(report):
        cases = report["cases"]
        assert len(cases) == 15
        assert sum(len(case["stages"]) for case in cases.values()) == 29
        assert all("selected" not in case for case in cases.values())
        return {label: [row["tiles"] for row in case["stages"]] for label, case in cases.items()}

    assert plans(first) == plans(second)
    assert plans(first)[first_label] == json.loads(json.dumps([primary]))
    assert plans(first)[alternate_label] == json.loads(json.dumps([primary, alternate]))
    assert len([stage for seed, stage, _ in calls if seed == 10728]) == (28 if failure == "reference" else 29)
    first_rows = [row for case in first["cases"].values() for row in case["stages"]]
    second_rows = [row for case in second["cases"].values() for row in case["stages"]]
    assert any(row.get("rejected") for row in first_rows) == (failure in {"reference", "prepacked", "stage"})
    assert any(row.get("rejected") for row in second_rows) == (failure in {"reference", "recheck-stage"})
    if failure == "recheck-stage":
        assert sum("timings" in row for row in first_rows) == 29
        assert sum("timings" in row for row in second_rows) == 28
        assert [row for row in second_rows if row.get("rejected")] == [
            {"tiles": json.loads(json.dumps(alternate)), "rejected": "guarded route failed"}
        ]


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ([], "requires --recheck-seed"),
        (["--recheck", "old.json"], "requires --recheck-seed"),
        (["--recheck-seed", "1"], "requires --output"),
        (["--recheck-seed", "1", "--case", "smoke"], "other case selectors"),
        (["--recheck-seed", "1", "--trace-shapes", "old.json"], "other case selectors"),
        (["--recheck-seed", "1", "--top", "2"], "with --top"),
    ],
    ids=["one-pass", "manual", "no-output", "case", "trace", "top"],
)
def test_rtx50_sweep_rejects_incompatible_options_before_cuda(monkeypatch, capsys, options, message):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("invalid options reached CUDA"))
    with pytest.raises(SystemExit) as stopped:
        bench.main(["--rtx50-targets", *options])
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


@pytest.fixture
def completed_reference(monkeypatch, admitted_cuda):
    monkeypatch.setattr(bench, "_fixture", lambda *_: None)
    monkeypatch.setattr(bench, "_first_fixture_sweep", lambda *_: ((), 0.001))
    monkeypatch.setattr(bench, "_verify_warm_route", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(bench, "_prepack", lambda stage, _: {shape: [] for shape in stage[1]})
    monkeypatch.setattr(bench, "_preparation_timings", lambda *_: {})
    monkeypatch.setattr(bench, "_tiles", lambda _: (_TILE,))


def test_one_command_rechecks_same_cases_and_fresh_inputs_as_manual_cli(
    monkeypatch, capsys, tmp_path, completed_reference
):
    model = ("single", (bench._shape(19, 128, 64),), ())
    shared = ("group", (bench._shape(20, 128, 64, bias=False),) * 2, ())
    smoke = ("single", (bench._shape(21, 128, 64, bias=False),), ())
    traced = ("single", (bench._shape(22, 128, 64, bias=False),), ())
    monkeypatch.setattr(bench, "_cases", lambda: {"ltx-small": model, "smoke": smoke})
    monkeypatch.setattr(bench, "_shared_cases", lambda: {"z-image-small-qkv": shared})
    trace = tmp_path / "trace.json"
    bench.write_trace_shapes(trace, {"trace-002": traced})
    received = []

    def fixture(stage, _device, generator):
        received.append((stage, generator.initial_seed(), torch.rand(1, generator=generator).item()))

    def rank(_packed, _args, _device, choices):
        return [
            {"tile": tile, "byte_parity": True, "prepacked_multiply": {"candidate": [{"us": i + 1}]}}
            for i, tile in enumerate(choices)
        ]

    def stage_record(stage, _fixtures, plan, _reference, _counts, _fingerprint, args, _device):
        if stage == smoke:
            return {"tiles": plan, "rejected": "full projection stage differs"}
        if args.seed == 0:
            ratio = 1.1 if stage == traced else 0.8 if plan[0] == _TILE else 0.9
        else:
            ratio = 0.85 if plan[0] == _ALTERNATE_TILE else 0.9 if stage == model else 1.1
        return {"tiles": plan, "timings": {"qualified": ratio < 0.98, "median_ratio": ratio}}

    def bias_control(_packed, _choices, generator, totals):
        totals[(32, 128, 64)] = {"value": torch.rand(1, generator=generator).item()}

    monkeypatch.setattr(bench, "_fixture", fixture)
    monkeypatch.setattr(bench, "_tiles", lambda _: (_TILE, _ALTERNATE_TILE))
    monkeypatch.setattr(bench, "_rank_tiles", rank)
    monkeypatch.setattr(bench, "_stage_record", stage_record)
    monkeypatch.setattr(bench, "_bias_control", bias_control)
    first = tmp_path / "first.json"
    second = tmp_path / "first-rechecked.json"
    common = [
        "--model-presets",
        "--shared-presets",
        "--case=smoke",
        f"--trace-shapes={trace}",
        "--fixtures=2",
        "--iterations=1",
        "--top=2",
        "--bias-control",
    ]
    bench.main([*common, f"--output={first}", "--recheck-seed=10728"])
    summary = [json.loads(line) for line in capsys.readouterr().err.splitlines() if line.startswith("{")]
    assert [(row["case"], row["first_timed_plans"], row["recheck_timed_plans"]) for row in summary] == [
        ("ltx-small", 2, 2),
        ("z-image-small-qkv", 2, 2),
        ("smoke", 0, 0),
        ("trace-002", 2, 2),
    ]
    assert summary[0]["rechecked_profile"] == [list(_TILE)]
    assert summary[1]["unqualified"] == "first-pass selection was not confirmed on the second seed"
    assert "rechecked_profile" not in summary[1]
    assert "rejected" in summary[2]
    assert summary[3]["unqualified"] == "no first-pass selection"
    assert "rechecked_profile" not in summary[3]
    assert not list(tmp_path.glob("*.partial.jsonl"))
    sweep_inputs = received.copy()
    assert [seed for _, seed, _ in sweep_inputs] == [0] * 8 + [10728] * 8
    assert [sample for _, _, sample in sweep_inputs[:8]] != [sample for _, _, sample in sweep_inputs[8:]]
    second_cases = json.loads(second.read_text(encoding="utf-8"))["cases"]
    assert second_cases["ltx-small"]["selected"] == [list(_ALTERNATE_TILE)]
    assert second_cases["z-image-small-qkv"]["selected"] == [list(_ALTERNATE_TILE)] * 2

    received.clear()
    manual_first = tmp_path / "manual-first.json"
    manual_second = tmp_path / "manual-second.json"
    bench.main([*common, f"--output={manual_first}"])
    bench.main([*common, f"--recheck={manual_first}", "--seed=10728", f"--output={manual_second}"])
    assert received == sweep_inputs
    assert first.read_bytes() == manual_first.read_bytes()
    assert second.read_bytes() == manual_second.read_bytes()


@pytest.mark.parametrize("interrupted_seed", [0, 10728], ids=["screening", "recheck"])
def test_sweep_retains_progress_and_completed_first_pass_on_interruption(
    monkeypatch, tmp_path, admitted_cuda, interrupted_seed
):
    first = tmp_path / "first.json"
    second = tmp_path / "first-rechecked.json"
    progress = tmp_path / ("first.partial.jsonl" if interrupted_seed == 0 else "first-rechecked.partial.jsonl")

    def case_record(stage, _fingerprint, args, _rng, _device, _previous, *, bias_rng, targets):
        if args.seed == interrupted_seed and stage[0] == "group":
            assert not second.exists()
            header, finished = (json.loads(line) for line in progress.read_text(encoding="utf-8").splitlines())
            assert header["seed"] == interrupted_seed
            assert finished["case"] == "smoke"
            assert finished["record"]["stages"][0]["timings"]["qualified"] is False
            raise KeyboardInterrupt
        return {"stage": stage, "stages": [{"timings": {"qualified": False}}]}

    monkeypatch.setattr(bench, "_case_record", case_record)
    with pytest.raises(KeyboardInterrupt):
        bench.main(["--case=smoke", "--case=smoke-group", f"--output={first}", "--recheck-seed=10728"])
    assert not second.exists()
    assert progress.exists()
    if interrupted_seed == 0:
        assert not first.exists()
    else:
        assert list(json.loads(first.read_text(encoding="utf-8"))["cases"]) == ["smoke", "smoke-group"]
        assert not (tmp_path / "first.partial.jsonl").exists()


def test_sweep_zero_timed_recheck_writes_diagnostics_before_failing(monkeypatch, capsys, tmp_path, completed_reference):
    def rank(_packed, args, _device, choices):
        if args.seed == 0:
            return [{"tile": _TILE, "byte_parity": True, "prepacked_multiply": {"candidate": [{"us": 1}]}}]
        assert choices == (_TILE,)
        return [{"tile": _TILE, "rejected": "specialization unavailable"}]

    monkeypatch.setattr(bench, "_rank_tiles", rank)
    monkeypatch.setattr(
        bench, "_stage_record", lambda *_: {"tiles": (_TILE,), "timings": {"qualified": True, "median_ratio": 0.9}}
    )
    first = tmp_path / "first.json"
    with pytest.raises(SystemExit) as stopped:
        bench.main([f"--output={first}", "--recheck-seed=1"])
    assert stopped.value.code == 1
    assert json.loads(first.read_text(encoding="utf-8"))["cases"]["smoke"]["selected"] == [list(_TILE)]
    second = json.loads((tmp_path / "first-rechecked.json").read_text(encoding="utf-8"))["cases"]["smoke"]
    assert second["prepacked"][0]["results"][0]["rejected"] == "specialization unavailable"
    assert "rechecked_profile" not in second
    stderr = capsys.readouterr().err
    assert '"first_timed_plans": 1, "recheck_timed_plans": 0' in stderr
    assert "A sweep pass timed no guarded projection stages" in stderr
    assert not list(tmp_path.glob("*.partial.jsonl"))


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (["--recheck-seed", "-1"], "unsigned 64-bit"),
        (["--recheck-seed", str(2**64)], "unsigned 64-bit"),
        (["--recheck-seed", "0"], "different seed"),
        (["--recheck-seed", "1", "--recheck", "previous.json"], "not allowed with argument"),
        (["--recheck-seed", "1"], "requires --output"),
    ],
    ids=["negative", "overflow", "same-seed", "manual-recheck", "missing-output"],
)
def test_sweep_rejects_invalid_arguments_before_running_passes(monkeypatch, capsys, options, message):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("started a sweep pass"))
    with pytest.raises(SystemExit) as stopped:
        bench.main(options)
    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    "name", ["first.json", "first-rechecked.json", "first.partial.jsonl", "first-rechecked.partial.jsonl"]
)
def test_sweep_preserves_existing_report_progress_and_input_paths(monkeypatch, capsys, tmp_path, name):
    first = tmp_path / "first.json"
    input_path = tmp_path / name
    input_path.write_text("trace input\n", encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("started a sweep pass"))
    with pytest.raises(SystemExit) as stopped:
        bench.main([f"--output={first}", "--recheck-seed=1", f"--trace-shapes={input_path}"])
    assert stopped.value.code == 2
    assert "requires unused report and progress paths" in capsys.readouterr().err
    assert input_path.read_text(encoding="utf-8") == "trace input\n"


def test_sweep_checks_hard_link_support_before_cuda_and_cleans_probe(monkeypatch, capsys, tmp_path):
    first = tmp_path / "first.json"

    def unsupported(source, target):
        assert source.is_file() and source.parent == target.parent
        assert source.parent.parent == tmp_path
        raise OSError("hard links are unavailable on this volume")

    monkeypatch.setattr(bench.os, "link", unsupported)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("started CUDA admission"))
    with pytest.raises(SystemExit) as stopped:
        bench.main([f"--output={first}", "--recheck-seed=1"])
    assert stopped.value.code == 2
    stderr = capsys.readouterr().err
    assert "requires a writable output directory with hard-link support" in stderr
    assert "hard links are unavailable on this volume" in stderr
    assert not list(tmp_path.iterdir())


def test_sweep_never_overwrites_a_report_created_at_publication(monkeypatch, tmp_path, benchmark_cli):
    first = tmp_path / "first.json"
    progress = tmp_path / "first.partial.jsonl"
    link = bench.os.link

    def concurrent_publish(source, target):
        if target == first:
            with target.open("x", encoding="utf-8") as stream:
                stream.write("concurrent report\n")
        return link(source, target)

    monkeypatch.setattr(bench.os, "link", concurrent_publish)
    with pytest.raises(FileExistsError):
        bench.main([f"--output={first}", "--recheck-seed=1"])
    assert first.read_text(encoding="utf-8") == "concurrent report\n"
    assert json.loads(progress.read_text(encoding="utf-8").splitlines()[1])["case"] == "smoke"
    assert set(tmp_path.iterdir()) == {first, progress}


def test_sweep_leaves_replaced_progress_file_alone(monkeypatch, tmp_path, benchmark_cli):
    first = tmp_path / "first.json"
    progress = tmp_path / "first.partial.jsonl"
    displaced = tmp_path / "displaced-progress.jsonl"
    link = bench.os.link

    def replace_progress(source, target):
        if target == first:
            progress.rename(displaced)
            progress.write_text("other file\n", encoding="utf-8")
        return link(source, target)

    monkeypatch.setattr(bench.os, "link", replace_progress)
    bench.main([f"--output={first}", "--recheck-seed=1"])
    assert progress.read_text(encoding="utf-8") == "other file\n"
    assert json.loads(displaced.read_text(encoding="utf-8").splitlines()[1])["case"] == "smoke"
    assert json.loads(first.read_text(encoding="utf-8"))["seed"] == 0
    assert json.loads((tmp_path / "first-rechecked.json").read_text(encoding="utf-8"))["seed"] == 1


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


def test_cli_rejects_existing_report_before_cuda(monkeypatch, capsys, tmp_path):
    output = tmp_path / "report.json"
    output.write_text("existing report\n", encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("started CUDA admission"))

    with pytest.raises(SystemExit) as stopped:
        bench.main([f"--output={output}"])

    assert stopped.value.code == 2
    assert "--output must name a new file" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "existing report\n"


def test_cli_preserves_report_created_during_benchmark(monkeypatch, capsys, tmp_path, admitted_cuda):
    output = tmp_path / "report.json"

    def case_record(*args, **kwargs):
        output.write_text("concurrent report\n", encoding="utf-8")
        return {"stages": [{"timings": True}]}

    monkeypatch.setattr(bench, "_case_record", case_record)

    with pytest.raises(SystemExit) as stopped:
        bench.main([f"--output={output}"])

    assert stopped.value.code == 2
    assert "could not write --output report" in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "concurrent report\n"


@pytest.mark.parametrize("content", [None, "invalid JSON"], ids=["missing", "invalid-json"])
def test_cli_reports_unreadable_recheck_before_cuda(monkeypatch, capsys, tmp_path, content):
    report = tmp_path / "previous.json"
    if content is not None:
        report.write_text(content, encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("started CUDA admission"))

    with pytest.raises(SystemExit) as stopped:
        bench.main([f"--recheck={report}", "--seed=1"])

    assert stopped.value.code == 2
    assert f"could not read --recheck report {report}" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "--recheck report must be a JSON object"),
        ([], "--recheck report must be a JSON object"),
        ({"seed": 0}, "the previous report's cases must be a nonempty JSON object"),
        ({"seed": 0, "cases": []}, "the previous report's cases must be a nonempty JSON object"),
        ({"seed": 0, "cases": {}}, "the previous report's cases must be a nonempty JSON object"),
        ({"seed": 1}, "--recheck requires a different --seed"),
    ],
    ids=["null", "array", "missing-cases", "array-cases", "empty-cases", "same-seed"],
)
def test_cli_rejects_invalid_recheck_structure_before_cuda(monkeypatch, capsys, tmp_path, content, message):
    report = tmp_path / "previous.json"
    report.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("started CUDA admission"))

    with pytest.raises(SystemExit) as stopped:
        bench.main([f"--recheck={report}", "--seed=1"])

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda report: report["cases"].update(smoke={}), "stage smoke does not match the previous report"),
        (lambda report: report["cases"].update(smoke=None), "stage smoke does not match the previous report"),
        (lambda report: report["cases"]["smoke"].update(stage=[]), "stage smoke does not match the previous report"),
        (lambda report: report["cases"]["smoke"].pop("stages"), "stages for smoke must be a JSON array of objects"),
        (lambda report: report["cases"]["smoke"].update(stages={}), "stages for smoke must be a JSON array of objects"),
        (
            lambda report: report["cases"]["smoke"].update(stages=[None]),
            "stages for smoke must be a JSON array of objects",
        ),
        (lambda report: report.pop("stack"), "stack must be a JSON object with the fingerprint fields"),
        (lambda report: report.update(stack=[]), "stack must be a JSON object with the fingerprint fields"),
        (lambda report: report["stack"].pop("gpu"), "stack must be a JSON object with the fingerprint fields"),
    ],
    ids=[
        "empty-case",
        "null-case",
        "different-stage",
        "missing-stages",
        "object-stages",
        "null-stage-row",
        "missing-stack",
        "array-stack",
        "incomplete-stack",
    ],
)
def test_cli_rejects_incomplete_recheck_records_before_cuda(monkeypatch, capsys, tmp_path, change, message):
    report = {
        "seed": 0,
        "stack": bench.tuning._GB10_STACK._asdict(),
        "cases": {"smoke": {"stage": bench._cases()["smoke"], "stages": []}},
    }
    change(report)
    path = tmp_path / "previous.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("started CUDA admission"))

    with pytest.raises(SystemExit) as stopped:
        bench.main([f"--recheck={path}", "--seed=1"])

    assert stopped.value.code == 2
    assert message in capsys.readouterr().err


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
            b'[{"label":"trace-001","kind":"group","projections":[[19,128,64,19,false,true],'
            b'[19,128,64,19,false,false]],"order":[]}]',
            "same calibration mode",
        ),
        (
            b'[{"label":"trace-001","kind":"cross","projections":[[19,128,64,19,false,true],'
            b'[19,128,64,19,false,false],[19,128,64,19,false,false]],"order":[0,1,2]}]',
            "supported for singles and groups",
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
        "mixed-calibration",
        "calibrated-cross",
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


@pytest.mark.parametrize(
    ("candidate", "wins", "qualified"),
    [
        ([90, 91, 92, 93, 94, 110], 5, True),
        ([90, 91, 92, 93, 110, 110], 4, False),
        ([98, 98, 98, 98, 98, 98], 6, False),
    ],
)
def test_stage_needs_both_paired_speedup_and_five_wins(candidate, wins, qualified):
    _, actual_wins, actual_qualified = bench._paired_result([100] * 6, candidate)
    assert (actual_wins, actual_qualified) == (wins, qualified)
    with pytest.raises(ValueError, match="six complete"):
        bench._paired_result([100] * 5, candidate[:5])


def test_pairs_reverse_order_and_use_profiles_only_for_candidate(monkeypatch):
    observed = []
    profile = {"single": {}}
    monkeypatch.setattr(bench.tuning, "_PROFILES", {})

    def measure(fn, fixtures, iterations, device):
        fn()
        return bench._Timing(100.0, 1, 2, 3, 4)

    def reference():
        assert not bench.tuning.has_triton_profiles("single")
        observed.append("reference")

    def candidate():
        assert bench.tuning.has_triton_profiles("single")
        observed.append("candidate")

    monkeypatch.setattr(bench, "_time", measure)
    result = bench._pairs(
        reference, candidate, (None, None), SimpleNamespace(iterations=4), None, candidate_profile=profile
    )
    assert observed == ["reference", "candidate", "candidate", "reference"] * 3
    assert result["calls_per_arm"] == 48
    assert not bench.tuning.has_triton_profiles("single")


def test_first_fixture_sweep_waits_for_existing_and_queued_work(monkeypatch):
    clock = 0
    queued = 100

    def synchronize(device):
        nonlocal clock, queued
        clock += queued
        queued = 0

    def run(fixture):
        nonlocal clock, queued
        clock += 5
        queued += 10
        return (fixture,)

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    monkeypatch.setattr(bench.time, "perf_counter", lambda: clock)
    outputs, seconds = bench._first_fixture_sweep(run, (1, 2), torch.device("cuda"))
    assert outputs == ((1,), (2,))
    assert seconds == 30


@pytest.mark.parametrize("seed", ["-1", str(2**64)])
def test_cli_rejects_seeds_outside_the_unsigned_range(capsys, seed):
    with pytest.raises(SystemExit) as error:
        bench.main(["--list", "--seed", seed])
    assert error.value.code == 2
    assert "--seed must be an unsigned 64-bit integer" in capsys.readouterr().err


def test_recheck_rejects_negative_alias_for_maximum_unsigned_seed(capsys, tmp_path):
    report = tmp_path / "legacy.json"
    report.write_text('{"seed": -1}', encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        bench.main(["--seed", str(2**64 - 1), "--recheck", str(report)])
    assert error.value.code == 2
    assert "previous report's seed must be an unsigned 64-bit integer" in capsys.readouterr().err


def test_joint_image_presets_match_projection_shapes_observed_in_forward():
    cases = bench._cases()
    workloads = [("krea2-1024-joint-text512-attention-kv", 4608, 1536, 6144)]
    for px, rows in ((1024, 4608), (2048, 16896)):
        for label, n, k in (("attention", 3840, 3840), ("ff-in", 10240, 3840), ("ff-out", 3840, 10240)):
            workloads.append((f"z-image-{px}-joint-text512-{label}", rows, n, k))

    for label, rows, n, k in workloads:
        activation = torch.empty((1, rows, k), device="meta", dtype=torch.bfloat16)
        assert cases[label] == ("single", bench.matmul._triton_projection_shapes(activation, n, (False,)), ())


class _Unsupported(RuntimeError):
    pass


def _patch_triton(monkeypatch, run):
    monkeypatch.setitem(
        sys.modules,
        "invokeai.backend.quantization.nvfp4_triton_matmul",
        SimpleNamespace(UnsupportedTritonNVFP4Error=_Unsupported, triton_matmul=run),
    )


@pytest.mark.parametrize("calibrated", [False, True], ids=["dynamic", "calibrated"])
def test_group_preflight_checks_shared_packed_bytes_and_reuses_them_for_each_multiply(monkeypatch, calibrated):
    first = bench.ProjectionShape(19, 128, 64, 16, False, calibrated)
    second = first._replace(bias=True)
    stage = ("group", (first, second), ())
    fixture = bench._fixture(stage, torch.device("cpu"), torch.Generator().manual_seed(9))
    scale = torch.tensor(0.01)
    checks = []
    singles = []
    packs = []
    multiplies = []

    def guard(_minimum, _maximum, factors, *, input_scales=None):
        checks.append((factors, input_scales))
        if input_scales is None:
            return scale, torch.zeros((), dtype=torch.int32)
        return input_scales[0], torch.tensor(0 if torch.equal(*input_scales) else 16, dtype=torch.int32)

    def single(_minimum, _maximum, factor, input_scale):
        singles.append((factor, input_scale))
        return input_scale, 0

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
        global_scale_and_check=single,
        global_scale_and_check_device=lambda *args: (single(*args)[0], torch.zeros((), dtype=torch.int32)),
        fused_activation=pack,
        guarded_pack_activation=guarded_pack,
    )
    monkeypatch.setattr(quantization, "nvfp4_matmul_kernels", kernels, raising=False)
    monkeypatch.setattr(bench.matmul, "_scaled_mm", multiply)
    packed = bench._prepack(stage, (fixture,))
    assert packs == ([16, 16, 3, 3] if calibrated else [16, 3])
    assert len(checks) == (1 if calibrated else 2)
    for factors, input_scales in checks:
        assert len(factors) == 2
        assert all(factor is module.weight_scale_2 for factor, module in zip(factors, fixture.modules, strict=True))
        if calibrated:
            assert all(g is module.input_scale for g, module in zip(input_scales, fixture.modules, strict=True))
        else:
            assert input_scales is None
    if calibrated:
        assert len(singles) == 2
        for (factor, g), module in zip(singles, fixture.modules, strict=True):
            assert factor is module.weight_scale_2 and g is module.input_scale
        assert fixture.modules[0].input_scale is not fixture.modules[1].input_scale
        fixture.modules[1].input_scale.fill_(0.004)
        with pytest.raises(bench._Rejected, match="status 16"):
            bench._prepack(stage, (fixture,))
        fixture.modules[1].input_scale.copy_(fixture.modules[0].input_scale)

        def measure(fn, samples, *_):
            fn(samples[0])
            return bench._Timing(1, 0, 0, 0, 0)

        monkeypatch.setattr(bench, "_time", measure)
        checks.clear()
        singles.clear()
        packs.clear()
        report = bench._preparation_timings(stage, (fixture,), SimpleNamespace(iterations=1), torch.device("cpu"))
        assert "reference_activation_extrema" in report
        assert len(checks) == 3
        assert len(singles) == 4
        assert packs == [16, 3, 16, 3]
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


def test_calibrated_group_warm_routes_measure_independent_singles_and_shared_candidate(monkeypatch):
    stage = bench._custom("group", [19, 128, 64, 2], bias=False, calibrated=True, perturbed=False)
    fixture = bench._fixture(stage, torch.device("cpu"), torch.Generator().manual_seed(9))
    active = False
    used_scales = []

    def guard(*_args):
        return torch.zeros((), dtype=torch.int32)

    kernels = SimpleNamespace(
        global_scale_and_check_device=guard,
        group_global_scale_and_check_device=guard,
        fused_activation=lambda x: x,
        guarded_pack_activation=lambda x: x,
    )
    native = SimpleNamespace(triton_matmul=lambda x: x.new_zeros((*x.shape[:-1], 128)))

    def protected(module, x):
        used_scales.append(module.input_scale)
        assert kernels.global_scale_and_check_device(module.input_scale).item() == 0
        return bench.matmul._scaled_mm(kernels.fused_activation(x))

    def candidate(x, modules):
        assert kernels.group_global_scale_and_check_device(tuple(m.input_scale for m in modules)).item() == 0
        packed = kernels.guarded_pack_activation(x)
        return tuple(native.triton_matmul(packed) for _ in modules)

    monkeypatch.setattr(bench.tuning, "has_triton_profiles", lambda kind: active and kind == "group")
    monkeypatch.setattr(quantization, "nvfp4_matmul_kernels", kernels, raising=False)
    monkeypatch.setattr(quantization, "nvfp4_triton_matmul", native, raising=False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    monkeypatch.setattr(bench.NVFP4Linear, "forward", protected)
    monkeypatch.setattr(bench.matmul, "_scaled_mm", lambda x: x.new_zeros((*x.shape[:-1], 128)))
    monkeypatch.setattr(bench.matmul, "try_nvfp4_projections", candidate)

    def run(fixture):
        return bench._stage_call(stage, fixture)

    reference = bench._verify_warm_route(run, (fixture,), stage, custom=False)
    assert reference["status_reads"] == reference["global_scale_and_check_device"] == reference["fused_activation"] == 2
    assert all(scale is module.input_scale for scale, module in zip(used_scales, fixture.modules, strict=True))

    active = True
    grouped = bench._verify_warm_route(run, (fixture,), stage, custom=True)
    assert (
        grouped["status_reads"]
        == grouped["group_global_scale_and_check_device"]
        == grouped["guarded_pack_activation"]
        == 1
    )
    assert reference["_scaled_mm"] == grouped["triton_matmul"] == 2
    monkeypatch.setattr(bench.matmul, "try_nvfp4_projections", lambda *_: bench.matmul.NVFP4_PROJECTION_REPLAY)
    with pytest.raises(bench._Rejected, match="declined or replayed"):
        run(fixture)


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
