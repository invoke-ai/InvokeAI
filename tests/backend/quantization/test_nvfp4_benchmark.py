"""Offline benchmark selection, native smoke checks and bias controls."""

import importlib.util
import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts import benchmark_nvfp4 as bench

_TILE = (16, 64, 64, 4, 2)


def test_model_presets_exclude_smoke_and_recheck_loads_the_report(monkeypatch, tmp_path):
    fingerprint = bench.tuning._GB10_STACK
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bench.TorchDevice, "normalize", lambda _: torch.device("cpu"))
    monkeypatch.setattr(bench.matmul, "set_nvfp4_compute_enabled", lambda _: None)
    monkeypatch.setattr(bench.matmul, "_qualified_context", lambda *_: object())
    monkeypatch.setattr(bench.tuning, "stack_fingerprint", lambda _: fingerprint)
    seen = []

    def case_record(stage, _fingerprint, args, rng, _device, previous, *, bias_rng):
        assert rng.initial_seed() == args.seed
        assert bias_rng.initial_seed() == args.seed + 1_000_003
        seen.append(previous)
        return {"stage": stage}

    monkeypatch.setattr(bench, "_case_record", case_record)
    candidate = tmp_path / "candidate.json"
    monkeypatch.setattr(
        sys, "argv", ["benchmark_nvfp4", "--model-presets", "--bias-control", "--output", str(candidate)]
    )
    bench.main()
    first = json.loads(candidate.read_text(encoding="utf-8"))
    cases = bench._cases()
    assert set(first["cases"]) == set(cases) - {"smoke", "smoke-group", "smoke-cross"}
    assert seen == [None] * len(first["cases"])
    assert first["bias_control"]["seed"] == 1_000_003

    second_path = tmp_path / "recheck.json"
    seen.clear()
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
    assert seen == list(first["cases"].values())
    assert second["cases"] == first["cases"]


class _Unsupported(RuntimeError):
    pass


def _patch_triton(monkeypatch, run):
    monkeypatch.setitem(
        sys.modules,
        "invokeai.backend.quantization.nvfp4_triton_matmul",
        SimpleNamespace(UnsupportedTritonNVFP4Error=_Unsupported, triton_matmul=run),
    )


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
        assert any(row.get("timings") for row in case["stages"]), case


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
