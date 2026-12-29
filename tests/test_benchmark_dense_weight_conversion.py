import json
import platform
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import dense_weights
from invokeai.backend.quantization.dense_weights import FP8_DTYPE, read_dense_weights
from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear, Int8Rotation
from scripts import benchmark_dense_weight_conversion as bench
from scripts.benchmark_dense_weight_conversion import (
    check_bytes,
    installed_checkpoint_digest,
    require_checkpoint_plan,
    write_fixture,
)


def test_benchmark_parity_checks_fp8_codes_bit_for_bit(tmp_path: Path) -> None:
    path = tmp_path / "weight.safetensors"
    write_fixture(path, (16, 256), "outliers")
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(256, 16, bias=False, device="meta")

    def read():
        return read_dense_weights(
            path,
            model,
            torch.bfloat16,
            storage="fp8_invokeai",
            device=torch.device("cpu"),
            targets=frozenset({"proj"}),
            skip_patterns=(),
            reserve=lambda *_args, **_kwargs: None,
            select=None,
            convert=None,
        )

    reference, candidate = read(), read()
    assert reference is not None and candidate is not None
    check_bytes(reference, candidate, "fp8_invokeai")

    # A sign-bit change in a zero code is invisible after decoding to a float.
    candidate.state_dict["proj.weight"][0, 0] = torch.tensor(-0.0).to(FP8_DTYPE)
    with pytest.raises(AssertionError, match="Result bytes differ for proj.weight"):
        check_bytes(reference, candidate, "fp8_invokeai")


def test_checkpoint_plan_accepts_mixed_fp8_and_requires_all_cuda_int8() -> None:
    gpu, cpu = torch.device("cuda:1"), torch.device("cpu")
    mixed = {"large": gpu, "small": cpu}
    require_checkpoint_plan(mixed, "cuda", "fp8_invokeai", gpu, None)
    require_checkpoint_plan({"small": cpu}, "cpu", "fp8_invokeai", gpu, None)
    with pytest.raises(RuntimeError, match="int8 checkpoint cannot qualify on cuda"):
        require_checkpoint_plan(mixed, "cuda", "int8", gpu, None)
    with pytest.raises(RuntimeError, match="fp8_invokeai checkpoint cannot qualify on cuda"):
        require_checkpoint_plan({"small": cpu}, "cuda", "fp8_invokeai", gpu, None)


def test_checkpoint_digest_counts_installed_layers_and_tracks_scale_bytes() -> None:
    model = torch.nn.Module()
    model.proj = torch.nn.Module()
    model.proj.register_buffer("weight", torch.tensor([[1.0, -0.0]]).to(FP8_DTYPE))
    model.proj.register_buffer("weight_scale", torch.tensor(0.5, dtype=torch.float32))

    digest = installed_checkpoint_digest(model, "fp8_invokeai", {"proj"}, hash_payloads=True)
    assert digest and installed_checkpoint_digest(model, "fp8_invokeai", {"proj"}, hash_payloads=True) == digest
    model.proj.weight_scale.fill_(1.0)
    assert installed_checkpoint_digest(model, "fp8_invokeai", {"proj"}, hash_payloads=True) != digest

    with pytest.raises(RuntimeError, match="Installed fp8_invokeai layers differ"):
        installed_checkpoint_digest(model, "fp8_invokeai", {"proj", "missing"}, hash_payloads=False)


@pytest.fixture
def candidate_card(monkeypatch):
    card = SimpleNamespace(
        name="NVIDIA GeForce RTX 4090",
        major=8,
        minor=9,
        total_memory=24 * 2**30,
        is_integrated=0,
        uuid="do-not-report",
    )
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "release", lambda: "6.18-generic")
    monkeypatch.setattr(torch, "__version__", "2.14.1+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: card if device.index == 1 else None)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_86", "sm_120"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**30, card.total_memory))
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(bench, "driver_version", lambda: "620.70.06")
    return card


@pytest.fixture
def int8_case(monkeypatch, tmp_path, candidate_card):
    shape = (16, 256)
    path = tmp_path / "input.safetensors"
    device = torch.device("cuda:1")
    profile = (candidate_card.name, (8, 9), 24 * 1024)
    write_fixture(path, shape, "normal")
    monkeypatch.setattr(dense_weights, "_INT8_RTX3060_ROW_CHUNKS", {shape: shape[0]})
    monkeypatch.setattr(dense_weights, "detect_int8_rotation", lambda: Int8Rotation.HALVES)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("initialized CUDA in a CPU test"))
    monkeypatch.setattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")
    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", lambda: torch._C._BlasBackend.Cublas)
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)

    encode = dense_weights._encode_int8_weight
    used_cuda = False

    def encode_on_cpu(weight, *args, encode_device, rotation_strategy):
        nonlocal used_cuda
        used_cuda = encode_device == device
        return encode(weight, *args, encode_device=weight.device)

    def measure(operation, *_args, **_kwargs):
        nonlocal used_cuda
        used_cuda = False
        return operation(), bench.Sample(1.0, 0, 0, 0, 0, int(used_cuda), 0)

    # Use real CPU encoding and bytes while simulating CUDA dispatch and allocator counters.
    monkeypatch.setattr(dense_weights, "_encode_int8_weight", encode_on_cpu)
    monkeypatch.setattr(bench, "measure", measure)
    return path, shape, device, profile


@pytest.mark.parametrize("outcome", ["exact", "changed", "unknown"])
def test_int8_case_reports_selected_rotation_and_refuses_unverified_dispatch(monkeypatch, int8_case, outcome):
    path, shape, device, profile = int8_case
    if outcome == "changed":
        rotations = iter((Int8Rotation.HALVES, Int8Rotation.FULL))
        monkeypatch.setattr(dense_weights, "detect_int8_rotation", lambda: next(rotations))
    elif outcome == "unknown":
        monkeypatch.setattr(dense_weights, "detect_int8_rotation", lambda: None)
    rows = []

    def run():
        bench.run_case(path, shape, "int8", "test", "normal", device, 0, 1, False, profile, rows.append)

    if outcome == "exact":
        run()
        (row,) = rows
        assert row["int8_rotation"] == "halves"
        assert row["production_device"] == "cpu"
        assert row["parity"] == "exact"
    else:
        error = "INT8 CUDA encoder dispatched" if outcome == "changed" else "expected .*cuda:1.*conversion"
        with pytest.raises(RuntimeError, match=error):
            run()
        assert rows == []


def test_checkpoint_reports_rotation_only_on_cuda_int8_trials(monkeypatch, int8_case):
    from invokeai.app.services.model_load.model_load_default import ModelLoadService
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory

    path, shape, device, profile = int8_case
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(shape[1], shape[0], bias=False, device="meta")
    record = SimpleNamespace(default_settings=None, model_copy=lambda *, update: SimpleNamespace(key="test", **update))
    monkeypatch.setattr(
        ModelConfigFactory, "from_model_on_disk", lambda *_args, **_kwargs: SimpleNamespace(config=record)
    )
    loaded = None

    def load(_service, selected, _submodel):
        nonlocal loaded
        if loaded is None:
            result = read_dense_weights(
                path,
                model,
                torch.bfloat16,
                storage=selected.default_settings.weight_storage,
                device=device,
                targets=frozenset({"proj"}),
                skip_patterns=(),
                reserve=lambda *_args, **_kwargs: None,
                select=None,
                convert=None,
            )
            assert result is not None
            packed = torch.nn.Module()
            packed.proj = Int8ConvrotLinear(
                result.state_dict["proj.weight"], result.state_dict["proj.weight_scale"], convrot=True
            )
            loaded = SimpleNamespace(model=packed, model_in_ram=nullcontext)
        return loaded

    def drop(_service, _keys):
        nonlocal loaded
        loaded = None
        return True

    monkeypatch.setattr(ModelLoadService, "load_model", load)
    monkeypatch.setattr(ModelLoadService, "drop_cached_models", drop)
    monkeypatch.setattr(dense_weights, "detect_int8_rotation", lambda: Int8Rotation.FULL)
    args = bench.parse_args(["--checkpoint", str(path), "--storage", "int8", "--warmups", "0", "--pairs", "1"])
    rows = []
    bench.run_checkpoint(args, device, profile, rows.append)
    (row,) = rows
    (cpu,), (cuda,) = row["samples"]["cpu"], row["samples"]["cuda"]
    assert "int8_rotation" not in cpu
    assert cuda["int8_rotation"] == "full"
    assert cpu["packed_sha256"] == cuda["packed_sha256"] == row["packed_sha256"]


@pytest.mark.parametrize(
    ("system", "machine", "model", "gib", "checkpoint"),
    [("Linux", "x86_64", "5090", 32, False), ("Windows", "AMD64", "5080", 16, True)],
)
def test_candidate_emits_actual_selected_gpu_on_supported_hosts(
    monkeypatch, capsys, candidate_card, system, machine, model, gib, checkpoint
):
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    candidate_card.name = f"NVIDIA GeForce RTX {model}"
    candidate_card.major, candidate_card.minor = 12, 0
    candidate_card.total_memory = gib * 2**30

    def run(args, device, profile, emit):
        assert bool(args.checkpoint) is checkpoint
        assert device == torch.device("cuda:1")
        assert profile == (candidate_card.name, (12, 0), gib * 1024)
        emit({"kind": "complete"})

    monkeypatch.setattr(bench, "run_checkpoint" if checkpoint else "run_projection_cases", run)
    with pytest.raises(SystemExit, match="requires the qualified WSL2"):
        bench.main(["--device", "cuda:1"])
    args = ["--device", "cuda:1", "--candidate"]
    bench.main(args + (["--checkpoint", "unused.safetensors"] if checkpoint else []))
    output = capsys.readouterr().out
    header, result = map(json.loads, output.splitlines())
    assert header["benchmark_mode"] == "candidate"
    assert header["gpu"] == {
        "name": candidate_card.name,
        "capability": [12, 0],
        "total_memory_bytes": gib * 2**30,
        "is_integrated": False,
    }
    assert result == {"kind": "complete"}


def test_native_checkpoint_candidate_plans_cuda_on_selected_device(monkeypatch, tmp_path, candidate_card):
    from invokeai.app.services.model_load.model_load_default import ModelLoadService
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory
    from invokeai.backend.util.devices import TorchDevice

    checkpoint = tmp_path / "tiny.safetensors"
    write_fixture(checkpoint, (513, 2048), "normal")
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(2048, 513, bias=False, device="meta")
    device = torch.device("cuda:1")
    record = SimpleNamespace(default_settings=None, model_copy=lambda *, update: SimpleNamespace(**update))
    monkeypatch.setattr(
        ModelConfigFactory, "from_model_on_disk", lambda *_args, **_kwargs: SimpleNamespace(config=record)
    )

    def planned_device(storage):
        plan = dense_weights.plan_dense_weights(
            checkpoint,
            model,
            torch.bfloat16,
            storage=storage,
            device=device,
            targets=frozenset({"proj"}),
            skip_patterns=(),
            select=None,
            convert=None,
        )
        assert plan.available
        (candidate,) = plan._candidates
        return candidate.encode_device

    class StopAtEncoding(Exception):
        pass

    def load(_service, selected, _submodel):
        assert TorchDevice.get_session_device() == device
        assert planned_device(selected.default_settings.weight_storage) == device
        raise StopAtEncoding

    monkeypatch.setattr(ModelLoadService, "load_model", load)
    monkeypatch.setattr(bench, "measure", lambda execute, *_args, **_kwargs: execute())
    args = bench.parse_args(
        [
            "--candidate",
            "--device",
            str(device),
            "--checkpoint",
            str(checkpoint),
            "--storage",
            "fp8_invokeai",
            "--backend",
            "cuda",
            "--warmups",
            "0",
            "--pairs",
            "1",
        ]
    )
    assert planned_device("fp8_invokeai").type == "cpu"
    with pytest.raises(StopAtEncoding):
        bench.run_checkpoint(
            args, device, (candidate_card.name, (8, 9), 24 * 1024), lambda _: pytest.fail("reported a timing")
        )
    assert TorchDevice.get_session_device() is None
    assert planned_device("fp8_invokeai").type == "cpu"


def test_candidate_rejects_device_index_that_torch_wraps_before_cuda(monkeypatch, candidate_card):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("invalid index reached CUDA"))
    with pytest.raises(SystemExit, match="explicit index"):
        bench.main(["--candidate", "--device", "cuda:257"])


@pytest.mark.parametrize(
    ("field", "value"),
    [("torch", "2.14.1+cu131"), ("cuda", "13.1"), ("hip", "7.1"), ("system", "Darwin"), ("machine", "aarch64")],
    ids=["torch-build", "cuda-build", "hip", "os", "architecture"],
)
def test_candidate_rejects_unsupported_host_or_build_before_cuda(monkeypatch, candidate_card, field, value):
    if field in {"system", "machine"}:
        monkeypatch.setattr(platform, field, lambda: value)
    elif field == "torch":
        monkeypatch.setattr(torch, "__version__", value)
    else:
        monkeypatch.setattr(torch.version, field, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unsupported host or build reached CUDA"))
    with pytest.raises(SystemExit, match=r"requires x86-64 Linux or Windows with PyTorch 2\.14\.1"):
        bench.main(["--candidate", "--device", "cuda:1"])


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("name", ""),
        ("name", "Unknown"),
        ("is_integrated", None),
        ("is_integrated", 1),
        ("major", 7),
        ("minor", 5),
        ("total_memory", 0),
    ],
)
def test_candidate_refuses_unknown_or_unsupported_card_before_running(monkeypatch, candidate_card, field, value):
    setattr(candidate_card, field, value)
    monkeypatch.setattr(bench, "run_projection_cases", lambda *_: pytest.fail("ran without qualifying"))
    with pytest.raises(SystemExit, match="supported discrete NVIDIA"):
        bench.main(["--device", "cuda:1", "--candidate"])


def test_candidate_conversion_context_preserves_live_planner_guards_and_restores_on_failure(
    monkeypatch, tmp_path, candidate_card
):
    device = torch.device("cuda:1")
    path = tmp_path / "input.safetensors"
    shape = (513, 2048)
    write_fixture(path, shape, "normal")
    precision = SimpleNamespace(fp32_precision="ieee")
    blas = SimpleNamespace(name="Cublas")
    monkeypatch.setattr(
        torch, "backends", SimpleNamespace(cuda=SimpleNamespace(matmul=precision, preferred_blas_library=lambda: blas))
    )
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    monkeypatch.setattr(dense_weights, "detect_int8_rotation", lambda: Int8Rotation.FULL)
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(shape[1], shape[0], bias=False, device="meta")

    def plan(storage="fp8_invokeai"):
        return (
            dense_weights.plan_dense_weights(
                path,
                model,
                torch.bfloat16,
                storage=storage,
                device=device,
                targets=frozenset({"proj"}),
                skip_patterns=(),
                select=None,
                convert=None,
            )
            ._candidates[0]
            .encode_device
        )

    profile = (candidate_card.name, (8, 9), 24 * 1024)
    original = dense_weights.WSL2_RTX3060_DEVICE_PROFILE
    assert plan().type == "cpu"
    with pytest.raises(RuntimeError, match="bench failure"):
        with bench.conversion_route("cuda", profile):
            assert dense_weights.WSL2_RTX3060_DEVICE_PROFILE == profile
            assert plan() == device
            assert plan("int8").type == "cpu"  # Row shape fails the existing guard.
            write_fixture(path, (2048, 2048), "normal")
            model.proj = torch.nn.Linear(2048, 2048, bias=False, device="meta")
            assert plan("int8") == device
            precision.fp32_precision = "tf32"
            assert plan("int8").type == "cpu"
            assert plan() == device
            monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (0, candidate_card.total_memory))
            assert plan().type == "cpu"
            raise RuntimeError("bench failure")
    assert dense_weights.WSL2_RTX3060_DEVICE_PROFILE == original
    assert not dense_weights.is_wsl2_rtx3060_build()
    assert plan().type == "cpu"


def test_output_keeps_completed_utf8_rows_on_error_and_refuses_overwrite(monkeypatch, capsys, tmp_path, candidate_card):
    output = tmp_path / "test.jsonl"

    def run(_args, _device, _profile, emit):
        print("loader chatter")
        emit({"checkpoint": "modèle"})
        raise RuntimeError("late benchmark failure")

    monkeypatch.setattr(bench, "run_projection_cases", run)
    args = ["--device", "cuda:1", "--candidate", "--output", str(output)]
    with pytest.raises(RuntimeError, match="late benchmark failure"):
        bench.main(args)
    content = output.read_bytes()
    header, result = map(json.loads, content.decode("utf-8").splitlines())
    assert header["benchmark_mode"] == "candidate"
    assert result == {"checkpoint": "modèle"}
    assert "modèle".encode() in content
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == "loader chatter\n"
    with pytest.raises(SystemExit, match="already exists"):
        bench.main(args)
    assert output.read_bytes() == content


def test_wsl2_3060_keeps_default_and_can_explicitly_exercise_candidate(monkeypatch, capsys, candidate_card):
    candidate_card.name = "NVIDIA GeForce RTX 3060"
    candidate_card.minor = 6
    candidate_card.total_memory = 12 * 2**30
    monkeypatch.setattr(platform, "release", lambda: "6.18-microsoft-standard-WSL2")
    seen = []

    def run(_args, _device, profile, _emit):
        seen.append(profile)

    monkeypatch.setattr(bench, "run_projection_cases", run)
    bench.main(["--device", "cuda:1"])
    bench.main(["--device", "cuda:1", "--candidate"])
    assert seen == [None, ("NVIDIA GeForce RTX 3060", (8, 6), 12 * 1024)]
    assert [json.loads(line)["benchmark_mode"] for line in capsys.readouterr().out.splitlines()] == [
        "wsl2-rtx3060",
        "candidate",
    ]


@pytest.mark.parametrize("outcome", ["exact", "fallback", "mismatch"])
def test_fp8_cutoff_reports_automatic_cpu_and_refuses_invalid_candidate_samples(
    monkeypatch, tmp_path, candidate_card, outcome
):
    shape = (128, 2048)
    path = tmp_path / "input.safetensors"
    write_fixture(path, shape, "outliers")
    rows = []

    def measure(operation, device, *, sample_rss):
        experimental = dense_weights.is_wsl2_rtx3060_build()
        assert device == torch.device("cuda:1")
        assert (dense_weights._FP8_RTX3060_MIN_SOURCE_BYTES == 0) == experimental
        # Keep the actual reader and numerical check on CPU, substituting only for CUDA execution.
        with bench.conversion_route("cpu", None):
            output = operation()
        if experimental and outcome == "mismatch":
            output.state_dict["proj.weight"][0, 0] = torch.tensor(-0.0).to(FP8_DTYPE)
        used_cuda = experimental and outcome != "fallback"
        return output, bench.Sample(1.0, 0, 0, 0, 0, int(used_cuda), 0)

    monkeypatch.setattr(bench, "measure", measure)

    def run():
        bench.run_case(
            path,
            shape,
            "fp8_invokeai",
            "FP8 cutoff",
            "outliers",
            torch.device("cuda:1"),
            0,
            1,
            True,
            (candidate_card.name, (8, 9), 24 * 1024),
            rows.append,
        )

    if outcome == "exact":
        run()
        (row,) = rows
        assert row["cuda_plan"] == "candidate"
        assert row["production_device"] == "cpu"
        assert row["fp8_cutoff_bypassed"] is True
        assert "int8_rotation" not in row
    elif outcome == "fallback":
        with pytest.raises(RuntimeError, match="Unexpected CUDA allocator activity"):
            run()
        assert rows == []
    else:
        with pytest.raises(AssertionError, match=r"fp8_invokeai \(128, 2048\) outliers: Result bytes differ"):
            run()
        assert rows == []
    assert dense_weights._FP8_RTX3060_MIN_SOURCE_BYTES == 2 * 2**20
