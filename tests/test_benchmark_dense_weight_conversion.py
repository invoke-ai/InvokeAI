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
def discrete_card(monkeypatch):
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
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda device: card if device in (1, torch.device("cuda:1")) else None
    )
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_86", "sm_120"])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2**30, card.total_memory))
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("initialized CUDA in a CPU test"))
    monkeypatch.setattr(dense_weights, "_discrete_cuda_parity", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    monkeypatch.setattr(bench, "driver_version", lambda: "620.70.06")
    return card


@pytest.fixture
def cuda_matmul(monkeypatch):
    matmul = SimpleNamespace(fp32_precision="ieee")
    blas = SimpleNamespace(name="Cublas")
    monkeypatch.setattr(torch.backends, "cuda", SimpleNamespace(matmul=matmul, preferred_blas_library=lambda: blas))
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    return matmul


def test_default_benchmark_covers_all_discrete_cuda_int8_geometries(monkeypatch, tmp_path, discrete_card, cuda_matmul):
    required = {
        (dense_weights._INT8_CUDA_ROW_CHUNK_ELEMENTS // width, width) for width in dense_weights._INT8_CUDA_WIDTHS
    } | {(row_chunk, width) for (_, width), row_chunk in dense_weights._INT8_DISCRETE_ROW_CHUNKS.items()}
    covered = set()

    def record_geometry(_path, shape, storage, _family, _distribution, device, *_args):
        if storage != "int8":
            return
        rows, width = shape
        view = dense_weights._OutputView(
            key="proj.weight",
            raw_key="proj.weight",
            shape=shape,
            dtype=torch.bfloat16,
            stride=(width, 1),
            storage_offset=0,
            start=0,
            end=rows * width * torch.bfloat16.itemsize,
            contiguous=True,
        )
        plan = dense_weights._plan_int8_cuda({"proj": view}, device, dedicated=True, check_cancelled=None)
        assert plan, f"Default INT8 benchmark shape {shape} has no discrete CUDA plan"
        row_chunk, _ = plan["proj"]
        covered.add((row_chunk, width))

    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (discrete_card.total_memory, discrete_card.total_memory))
    monkeypatch.setattr(bench, "write_fixture", lambda *_args: None)
    monkeypatch.setattr(bench, "run_case", record_geometry)
    args = bench.parse_args(["--fixture-dir", str(tmp_path)])
    bench.run_projection_cases(args, torch.device("cuda:1"), lambda _: None)

    missing = required - covered
    assert not missing, f"Default INT8 benchmark misses (row_chunk, width): {sorted(missing)}"


@pytest.fixture
def int8_case(monkeypatch, tmp_path, discrete_card, cuda_matmul):
    shape = (16, 256)
    path = tmp_path / "input.safetensors"
    device = torch.device("cuda:1")
    write_fixture(path, shape, "normal")
    monkeypatch.setattr(dense_weights, "_INT8_DISCRETE_ROW_CHUNKS", {shape: shape[0]})
    monkeypatch.setattr(dense_weights, "detect_int8_rotation", lambda: Int8Rotation.HALVES)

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
    return path, shape, device


@pytest.mark.parametrize("outcome", ["exact", "changed", "unknown"])
def test_int8_case_reports_selected_rotation_and_refuses_unverified_dispatch(monkeypatch, int8_case, outcome):
    path, shape, device = int8_case
    if outcome == "changed":
        rotations = iter((Int8Rotation.HALVES, Int8Rotation.FULL))
        monkeypatch.setattr(dense_weights, "detect_int8_rotation", lambda: next(rotations))
    elif outcome == "unknown":
        monkeypatch.setattr(dense_weights, "detect_int8_rotation", lambda: None)
    rows = []

    def run():
        bench.run_case(path, shape, "int8", "test", "normal", device, 0, 1, False, rows.append)

    if outcome == "exact":
        run()
        (row,) = rows
        assert row["int8_rotation"] == "halves"
        assert row["production_device"] == str(device)
        assert row["cuda_plan"] == "production"
        assert row["parity"] == "exact"
    else:
        error = "encoder dispatch changed" if outcome == "changed" else "dispatched cpu, expected cuda:1"
        with pytest.raises(RuntimeError, match=error):
            run()
        assert rows == []


def test_checkpoint_reports_rotation_only_on_cuda_int8_trials(monkeypatch, int8_case):
    from invokeai.app.services.model_load.model_load_default import ModelLoadService
    from invokeai.backend.model_manager.configs.factory import ModelConfigFactory

    path, shape, device = int8_case
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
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
    bench.run_checkpoint(args, device, rows.append)
    (row,) = rows
    (cpu,), (cuda,) = row["samples"]["cpu"], row["samples"]["cuda"]
    assert "int8_rotation" not in cpu
    assert cuda["int8_rotation"] == "full"
    assert row["cuda_plan"] == "production"
    assert cpu["planned_devices"] == cpu["attempted_devices"] == cpu["encoder_devices"] == {"cpu": 1}
    assert cuda["planned_devices"] == cuda["attempted_devices"] == cuda["encoder_devices"] == {str(device): 1}
    assert cpu["packed_sha256"] == cuda["packed_sha256"] == row["packed_sha256"]


@pytest.mark.parametrize(
    ("system", "machine", "model", "gib", "checkpoint"),
    [("Linux", "x86_64", "5090", 32, False), ("Windows", "AMD64", "5080", 16, True)],
)
def test_production_emits_actual_selected_gpu_on_supported_hosts(
    monkeypatch, capsys, discrete_card, system, machine, model, gib, checkpoint
):
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    discrete_card.name = f"NVIDIA GeForce RTX {model}"
    discrete_card.major, discrete_card.minor = 12, 0
    discrete_card.total_memory = gib * 2**30

    def run(args, device, emit):
        assert bool(args.checkpoint) is checkpoint
        assert device == torch.device("cuda:1")
        emit({"kind": "complete"})

    monkeypatch.setattr(bench, "run_checkpoint" if checkpoint else "run_projection_cases", run)
    args = ["--device", "cuda:1"]
    bench.main(args + (["--checkpoint", "unused.safetensors"] if checkpoint else []))
    output = capsys.readouterr().out
    header, result = map(json.loads, output.splitlines())
    assert header["benchmark_mode"] == "production"
    assert header["gpu"] == {
        "name": discrete_card.name,
        "capability": [12, 0],
        "total_memory_bytes": gib * 2**30,
        "is_integrated": False,
    }
    assert result == {"kind": "complete"}


def test_native_checkpoint_plans_cuda_on_selected_device(monkeypatch, tmp_path, discrete_card):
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
    assert planned_device("fp8_invokeai") == device
    with pytest.raises(StopAtEncoding):
        bench.run_checkpoint(args, device, lambda _: pytest.fail("reported a timing"))
    assert TorchDevice.get_session_device() is None
    assert planned_device("fp8_invokeai") == device


def test_production_rejects_device_index_that_torch_wraps_before_cuda(monkeypatch, discrete_card):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("invalid index reached CUDA"))
    with pytest.raises(SystemExit, match="explicit index"):
        bench.main(["--device", "cuda:257"])


@pytest.mark.parametrize(
    ("field", "value"),
    [("torch", "2.14.1+cu131"), ("cuda", "13.1"), ("hip", "7.1"), ("system", "Darwin"), ("machine", "aarch64")],
    ids=["torch-build", "cuda-build", "hip", "os", "architecture"],
)
def test_production_rejects_unsupported_host_or_build_before_cuda(monkeypatch, discrete_card, field, value):
    if field in {"system", "machine"}:
        monkeypatch.setattr(platform, field, lambda: value)
    elif field == "torch":
        monkeypatch.setattr(torch, "__version__", value)
    else:
        monkeypatch.setattr(torch.version, field, value)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unsupported host or build reached CUDA"))
    with pytest.raises(SystemExit, match=r"requires x86-64 Linux or Windows with PyTorch 2\.14\.1"):
        bench.main(["--device", "cuda:1"])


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
def test_production_refuses_unknown_or_unsupported_card_before_running(monkeypatch, discrete_card, field, value):
    setattr(discrete_card, field, value)
    monkeypatch.setattr(bench, "run_projection_cases", lambda *_: pytest.fail("ran without qualifying"))
    with pytest.raises(SystemExit, match="supported discrete NVIDIA"):
        bench.main(["--device", "cuda:1"])


def test_cpu_reference_disables_only_the_benchmark_conversion_and_restores_on_failure(
    monkeypatch, tmp_path, discrete_card
):
    device = torch.device("cuda:1")
    path = tmp_path / "input.safetensors"
    shape = (513, 2048)
    write_fixture(path, shape, "normal")
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(shape[1], shape[0], bias=False, device="meta")

    def planned_device():
        plan = dense_weights.plan_dense_weights(
            path,
            model,
            torch.bfloat16,
            storage="fp8_invokeai",
            device=device,
            targets=frozenset({"proj"}),
            skip_patterns=(),
            select=None,
            convert=None,
        )
        (candidate,) = plan._candidates
        return candidate.encode_device

    assert planned_device() == device
    with pytest.raises(RuntimeError, match="bench failure"), bench.conversion_route("cpu"):
        assert planned_device() == torch.device("cpu")
        raise RuntimeError("bench failure")
    assert planned_device() == device
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (0, discrete_card.total_memory))
    assert planned_device() == torch.device("cpu")


def test_output_keeps_completed_utf8_rows_on_error_and_refuses_overwrite(monkeypatch, capsys, tmp_path, discrete_card):
    output = tmp_path / "test.jsonl"

    def run(_args, _device, emit):
        print("loader chatter")
        emit({"checkpoint": "modèle"})
        raise RuntimeError("late benchmark failure")

    monkeypatch.setattr(bench, "run_projection_cases", run)
    args = ["--device", "cuda:1", "--output", str(output)]
    with pytest.raises(RuntimeError, match="late benchmark failure"):
        bench.main(args)
    content = output.read_bytes()
    header, result = map(json.loads, content.decode("utf-8").splitlines())
    assert header["benchmark_mode"] == "production"
    assert result == {"checkpoint": "modèle"}
    assert "modèle".encode() in content
    out = capsys.readouterr()
    assert out.out == ""
    assert out.err == "loader chatter\n"
    with pytest.raises(SystemExit, match="already exists"):
        bench.main(args)
    assert output.read_bytes() == content


def test_candidate_alias_uses_the_same_production_benchmark(monkeypatch, capsys, discrete_card):
    discrete_card.name = "NVIDIA GeForce RTX 3060"
    discrete_card.minor = 6
    discrete_card.total_memory = 12 * 2**30
    monkeypatch.setattr(platform, "release", lambda: "6.18-microsoft-standard-WSL2")
    seen = []

    def run(_args, device, _emit):
        seen.append(device)

    monkeypatch.setattr(bench, "run_projection_cases", run)
    bench.main(["--device", "cuda:1"])
    bench.main(["--device", "cuda:1", "--candidate"])
    assert seen == [torch.device("cuda:1"), torch.device("cuda:1")]
    assert [json.loads(line)["benchmark_mode"] for line in capsys.readouterr().out.splitlines()] == [
        "production",
        "production",
    ]


@pytest.mark.parametrize("outcome", ["production", "cutoff", "fallback", "mismatch", "probe-rejected", "no-allocation"])
def test_fp8_samples_measure_production_or_explicit_cutoff_and_withdraw_invalid_results(
    monkeypatch, tmp_path, discrete_card, outcome
):
    cutoff = outcome != "production"
    shape = (128, 2048) if cutoff else (513, 2048)
    path = tmp_path / "input.safetensors"
    write_fixture(path, shape, "outliers")
    rows = []
    encode = dense_weights._encode_scaled_fp8_weight
    measuring_timed_sample = False
    used_cuda = False
    probes = 0

    def probe(device, storage, *_args, **_kwargs):
        nonlocal probes
        assert device == torch.device("cuda:1")
        assert storage == "fp8_invokeai"
        assert dense_weights._FP8_DISCRETE_MIN_SOURCE_BYTES == (0 if cutoff else 2 * 2**20)
        if probes == 0:
            assert measuring_timed_sample
        probes += 1
        return outcome != "probe-rejected"

    def encode_on_cpu(weight, layer, dtype, chunk, target, *args):
        nonlocal used_cuda
        used_cuda = target == torch.device("cuda:1")
        encoded = encode(weight, layer, dtype, chunk, weight.device, *args)
        if used_cuda and outcome == "mismatch":
            encoded[0][0, 0] = torch.tensor(-0.0).to(FP8_DTYPE)
        return encoded

    def measure(operation, device, *, sample_rss):
        nonlocal measuring_timed_sample, used_cuda
        used_cuda = False
        measuring_timed_sample = sample_rss
        with monkeypatch.context() as patches:
            if outcome == "fallback" and dense_weights._FP8_DISCRETE_MIN_SOURCE_BYTES == 0:
                patches.setattr(torch.cuda, "mem_get_info", lambda _: (0, discrete_card.total_memory))
            try:
                output = operation()
            finally:
                measuring_timed_sample = False
        return output, bench.Sample(1.0, 0, 0, 0, 0, int(used_cuda and outcome != "no-allocation"), 0)

    monkeypatch.setattr(dense_weights, "_discrete_cuda_parity", probe)
    monkeypatch.setattr(dense_weights, "_encode_scaled_fp8_weight", encode_on_cpu)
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
            cutoff,
            rows.append,
        )

    if outcome in {"production", "cutoff"}:
        run()
        (row,) = rows
        assert row["cuda_plan"] == ("cutoff-bypass" if cutoff else "production")
        assert row["production_device"] == ("cpu" if cutoff else "cuda:1")
        assert row["fp8_cutoff_bypassed"] == cutoff
        assert "int8_rotation" not in row
        assert probes
    else:
        error, message = {
            "fallback": (RuntimeError, "dispatched cpu, expected cuda:1"),
            "probe-rejected": (RuntimeError, "dispatched cpu, expected cuda:1"),
            "no-allocation": (RuntimeError, "Unexpected CUDA allocator activity"),
            "mismatch": (AssertionError, r"fp8_invokeai \(128, 2048\) outliers: Result bytes differ"),
        }[outcome]
        with pytest.raises(error, match=message):
            run()
        assert rows == []
    assert dense_weights._FP8_DISCRETE_MIN_SOURCE_BYTES == 2 * 2**20
