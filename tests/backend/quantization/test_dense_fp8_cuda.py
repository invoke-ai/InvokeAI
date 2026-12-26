"""Integrated-CUDA FP8 load-time encoding stays qualified and bounded."""

import platform
import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager import memory_capacity
from invokeai.backend.quantization import dense_weights
from invokeai.backend.quantization.torch_builds import is_linux_gb10_build, is_windows_n1x_build


def _add_linear(model: torch.nn.Module, rows: int, cols: int) -> None:
    model.add_module("attention", torch.nn.Module())
    model.attention.add_module("proj", torch.nn.Linear(cols, rows, bias=False))


def _source_model(tmp_path, weight: torch.Tensor, name: str = "weights.safetensors"):
    path = tmp_path / name
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    _add_linear(model, *weight.shape)
    return path, model


def _read(
    path,
    model,
    *,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    reserve=lambda *_args, **_kwargs: None,
):
    return dense_weights.read_dense_weights(
        path,
        model,
        dtype,
        storage="fp8_invokeai",
        device=device,
        targets=frozenset({"attention"}),
        skip_patterns=(),
        reserve=reserve,
        select=None,
        convert=None,
    )


def _qualify_windows_n1x(
    monkeypatch: pytest.MonkeyPatch, *, capability=(12, 1), integrated: bool | int = True
) -> list[torch.device]:
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(dense_weights.torch, "__version__", "2.14.0+cu134")
    monkeypatch.setattr(dense_weights.torch.version, "cuda", "13.4")
    monkeypatch.setattr(dense_weights.torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    requested_devices: list[torch.device] = []

    def get_properties(device):
        requested_devices.append(device)
        return SimpleNamespace(major=capability[0], minor=capability[1], is_integrated=integrated)

    monkeypatch.setattr(torch.cuda, "get_device_properties", get_properties)
    return requested_devices


def _qualify_linux_gb10(
    monkeypatch: pytest.MonkeyPatch,
    *,
    capability=(12, 1),
    integrated: int | bool = 1,
    name="NVIDIA GB10",
) -> list[torch.device]:
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(dense_weights.torch, "__version__", "2.14.1+cu130")
    monkeypatch.setattr(dense_weights.torch.version, "cuda", "13.0")
    monkeypatch.setattr(dense_weights.torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    requested_devices: list[torch.device] = []

    def get_properties(device):
        requested_devices.append(device)
        return SimpleNamespace(major=capability[0], minor=capability[1], is_integrated=integrated, name=name)

    monkeypatch.setattr(torch.cuda, "get_device_properties", get_properties)
    return requested_devices


def _queried_indices(requested: list) -> set[int | None]:
    """Properties are read by device or, for the integrated check, by its bare index."""
    return {getattr(entry, "index", entry) for entry in requested}


def _raise(error: Exception) -> None:
    raise error


def _set_free_memory(monkeypatch: pytest.MonkeyPatch, query) -> None:
    monkeypatch.setattr(
        memory_capacity.TorchDevice,
        "integrated_cuda_memory_free",
        classmethod(lambda _cls, device: query(device)),
    )


def _record_encoder(monkeypatch: pytest.MonkeyPatch, *, force_cpu: bool = False) -> list[tuple[int, torch.device]]:
    calls: list[tuple[int, torch.device]] = []
    original = dense_weights._encode_scaled_fp8_weight

    def record(weight, path, dtype, chunk, encode_device, *args):
        calls.append((chunk, encode_device))
        target = torch.device("cpu") if force_cpu else encode_device
        return original(weight, path, dtype, chunk, target, *args)

    monkeypatch.setattr(dense_weights, "_encode_scaled_fp8_weight", record)
    return calls


def _track_tensor_reads(monkeypatch: pytest.MonkeyPatch, events: list[tuple[str, str]], before_read=None) -> None:
    import safetensors

    original_open = safetensors.safe_open

    class Handle:
        def __init__(self, handle) -> None:
            self.handle = handle

        def get_tensor(self, key: str):
            if before_read is not None:
                before_read(key)
            events.append(("read", key))
            return self.handle.get_tensor(key)

        def __getattr__(self, name):
            return getattr(self.handle, name)

    class Open:
        def __init__(self, *args, **kwargs) -> None:
            self.context = original_open(*args, **kwargs)

        def __enter__(self):
            events.append(("open", "pread"))
            return Handle(self.context.__enter__())

        def __exit__(self, *exc):
            return self.context.__exit__(*exc)

    monkeypatch.setattr("safetensors.safe_open", Open)


def _cuda_planned_fixture(tmp_path, monkeypatch, build: str = "windows"):
    path, model = _source_model(tmp_path, torch.ones((256, 128), dtype=torch.bfloat16), "planned.safetensors")
    if build == "linux":
        _qualify_linux_gb10(monkeypatch)
    else:
        _qualify_windows_n1x(monkeypatch)
    _set_free_memory(monkeypatch, lambda _device: 2**40)
    return path, model


@pytest.mark.parametrize("build", ["windows", "linux"])
def test_fp8_cuda_preflight_uses_requested_device_and_low_headroom_keeps_cpu(tmp_path, monkeypatch, build) -> None:
    path, model = _source_model(
        tmp_path, torch.arange(4 * 8, dtype=torch.bfloat16).reshape(4, 8), "low-headroom.safetensors"
    )
    device = torch.device("cuda:3")
    properties_devices = _qualify_linux_gb10(monkeypatch) if build == "linux" else _qualify_windows_n1x(monkeypatch)
    memory_devices = []
    _set_free_memory(monkeypatch, lambda requested: memory_devices.append(requested) or 0)
    encoder_calls = _record_encoder(monkeypatch)

    result = _read(path, model, device=device)

    assert result is not None
    assert result.generated_fp8 == frozenset({"attention.proj"})
    assert _queried_indices(properties_devices) == {device.index}
    assert memory_devices == [device]
    assert [encode_device for _, encode_device in encoder_calls] == [torch.device("cpu")]
    assert torch.equal(result.state_dict["attention.proj.weight_scale"], torch.tensor(31 / 448))


def test_fp8_recoverable_probe_error_and_unsupported_build_keep_cpu(tmp_path, monkeypatch) -> None:
    path, model = _source_model(tmp_path, torch.ones((4, 8), dtype=torch.bfloat16), "probe.safetensors")
    device = torch.device("cuda:2")
    _qualify_windows_n1x(monkeypatch)
    _set_free_memory(monkeypatch, lambda _device: _raise(RuntimeError("CUDA error: device not ready")))
    encoder_calls = _record_encoder(monkeypatch)

    result = _read(path, model, device=device)
    assert result is not None
    assert [encode_device for _, encode_device in encoder_calls] == [torch.device("cpu")]
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    _set_free_memory(monkeypatch, lambda _device: pytest.fail("must not probe unsupported build"))
    encoder_calls.clear()
    result = _read(path, model, device=device)
    assert result is not None
    assert [encode_device for _, encode_device in encoder_calls] == [torch.device("cpu")]


@pytest.mark.parametrize(
    ("system", "machine", "version", "cuda", "hip", "expected"),
    [
        ("Linux", "aarch64", "2.14.1+cu130", "13.0", None, True),
        ("Linux", "x86_64", "2.14.1+cu130", "13.0", None, False),
        ("Linux", "aarch64", "2.14.1+cu130", "13.0", "5.7", False),
        ("Linux", "aarch64", "2.14.1+cu130", "13.1", None, False),
        ("Linux", "aarch64", "2.14.1", "13.0", None, False),
        ("Windows", "aarch64", "2.14.1+cu130", "13.0", None, False),
    ],
)
def test_fp8_linux_build_gate_requires_the_exact_linux_cuda_variant(
    monkeypatch, system, machine, version, cuda, hip, expected
) -> None:
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    monkeypatch.setattr(torch.version, "hip", hip)

    assert is_linux_gb10_build() is expected


@pytest.mark.parametrize(
    "device_properties",
    [((12, 1), 0, "NVIDIA GB10"), ((12, 0), 1, "NVIDIA GB10"), ((12, 1), 1, "NVIDIA GB10X")],
)
def test_fp8_linux_wrong_device_properties_stay_on_cpu_without_pool_query(
    tmp_path, monkeypatch, device_properties
) -> None:
    path, model = _source_model(tmp_path, torch.ones((4, 8), dtype=torch.bfloat16), "linux-unqualified.safetensors")
    device = torch.device("cuda:3")
    capability, integrated, name = device_properties
    properties_devices = _qualify_linux_gb10(monkeypatch, capability=capability, integrated=integrated, name=name)
    _set_free_memory(monkeypatch, lambda _device: pytest.fail("must reject device before pool query"))
    encoder_calls = _record_encoder(monkeypatch)

    result = _read(path, model, device=device)

    assert result is not None
    assert _queried_indices(properties_devices) == {device.index}
    assert [encode_device for _, encode_device in encoder_calls] == [torch.device("cpu")]


@pytest.mark.parametrize("build", ["windows", "linux"])
def test_fp8_cuda_admission_charges_unified_temporary_codes_and_uses_bounded_chunk(
    tmp_path, monkeypatch, build
) -> None:
    path, model = _source_model(tmp_path, torch.ones((256, 128), dtype=torch.bfloat16), "admission.safetensors")
    device = torch.device("cuda:1")
    if build == "linux":
        _qualify_linux_gb10(monkeypatch, integrated=1)
    else:
        _qualify_windows_n1x(monkeypatch, integrated=1)
    _set_free_memory(monkeypatch, lambda _device: 2**40)
    admissions = []
    encoder_calls = _record_encoder(monkeypatch, force_cpu=True)

    result = _read(
        path, model, device=device, reserve=lambda cache, **kw: admissions.append((cache, kw["host_bytes_needed"]))
    )

    assert result is not None
    gpu_chunk = min(
        dense_weights._CUDA_ROW_CHUNK,
        dense_weights._CUDA_STAGING_BYTES // (dense_weights._SCRATCH_BYTES_PER_ELEMENT * 128),
    )
    assert encoder_calls == [(gpu_chunk, device)]
    assert gpu_chunk == dense_weights._CUDA_ROW_CHUNK
    assert len(admissions) == 1
    elements = 256 * 128
    source_bytes = elements * torch.bfloat16.itemsize
    output_bytes = elements + torch.float32.itemsize
    chunk_scratch = min(gpu_chunk, 256) * 128 * dense_weights._SCRATCH_BYTES_PER_ELEMENT
    assert admissions[0][1] >= 2 * (source_bytes + output_bytes) + chunk_scratch


def test_fp8_cuda_chunk_respects_scratch_ceiling_and_falls_back_for_zero_rows() -> None:
    device = torch.device("cuda:7")
    cols = 16_384
    rows, encode_device = dense_weights._fp8_encoding_plan(device, 4096 * cols * 2, (4096, cols), 2**40)
    assert rows == 256
    assert rows * cols * dense_weights._SCRATCH_BYTES_PER_ELEMENT <= dense_weights._CUDA_STAGING_BYTES
    assert encode_device == device

    too_wide = dense_weights._CUDA_STAGING_BYTES // dense_weights._SCRATCH_BYTES_PER_ELEMENT + 1
    rows, encode_device = dense_weights._fp8_encoding_plan(device, too_wide * 2, (1, too_wide), 2**40)
    assert rows == dense_weights._CPU_ROW_CHUNK
    assert encode_device == torch.device("cpu")


@pytest.mark.parametrize(
    "failure",
    [
        torch.cuda.OutOfMemoryError("CUDA out of memory during device memory query"),
        MemoryError("host allocation failed during device memory query"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        RuntimeError("device query failed unexpectedly"),
    ],
)
def test_fp8_probe_oom_fatal_and_unknown_errors_propagate_at_reader_boundary(tmp_path, monkeypatch, failure) -> None:
    path, model = _source_model(tmp_path, torch.ones((4, 8), dtype=torch.bfloat16), "fatal-probe.safetensors")
    _qualify_windows_n1x(monkeypatch)
    _set_free_memory(monkeypatch, lambda _device: _raise(failure))
    monkeypatch.setattr(
        dense_weights,
        "_encode_scaled_fp8_weight",
        lambda *_args, **_kwargs: pytest.fail("must not encode after a fatal preflight error"),
    )

    with pytest.raises(type(failure), match=str(failure)):
        _read(path, model, device=torch.device("cuda:1"))


@pytest.mark.parametrize(("capability", "integrated"), [((12, 0), True), ((12, 1), False)])
def test_fp8_wrong_capability_or_discrete_cuda_stays_on_cpu(tmp_path, monkeypatch, capability, integrated) -> None:
    path, model = _source_model(tmp_path, torch.ones((4, 8), dtype=torch.bfloat16), "unqualified.safetensors")
    device = torch.device("cuda:2")
    properties_devices = _qualify_windows_n1x(monkeypatch, capability=capability, integrated=integrated)
    _set_free_memory(monkeypatch, lambda _device: pytest.fail("must reject device before memory query"))
    encoder_calls = _record_encoder(monkeypatch)

    result = _read(path, model, device=device)

    assert result is not None
    assert _queried_indices(properties_devices) == {device.index}
    assert [encode_device for _, encode_device in encoder_calls] == [torch.device("cpu")]


@pytest.mark.parametrize(
    ("source_dtype", "compute_dtype"), [(torch.float16, torch.bfloat16), (torch.bfloat16, torch.float16)]
)
def test_fp8_non_bf16_source_or_compute_stays_on_cpu_without_probe(
    tmp_path, monkeypatch, source_dtype, compute_dtype
) -> None:
    path, model = _source_model(tmp_path, torch.ones((4, 8), dtype=source_dtype), "non-bf16.safetensors")
    _qualify_windows_n1x(monkeypatch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: pytest.fail("must not query CUDA"))
    _set_free_memory(monkeypatch, lambda _device: pytest.fail("must not query memory"))
    encoder_calls = _record_encoder(monkeypatch)

    result = _read(path, model, device=torch.device("cuda:2"), dtype=compute_dtype)

    assert result is not None
    assert [encode_device for _, encode_device in encoder_calls] == [torch.device("cpu")]


def test_fp8_cpu_path_never_probes_cuda(tmp_path, monkeypatch) -> None:
    path, model = _source_model(tmp_path, torch.ones((4, 8), dtype=torch.bfloat16), "cpu.safetensors")
    _qualify_windows_n1x(monkeypatch)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: pytest.fail("must not probe CUDA"))
    _set_free_memory(monkeypatch, lambda _device: pytest.fail("must not probe CUDA memory"))
    encoder_calls = _record_encoder(monkeypatch)

    result = _read(path, model, device=torch.device("cpu"))

    assert result is not None
    assert [encode_device for _, encode_device in encoder_calls] == [torch.device("cpu")]


@pytest.mark.parametrize("build", ["windows", "linux"])
def test_fp8_host_admission_replans_all_gpu_candidates_on_cpu_before_read(tmp_path, monkeypatch, build) -> None:
    path, model = _cuda_planned_fixture(tmp_path, monkeypatch, build)
    events = []
    _track_tensor_reads(monkeypatch, events)
    admissions = []
    encoder_calls = _record_encoder(monkeypatch)

    def reserve(_cache_bytes, *, host_bytes_needed):
        events.append(("reserve", str(host_bytes_needed)))
        admissions.append(host_bytes_needed)
        if len(admissions) == 1:
            raise MemoryError("integrated CUDA peak does not fit")

    result = _read(path, model, device=torch.device("cuda:1"), reserve=reserve)

    assert result is not None
    assert len(admissions) == 2 and admissions[1] < admissions[0]
    assert [encode_device for _, encode_device in encoder_calls] == [torch.device("cpu")]
    assert [event[0] for event in events] == ["open", "reserve", "reserve", "read"]


def test_fp8_host_fallback_releases_each_encoder_input_before_next_source_read(tmp_path, monkeypatch) -> None:
    first = torch.ones((4, 8), dtype=torch.bfloat16)
    second = torch.full((4, 8), 2, dtype=torch.bfloat16)
    path = tmp_path / "two-sources.safetensors"
    save_file({"attention.proj.weight": first, "attention.out.weight": second}, path)
    model = torch.nn.Module()
    _add_linear(model, 4, 8)
    model.attention.add_module("out", torch.nn.Linear(8, 4, bias=False))
    _qualify_windows_n1x(monkeypatch)
    _set_free_memory(monkeypatch, lambda _device: 2**40)

    events = []
    encoder_input_refs = []

    def before_read(_key):
        assert all(ref() is None for ref in encoder_input_refs), "the prior encoder input view survived the next read"

    _track_tensor_reads(monkeypatch, events, before_read)
    original_encoder = dense_weights._encode_scaled_fp8_weight

    encoder_devices = []

    def record_input(weight, path, dtype, chunk, encode_device, *args):
        encoder_input_refs.append(weakref.ref(weight))
        encoder_devices.append(encode_device)
        return original_encoder(weight, path, dtype, chunk, encode_device, *args)

    monkeypatch.setattr(dense_weights, "_encode_scaled_fp8_weight", record_input)
    admission_count = 0

    def reserve(_cache_bytes, *, host_bytes_needed):
        nonlocal admission_count
        admission_count += 1
        if admission_count == 1:
            raise MemoryError("integrated CUDA peak does not fit")

    result = _read(path, model, device=torch.device("cuda:1"), reserve=reserve)

    assert result is not None
    assert admission_count == 2
    assert encoder_devices == [torch.device("cpu"), torch.device("cpu")]
    assert len(encoder_input_refs) == 2
    assert all(ref() is None for ref in encoder_input_refs)
    assert sorted(key for action, key in events if action == "read") == [
        "attention.out.weight",
        "attention.proj.weight",
    ]


def test_fp8_cpu_re_admission_refusal_propagates_before_read(tmp_path, monkeypatch) -> None:
    path, model = _cuda_planned_fixture(tmp_path, monkeypatch)
    events = []
    _track_tensor_reads(monkeypatch, events)
    admissions = []

    def reserve(_cache_bytes, *, host_bytes_needed):
        events.append(("reserve", str(host_bytes_needed)))
        admissions.append(host_bytes_needed)
        raise MemoryError("insufficient host memory")

    with pytest.raises(MemoryError, match="insufficient host memory"):
        _read(path, model, device=torch.device("cuda:1"), reserve=reserve)

    assert len(admissions) == 2 and admissions[1] < admissions[0]
    assert [event[0] for event in events] == ["open", "reserve", "reserve"]


@pytest.mark.slow
@pytest.mark.skipif(
    not (
        (platform.system() == "Windows" and platform.machine() in {"ARM64", "aarch64"})
        or (platform.system() == "Linux" and platform.machine() == "aarch64")
    ),
    reason="requires a native integrated-CUDA build and device",
)
def test_fp8_cuda_codes_and_scale_match_cpu_for_ties_and_signed_zero() -> None:
    windows_n1x = is_windows_n1x_build()
    if not (windows_n1x or is_linux_gb10_build()) or not torch.cuda.is_available():
        pytest.skip("requires the qualified Windows N1X or Linux GB10 CUDA build")
    device = torch.device("cuda", torch.cuda.current_device())
    properties = torch.cuda.get_device_properties(device)
    if (
        (properties.major, properties.minor) != (12, 1)
        or not bool(getattr(properties, "is_integrated", False))
        or (is_linux_gb10_build() and properties.name != "NVIDIA GB10")
    ):
        pytest.skip("requires the qualified integrated SM 12.1 NVIDIA CUDA device")
    # Scale is exactly one. 1.0625 is the tie between adjacent E4M3 values 1 and 1.125.
    weight = torch.tensor(
        [[448.0, -448.0, 1.0625, -1.0625], [0.0, -0.0, 0.001953125, -0.001953125]], dtype=torch.bfloat16
    )
    cpu_codes, cpu_scale = dense_weights._encode_scaled_fp8_weight(
        weight, "attention.proj", torch.bfloat16, 1, torch.device("cpu")
    )
    cuda_codes, cuda_scale = dense_weights._encode_scaled_fp8_weight(
        weight, "attention.proj", torch.bfloat16, 1, device
    )

    assert cpu_codes is not None and cuda_codes is not None
    # Literal E4M3FN bytes independently fix the tie and signed-zero cases.
    expected_codes = torch.tensor([0x7E, 0xFE, 0x38, 0xB8, 0x00, 0x80, 0x01, 0x81], dtype=torch.uint8)
    expected_scale = torch.tensor(1.0, dtype=torch.float32)
    assert torch.equal(cpu_codes.view(torch.uint8).flatten(), expected_codes)
    assert torch.equal(cuda_codes.view(torch.uint8).flatten(), expected_codes)
    assert torch.equal(cpu_codes.view(torch.uint8), cuda_codes.view(torch.uint8))
    assert torch.equal(cpu_scale, expected_scale)
    assert torch.equal(cuda_scale, expected_scale)
