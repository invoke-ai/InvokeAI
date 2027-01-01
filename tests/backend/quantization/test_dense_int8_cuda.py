"""The opt-in integrated-CUDA INT8 load encoder is an all-or-CPU plan."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.backend.model_manager import memory_capacity
from invokeai.backend.quantization import dense_weights
from invokeai.backend.quantization.int8_convrot import CONVROT_GROUP_SIZE, Int8ConvrotPayload
from invokeai.backend.util import nvml
from tests.backend.quantization.int8_cuda_cases import INT8_CUDA_CHUNKS


@pytest.fixture(autouse=True)
def integrated_cuda_plan(monkeypatch):
    monkeypatch.setattr(dense_weights, "is_discrete_cuda_build", lambda: False)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("unexpected CUDA initialization"))
    monkeypatch.setattr(
        dense_weights,
        "detect_int8_rotation",
        lambda: pytest.fail("the dedicated CPU rotation probe ran on another route"),
    )


def _metadata_model(shapes: dict[str, tuple[int, int]]) -> tuple[torch.nn.Module, dict, dict]:
    model = torch.nn.Module()
    attention = torch.nn.Module()
    model.add_module("attention", attention)
    output_views = {}
    by_raw = {}
    for name, (rows, cols) in shapes.items():
        attention.add_module(name, torch.nn.Linear(cols, rows, bias=False, device="meta", dtype=torch.bfloat16))
        key = f"attention.{name}.weight"
        view = dense_weights._OutputView(
            key=key,
            raw_key=key,
            shape=(rows, cols),
            dtype=torch.bfloat16,
            stride=(cols, 1),
            storage_offset=0,
            start=0,
            end=rows * cols * torch.bfloat16.itemsize,
            contiguous=True,
        )
        output_views[key] = view
        by_raw[key] = [view]
    return model, output_views, by_raw


def _select(monkeypatch, shapes, free_bytes=None, *, device=torch.device("cuda")):
    model, output_views, by_raw = _metadata_model(shapes)
    if free_bytes is not None:
        monkeypatch.setattr(dense_weights, "_cuda_conversion_memory_free", lambda *_args: free_bytes)
    return dense_weights._select_candidates(
        model,
        output_views,
        by_raw,
        frozenset({"attention"}),
        (),
        device,
        "int8",
        torch.bfloat16,
    )[0]


@pytest.mark.parametrize("unsupported", [(1025, 4096), (3072, 6144)], ids=["tail", "unqualified-multiple"])
def test_int8_cuda_plan_requires_every_eligible_layer_to_fit(monkeypatch, unsupported) -> None:
    queried = []
    monkeypatch.setattr(
        dense_weights,
        "_cuda_conversion_memory_free",
        lambda *_args: queried.append(True) or 2**40,
    )

    candidates = _select(monkeypatch, {"good": (2048, 2048), "unsupported": unsupported, "krea": (1536, 6144)})

    assert len(candidates) == 3
    assert all(candidate.encode_device.type == "cpu" for candidate in candidates)
    assert all(candidate.row_chunk == dense_weights._INT8_ROW_CHUNK for candidate in candidates)
    assert not queried


def test_int8_cuda_plan_charges_both_shared_copies_and_the_qualified_row_chunk(monkeypatch) -> None:
    shapes = {"small": (3840, 3840), "large": (16384, 6144)}
    # BF16 source, INT8 codes and FP32 scales coexist on both devices. Only the CUDA chunk needs scratch.
    source_and_payload = 16384 * (6144 * 3 + 4)
    scratch = 512 * 6144 * 64 + 256**2 * 4
    peak = 2 * source_and_payload + scratch
    required_free = peak + 512 * 2**20

    candidates = _select(monkeypatch, shapes, required_free - 1)
    assert [candidate.encode_device.type for candidate in candidates] == ["cpu", "cpu"]
    for free in (required_free, required_free + 1):
        candidates = _select(monkeypatch, shapes, free)
        assert [candidate.encode_device.type for candidate in candidates] == ["cuda", "cuda"]
        assert candidates[1].cuda_peak_bytes == peak
        assert candidates[1].host_scratch_bytes == source_and_payload + scratch


def test_int8_cuda_plan_uses_one_memory_headroom_decision_for_all_layers(monkeypatch) -> None:
    candidates = _select(
        monkeypatch,
        {"first": (2048, 2048), "second": (4096, 2048)},
        2**40,
    )

    assert len(candidates) == 2
    assert all(candidate.encode_device.type == "cuda" for candidate in candidates)
    assert all(candidate.row_chunk == 2048 for candidate in candidates)

    candidates = _select(
        monkeypatch,
        {"first": (2048, 2048), "second": (4096, 2048)},
        804 * 2**20,
    )

    assert all(candidate.encode_device.type == "cpu" for candidate in candidates)
    free_bytes = 804 * 2**20
    required = []
    for rows in (2048, 4096):
        cols = 2048
        source = rows * cols * torch.bfloat16.itemsize
        codes = rows * cols
        scales = rows * torch.float32.itemsize
        scratch = 4_194_304 * dense_weights._SCRATCH_BYTES_PER_ELEMENT + CONVROT_GROUP_SIZE**2 * 4
        peak = 2 * source + 2 * codes + 2 * scales + scratch
        required.append(peak + max(dense_weights._CUDA_HEADROOM_SLACK, peak // 4))
    assert required[0] < free_bytes < required[1]


def test_int8_cuda_plan_skips_probe_when_input_exceeds_staging_cap(monkeypatch) -> None:
    queried = []
    monkeypatch.setattr(
        dense_weights,
        "_cuda_conversion_memory_free",
        lambda *_args: queried.append(True) or 2**40,
    )

    candidates = _select(monkeypatch, {"oversize": (16384, 16384)})

    assert len(candidates) == 1
    assert candidates[0].encode_device.type == "cpu"
    assert not queried


def test_int8_cuda_probe_rejects_tf32_and_override_before_legacy_queries(monkeypatch) -> None:
    monkeypatch.setattr(dense_weights, "is_linux_gb10_build", lambda: True)
    monkeypatch.setattr(dense_weights, "is_windows_n1x_build", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(major=12, minor=1, is_integrated=True, name="NVIDIA GB10"),
    )
    matmul = SimpleNamespace(fp32_precision="tf32")
    backends = SimpleNamespace(
        cuda=SimpleNamespace(
            matmul=matmul,
            preferred_blas_library=lambda: SimpleNamespace(name="Cublas"),
        ),
        fp32_precision="tf32",
        cudnn=SimpleNamespace(fp32_precision="tf32"),
    )
    monkeypatch.setattr(dense_weights.torch, "backends", backends)
    monkeypatch.setattr(
        dense_weights.torch,
        "get_float32_matmul_precision",
        lambda: pytest.fail("legacy precision query must not run for an explicit TF32 setting"),
    )
    monkeypatch.setattr(memory_capacity.TorchDevice, "integrated_cuda_memory_free", classmethod(lambda *_: 2**40))

    assert dense_weights._cuda_conversion_memory_free(torch.device("cuda"), "int8") is None

    matmul.fp32_precision = "ieee"
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    assert dense_weights._cuda_conversion_memory_free(torch.device("cuda"), "int8") is None

    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    matmul.fp32_precision = "ieee"
    assert dense_weights._cuda_conversion_memory_free(torch.device("cuda"), "int8") == 2**40

    matmul.fp32_precision = "none"
    assert dense_weights._cuda_conversion_memory_free(torch.device("cuda"), "int8") == 2**40


@pytest.mark.parametrize("build", ["windows", "linux"])
def test_int8_cuda_probe_rejects_a_qualified_but_discrete_device_without_sampling_the_pool(
    monkeypatch, build: str
) -> None:
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    monkeypatch.setattr(dense_weights, "is_linux_gb10_build", lambda: build == "linux")
    monkeypatch.setattr(dense_weights, "is_windows_n1x_build", lambda: build == "windows")
    name = "NVIDIA GB10" if build == "linux" else "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _device: SimpleNamespace(major=12, minor=1, is_integrated=False, name=name),
    )
    monkeypatch.setattr(
        torch,
        "backends",
        SimpleNamespace(
            cuda=SimpleNamespace(
                matmul=SimpleNamespace(fp32_precision="ieee"),
                preferred_blas_library=lambda: SimpleNamespace(name="Cublas"),
            )
        ),
    )
    monkeypatch.setattr(
        memory_capacity.TorchDevice,
        "integrated_cuda_memory_free",
        classmethod(lambda *_: pytest.fail("a discrete device must not sample the shared pool")),
    )

    assert dense_weights._cuda_conversion_memory_free(torch.device("cuda:0"), "int8") is None


@pytest.mark.parametrize(
    ("build", "name", "expected"),
    [
        ("windows", "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", True),
        ("windows", None, False),
        ("linux", "NVIDIA GB10", True),
        ("windows", "NVIDIA GB10", False),
        ("linux", "NVIDIA GB10X", False),
        ("unsupported", "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", False),
    ],
    ids=[
        "windows-n1x",
        "windows-missing-name",
        "linux-gb10",
        "windows-wrong-name",
        "linux-wrong-name",
        "unsupported-build",
    ],
)
def test_int8_cuda_plan_uses_qualified_chunks_only_on_supported_integrated_profiles(
    monkeypatch, build: str, name: str | None, expected: bool
) -> None:
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    monkeypatch.setattr(dense_weights, "is_linux_gb10_build", lambda: build == "linux")
    monkeypatch.setattr(dense_weights, "is_windows_n1x_build", lambda: build == "windows")
    properties_devices = []
    memory_devices = []

    def get_properties(device):
        properties_devices.append(device)
        properties = {"major": 12, "minor": 1, "is_integrated": True}
        if name is not None:
            properties["name"] = name
        return SimpleNamespace(**properties)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_properties)
    monkeypatch.setattr(nvml, "driver_version", lambda: pytest.fail("INT8 admission must not query NVML"))
    monkeypatch.setattr(
        torch,
        "backends",
        SimpleNamespace(
            cuda=SimpleNamespace(
                matmul=SimpleNamespace(fp32_precision="ieee"),
                preferred_blas_library=lambda: SimpleNamespace(name="Cublas"),
            )
        ),
    )
    monkeypatch.setattr(
        memory_capacity.TorchDevice,
        "integrated_cuda_memory_free",
        classmethod(lambda _cls, device: memory_devices.append(device) or 2**40),
    )

    device = torch.device("cuda:2")
    projections = INT8_CUDA_CHUNKS.keys() | dense_weights._INT8_CUDA_ROW_CHUNKS.keys()
    shapes = {f"proj{i}": shape for i, shape in enumerate(projections)}
    candidates = _select(monkeypatch, shapes, device=device)

    assert {candidate.shape: candidate.row_chunk for candidate in candidates} == {
        shape: chunk if expected else 256 for shape, chunk in INT8_CUDA_CHUNKS.items()
    }
    assert all(candidate.encode_device == (device if expected else torch.device("cpu")) for candidate in candidates)
    assert all(candidate.int8_rotation is None for candidate in candidates)
    assert properties_devices == ([device] if build in {"windows", "linux"} else [])
    assert memory_devices == ([device] if expected else [])


def test_int8_cuda_host_admission_retries_as_one_cpu_plan_before_reads(tmp_path, monkeypatch) -> None:
    weight = torch.ones((2048, 2048), dtype=torch.bfloat16)
    path = tmp_path / "int8-admission.safetensors"
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    model.add_module("attention", torch.nn.Module())
    model.attention.add_module("proj", torch.nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16))
    monkeypatch.setattr(dense_weights, "_cuda_conversion_memory_free", lambda *_args: 2**40)
    monkeypatch.setattr(dense_weights, "_int8_decoded_fits_dtype", lambda *_args: True)
    encoded = []

    def encode(source, _path, _dtype, row_chunk, *args, encode_device=None, **kwargs):
        encoded.append((source.device.type, row_chunk, encode_device.type))
        return Int8ConvrotPayload(
            weight=torch.zeros(source.shape, dtype=torch.int8),
            weight_scale=torch.ones(source.shape[0], 1, dtype=torch.float32),
        )

    monkeypatch.setattr(dense_weights, "_encode_int8_weight", encode)
    admissions = []
    events = []

    def reserve(_cache_bytes, *, host_bytes_needed):
        events.append("admit")
        admissions.append(host_bytes_needed)
        if len(admissions) == 1:
            raise MemoryError("GPU staging did not fit the host reservation")

    import safetensors

    original_open = safetensors.safe_open

    class Handle:
        def __init__(self, handle) -> None:
            self.handle = handle

        def get_tensor(self, key):
            events.append("read")
            return self.handle.get_tensor(key)

        def __getattr__(self, name):
            return getattr(self.handle, name)

    class Open:
        def __init__(self, *args, **kwargs) -> None:
            self.context = original_open(*args, **kwargs)

        def __enter__(self):
            return Handle(self.context.__enter__())

        def __exit__(self, *exc):
            return self.context.__exit__(*exc)

    monkeypatch.setattr("safetensors.safe_open", Open)
    result = dense_weights.read_dense_weights(
        path,
        model,
        torch.bfloat16,
        storage="int8",
        device=torch.device("cuda"),
        targets=frozenset({"attention"}),
        skip_patterns=(),
        reserve=reserve,
        select=None,
        convert=None,
    )

    assert result is not None
    assert events[:3] == ["admit", "admit", "read"]
    assert admissions[0] > admissions[1]
    assert encoded == [("cpu", dense_weights._INT8_ROW_CHUNK, "cpu")]
    cpu_scratch = (
        dense_weights._INT8_ROW_CHUNK * 2048 * dense_weights._SCRATCH_BYTES_PER_ELEMENT
        + CONVROT_GROUP_SIZE**2 * torch.float32.itemsize
    )
    assert admissions[1] >= weight.numel() * weight.element_size() + cpu_scratch


def test_int8_reader_uses_cpu_for_all_layers_when_one_shape_has_a_tail(tmp_path, monkeypatch) -> None:
    weights = {
        "attention.full.weight": torch.ones((2048, 2048), dtype=torch.bfloat16),
        "attention.tail.weight": torch.ones((1025, 4096), dtype=torch.bfloat16),
    }
    path = tmp_path / "int8-mixed-shapes.safetensors"
    save_file(weights, path)
    model = torch.nn.Module()
    model.add_module("attention", torch.nn.Module())
    model.attention.add_module("full", torch.nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16))
    model.attention.add_module("tail", torch.nn.Linear(4096, 1025, bias=False, dtype=torch.bfloat16))
    monkeypatch.setattr(
        dense_weights,
        "_cuda_conversion_memory_free",
        lambda *_args: pytest.fail("metadata rejection must happen before the CUDA probe"),
    )
    monkeypatch.setattr(dense_weights, "_int8_decoded_fits_dtype", lambda *_args: True)
    encoded = []

    def encode(source, _path, _dtype, row_chunk, *args, encode_device=None, **kwargs):
        encoded.append((source.device.type, row_chunk, encode_device.type))
        return Int8ConvrotPayload(
            weight=torch.zeros(source.shape, dtype=torch.int8),
            weight_scale=torch.ones(source.shape[0], 1, dtype=torch.float32),
        )

    monkeypatch.setattr(dense_weights, "_encode_int8_weight", encode)
    result = dense_weights.read_dense_weights(
        path,
        model,
        torch.bfloat16,
        storage="int8",
        device=torch.device("cuda"),
        targets=frozenset({"attention"}),
        skip_patterns=(),
        reserve=lambda *_args, **_kwargs: None,
        select=None,
        convert=None,
    )

    assert result is not None
    assert encoded == [("cpu", dense_weights._INT8_ROW_CHUNK, "cpu")] * 2


@pytest.mark.parametrize(
    "message", ["CUDA allocation failed", "CUDA error: operation not supported"], ids=["unknown", "unsupported"]
)
def test_int8_integrated_cuda_failure_after_admission_propagates_without_cpu_retry(
    tmp_path, monkeypatch, message
) -> None:
    weight = torch.ones((2048, 2048), dtype=torch.bfloat16)
    path = tmp_path / "int8-error.safetensors"
    save_file({"attention.proj.weight": weight}, path)
    model = torch.nn.Module()
    model.add_module("attention", torch.nn.Module())
    model.attention.add_module("proj", torch.nn.Linear(2048, 2048, bias=False, dtype=torch.bfloat16))
    monkeypatch.setattr(dense_weights, "_cuda_conversion_memory_free", lambda *_args: 2**40)
    admissions = []

    def reserve(_cache_bytes, *, host_bytes_needed):
        admissions.append(host_bytes_needed)

    attempts = []

    def fail(*_args, encode_device=None, **_kwargs):
        attempts.append(encode_device)
        raise RuntimeError(message)

    monkeypatch.setattr(dense_weights, "_encode_int8_weight", fail)
    with pytest.raises(RuntimeError, match=message):
        dense_weights.read_dense_weights(
            path,
            model,
            torch.bfloat16,
            storage="int8",
            device=torch.device("cuda"),
            targets=frozenset({"attention"}),
            skip_patterns=(),
            reserve=reserve,
            select=None,
            convert=None,
        )
    assert len(admissions) == 1
    assert attempts == [torch.device("cuda")]


@pytest.mark.parametrize("unified", [True, False])
def test_nvfp4_cuda_plan_charges_host_scratch_only_when_host_temporaries_share_the_pool(
    monkeypatch, unified: bool
) -> None:
    monkeypatch.setattr(dense_weights, "conversion_driver_free", lambda _device: (2**40, unified))
    model, output_views, by_raw = _metadata_model({"proj": (2048, 2048)})

    candidates = dense_weights._select_candidates(
        model,
        output_views,
        by_raw,
        frozenset({"attention"}),
        (),
        torch.device("cuda"),
        "nvfp4",
        torch.bfloat16,
    )[0]

    assert [candidate.encode_device.type for candidate in candidates] == ["cuda"]
    source_bytes = 2048 * 2048 * torch.bfloat16.itemsize
    assert (candidates[0].host_scratch_bytes > source_bytes) is unified
    assert (candidates[0].host_scratch_bytes == 0) is not unified
