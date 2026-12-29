import logging
import platform
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.backend.quantization import dense_weights
from invokeai.backend.quantization.int8_convrot import Int8Rotation
from invokeai.backend.util import logging as invokeai_logging

_MIB = 2**20
_DEVICE = torch.device("cuda:3")
_TOTAL_BYTES = 12 * 2**30 - _MIB // 2


@pytest.fixture
def rtx3060(monkeypatch):
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "release", lambda: "6.18.58.1-microsoft-standard-WSL2")
    monkeypatch.setattr(torch, "__version__", "2.14.1+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("unexpected CUDA initialization"))
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    properties = SimpleNamespace(
        name="NVIDIA GeForce RTX 3060", major=8, minor=6, total_memory=_TOTAL_BYTES, is_integrated=0
    )
    matmul = SimpleNamespace(fp32_precision="ieee")
    blas = SimpleNamespace(name="Cublas")
    monkeypatch.setattr(
        torch, "backends", SimpleNamespace(cuda=SimpleNamespace(matmul=matmul, preferred_blas_library=lambda: blas))
    )
    card = SimpleNamespace(
        properties=properties,
        free=2**30,
        properties_calls=[],
        memory_calls=[],
        matmul=matmul,
        blas=blas,
        rotation=Int8Rotation.FULL,
        detection_after_memory_queries=[],
    )

    def get_device_properties(device):
        card.properties_calls.append(device)
        return card.properties

    def mem_get_info(device):
        card.memory_calls.append(device)
        return card.free, card.properties.total_memory

    def detect_int8_rotation():
        card.detection_after_memory_queries.append(len(card.memory_calls))
        return card.rotation

    monkeypatch.setattr(torch.cuda, "get_device_properties", get_device_properties)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(dense_weights, "detect_int8_rotation", detect_int8_rotation)
    return card


def _meta_model(shapes):
    model = torch.nn.Module()
    model.attention = torch.nn.Module()
    for name, (rows, cols) in shapes.items():
        model.attention.add_module(name, torch.nn.Linear(cols, rows, bias=False, device="meta"))
    return model


def _plan(monkeypatch, shapes, storage, *, raw_shapes=None, convert=None, device=_DEVICE):
    if raw_shapes is None:
        raw_shapes = {f"attention.{name}.weight": shape for name, shape in shapes.items()}

    def get_slice(key):
        return SimpleNamespace(get_dtype=lambda: "BF16", get_shape=lambda: raw_shapes[key])

    header = SimpleNamespace(keys=raw_shapes.keys, metadata=lambda: None, get_slice=get_slice)
    monkeypatch.setattr("safetensors.safe_open", lambda *_args, **_kwargs: nullcontext(header))
    plan = dense_weights.plan_dense_weights(
        Path("weights.safetensors"),
        _meta_model(shapes),
        torch.bfloat16,
        device=device,
        storage=storage,
        targets=frozenset({"attention"}),
        skip_patterns=(),
        select=None,
        convert=convert,
    )
    assert plan.available
    return plan


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
@pytest.mark.parametrize(
    ("field", "value", "queried"),
    [
        ("system", "Windows", False),
        ("machine", "riscv64", False),
        ("release", "6.18.58-generic", False),
        ("torch", "2.14.1+cu131", False),
        ("cuda", "13.1", False),
        ("hip", "7.1", False),
        ("name", "NVIDIA GeForce RTX 3060 Ti", True),
        ("minor", 0, True),
        ("total_memory", 8 * 2**30, True),
        ("is_integrated", None, True),
        ("is_integrated", 1, True),
    ],
)
def test_unqualified_rtx3060_profiles_use_cpu_before_sampling_free_vram(
    monkeypatch, rtx3060, field, value, queried, storage
):
    if field in ("system", "machine", "release"):
        monkeypatch.setattr(platform, field, lambda: value)
    elif field == "torch":
        monkeypatch.setattr(torch, "__version__", value)
    elif field in ("cuda", "hip"):
        monkeypatch.setattr(torch.version, field, value)
    else:
        setattr(rtx3060.properties, field, value)

    plan = _plan(monkeypatch, {"proj": (2048, 2048)}, storage)

    assert plan._candidates[0].encode_device.type == "cpu"
    assert rtx3060.properties_calls == ([_DEVICE] if queried else [])
    assert rtx3060.memory_calls == []
    assert rtx3060.detection_after_memory_queries == []


def test_fp8_dedicated_plan_uses_per_tensor_transfer_threshold_and_free_vram(monkeypatch, rtx3060):
    shapes = {"threshold": (512, 2048), "just_above": (513, 2048), "larger": (2048, 1024)}
    # The smallest GPU transfer fits exactly, with independent space for codes, scale, row scratch and slack.
    rtx3060.free = 513 * 2048 * (2 + 1 + 64) + 4 + 512 * _MIB
    plan = _plan(monkeypatch, shapes, "fp8_invokeai")

    assert {candidate.path: candidate.encode_device.type for candidate in plan._candidates} == {
        "attention.threshold": "cpu",
        "attention.just_above": "cuda",
        "attention.larger": "cpu",
    }
    assert rtx3060.properties_calls == rtx3060.memory_calls == [_DEVICE]

    plan = _plan(monkeypatch, {"threshold": shapes["threshold"]}, "fp8_invokeai")

    assert plan._candidates[0].encode_device.type == "cpu"
    assert rtx3060.properties_calls == rtx3060.memory_calls == [_DEVICE]
    assert rtx3060.detection_after_memory_queries == []


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
def test_fused_projection_gpu_plan_caps_each_device_transfer_and_accounts_for_full_host_source(
    monkeypatch, rtx3060, storage
):
    def split(weights):
        first, second = weights["qkv.weight"].chunk(2)
        return {"attention.q.weight": first, "attention.k.weight": second}

    rtx3060.free = 2**31
    plan = _plan(
        monkeypatch,
        {"q": (8192, 16384), "k": (8192, 16384)},
        storage,
        raw_shapes={"qkv.weight": (16384, 16384)},
        convert=split,
    )

    assert plan._largest_source_bytes == 512 * _MIB
    assert all(candidate.encode_device == _DEVICE for candidate in plan._candidates)
    assert rtx3060.properties_calls == rtx3060.memory_calls == [_DEVICE]


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
def test_projection_above_cuda_staging_limit_uses_cpu_without_querying_cuda(monkeypatch, rtx3060, storage):
    plan = _plan(monkeypatch, {"oversized": (8448, 16384)}, storage)

    assert plan._candidates[0].encode_device.type == "cpu"
    assert rtx3060.properties_calls == rtx3060.memory_calls == []
    assert rtx3060.detection_after_memory_queries == []


def test_fp8_dedicated_read_reserves_host_source_and_outputs_separately(tmp_path, monkeypatch, rtx3060, capsys):
    weights = {
        "attention.small.weight": torch.ones((4, 64), dtype=torch.bfloat16),
        "attention.large.weight": torch.full((513, 2048), 0.5, dtype=torch.bfloat16),
        "attention.protected.weight": torch.ones((8, 64), dtype=torch.bfloat16),
    }
    path = tmp_path / "weights.safetensors"
    save_file(weights, path)
    model = _meta_model({key.split(".")[1]: value.shape for key, value in weights.items()})
    original_encoder = dense_weights._encode_scaled_fp8_weight
    encoded = {}

    def encode(weight, path, dtype, rows, device, *args):
        encoded[path] = device
        return original_encoder(weight, path, dtype, rows, torch.device("cpu"), *args)

    monkeypatch.setattr(dense_weights, "_encode_scaled_fp8_weight", encode)
    admission = []
    monkeypatch.setenv("INVOKEAI_LOG_LEVEL", "debug")
    monkeypatch.setattr(
        invokeai_logging, "get_config", lambda: InvokeAIAppConfig(log_handlers=["console"], log_format="plain")
    )
    monkeypatch.setattr(invokeai_logging.InvokeAILogger, "loggers", {})
    logger = logging.getLogger(dense_weights.__name__)
    previous_level = logger.level
    monkeypatch.setattr(logger, "handlers", [])
    try:
        result = dense_weights.read_dense_weights(
            path,
            model,
            torch.bfloat16,
            device=_DEVICE,
            storage="fp8_invokeai",
            targets=frozenset({"attention"}),
            skip_patterns=("protected",),
            reserve=lambda _, *, host_bytes_needed: admission.append(host_bytes_needed),
            select=None,
            convert=None,
        )
    finally:
        logger.setLevel(previous_level)

    assert result is not None
    assert encoded == {"attention.large": _DEVICE, "attention.small": torch.device("cpu")}
    assert result.generated_fp8 == {"attention.small", "attention.large"}
    assert torch.equal(result.state_dict["attention.protected.weight"], weights["attention.protected.weight"])
    host_peak = 513 * 2048 * (2 + 1) + 4 + 4 * 64 * (1 + 64) + 4 + 8 * 64 * 2
    assert admission == [host_peak]
    debug_records = [line for line in capsys.readouterr().err.splitlines() if "Dense storage plan" in line]
    assert len(debug_records) == 1
    assert "::DEBUG" in debug_records[0]
    cuda_peak = 513 * 2048 * (2 + 1 + 64) + 4
    assert f"cpu_layers=1 cuda_layers=1 host_peak_bytes={host_peak} cuda_peak_bytes={cuda_peak}" in debug_records[0]


@pytest.mark.parametrize("rotation", list(Int8Rotation), ids=lambda rotation: rotation.value)
def test_int8_dedicated_plan_selects_verified_chunks_and_rotation_for_the_entire_model(monkeypatch, rtx3060, rotation):
    chunks = {
        (2048, 2048): 2048,
        (4096, 4096): 1024,
        (4096, 8192): 512,
        (8192, 16384): 256,
        (2560, 2560): 1280,
        (6912, 2560): 1152,
        (3840, 3840): 640,
        (10240, 3840): 640,
        (2560, 6912): 512,
        (6144, 6144): 512,
        (1536, 6144): 512,
        (16384, 6144): 512,
        (3840, 10240): 256,
    }
    shapes = {f"proj{i}": shape for i, shape in enumerate(chunks)}
    rtx3060.free = (256 + 128 + 256 + 512) * _MIB + 8192 * 4 + 256**2 * 4
    rtx3060.rotation = rotation
    plan = _plan(monkeypatch, shapes, "int8")

    assert all(
        candidate.encode_device == _DEVICE
        and candidate.row_chunk == chunks[candidate.shape]
        and candidate.int8_rotation is rotation
        for candidate in plan._candidates
    )
    assert rtx3060.properties_calls == rtx3060.memory_calls == [_DEVICE]
    assert rtx3060.detection_after_memory_queries == [1]

    rtx3060.free -= 1
    plan = _plan(monkeypatch, shapes, "int8")

    assert all(candidate.encode_device.type == "cpu" for candidate in plan._candidates)
    assert rtx3060.properties_calls == rtx3060.memory_calls == [_DEVICE, _DEVICE]
    assert rtx3060.detection_after_memory_queries == [1]


def test_int8_unrecognized_cpu_rotation_uses_normal_cpu_memory_plan_for_every_layer(monkeypatch, rtx3060):
    shapes = {"first": (2560, 2560), "second": (6912, 2560)}
    rtx3060.rotation = None
    reference = _plan(monkeypatch, shapes, "int8", device=torch.device("cpu"))
    assert rtx3060.detection_after_memory_queries == []

    plan = _plan(monkeypatch, shapes, "int8")

    assert plan._candidates == reference._candidates
    assert plan._max_encoder_scratch == reference._max_encoder_scratch
    assert rtx3060.properties_calls == rtx3060.memory_calls == [_DEVICE]
    assert rtx3060.detection_after_memory_queries == [1]


@pytest.mark.parametrize("shape", [(2561, 2560), (2049, 2048)])
def test_int8_one_unverified_projection_keeps_all_conversions_on_cpu(monkeypatch, rtx3060, shape):
    plan = _plan(monkeypatch, {"verified": (2560, 2560), "unverified": shape}, "int8")

    assert all(candidate.encode_device.type == "cpu" for candidate in plan._candidates)
    assert rtx3060.properties_calls == rtx3060.memory_calls == []
    assert rtx3060.detection_after_memory_queries == []


@pytest.mark.parametrize("setting", ["precision", "blas", "override"])
def test_int8_dedicated_plan_requires_ieee_fp32_cublas(monkeypatch, rtx3060, setting):
    if setting == "precision":
        rtx3060.matmul.fp32_precision = "tf32"
    elif setting == "blas":
        rtx3060.blas.name = "Cublaslt"
    else:
        monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")

    plan = _plan(monkeypatch, {"proj": (2560, 2560)}, "int8")

    assert plan._candidates[0].encode_device.type == "cpu"
    assert rtx3060.properties_calls == rtx3060.memory_calls == []
    assert rtx3060.detection_after_memory_queries == []


@pytest.mark.parametrize("scenario", ["qualified", "unknown", "host-retry"])
def test_int8_dedicated_read_uses_the_selected_rotation_or_cpu_reference(tmp_path, monkeypatch, rtx3060, scenario):
    shape = (128, 256)
    monkeypatch.setitem(dense_weights._INT8_RTX3060_ROW_CHUNKS, shape, 128)
    # Simulate a higher CUDA host estimate so the reader can retry with a smaller CPU reservation.
    monkeypatch.setattr(dense_weights, "_hadamard_build_peak_bytes", lambda _size: 3 * _MIB)
    rtx3060.rotation = None if scenario == "unknown" else Int8Rotation.HALVES
    values = {"first": 1.0, "second": -0.5}
    path = tmp_path / "weights.safetensors"
    save_file(
        {f"attention.{name}.weight": torch.full(shape, v, dtype=torch.bfloat16) for name, v in values.items()}, path
    )
    real_to = torch.Tensor.to
    real_encode = dense_weights.quantize_dense_to_int8convrot
    transfers = []
    encodes = []
    admissions = []

    def transfer(source, *args, **kwargs):
        if args == (_DEVICE,):
            transfers.append(source.shape)
            return source
        return real_to(source, *args, **kwargs)

    def encode(source, name, **kwargs):
        encodes.append((name, kwargs["cuda_candidate"], kwargs["rotation_strategy"]))
        return real_encode(source, name, **kwargs)

    def reserve(_cache_bytes, *, host_bytes_needed):
        admissions.append(host_bytes_needed)
        if scenario == "host-retry" and len(admissions) == 1:
            raise MemoryError("dedicated staging did not fit the host reservation")

    monkeypatch.setattr(torch.Tensor, "to", transfer)
    monkeypatch.setattr(dense_weights, "quantize_dense_to_int8convrot", encode)
    result = dense_weights.read_dense_weights(
        path,
        _meta_model(dict.fromkeys(values, shape)),
        torch.bfloat16,
        device=_DEVICE,
        storage="int8",
        targets=frozenset({"attention"}),
        skip_patterns=(),
        reserve=reserve,
        select=None,
        convert=None,
    )

    assert rtx3060.detection_after_memory_queries == [1]
    use_cuda = scenario == "qualified"
    rotation = Int8Rotation.HALVES if use_cuda else Int8Rotation.FULL
    assert transfers == ([shape] * len(values) if use_cuda else [])
    assert encodes == [(f"attention.{name}", use_cuda, rotation) for name in values]
    assert len(admissions) == (2 if scenario == "host-retry" else 1)
    if scenario == "host-retry":
        assert admissions[0] > admissions[1]
    assert result is not None
    for name, value in values.items():
        assert torch.equal(
            result.state_dict[f"attention.{name}.weight"],
            torch.full(shape, 127 if value > 0 else -127, dtype=torch.int8),
        )
        assert torch.equal(
            result.state_dict[f"attention.{name}.weight_scale"],
            torch.full((shape[0], 1), abs(value) / 127, dtype=torch.float32),
        )
