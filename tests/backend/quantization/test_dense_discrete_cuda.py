import logging
import platform
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from weakref import ref

import pytest
import torch
from safetensors.torch import save_file

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.backend.quantization import dense_weights, int8_convrot
from invokeai.backend.quantization.int8_convrot import Int8Rotation
from invokeai.backend.util import devices
from invokeai.backend.util import logging as invokeai_logging

_MIB = 2**20
_DEVICE = torch.device("cuda:3")
_TOTAL_BYTES = 12 * 2**30 - _MIB // 2


@pytest.fixture
def discrete_cuda(monkeypatch):
    monkeypatch.setattr(devices, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(platform, "system", lambda: "Linux")
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(platform, "release", lambda: "6.18.58-generic")
    monkeypatch.setattr(torch, "__version__", "2.14.1+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_80", "sm_86"])
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("unexpected CUDA initialization"))
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    properties = SimpleNamespace(
        name="NVIDIA GeForce RTX 3080", major=8, minor=6, total_memory=_TOTAL_BYTES, is_integrated=0
    )
    matmul = SimpleNamespace(fp32_precision="ieee")
    blas = SimpleNamespace(name="Cublas")
    monkeypatch.setattr(
        torch,
        "backends",
        SimpleNamespace(
            cuda=SimpleNamespace(matmul=matmul, preferred_blas_library=lambda: blas),
            mkldnn=torch.backends.mkldnn,
        ),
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
        probes=[],
        parity=True,
        parity_helper=dense_weights._discrete_cuda_parity,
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

    def verify_parity(device, storage, rotation, check_cancelled):
        card.probes.append((device, storage, rotation, len(card.memory_calls)))
        return card.parity

    monkeypatch.setattr(dense_weights, "_discrete_cuda_parity", verify_parity)
    monkeypatch.setattr(torch.cuda, "get_device_properties", get_device_properties)
    monkeypatch.setattr(torch.cuda, "mem_get_info", mem_get_info)
    monkeypatch.setattr(dense_weights, "detect_int8_rotation", detect_int8_rotation)
    return card


@pytest.fixture
def windows_cuda(monkeypatch, discrete_cuda):
    monkeypatch.setattr(devices, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(platform, "machine", lambda: "AMD64")
    discrete_cuda.free = 1500 * _MIB
    discrete_cuda.nvml_free = 1500 * _MIB
    discrete_cuda.nvml_calls = []

    def free_memory(device):
        discrete_cuda.nvml_calls.append(device)
        return discrete_cuda.nvml_free

    monkeypatch.setattr(devices.nvml, "free_memory", free_memory)
    return discrete_cuda


def _meta_model(shapes):
    model = torch.nn.Module()
    model.attention = torch.nn.Module()
    for name, (rows, cols) in shapes.items():
        model.attention.add_module(name, torch.nn.Linear(cols, rows, bias=False, device="meta"))
    return model


def _plan(monkeypatch, shapes, storage, *, raw_shapes=None, dtypes=None, convert=None, device=_DEVICE):
    if raw_shapes is None:
        raw_shapes = {f"attention.{name}.weight": shape for name, shape in shapes.items()}

    dtypes = dtypes or {}

    def get_slice(key):
        return SimpleNamespace(get_dtype=lambda: dtypes.get(key, "BF16"), get_shape=lambda: raw_shapes[key])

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
        ("system", "FreeBSD", False),
        ("machine", "riscv64", False),
        ("torch", "2.14.1+cu131", False),
        ("cuda", "13.1", False),
        ("hip", "7.1", False),
        ("name", "", True),
        ("major", 7, True),
        ("total_memory", 0, True),
        ("is_integrated", None, True),
        ("is_integrated", 1, True),
    ],
)
def test_unqualified_discrete_cuda_uses_cpu_before_sampling_free_vram(
    monkeypatch, discrete_cuda, field, value, queried, storage
):
    if field in ("system", "machine"):
        monkeypatch.setattr(platform, field, lambda: value)
    elif field == "torch":
        monkeypatch.setattr(torch, "__version__", value)
    elif field in ("cuda", "hip"):
        monkeypatch.setattr(torch.version, field, value)
    else:
        setattr(discrete_cuda.properties, field, value)

    plan = _plan(monkeypatch, {"proj": (2048, 2048)}, storage)

    assert plan._candidates[0].encode_device.type == "cpu"
    assert discrete_cuda.properties_calls == ([_DEVICE] if queried else [])
    assert discrete_cuda.memory_calls == []
    assert discrete_cuda.detection_after_memory_queries == []
    assert discrete_cuda.probes == []


@pytest.mark.parametrize(("system", "machine"), [("Linux", "x86_64"), ("Windows", "AMD64")])
def test_fp8_dedicated_plan_uses_per_tensor_transfer_threshold_and_free_vram(
    monkeypatch, discrete_cuda, system, machine
):
    monkeypatch.setattr(platform, "system", lambda: system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    shapes = {"threshold": (512, 2048), "just_above": (513, 2048), "larger": (2048, 1024)}
    # The smallest GPU transfer fits exactly, with independent space for codes, scale, row scratch and slack.
    discrete_cuda.free = 513 * 2048 * (2 + 1 + 64) + 4 + 512 * _MIB
    plan = _plan(monkeypatch, shapes, "fp8_invokeai")

    assert {candidate.path: candidate.encode_device.type for candidate in plan._candidates} == {
        "attention.threshold": "cpu",
        "attention.just_above": "cuda",
        "attention.larger": "cpu",
    }
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == [_DEVICE, _DEVICE]
    assert discrete_cuda.probes == [(_DEVICE, "fp8_invokeai", None, 1)]

    plan = _plan(monkeypatch, {"threshold": shapes["threshold"]}, "fp8_invokeai")

    assert plan._candidates[0].encode_device.type == "cpu"
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == [_DEVICE, _DEVICE]
    assert discrete_cuda.detection_after_memory_queries == []


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
@pytest.mark.parametrize("during_parity", [False, True], ids=["preflight", "after-parity"])
def test_windows_cuda_plan_checks_card_wide_free_vram_before_and_after_parity(
    monkeypatch, windows_cuda, storage, during_parity
):
    if during_parity:
        verify_parity = dense_weights._discrete_cuda_parity

        def allocate_during_parity(*args):
            passed = verify_parity(*args)
            windows_cuda.nvml_free = 900 * _MIB
            return passed

        monkeypatch.setattr(dense_weights, "_discrete_cuda_parity", allocate_during_parity)
    else:
        windows_cuda.nvml_free = 900 * _MIB

    plan = _plan(monkeypatch, {"proj": (8192, 16384)}, storage)

    assert plan._candidates[0].encode_device.type == "cpu"
    assert len(windows_cuda.probes) == int(during_parity)
    assert windows_cuda.memory_calls == windows_cuda.nvml_calls == [_DEVICE] * (1 + during_parity)


@pytest.mark.parametrize(("storage", "overhead"), [("fp8_invokeai", 4), ("int8", (8192 + 256**2) * 4)])
def test_windows_cuda_plan_applies_one_margin_to_the_lower_available_reading(
    monkeypatch, windows_cuda, storage, overhead
):
    shapes = {"proj": (8192, 16384)}
    # BF16 source, packed weights, row scratch, and a single 512 MiB safety margin.
    required_free = (256 + 128 + 256 + 512) * _MIB + overhead
    windows_cuda.nvml_free = required_free - 1
    assert _plan(monkeypatch, shapes, storage)._candidates[0].encode_device.type == "cpu"

    for free in (required_free, required_free + 1):
        windows_cuda.nvml_free = free
        assert _plan(monkeypatch, shapes, storage)._candidates[0].encode_device == _DEVICE

    windows_cuda.free = required_free - 1
    assert _plan(monkeypatch, shapes, storage)._candidates[0].encode_device.type == "cpu"

    windows_cuda.nvml_free = None
    windows_cuda.free = required_free
    assert _plan(monkeypatch, shapes, storage)._candidates[0].encode_device == _DEVICE


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
def test_fused_projection_gpu_plan_caps_each_device_transfer_and_accounts_for_full_host_source(
    monkeypatch, discrete_cuda, storage
):
    def split(weights):
        first, second = weights["qkv.weight"].chunk(2)
        return {"attention.q.weight": first, "attention.k.weight": second}

    discrete_cuda.free = 2**31
    plan = _plan(
        monkeypatch,
        {"q": (8192, 16384), "k": (8192, 16384)},
        storage,
        raw_shapes={"qkv.weight": (16384, 16384)},
        convert=split,
    )

    assert plan._largest_source_bytes == 512 * _MIB
    assert all(candidate.encode_device == _DEVICE for candidate in plan._candidates)
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == [_DEVICE, _DEVICE]


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
def test_projection_above_cuda_staging_limit_uses_cpu_without_querying_cuda(monkeypatch, discrete_cuda, storage):
    plan = _plan(monkeypatch, {"oversized": (8448, 16384)}, storage)

    assert plan._candidates[0].encode_device.type == "cpu"
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == []
    assert discrete_cuda.detection_after_memory_queries == []


def test_fp8_dedicated_read_reserves_host_source_and_outputs_separately(tmp_path, monkeypatch, discrete_cuda, capsys):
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
def test_int8_dedicated_plan_selects_verified_chunks_and_rotation_for_the_entire_model(
    monkeypatch, discrete_cuda, rotation
):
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
    discrete_cuda.free = (256 + 128 + 256 + 512) * _MIB + 8192 * 4 + 256**2 * 4
    discrete_cuda.rotation = rotation
    plan = _plan(monkeypatch, shapes, "int8")

    assert all(
        candidate.encode_device == _DEVICE
        and candidate.row_chunk == chunks[candidate.shape]
        and candidate.int8_rotation is rotation
        for candidate in plan._candidates
    )
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == [_DEVICE, _DEVICE]
    assert discrete_cuda.detection_after_memory_queries == [1]
    assert discrete_cuda.probes == [(_DEVICE, "int8", rotation, 1)]

    discrete_cuda.free -= 1
    plan = _plan(monkeypatch, shapes, "int8")

    assert all(candidate.encode_device.type == "cpu" for candidate in plan._candidates)
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == [_DEVICE] * 3
    assert discrete_cuda.detection_after_memory_queries == [1]
    assert discrete_cuda.probes == [(_DEVICE, "int8", rotation, 1)]


def test_int8_unrecognized_cpu_rotation_uses_normal_cpu_memory_plan_for_every_layer(monkeypatch, discrete_cuda):
    shapes = {"first": (2560, 2560), "second": (6912, 2560)}
    discrete_cuda.rotation = None
    reference = _plan(monkeypatch, shapes, "int8", device=torch.device("cpu"))
    assert discrete_cuda.detection_after_memory_queries == []

    plan = _plan(monkeypatch, shapes, "int8")

    assert plan._candidates == reference._candidates
    assert plan._max_encoder_scratch == reference._max_encoder_scratch
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == [_DEVICE]
    assert discrete_cuda.detection_after_memory_queries == [1]


@pytest.mark.parametrize("precision", ["bf16", "tf32"])
def test_int8_plan_declines_reduced_mkldnn_precision_and_recovers(monkeypatch, discrete_cuda, precision):
    matmul = getattr(torch.backends.mkldnn, "matmul", None)
    if not torch.backends.mkldnn.is_available() or not hasattr(matmul, "fp32_precision"):
        pytest.skip("requires the MKLDNN matmul precision setting")

    shapes = {"proj": (2560, 2560)}
    monkeypatch.setattr(dense_weights, "detect_int8_rotation", int8_convrot.detect_int8_rotation)
    monkeypatch.setattr(int8_convrot, "_probe_int8_rotation", lambda _: Int8Rotation.FULL)
    legacy_precision = Mock(wraps=torch.get_float32_matmul_precision)
    with monkeypatch.context() as patches:
        patches.setattr(matmul, "fp32_precision", precision)
        assert matmul.fp32_precision == precision
        patches.setattr(torch, "get_float32_matmul_precision", legacy_precision)
        plan = _plan(patches, shapes, "int8")
        assert plan._candidates[0].encode_device.type == "cpu"
        legacy_precision.assert_not_called()
    assert not discrete_cuda.probes

    plan = _plan(monkeypatch, shapes, "int8")
    assert plan._candidates[0].encode_device == _DEVICE
    assert plan._candidates[0].int8_rotation is Int8Rotation.FULL


@pytest.mark.parametrize("shape", [(2561, 2560), (2049, 2048)])
def test_int8_one_unverified_projection_keeps_all_conversions_on_cpu(monkeypatch, discrete_cuda, shape):
    plan = _plan(monkeypatch, {"verified": (2560, 2560), "unverified": shape}, "int8")

    assert all(candidate.encode_device.type == "cpu" for candidate in plan._candidates)
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == []
    assert discrete_cuda.detection_after_memory_queries == []


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
def test_discrete_cuda_checks_source_dtype_per_projection(monkeypatch, discrete_cuda, storage):
    plan = _plan(
        monkeypatch,
        {"bf16": (2048, 2048), "fp16": (2048, 2048)},
        storage,
        dtypes={"attention.fp16.weight": "F16"},
    )
    expected_bf16 = _DEVICE if storage == "fp8_invokeai" else torch.device("cpu")
    assert {candidate.path: candidate.encode_device for candidate in plan._candidates} == {
        "attention.bf16": expected_bf16,
        "attention.fp16": torch.device("cpu"),
    }
    assert len(discrete_cuda.probes) == int(storage == "fp8_invokeai")


@pytest.mark.parametrize("setting", ["precision", "blas", "override"])
def test_int8_dedicated_plan_requires_ieee_fp32_cublas(monkeypatch, discrete_cuda, setting):
    if setting == "precision":
        discrete_cuda.matmul.fp32_precision = "tf32"
    elif setting == "blas":
        discrete_cuda.blas.name = "Cublaslt"
    else:
        monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")

    plan = _plan(monkeypatch, {"proj": (2560, 2560)}, "int8")

    assert plan._candidates[0].encode_device.type == "cpu"
    assert discrete_cuda.properties_calls == discrete_cuda.memory_calls == []
    assert discrete_cuda.detection_after_memory_queries == []


@pytest.mark.parametrize("scenario", ["qualified", "unknown", "host-retry"])
def test_int8_dedicated_read_uses_the_selected_rotation_or_cpu_reference(
    tmp_path, monkeypatch, discrete_cuda, scenario
):
    shape = (128, 256)
    monkeypatch.setitem(dense_weights._INT8_DISCRETE_ROW_CHUNKS, shape, 128)
    # Simulate a higher CUDA host estimate so the reader can retry with a smaller CPU reservation.
    monkeypatch.setattr(dense_weights, "_hadamard_build_peak_bytes", lambda _size: 3 * _MIB)
    discrete_cuda.rotation = None if scenario == "unknown" else Int8Rotation.HALVES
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

    assert discrete_cuda.detection_after_memory_queries == [1]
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


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
def test_discrete_parity_refusal_and_headroom_changes_keep_the_cpu_plan(monkeypatch, discrete_cuda, storage):
    shapes = {"one": (2048, 2048), "two": (2048, 2048)}
    reference = _plan(monkeypatch, shapes, storage, device=torch.device("cpu"))

    discrete_cuda.parity = False
    declined = _plan(monkeypatch, shapes, storage)
    assert declined._candidates == reference._candidates
    assert declined._max_encoder_scratch == reference._max_encoder_scratch
    assert len(discrete_cuda.probes) == len(discrete_cuda.memory_calls) == 1

    discrete_cuda.parity = True
    initial_probe = dense_weights._discrete_cuda_parity

    def allocate_during_probe(*args):
        passed = initial_probe(*args)
        discrete_cuda.free = 0
        return passed

    with monkeypatch.context() as scoped:
        scoped.setattr(dense_weights, "_discrete_cuda_parity", allocate_during_probe)
        shortfall = _plan(monkeypatch, shapes, storage)
    assert shortfall._candidates == reference._candidates
    assert len(discrete_cuda.probes) == 2
    assert len(discrete_cuda.memory_calls) == 3

    _plan(monkeypatch, shapes, storage)
    assert len(discrete_cuda.probes) == 2
    discrete_cuda.free = 2**30
    recovered = _plan(monkeypatch, shapes, storage)
    assert all(candidate.encode_device == _DEVICE for candidate in recovered._candidates)


@pytest.fixture
def probe_on_cpu(discrete_cuda, monkeypatch):
    dense_weights._probe_discrete_cuda_parity.cache_clear()
    monkeypatch.setattr(dense_weights, "_discrete_cuda_parity", discrete_cuda.parity_helper)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: _DEVICE.index)
    transfers = []
    original_to = torch.Tensor.to

    def redirect_to_cpu(source, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], torch.device) and args[0].type == "cuda":
            assert args[0].index is not None
            transfers.append(args[0])
            return source
        return original_to(source, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", redirect_to_cpu)
    yield transfers
    dense_weights._probe_discrete_cuda_parity.cache_clear()


@pytest.mark.parametrize("difference", [None, "codes", "scale"])
def test_fp8_parity_compares_bytes_and_caches_the_result_per_selected_device(monkeypatch, probe_on_cpu, difference):
    shape = {"proj": (1024, 2048)}
    original_encoder = dense_weights._encode_scaled_fp8

    def encode(weight, path, dtype, chunk, device):
        codes, scale = original_encoder(weight, path, dtype, chunk, device)
        if device == _DEVICE and difference == "codes":
            # The decoded value stays zero. Only its packed sign changes.
            signed_zeros = codes.view(torch.uint8) == 0x80
            assert signed_zeros.any()
            codes.view(torch.uint8)[signed_zeros] = 0
        if device == _DEVICE and difference == "scale":
            scale.view(torch.int32).bitwise_xor_(1)
        return codes, scale

    monkeypatch.setattr(dense_weights, "_encode_scaled_fp8", encode)
    rng_state = torch.random.get_rng_state()
    expected_device = _DEVICE if difference is None else torch.device("cpu")

    with torch.device("meta"):
        unindexed = _plan(monkeypatch, shape, "fp8_invokeai", device=torch.device("cuda"))
    repeated = _plan(monkeypatch, shape, "fp8_invokeai")
    other = _plan(monkeypatch, shape, "fp8_invokeai", device=torch.device("cuda:5"))

    assert unindexed._candidates[0].encode_device == repeated._candidates[0].encode_device == expected_device
    assert other._candidates[0].encode_device == torch.device("cuda:5")
    assert probe_on_cpu == [_DEVICE, torch.device("cuda:5")]
    assert torch.equal(torch.random.get_rng_state(), rng_state)


@pytest.mark.parametrize("difference", [False, True], ids=["matching", "wrong-rotation"])
def test_int8_parity_uses_the_cpu_reduction_at_a_rounding_tie(monkeypatch, probe_on_cpu, difference):
    def sequential_fp32(source, rotation):
        # The fixture repeats complete groups in every 4-row tile. Sum one tile in production order.
        tile = source[:32]
        assert torch.equal(source.view(-1, *tile.shape), tile.expand(source.shape[0] // 32, -1, -1))
        rotated = torch.zeros_like(tile)
        for column, signs in zip(tile.unbind(1), rotation.unbind(), strict=True):
            rotated += column[:, None] * signs
        return rotated.repeat(source.shape[0] // 32, 1)

    def add_separate_half(accumulator, rows, rotation):
        return accumulator.add_(torch.bmm(rows, rotation))

    original_encoder = dense_weights.quantize_dense_to_int8convrot
    observed_tie_codes = []

    def encode(source, name, **kwargs):
        if kwargs.get("cuda_candidate") and difference:
            kwargs["rotation_strategy"] = Int8Rotation.HALVES
        payload = original_encoder(source, name, **kwargs)
        assert payload.weight_scale[0, 0] == 1
        observed_tie_codes.append(payload.weight[0, 0].item())
        return payload

    monkeypatch.setattr(torch.Tensor, "__matmul__", sequential_fp32)
    monkeypatch.setattr(torch.Tensor, "baddbmm_", add_separate_half)
    monkeypatch.setattr(dense_weights, "quantize_dense_to_int8convrot", encode)
    shape = {"proj": (2048, 2048)}
    plan = _plan(monkeypatch, shape, "int8")
    repeated = _plan(monkeypatch, shape, "int8")

    expected = torch.device("cpu") if difference else _DEVICE
    assert plan._candidates[0].encode_device == repeated._candidates[0].encode_device == expected
    tie_codes = [2, 3 if difference else 2]
    assert observed_tie_codes == tie_codes
    assert probe_on_cpu == [_DEVICE]

    different_threads = torch.get_num_threads() + 1
    monkeypatch.setattr(torch, "get_num_threads", lambda: different_threads)
    new_settings = _plan(monkeypatch, shape, "int8")
    assert new_settings._candidates[0].encode_device == expected
    assert observed_tie_codes == tie_codes * 2
    assert probe_on_cpu == [_DEVICE, _DEVICE]


_ACCELERATOR_ERROR = getattr(torch, "AcceleratorError", None)
_CUDA_MISSING_KERNEL = "CUDA error: no kernel image is available for execution on the device"
_CUDA_UNSUPPORTED = "CUDA error: operation not supported"
_CUDA_ILLEGAL_ACCESS = "CUDA error: an illegal memory access was encountered"


@pytest.mark.parametrize(
    ("error_type", "message", "error_code", "falls_back"),
    [
        pytest.param(RuntimeError, _CUDA_MISSING_KERNEL, None, True, id="legacy-unsupported"),
        pytest.param(RuntimeError, _CUDA_ILLEGAL_ACCESS, None, False, id="fatal"),
        pytest.param(RuntimeError, "unexpected PyTorch failure", None, False, id="unknown"),
        pytest.param(torch.OutOfMemoryError, "CUDA out of memory", None, False, id="oom"),
        pytest.param(_ACCELERATOR_ERROR, _CUDA_MISSING_KERNEL, 209, True, id="missing-kernel-code"),
        pytest.param(_ACCELERATOR_ERROR, _CUDA_UNSUPPORTED, 801, True, id="not-supported-code"),
        pytest.param(_ACCELERATOR_ERROR, _CUDA_UNSUPPORTED, None, True, id="not-supported-without-code"),
        pytest.param(_ACCELERATOR_ERROR, _CUDA_UNSUPPORTED, 700, False, id="conflicting-code"),
        pytest.param(_ACCELERATOR_ERROR, _CUDA_ILLEGAL_ACCESS, 700, False, id="illegal-access-code"),
        pytest.param(
            _ACCELERATOR_ERROR, f"{_CUDA_UNSUPPORTED}\n{_CUDA_ILLEGAL_ACCESS}", 801, False, id="secondary-cuda-error"
        ),
    ],
)
def test_cuda_parity_only_caches_recognized_support_failures(
    monkeypatch, probe_on_cpu, error_type, message, error_code, falls_back
):
    if error_type is None:
        pytest.skip("this PyTorch does not expose AcceleratorError")
    error = error_type(message)
    if error_code is not None:
        error.error_code = error_code
    original_encoder = dense_weights._encode_scaled_fp8
    shape = {"proj": (1024, 2048)}

    def fail_on_cuda(weight, path, dtype, chunk, device):
        if device == _DEVICE:
            raise error
        return original_encoder(weight, path, dtype, chunk, device)

    with monkeypatch.context() as scoped:
        scoped.setattr(dense_weights, "_encode_scaled_fp8", fail_on_cuda)
        if falls_back:
            plan = _plan(monkeypatch, shape, "fp8_invokeai")
            assert plan._candidates[0].encode_device.type == "cpu"
        else:
            with pytest.raises(type(error)) as raised:
                _plan(monkeypatch, shape, "fp8_invokeai")
            assert raised.value is error

    recovered = _plan(monkeypatch, shape, "fp8_invokeai")
    expected = torch.device("cpu") if falls_back else _DEVICE
    assert recovered._candidates[0].encode_device == expected


@pytest.mark.parametrize("storage", ["fp8_invokeai", "int8"])
@pytest.mark.parametrize(
    "failure", ["unsupported", "host-refusal", "cancel", "fatal", "oom", "callback", "cancel-callback", "cpu"]
)
def test_discrete_cuda_read_replays_on_cpu_only_after_unsupported_encoding(
    tmp_path, monkeypatch, discrete_cuda, storage, failure
):
    fp8 = storage == "fp8_invokeai"
    cpu = torch.device("cpu")
    device = cpu if failure == "cpu" else _DEVICE
    shape = (513, 2048) if fp8 else (128, 256)
    second_shape = (517, 2048) if fp8 else (256, 256)
    cpu_chunk = 128 if fp8 else 256
    gpu_chunk = 1024 if fp8 else 128
    if not fp8:
        monkeypatch.setitem(dense_weights._INT8_DISCRETE_ROW_CHUNKS, shape, gpu_chunk)
        monkeypatch.setitem(dense_weights._INT8_DISCRETE_ROW_CHUNKS, second_shape, gpu_chunk)
        discrete_cuda.rotation = Int8Rotation.HALVES

    path = tmp_path / "runtime-fallback.safetensors"
    values = {"attention.first": (shape, 1.0), "attention.second": (second_shape, -0.5)}
    save_file(
        {f"{key}.weight": torch.full(size, value, dtype=torch.bfloat16) for key, (size, value) in values.items()}, path
    )
    model = _meta_model({"first": shape, "second": second_shape})
    encoder_name = "_encode_scaled_fp8_weight" if fp8 else "_encode_int8_weight"
    initial_encoder = getattr(dense_weights, encoder_name)
    original_to = torch.Tensor.to
    attempts = []
    admissions = []
    progress = []
    selected = []
    converted = []
    failed_workspace = None
    discarded_weight = None
    callback_failed = False

    def transfer(source, *args, **kwargs):
        return source if args == (_DEVICE,) else original_to(source, *args, **kwargs)

    def encode(weight, name, dtype, chunk, *args, **kwargs):
        nonlocal failed_workspace, discarded_weight, callback_failed
        target = args[0] if fp8 else kwargs["encode_device"]
        rotation = kwargs.get("rotation_strategy")
        report = args[-1]
        attempts.append((name, chunk, target, rotation))
        if name == "attention.second" and target == device and failed_workspace is None:
            workspace = torch.empty(())
            failed_workspace = ref(workspace)
            callback_failed = failure in {"callback", "cancel-callback"}
            if failure == "cancel-callback":
                args[-2]()
            report(0.75)
            if failure == "fatal":
                raise RuntimeError(_CUDA_ILLEGAL_ACCESS)
            if failure == "oom":
                raise torch.OutOfMemoryError("CUDA out of memory")
            raise RuntimeError(_CUDA_UNSUPPORTED)
        result = initial_encoder(weight, name, dtype, chunk, *args, **kwargs)
        if name == "attention.first" and target == _DEVICE:
            discarded_weight = ref(result[0] if fp8 else result.weight)
        return result

    def reserve(cache_bytes, *, host_bytes_needed):
        admissions.append((cache_bytes, host_bytes_needed))
        if len(admissions) == 2:
            assert device == _DEVICE
            assert failed_workspace() is None and discarded_weight() is None
            if failure == "host-refusal":
                raise MemoryError("CPU plan does not fit")

    def report_progress(value):
        nonlocal callback_failed
        progress.append(value)
        if callback_failed:
            callback_failed = False
            raise RuntimeError(_CUDA_UNSUPPORTED)

    def check_cancelled():
        nonlocal callback_failed
        if failure == "cancel" and failed_workspace is not None:
            raise RuntimeError("read cancelled")
        if failure == "cancel-callback" and callback_failed:
            callback_failed = False
            raise RuntimeError(_CUDA_UNSUPPORTED)

    def select(keys):
        selected.append(keys)
        return keys

    def convert(weights):
        converted.append(len(weights))
        return weights

    def read(target, reserve, *, select=None, convert=None, **kwargs):
        return dense_weights.read_dense_weights(
            path,
            model,
            torch.bfloat16,
            storage=storage,
            device=target,
            targets=frozenset({"attention"}),
            skip_patterns=(),
            reserve=reserve,
            select=select,
            convert=convert,
            **kwargs,
        )

    if failure == "unsupported":
        cpu_admissions = []
        reference = read(cpu, lambda size, *, host_bytes_needed: cpu_admissions.append((size, host_bytes_needed)))
        assert reference is not None

    monkeypatch.setattr(torch.Tensor, "to", transfer)
    monkeypatch.setattr(dense_weights, encoder_name, encode)
    read_kwargs = {
        "select": select,
        "convert": convert,
        "check_cancelled": check_cancelled,
        "report_progress": report_progress,
    }
    errors = {
        "host-refusal": (MemoryError, "CPU plan does not fit"),
        "cancel": (RuntimeError, "read cancelled"),
        "fatal": (RuntimeError, _CUDA_ILLEGAL_ACCESS),
        "oom": (torch.OutOfMemoryError, "CUDA out of memory"),
        "callback": (RuntimeError, _CUDA_UNSUPPORTED),
        "cancel-callback": (RuntimeError, _CUDA_UNSUPPORTED),
        "cpu": (RuntimeError, _CUDA_UNSUPPORTED),
    }
    if failure in errors:
        error, message = errors[failure]
        with pytest.raises(error, match=message):
            read(device, reserve, **read_kwargs)
    else:
        result = read(device, reserve, **read_kwargs)
        assert result is not None
        assert result.generated_fp8 == reference.generated_fp8
        assert result.state_dict.keys() == reference.state_dict.keys()
        for key, expected in reference.state_dict.items():
            actual = result.state_dict[key]
            assert actual.device == cpu and actual.dtype == expected.dtype
            assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))
        assert admissions[1:] == cpu_admissions
        assert admissions[1][1] > admissions[0][1]
        assert progress[-1] == 0.85

    assert len(selected) == len(converted) == 1
    assert len(discrete_cuda.probes) == int(device == _DEVICE)
    rotation = discrete_cuda.rotation if not fp8 and device == _DEVICE else None
    assert attempts[:2] == [(name, gpu_chunk if device == _DEVICE else cpu_chunk, device, rotation) for name in values]
    assert attempts[2:] == ([(name, cpu_chunk, cpu, None) for name in values] if failure == "unsupported" else [])
    assert len(admissions) == (2 if failure in {"unsupported", "host-refusal"} else 1)
    assert progress == sorted(set(progress))
