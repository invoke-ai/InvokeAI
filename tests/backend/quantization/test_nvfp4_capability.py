"""Native NVFP4 capability lifetime and probe arithmetic, without a CUDA device."""

import logging
import platform
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_health as health
from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization import torch_builds
from invokeai.backend.quantization.nvfp4 import dequantize_nvfp4_weight
from invokeai.backend.util import nvml

_fast_dispatch_build_family_cache = caps._fast_dispatch_build_family
_scaled_mm_v2_recipe_values_cache = caps._scaled_mm_v2_recipe_values


@pytest.fixture(autouse=True)
def isolation(monkeypatch, caplog):
    monkeypatch.setattr(caps, "_capability", {})
    caplog.set_level(logging.INFO, logger=caps.__name__)
    caps._device_identity.cache_clear()
    _fast_dispatch_build_family_cache.cache_clear()
    _scaled_mm_v2_recipe_values_cache.cache_clear()
    yield
    caps._device_identity.cache_clear()
    _fast_dispatch_build_family_cache.cache_clear()
    _scaled_mm_v2_recipe_values_cache.cache_clear()


@pytest.fixture
def hardware(monkeypatch):
    """A measured GB10 target. The probe operation is replaced separately."""
    machine = SimpleNamespace(
        system="Linux",
        arch="aarch64",
        release="6.8.0-52-generic",
        wsl_gpu_bridge=False,
        driver="580.178.04",
        count=1,
        stream=0,
        properties=SimpleNamespace(name="NVIDIA GB10", uuid="GPU-A", major=12, minor=1),
    )
    monkeypatch.setattr(platform, "system", lambda: machine.system)
    monkeypatch.setattr(platform, "machine", lambda: machine.arch)
    monkeypatch.setattr(platform, "release", lambda: machine.release)
    monkeypatch.setattr(torch_builds, "_has_wsl_gpu_bridge", lambda: machine.wsl_gpu_bridge)
    monkeypatch.setattr(torch, "__version__", "2.14.1+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: machine.count)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: machine.properties)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: machine.stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("initialized real CUDA"))
    monkeypatch.setattr(nvml, "driver_version", lambda: machine.driver)
    # Some CPU CI wheels do not ship the packed dtype or recipe API.
    monkeypatch.setattr(torch, "float4_e2m1fn_x2", torch.uint8, raising=False)
    monkeypatch.setattr(
        torch.nn.functional, "scaled_mm", lambda *args, **kwargs: pytest.fail("real CUDA"), raising=False
    )
    monkeypatch.setattr(
        torch.nn.functional, "ScalingType", SimpleNamespace(BlockWise1x16=1, TensorWise=2), raising=False
    )
    monkeypatch.setattr(
        torch.nn.functional, "SwizzleType", SimpleNamespace(SWIZZLE_32_4_4=1, NO_SWIZZLE=2), raising=False
    )
    return machine


@pytest.fixture(
    params=[
        ("Linux", "aarch64", "2.14.1+cu130", "13.0", "580.178.04"),
        ("Linux", "x86_64", "2.14.1+cu130", "13.0", "620.70.06"),
        ("Windows", "ARM64", "2.14.0+cu134", "13.4", "621.47"),
        ("Windows", "aarch64", "2.14.0+cu134", "13.4", "621.47"),
        ("Windows", "AMD64", "2.14.1+cu130", "13.0", "621.47"),
        ("Windows", "x86_64", "2.14.1+cu130", "13.0", "621.47"),
    ]
)
def validated_stack(hardware, request, monkeypatch):
    hardware.system, hardware.arch, torch_build, cuda, hardware.driver = request.param
    monkeypatch.setattr(torch, "__version__", torch_build)
    monkeypatch.setattr(torch.version, "cuda", cuda)
    return hardware


def _key(device="cuda:0", dtype=torch.bfloat16):
    return caps._capability_key(SimpleNamespace(device=torch.device(device), dtype=dtype))


@pytest.fixture
def probes(monkeypatch):
    calls = []
    monkeypatch.setattr(caps, "_probe_native_compute", calls.append)
    return calls


def _messages(caplog):
    return [r.message for r in caplog.records if r.name == caps.__name__]


@pytest.mark.parametrize(
    "name",
    [
        "NVIDIA GB10",
        "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
        "NVIDIA GeForce RTX 5080",
        "unrecognized NVIDIA Blackwell model",
    ],
)
@pytest.mark.parametrize("minor", [0, 1])
def test_sm12_admission_does_not_depend_on_product_name(validated_stack, name, minor):
    validated_stack.properties.name = name
    validated_stack.properties.minor = minor
    key = _key()
    assert caps.safe_nvfp4_execution_context()
    assert caps._unavailable_reason(key) is None


@pytest.mark.parametrize("minor", [0, 1])
def test_qualified_sm12_probe_is_cached_across_loads(monkeypatch, validated_stack, probes, minor):
    validated_stack.properties.minor = minor
    key = _key()
    assert caps.check_launch(key)
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert all(pool.map(caps._native_compute_available, [key] * 8))
    caps.begin_nvfp4_load()
    assert caps._native_compute_available(_key())
    assert probes == [key]

    # A different device at the same ordinal must establish its own qualification.
    validated_stack.properties.name = "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)"
    validated_stack.properties.uuid = "GPU-B"
    caps._device_identity.cache_clear()
    assert not caps.check_launch(key)
    assert caps._native_compute_available(_key())
    assert len(probes) == 2
    validated_stack.driver = "unknown"
    caps._device_identity.cache_clear()
    assert not caps._native_compute_available(_key())
    assert len(probes) == 2


def test_wsl2_refuses_a_windows_driver_that_meets_the_native_linux_floor(hardware, probes, caplog):
    hardware.arch = "x86_64"
    hardware.driver = "621.48"
    hardware.properties.name = "NVIDIA GeForce RTX 5090"
    hardware.properties.minor = 0
    device = torch.device("cuda:0")

    assert caps.static_refusal_reason(device) is None
    assert caps.check_launch(_key())

    hardware.release = "6.18.58.1-microsoft-standard-WSL2"
    reason = caps.static_refusal_reason(device)
    assert reason is not None and "Windows host driver 621.47" in reason and "621.48" in reason
    for _ in range(2):
        key = _key()
        assert not caps.check_launch(key)
        assert not caps._native_compute_available(key)
    assert not probes
    (message,) = _messages(caplog)
    assert reason in message


@pytest.fixture(
    params=[
        pytest.param(("aarch64", "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", 1), id="n1x"),
        pytest.param(("x86_64", "NVIDIA GeForce RTX 5090", 0), id="5090"),
    ]
)
def wsl2_stack(monkeypatch, hardware, request):
    hardware.release = "6.18.58.1-microsoft-standard-WSL2"
    hardware.driver = "621.47"
    hardware.arch, hardware.properties.name, hardware.properties.minor = request.param
    monkeypatch.setattr(health, "matmul_health", health.NVFP4MatmulHealth())
    monkeypatch.setattr(
        matmul, "importlib", SimpleNamespace(import_module=lambda name: SimpleNamespace(__version__="3.8.0"))
    )
    matmul._fused_device_qualified.cache_clear()
    yield hardware
    matmul._fused_device_qualified.cache_clear()


class _SimulatedCudaActivation(torch.Tensor):
    @property
    def device(self):
        return torch.device("cuda:0")


@pytest.mark.parametrize(
    "wsl2_stack",
    [
        pytest.param(("x86_64", f"NVIDIA GeForce RTX {model}", 0), id=model.replace(" ", "-"))
        for model in ("5050", "5060", "5060 Ti", "5070", "5070 Ti", "5080", "5090", "5090 D", "5090 D v2")
    ],
    indirect=True,
)
def test_wsl2_admits_each_listed_desktop_rtx_50_name(monkeypatch, wsl2_stack, probes):
    monkeypatch.setattr(matmul, "_nvfp4_compute_override", True)
    x = torch.empty((1, 64), dtype=torch.bfloat16, device="meta").as_subclass(_SimulatedCudaActivation)

    assert caps.static_refusal_reason(x.device) is None
    assert matmul.can_use_nvfp4_matmul(x, 64)
    (key,) = probes
    assert caps.check_launch(key)


@pytest.mark.parametrize(
    "release", ["6.18.58.1-microsoft-standard-WSL2", "6.18.58-microsoft-standard-wsl2"], ids=["four", "three"]
)
def test_wsl2_native_is_opt_in_and_keeps_live_execution_checks(monkeypatch, wsl2_stack, probes, caplog, release):
    wsl2_stack.release = release
    x = torch.empty((1, 64), dtype=torch.bfloat16, device="meta").as_subclass(_SimulatedCudaActivation)
    monkeypatch.setattr(matmul, "_nvfp4_compute_override", False)
    assert not matmul.can_use_nvfp4_matmul(x, 64)
    assert not probes

    matmul.set_nvfp4_compute_enabled(True)
    assert caps.static_refusal_reason(x.device) is None
    assert not probes
    assert matmul.can_use_nvfp4_matmul(x, 64)
    (key,) = probes
    assert matmul._fused_activation_qualified(x) is True
    assert torch_builds.nvfp4_driver_for_build() is None
    assert not _messages(caplog)
    assert not matmul.can_use_nvfp4_matmul(x.to(torch.float16), 64)

    wsl2_stack.stream = 1
    assert not caps.check_launch(key)
    wsl2_stack.stream = 0
    wsl2_stack.count = 2
    assert not caps.check_launch(key)
    wsl2_stack.count = 1
    assert matmul.can_use_nvfp4_matmul(x, 64)
    assert probes == [key]


@pytest.mark.parametrize(
    "condition",
    ["wsl1", "custom-wsl-release", "custom-wsl-dxg", "other-arch", "torch", "torch-normalized", "cuda", "hip"],
)
def test_wsl_requires_the_qualified_guest_build_before_cuda_lookup(monkeypatch, wsl2_stack, probes, condition):
    match condition:
        case "wsl1":
            wsl2_stack.release = "4.4.0-19041-Microsoft"
        case "custom-wsl-release":
            wsl2_stack.release = "6.18.58.1-custom-WSL2"
        case "custom-wsl-dxg":
            wsl2_stack.release = "6.18.58.1-generic"
            wsl2_stack.wsl_gpu_bridge = True
        case "other-arch":
            wsl2_stack.arch = "riscv64"
        case "torch":
            monkeypatch.setattr(torch, "__version__", "2.14.1+cu131")
        case "torch-normalized":
            monkeypatch.setattr(torch, "__version__", torch.torch_version.TorchVersion("2.14.01+cu130"))
        case "cuda":
            monkeypatch.setattr(torch.version, "cuda", "13.4")
        case "hip":
            monkeypatch.setattr(torch.version, "hip", "7.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("queried CUDA"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: pytest.fail("queried GPU"))
    key = _key()
    assert not caps.check_launch(key)
    assert not caps._native_compute_available(key)
    assert not matmul._fused_device_qualified(0)
    assert not probes
    reason = caps.static_refusal_reason(key.device)
    assert reason is not None and repr(wsl2_stack.release) in reason


@pytest.mark.parametrize(
    "release",
    [
        pytest.param("", id="missing"),
        pytest.param("-microsoft-standard-WSL2", id="suffix-only"),
        pytest.param("garbage-microsoft-standard-WSL2", id="text-prefix"),
        pytest.param("custom6.18.58.1-microsoft-standard-WSL2", id="vendor-text-prefix"),
        pytest.param("6.18.58.1-custom-microsoft-standard-WSL2", id="custom-prefix"),
        pytest.param("6x18x58x1-microsoft-standard-WSL2", id="wrong-separators"),
        pytest.param("6-microsoft-standard-WSL2", id="major-only"),
        pytest.param("6.18-microsoft-standard-WSL2", id="two-components"),
        pytest.param("6.18.58.1.1-microsoft-standard-WSL2", id="extra-component"),
        pytest.param("６.18.58.1-microsoft-standard-WSL2", id="non-ascii-number"),
        pytest.param("6.18.58.1-microsoft-standard-WSL2\n", id="trailing-newline"),
    ],
)
def test_wsl_requires_the_full_standard_kernel_release_before_cuda_lookup(monkeypatch, wsl2_stack, probes, release):
    wsl2_stack.release = release
    wsl2_stack.wsl_gpu_bridge = True
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("queried CUDA"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: pytest.fail("queried GPU"))
    key = _key()
    assert not caps._native_compute_available(key)
    assert not matmul._fused_device_qualified(0)
    assert not probes


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("NVIDIA GB10", id="gb10"),
        pytest.param("NVIDIA RTX Spark N1X", id="short-spark"),
        pytest.param("NVIDIA GeForce RTX 5090 Laptop GPU", id="laptop"),
        pytest.param("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", id="workstation"),
        pytest.param("NVIDIA GeForce RTX 5070 SUPER", id="unlisted-desktop"),
        pytest.param("NVIDIA GeForce RTX 5090 d v2", id="wrong-case"),
        pytest.param("NVIDIA GeForce RTX 5090 ", id="trailing-space"),
        pytest.param("", id="empty"),
    ],
)
def test_wsl2_requires_the_exact_qualified_gpu_name(wsl2_stack, probes, name):
    wsl2_stack.properties.name = name
    key = _key()
    assert not caps.check_launch(key)
    assert not caps._native_compute_available(key)
    assert not matmul._fused_device_qualified(0)
    assert not probes


@pytest.mark.parametrize("condition", ["other-sm", "bool-minor", "text-minor", "float-major"])
def test_wsl2_requires_the_qualified_gpu_compute_capability(wsl2_stack, probes, condition):
    properties = wsl2_stack.properties
    match condition:
        case "other-sm":
            properties.major = 13
        case "bool-minor":
            properties.minor = bool(properties.minor)
        case "text-minor":
            properties.minor = str(properties.minor)
        case "float-major":
            properties.major = float(properties.major)
    key = _key()
    assert not caps.check_launch(key)
    assert not caps._native_compute_available(key)
    assert not matmul._fused_device_qualified(0)
    assert not probes


@pytest.mark.parametrize("mismatch", ["architecture", "name", "sm"])
def test_wsl2_refuses_crossed_qualified_profiles(monkeypatch, wsl2_stack, probes, mismatch):
    properties = wsl2_stack.properties
    other_arch, other_name, other_minor = (
        ("x86_64", "NVIDIA GeForce RTX 5090", 0)
        if wsl2_stack.arch == "aarch64"
        else ("aarch64", "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", 1)
    )
    match mismatch:
        case "architecture":
            wsl2_stack.arch = other_arch
        case "name":
            properties.name = other_name
        case "sm":
            properties.minor = other_minor

    monkeypatch.setattr(matmul, "_nvfp4_compute_override", True)
    x = torch.empty((1, 64), dtype=torch.bfloat16, device="meta").as_subclass(_SimulatedCudaActivation)
    reason = caps.static_refusal_reason(x.device)
    assert not caps.check_launch(_key())
    assert not matmul.can_use_nvfp4_matmul(x, 64)
    assert not matmul._fused_activation_qualified(x)
    assert not probes
    expected_device, expected_sm = (
        ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", "12.1")
        if wsl2_stack.arch == "aarch64"
        else ("a listed GeForce RTX 50-series desktop GPU", "12.0")
    )
    assert reason is not None and f"{expected_device} with SM {expected_sm}" in reason
    assert f"{properties.name} with capability (12, {properties.minor})" in reason


@pytest.mark.parametrize("attribute", ["name", "major", "minor"])
def test_wsl2_decodes_if_a_required_gpu_property_is_missing(monkeypatch, wsl2_stack, probes, attribute):
    delattr(wsl2_stack.properties, attribute)
    monkeypatch.setattr(matmul, "_nvfp4_compute_override", True)
    x = torch.empty((1, 64), dtype=torch.bfloat16, device="meta").as_subclass(_SimulatedCudaActivation)
    weight = torch.empty((128, 32), dtype=torch.uint8)
    scale = torch.empty((128, 4), dtype=torch.float8_e4m3fn)
    decoded = torch.ones((1, 128))
    assert not matmul.can_use_nvfp4_matmul(x, 64)
    observed = matmul.nvfp4_native_linear(x, weight, scale, torch.tensor(1.0), None, fallback=lambda inputs: decoded)
    assert observed is decoded
    assert not matmul._fused_activation_qualified(x)
    assert not probes


@pytest.mark.parametrize(
    "driver", [None, "580.178.04", "621.46", "621.48", "621.47.0", "0621.47", " 621.47", "unknown", 62147]
)
def test_wsl2_requires_the_exact_qualified_windows_host_driver(wsl2_stack, probes, driver):
    wsl2_stack.driver = driver
    key = _key()
    reason = caps.static_refusal_reason(key.device)
    assert not caps.check_launch(key)
    assert not caps._native_compute_available(key)
    assert not matmul._fused_device_qualified(0)
    assert not probes
    assert reason is not None and "Windows host driver 621.47" in reason and f"reported {driver!r}" in reason


@pytest.mark.parametrize("condition", ["torch-build", "cuda-runtime", "os", "platform-architecture", "driver"])
def test_validated_stack_near_misses_never_probe(monkeypatch, validated_stack, probes, condition):
    match condition:
        case "torch-build":
            monkeypatch.setattr(torch, "__version__", "2.14.1+cu131")
        case "cuda-runtime":
            monkeypatch.setattr(torch.version, "cuda", "13.1")
        case "os":
            validated_stack.system = "Darwin"
        case "platform-architecture":
            validated_stack.arch = "other-architecture"
        case "driver":
            validated_stack.driver = {
                ("Linux", "aarch64"): "580.178.03",
                ("Linux", "x86_64"): "620.70.05",
                ("Windows", "ARM64"): "621.46",
                ("Windows", "aarch64"): "621.46",
                ("Windows", "AMD64"): "621.46",
                ("Windows", "x86_64"): "621.46",
            }[(validated_stack.system, validated_stack.arch)]

    build_is_valid = condition == "driver"
    assert caps.safe_nvfp4_execution_context() is build_is_valid
    assert not caps._native_compute_available(_key())
    assert probes == []


def test_a_newer_driver_passes_the_native_probe_once_and_logs_the_platform_minimum(validated_stack, probes, caplog):
    minimum = validated_stack.driver
    driver = {"580.178.04": "580.178.05", "620.70.06": "620.85.02", "621.47": "621.48"}[minimum]
    validated_stack.driver = driver
    if driver == "620.85.02":
        validated_stack.properties.name = "NVIDIA GeForce RTX 5090"
        validated_stack.properties.minor = 0

    key = _key()
    assert caps._native_compute_available(key)
    caps.begin_nvfp4_load()
    assert caps._native_compute_available(_key())
    assert probes == [key]

    (record,) = [record for record in caplog.records if record.name == caps.__name__]
    assert record.levelno == logging.INFO
    assert record.message == f"Native NVFP4 probe passed on driver {driver}, newer than the platform minimum {minimum}."


@pytest.mark.parametrize(
    "system,arch,driver,admitted",
    [
        ("Linux", "x86_64", "621.47", True),  # Linux NVML can omit a zero patch component.
        ("Linux", "x86_64", "620.70.6", True),  # Components compare numerically, not lexicographically.
        ("Linux", "x86_64", "620.70.05", False),
        ("Linux", "x86_64", "621.47.0", True),  # Linux accepts two or three components, not four or more.
        ("Linux", "x86_64", "620.70.06.0", False),
        ("Linux", "x86_64", "620.70", False),  # An omitted patch component is zero.
        ("Linux", "x86_64", "620.100.01", True),
        ("Linux", "aarch64", "580.99.99", False),
        ("Linux", "aarch64", "580.178.4", True),
        ("Linux", "aarch64", "580.179.0", True),
        ("Linux", "aarch64", "580.178", False),
        ("Windows", "AMD64", "621.47", True),
        ("Windows", "AMD64", "621.48", True),
        ("Windows", "AMD64", "621.46", False),
        ("Windows", "AMD64", "620.70.06", False),  # The Linux x64 floor does not cross into Windows.
        ("Windows", "AMD64", "621.47.0", False),
        ("Windows", "AMD64", " 621.47", False),
        ("Windows", "AMD64", "621.47 ", False),
        ("Windows", "AMD64", "621.47rc1", False),
        ("Windows", "AMD64", "621..47", False),
        ("Windows", "AMD64", "６２１.４７", False),  # Only ASCII digits are accepted.
        ("Windows", "AMD64", 62147, False),
        ("Windows", "AMD64", None, False),
    ],
)
def test_driver_versions_are_strict_and_compared_by_numeric_component(
    monkeypatch, hardware, system, arch, driver, admitted
):
    hardware.system, hardware.arch = system, arch
    monkeypatch.setattr(torch, "__version__", "2.14.1+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")

    refusal = caps._device_stack_refusal(hardware.properties.name, (12, 1), driver)

    assert (refusal is None) is admitted


@pytest.mark.parametrize(
    "version",
    [
        "2.13.0+cu130",
        "2.14.0",
        "2.14.0rc2+cu134",
        "2.14.1",
        "2.14.1.dev20260601",
        "2.14.1+cu134",
        torch.torch_version.TorchVersion("2.14.01+cu130"),
        "2.15.0+cu130",
        "unparseable",
    ],
)
def test_an_unqualified_build_never_queries_cuda(monkeypatch, hardware, probes, caplog, version):
    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("queried CUDA"))
    assert not caps.safe_nvfp4_execution_context()
    assert not caps._native_compute_available(_key())
    assert not probes
    (message,) = _messages(caplog)
    assert version in message
    assert ("shared device allocation" in message) == version.startswith("2.13.")


@pytest.mark.parametrize("device", ["cpu", "mps", "xpu"])
def test_non_cuda_backends_explain_once_per_dtype_without_cuda(monkeypatch, hardware, probes, caplog, device):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("queried CUDA"))
    for dtype in (torch.bfloat16, torch.float32):
        for _ in range(2):
            assert not caps._native_compute_available(_key(device, dtype))
    assert not probes
    messages = _messages(caplog)
    assert len(messages) == 2
    assert "torch.bfloat16" in messages[0] and "torch.float32" in messages[1]


@pytest.mark.parametrize(
    "condition",
    [
        "rocm",
        "cuda-unavailable",
        "runtime",
        "arch",
        "system",
        "fp16",
        "fp32",
        "old-gpu",
        "sm-10",
        "sm-11",
        "sm-13",
        "unknown-architecture",
        "unknown-driver",
        "wrong-driver",
        "multi-device",
        "zero-devices",
        "side-stream",
        "packed-dtype",
        "scaled-mm",
        "legacy-signature",
        "scaling",
        "swizzle",
    ],
)
def test_rejects_before_probe_and_explains_once(monkeypatch, hardware, probes, caplog, condition):
    dtype = torch.bfloat16
    driver_calls = []
    monkeypatch.setattr(nvml, "driver_version", lambda: driver_calls.append(hardware.driver) or hardware.driver)
    match condition:
        case "rocm":
            monkeypatch.setattr(torch.version, "hip", "7.0")
        case "cuda-unavailable":
            monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        case "runtime":
            monkeypatch.setattr(torch.version, "cuda", "13.4")
        case "arch":
            hardware.arch = "AMD64"
        case "system":
            hardware.system = "Windows"
        case "fp16":
            dtype = torch.float16
        case "fp32":
            dtype = torch.float32
        case "old-gpu":
            hardware.properties.major = 9
        case "sm-10":
            hardware.properties.major, hardware.properties.minor = 10, 0
        case "sm-11":
            hardware.properties.major, hardware.properties.minor = 11, 0
        case "sm-13":
            hardware.properties.major, hardware.properties.minor = 13, 0
        case "unknown-architecture":
            hardware.properties.major = hardware.properties.minor = None
        case "unknown-driver":
            hardware.driver = None
        case "wrong-driver":
            hardware.driver = "580.178.03"
        case "multi-device":
            hardware.count = 2
        case "zero-devices":
            hardware.count = 0
        case "side-stream":
            hardware.stream = 1
        case "packed-dtype":
            monkeypatch.delattr(torch, "float4_e2m1fn_x2")
        case "scaled-mm":
            monkeypatch.delattr(torch.nn.functional, "scaled_mm")
        case "legacy-signature":
            monkeypatch.setattr(torch.nn.functional, "scaled_mm", lambda a, b, scale_a, scale_b: None)
        case "scaling":
            monkeypatch.delattr(torch.nn.functional.ScalingType, "BlockWise1x16")
        case "swizzle":
            monkeypatch.delattr(torch.nn.functional.SwizzleType, "NO_SWIZZLE")

    for _ in range(2):
        key = _key(dtype=dtype)
        assert not caps.check_launch(key)
        assert not caps._native_compute_available(key)
    assert not probes
    if condition in {"old-gpu", "sm-10", "sm-11", "sm-13", "unknown-architecture"}:
        assert driver_calls == []
    (message,) = _messages(caplog)
    if condition in {"old-gpu", "sm-10", "sm-11", "sm-13"}:
        assert "12.x" in message
    if condition in {"packed-dtype", "scaled-mm", "legacy-signature", "scaling", "swizzle"}:
        assert caplog.records[-1].levelno == logging.WARNING


def test_context_is_checked_again_on_warm_calls_and_before_launch(hardware, probes, monkeypatch):
    key = _key()
    assert caps._native_compute_available(key)
    hardware.stream = 3
    assert not caps.check_launch(key)
    assert not caps._native_compute_available(key)
    hardware.stream = 0
    hardware.count = 2
    assert not caps.check_launch(key)
    hardware.count = 1
    assert caps._native_compute_available(key)
    assert probes == [key]
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu130")
    assert not caps.check_launch(key)


def test_qualified_fast_stream_records_are_read_live_each_time(monkeypatch, hardware):
    current_default = [(0, 0, 1), (0, 0, 1)]
    monkeypatch.setattr(caps, "_current_default_stream_records", lambda device: tuple(current_default))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: pytest.fail("used public stream wrapper"))
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device: pytest.fail("used public stream wrapper"))

    assert caps._execution_mode(torch.device("cuda:0")) == caps._SERIAL
    current_default[0] = (3, 0, 1)
    assert caps._execution_mode(torch.device("cuda:0")) == "non-default stream execution is unqualified"


def test_stream_record_helper_uses_live_c_records_for_indexed_device(monkeypatch):
    calls = []

    def current_helper(device):
        return device

    def default_helper(device):
        return device

    current_helper.__module__ = default_helper.__module__ = "torch.cuda"
    current_helper.__name__ = "current_stream"
    default_helper.__name__ = "default_stream"
    monkeypatch.setattr(caps, "_STOCK_CURRENT_STREAM", current_helper)
    monkeypatch.setattr(caps, "_STOCK_DEFAULT_STREAM", default_helper)
    monkeypatch.setattr(torch.cuda, "current_stream", current_helper)
    monkeypatch.setattr(torch.cuda, "default_stream", default_helper)
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: calls.append("initialized"), raising=False)
    monkeypatch.setattr(
        torch.cuda,
        "_get_device_index",
        lambda device, optional: (calls.append(("index", device, optional)) or device.index),
        raising=False,
    )
    monkeypatch.setattr(
        torch._C,
        "_cuda_getCurrentStream",
        lambda index: (calls.append(("current", index)) or (7, index, 1)),
        raising=False,
    )
    monkeypatch.setattr(
        torch._C,
        "_cuda_getDefaultStream",
        lambda index: (calls.append(("default", index)) or (0, index, 1)),
        raising=False,
    )

    assert caps._current_default_stream_records(torch.device("cuda:3")) == ((7, 3, 1), (0, 3, 1))
    assert "initialized" in calls
    assert ("index", torch.device("cuda:3"), True) in calls
    assert ("current", 3) in calls
    assert ("default", 3) in calls


@pytest.mark.parametrize("error", [caps._ProbeNotReady("busy"), caps._ProbeUnsupported("unsupported")])
def test_held_key_cannot_launch_after_failed_probe(monkeypatch, hardware, error):
    def fail(key):
        raise error

    monkeypatch.setattr(caps, "_probe_native_compute", fail)
    key = _key()
    assert caps.check_launch(key)  # The initial probe is permitted.
    assert not caps._native_compute_available(key)
    assert not caps.check_launch(key)


@pytest.mark.parametrize("operation", ["get_device_properties", "device_count"])
def test_oom_reading_hardware_is_not_cached(monkeypatch, hardware, probes, operation):
    def fail(*args):
        raise torch.cuda.OutOfMemoryError("out of memory")

    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, operation, fail)
        with pytest.raises(torch.cuda.OutOfMemoryError):
            caps._native_compute_available(_key())
    assert caps._native_compute_available(_key())
    assert len(probes) == 1


@pytest.fixture
def cpu_probe(monkeypatch):
    """Only the unavailable FP4 tensor cores are emulated. Exercise both real eager packers and the decoder."""
    calls = []
    monkeypatch.setattr(caps, "_unavailable_reason", lambda key: None)
    monkeypatch.setattr(caps, "check_launch", lambda key: True)
    monkeypatch.setattr(matmul, "_pack_fused", lambda *a, **kw: pytest.fail("fused probe"))

    def emulate(packed, grid, g, weight, weight_scale, weight_scale_2, bias, dtype):
        assert bias is None
        assert g.item() != weight_scale_2.item()
        assert grid.view(torch.uint8).unique().numel() > 2
        assert weight_scale.view(torch.uint8).unique().numel() > 1
        assert packed.shape == (144, 32) and grid.shape == (256, 4)
        a = dequantize_nvfp4_weight(
            torch.nn.functional.pad(packed, (0, 0, 0, 256 - packed.shape[0])),
            grid.view(torch.float8_e4m3fn),
            g,
            torch.float32,
        )
        w = dequantize_nvfp4_weight(weight, weight_scale.view(torch.float8_e4m3fn), weight_scale_2, torch.float32)
        calls.append(1)
        return (a[:144] @ w.T).to(dtype)

    monkeypatch.setattr(matmul, "_scaled_mm", emulate)
    return calls


def test_probe_compares_real_packed_operands_across_tile_boundary(cpu_probe):
    caps._probe_native_compute(_key("cpu"))
    assert cpu_probe == [1]


@pytest.mark.parametrize(
    "error",
    [
        torch.cuda.OutOfMemoryError("out of memory"),
        RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 100 bytes"),
        MemoryError("out of memory"),
        RuntimeError("CUDA error: an illegal memory access was encountered"),
        RuntimeError("CUDA error: device-side assert triggered"),
        RuntimeError("CUDA error: context is destroyed"),
        RuntimeError("programming error"),
        OSError("unrelated file failure"),
        ValueError("bad scale"),
        KeyboardInterrupt(),
    ],
)
def test_fatal_and_unknown_multiply_failures_propagate_without_a_cache_entry(monkeypatch, cpu_probe, error):
    def fail(*args):
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(matmul, "_scaled_mm", fail)
        with pytest.raises(type(error)):
            caps._native_compute_available(_key("cpu"))
    assert caps._native_compute_available(_key("cpu"))
    assert cpu_probe == [1]


@pytest.mark.parametrize("failure", ["last-row", "nonfinite", "shape", "unsupported"])
def test_definitive_probe_failures_are_not_retried_next_load(cpu_probe, monkeypatch, caplog, failure):
    emulate = matmul._scaled_mm

    def faulty(*args):
        result = emulate(*args)
        if failure == "unsupported":
            raise RuntimeError("CUDA error: CUBLAS_STATUS_NOT_SUPPORTED")
        if failure == "shape":
            return result[:128]
        result[128, -1] = torch.nan if failure == "nonfinite" else result[128, -1] * 2
        return result

    monkeypatch.setattr(matmul, "_scaled_mm", faulty)
    key = _key("cpu")
    assert not caps._native_compute_available(key)
    caps.begin_nvfp4_load()
    assert not caps._native_compute_available(key)
    assert cpu_probe == [1]
    assert len(_messages(caplog)) == 1
    assert caplog.records[-1].levelno == (logging.INFO if failure == "unsupported" else logging.WARNING)


def test_transient_probe_failure_retries_only_on_next_model_load(cpu_probe, monkeypatch):
    key = _key("cpu")
    with monkeypatch.context() as patch:

        def not_ready(*args):
            raise RuntimeError("CUDA error: device not ready")

        patch.setattr(matmul, "_scaled_mm", not_ready)
        assert not caps._native_compute_available(key)
    assert not caps._native_compute_available(key)
    assert cpu_probe == []
    caps.begin_nvfp4_load()
    assert caps._native_compute_available(key)
    assert cpu_probe == [1]


def test_probe_refuses_changed_mode_after_packing(cpu_probe, monkeypatch):
    pack = matmul._pack_activation

    def change_mode(*args):
        result = pack(*args)
        monkeypatch.setattr(caps, "check_launch", lambda key: False)
        return result

    monkeypatch.setattr(matmul, "_pack_activation", change_mode)
    assert not caps._native_compute_available(_key("cpu"))
    assert cpu_probe == []
