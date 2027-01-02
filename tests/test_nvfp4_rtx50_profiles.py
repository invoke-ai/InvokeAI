"""Desktop RTX 50 release and benchmark dispatch without live CUDA."""

import platform
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_health as health
from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization import nvfp4_tuning as tuning
from invokeai.backend.quantization import torch_builds
from scripts import nvfp4_rtx50_profiles

_DESKTOP_MODELS = ("5050", "5060", "5060 Ti", "5070", "5070 Ti", "5080", "5090", "5090 D", "5090 D v2")
_STAGES = {
    "z-image-2048-joint-text512-ff-in": (16896, 10240, 4128, False, 1, 3),
    "z-image-1024-joint-text512-w1-w3": (4608, 10240, 4128, False, 2, 3),
    "z-image-2048-joint-text512-w1-w3": (16896, 10240, 4128, False, 2, 3),
    "z-image-2048-image-refiner-w1-w3": (16384, 10240, 4128, False, 2, 3),
    "trace-001": (4224, 3840, 2960, True, 3, 2),
    "trace-002": (4224, 10240, 4128, True, 2, 3),
}


class _CUDAProjectionTensor(torch.Tensor):
    @property
    def device(self):
        return torch.device("cuda:0")


@pytest.fixture
def hardware(monkeypatch):
    device = torch.device("cuda:0")
    gpu = SimpleNamespace(name="NVIDIA GeForce RTX 5080", uuid="RTX-test", major=12, minor=0)
    stack = SimpleNamespace(
        system="Linux",
        machine="x86_64",
        release="6.8.0-generic",
        driver="620.70.06",
        distribution="triton",
        triton="3.8.0",
        stream=0,
        count=1,
        probes=[],
    )
    monkeypatch.setattr(platform, "system", lambda: stack.system)
    monkeypatch.setattr(platform, "machine", lambda: stack.machine)
    monkeypatch.setattr(platform, "release", lambda: stack.release)
    monkeypatch.setattr(torch_builds, "_has_wsl_gpu_bridge", lambda: False)
    monkeypatch.setattr(torch, "__version__", "2.14.1+cu130")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "git_version", "5c4886908584029761b579af026dcfb627c84070")
    monkeypatch.setattr(torch.cuda, "_lazy_init", lambda: pytest.fail("CUDA initialized during an isolated test"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: stack.count)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda ordinal: gpu)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda ordinal: stack.stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda ordinal: 0)
    monkeypatch.setattr(caps.nvml, "driver_version", lambda: stack.driver)

    def version(distribution):
        if distribution != stack.distribution or stack.triton is None:
            raise PackageNotFoundError(distribution)
        return stack.triton

    empty = torch.empty

    def simulated_cuda_empty(*shape, device=None, **kwargs):
        if device == torch.device("cuda:0"):
            return empty(*shape, device="meta", **kwargs).as_subclass(_CUDAProjectionTensor)
        return empty(*shape, device=device, **kwargs)

    monkeypatch.setattr(tuning, "version", version)
    monkeypatch.setattr(torch, "empty", simulated_cuda_empty)
    # CPU CI wheels may omit the packed recipe symbols. The probe itself is replaced below.
    monkeypatch.setattr(torch, "float4_e2m1fn_x2", torch.uint8, raising=False)
    monkeypatch.setattr(
        torch.nn.functional, "scaled_mm", lambda *args, **kwargs: pytest.fail("real CUDA multiply"), raising=False
    )
    monkeypatch.setattr(
        torch.nn.functional, "ScalingType", SimpleNamespace(BlockWise1x16=1, TensorWise=2), raising=False
    )
    monkeypatch.setattr(
        torch.nn.functional, "SwizzleType", SimpleNamespace(SWIZZLE_32_4_4=1, NO_SWIZZLE=2), raising=False
    )
    monkeypatch.setattr(caps, "_probe_native_compute", stack.probes.append)
    monkeypatch.setattr(caps, "_capability", {})
    monkeypatch.setattr(health, "matmul_health", health.NVFP4MatmulHealth())
    monkeypatch.setattr(matmul, "_nvfp4_compute_override", True)

    caches = (
        caps._device_identity,
        caps._fast_dispatch_build_family,
        tuning._device_fingerprint,
        tuning.stack_fingerprint,
    )
    for cache in caches:
        cache.cache_clear()
    yield device, gpu, stack
    for cache in caches:
        cache.cache_clear()


def _install_release_profiles(monkeypatch):
    profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_PROFILES", profiles)
    return profiles


@pytest.mark.parametrize("model", _DESKTOP_MODELS)
@pytest.mark.parametrize(
    ("system", "machine", "driver", "distribution", "triton"),
    [
        ("Linux", "x86_64", "620.70.06", "triton", "3.8.0"),
        ("Linux", "x86_64", "620.85.02", "triton", "3.8.0"),
        ("Windows", "AMD64", "621.47", "triton-windows", "3.8.0.post29"),
        ("Windows", "x86_64", "621.47", "triton-windows", "3.8.0.post29"),
    ],
    ids=["linux-620.70.06", "linux-620.85.02", "windows-amd64", "windows-x86_64"],
)
def test_desktop_release_stack_requires_live_native_qualification(
    hardware, monkeypatch, model, system, machine, driver, distribution, triton
):
    device, gpu, stack = hardware
    gpu.name = f"NVIDIA GeForce RTX {model}"
    stack.system, stack.machine, stack.driver, stack.distribution, stack.triton = (
        system,
        machine,
        driver,
        distribution,
        triton,
    )

    profiles = _install_release_profiles(monkeypatch)
    admitted = nvfp4_rtx50_profiles.require_stack(device)
    assert admitted == tuning.StackFingerprint(
        system,
        machine,
        gpu.name,
        (12, 0),
        driver,
        "13.0",
        "2.14.1+cu130",
        "5c4886908584029761b579af026dcfb627c84070",
        distribution,
        triton,
        1,
    )
    (context,) = stack.probes
    assert context.device == device
    assert context.dtype is torch.bfloat16
    assert tuning._PROFILES is profiles
    assert tuning.has_triton_profiles("single", context=context)
    assert tuning.has_triton_profiles("group", context=context)
    assert not tuning.has_triton_profiles("cross", context=context)


def test_stack_mismatches_do_not_launch_a_probe(hardware, monkeypatch):
    device, gpu, stack = hardware
    _install_release_profiles(monkeypatch)
    for owner, name, value in (
        (stack, "count", 2),
        (stack, "stream", 1),
        (stack, "driver", None),
        (stack, "driver", "620.70.05"),
        (stack, "driver", "620.70.07"),
        (stack, "driver", "620.85.03"),
        (stack, "distribution", "triton-windows"),
        (stack, "triton", "3.8.1"),
        (stack, "triton", None),
        (gpu, "name", "NVIDIA GeForce RTX 5080 Laptop GPU"),
        (gpu, "name", "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"),
        (gpu, "name", "NVIDIA GeForce RTX 5040"),
        (gpu, "minor", 1),
        (torch.version, "git_version", None),
        (torch.version, "git_version", "other-commit"),
        (tuning, "_LAYOUT_REVISION", 2),
    ):
        with monkeypatch.context() as scoped:
            scoped.setattr(owner, name, value)
            scoped.setattr(torch, "empty", lambda *args, **kwargs: pytest.fail("allocated before exact stack check"))
            caps._device_identity.cache_clear()
            tuning.stack_fingerprint.cache_clear()
            with pytest.raises(RuntimeError, match="supported desktop RTX 50 release stack"):
                nvfp4_rtx50_profiles.require_stack(device)
            assert stack.probes == []

    caps._device_identity.cache_clear()
    tuning.stack_fingerprint.cache_clear()
    admitted = nvfp4_rtx50_profiles.require_stack(device)
    assert admitted.driver == "620.70.06"

    with monkeypatch.context() as scoped:
        scoped.setattr(stack, "stream", 1)
        with pytest.raises(RuntimeError, match="non-default stream"):
            nvfp4_rtx50_profiles.require_stack(device)
    assert nvfp4_rtx50_profiles.require_stack(device) == admitted
    assert len(stack.probes) == 1


@pytest.mark.parametrize("mismatch", ["torch-commit", "layout-revision", "triton-version"])
def test_release_table_is_built_only_for_qualified_software(hardware, monkeypatch, mismatch):
    _, _, stack = hardware
    assert tuning._release_profiles().keys() == {"single", "group"}
    owner, name, value = {
        "torch-commit": (torch.version, "git_version", "other-commit"),
        "layout-revision": (tuning, "_LAYOUT_REVISION", 2),
        "triton-version": (stack, "triton", "3.8.1"),
    }[mismatch]
    monkeypatch.setattr(owner, name, value)
    assert tuning._release_profiles() == {}


def test_cpu_unsupported_torch_and_disabled_compute_refuse_before_cuda(hardware, monkeypatch):
    device, _, _ = hardware
    _install_release_profiles(monkeypatch)
    monkeypatch.setattr(
        torch.cuda, "is_available", lambda: pytest.fail("queried CUDA before the device or build check")
    )
    with pytest.raises(RuntimeError, match="Native NVFP4 is unavailable"):
        nvfp4_rtx50_profiles.require_stack(torch.device("cpu"))
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    with pytest.raises(RuntimeError, match="Native NVFP4 is unavailable"):
        nvfp4_rtx50_profiles.require_stack(device)
    monkeypatch.setattr(matmul, "_nvfp4_compute_override", False)
    with pytest.raises(RuntimeError, match="Enable native NVFP4 compute"):
        nvfp4_rtx50_profiles.require_stack(device)


@pytest.mark.parametrize("device_name", ["cuda", "cuda:0"], ids=["implicit-index", "explicit-index"])
def test_wsl_has_no_release_table_and_refuses_before_cuda(hardware, monkeypatch, device_name):
    device, gpu, stack = hardware
    gpu.name = "NVIDIA GeForce RTX 5090"
    stack.release, stack.driver = "6.18.58.1-microsoft-standard-WSL2", "621.47"
    assert caps.static_refusal_reason(device) is None

    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("queried CUDA without release profiles"))
    assert _install_release_profiles(monkeypatch) == {}
    with pytest.raises(RuntimeError, match="No desktop RTX 50 release profiles are loaded"):
        nvfp4_rtx50_profiles.require_stack(torch.device(device_name))
    assert stack.probes == []


def test_matching_fingerprint_refuses_failed_native_probe(hardware, monkeypatch):
    device, _, _ = hardware
    _install_release_profiles(monkeypatch)

    def rejected(_):
        raise caps._ProbeUnsupported("simulated scaled_mm refusal")

    monkeypatch.setattr(caps, "_probe_native_compute", rejected)
    with pytest.raises(RuntimeError, match="Native NVFP4 qualification failed"):
        nvfp4_rtx50_profiles.require_stack(device)


def test_release_admits_exact_six_software_packed_stages(hardware, monkeypatch):
    device, _, _ = hardware
    profiles = _install_release_profiles(monkeypatch)
    fingerprint = nvfp4_rtx50_profiles.require_stack(device)
    assert nvfp4_rtx50_profiles.STAGES.keys() == _STAGES.keys()
    expected_profiles = {}
    for label, (rows, n, chunk, calibrated, arity, stages) in _STAGES.items():
        x = torch.empty((rows, 3840), dtype=torch.bfloat16, device=device)
        weight = torch.empty((n, 1920), dtype=torch.uint8, device=device)
        grid = torch.empty((n, 240), dtype=torch.uint8, device=device)
        scale = torch.empty((), dtype=torch.float32, device=device)
        context = matmul._qualified_context(x, 3840)
        assert context is not None
        projection = matmul._Projection(
            x, ((weight, grid, scale, None),) * arity, context, scale if calibrated else None
        )
        kind = "group" if arity > 1 else "single"
        shape = tuning.ProjectionShape(rows, n, 3840, chunk, False, calibrated)
        stage = (kind, (shape,) * arity, ())
        tiles = ((128, 128, 128, 4, stages),) * arity
        expected_profiles[stage] = tiles

        assert nvfp4_rtx50_profiles.STAGES[label] == stage
        assert matmul.has_nvfp4_image_group_profile(x, n, arity, calibrated=calibrated) is (arity > 1)
        assert matmul._select_triton_stage(projection) == (kind, (shape,) * arity, tiles)
        assert not tuning._uses_native_packing(context, stage, tiles)

        biased = (weight, grid, scale, torch.empty((n,), dtype=torch.bfloat16, device=device))
        for changed in (
            projection._replace(x=x[:-1]),
            projection._replace(x=x[:, :-64]),
            projection._replace(operands=((weight[:-128], grid[:-128], scale, None),) * arity),
            projection._replace(operands=(biased,) + projection.operands[1:]),
            projection._replace(input_scale=None if calibrated else scale),
        ):
            assert matmul._select_triton_stage(changed) is None
        assert matmul._select_triton_stage(projection, order=tuple(reversed(range(arity)))) is None
        with monkeypatch.context() as changed_chunk:
            changed_chunk.setattr(matmul, "nvfp4_chunk_rows", lambda *_, chunk=chunk, **__: chunk - 16)
            assert matmul._select_triton_stage(projection) is None
        assert matmul._select_triton_stage(projection) == (kind, (shape,) * arity, tiles)

    assert {stage: tiles for by_stack in profiles.values() for stage, tiles in by_stack[fingerprint].items()} == (
        expected_profiles
    )


def test_benchmark_refuses_missing_release_stage_before_probe(hardware, monkeypatch):
    device, _, stack = hardware
    profiles = _install_release_profiles(monkeypatch)
    stage = nvfp4_rtx50_profiles.STAGES["trace-002"]
    for profile in profiles["group"].values():
        profile.pop(stage, None)

    with pytest.raises(RuntimeError, match="Release NVFP4 profile for trace-002 is unavailable"):
        nvfp4_rtx50_profiles.require_stack(device)
    assert stack.probes == []


def test_rtx50_benchmark_refuses_gb10_even_with_all_six_shipped_stages(hardware, monkeypatch):
    device, gpu, stack = hardware
    gpu.name, gpu.minor = "NVIDIA GB10", 1
    stack.machine, stack.driver = "aarch64", "580.178.04"
    _install_release_profiles(monkeypatch)

    context = caps._capability_key_for(device, torch.bfloat16)
    assert tuning.stack_fingerprint(context) == tuning._GB10_STACK
    assert caps.static_refusal_reason(device) is None
    assert len(nvfp4_rtx50_profiles.STAGES) == 6
    for kind, shapes, order in nvfp4_rtx50_profiles.STAGES.values():
        assert tuning.select_triton_tiles(context, kind, shapes, order=order) is not None

    with pytest.raises(RuntimeError, match="Expected a supported desktop RTX 50 release stack.*NVIDIA GB10"):
        nvfp4_rtx50_profiles.require_stack(device)
    assert stack.probes == []


def test_image_group_preflight_requires_exact_shape_and_stack(hardware, monkeypatch):
    device, gpu, stack = hardware
    _install_release_profiles(monkeypatch)
    x = torch.empty((4608, 3840), dtype=torch.bfloat16, device=device)
    assert matmul.has_nvfp4_image_group_profile(x, 10240, 2)

    tuning._device_fingerprint.cache_clear()
    with monkeypatch.context() as unprofiled:
        unprofiled.setattr(
            tuning, "_device_identity", lambda _: pytest.fail("queried a device for an unprofiled shape")
        )
        assert not matmul.has_nvfp4_image_group_profile(x[:-1], 10240, 2)

    for owner, field, value in (
        (gpu, "name", "NVIDIA GeForce RTX 5080 Laptop GPU"),
        (stack, "driver", "620.85.03"),
    ):
        with monkeypatch.context() as ineligible:
            ineligible.setattr(owner, field, value)
            caps._device_identity.cache_clear()
            tuning._device_fingerprint.cache_clear()
            assert not matmul.has_nvfp4_image_group_profile(x, 10240, 2)
        caps._device_identity.cache_clear()
        tuning._device_fingerprint.cache_clear()
        assert matmul.has_nvfp4_image_group_profile(x, 10240, 2)
    assert stack.probes == []


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_recoverable_triton_launch_and_unqualified_driver_use_protected_pytorch(hardware, monkeypatch, system):
    device, _, stack = hardware
    if system == "Windows":
        stack.system = system
        stack.machine, stack.driver = "AMD64", "621.47"
        stack.distribution, stack.triton = "triton-windows", "3.8.0.post29"
        newer_driver, retry_driver = "621.48", "621.47"
    else:
        newer_driver, retry_driver = "620.85.03", "620.85.02"
    initial_driver = stack.driver
    _install_release_profiles(monkeypatch)
    x = torch.empty((16896, 3840), dtype=torch.bfloat16, device=device)
    weight = torch.empty((10240, 1920), dtype=torch.uint8, device=device)
    grid = torch.empty((10240, 240), dtype=torch.uint8, device=device)
    scale = torch.empty((), dtype=torch.float32, device=device)
    expected = torch.empty((16896, 10240), dtype=torch.bfloat16, device=device)
    module = torch.nn.Module()
    calls = []

    class UnsupportedKernel(RuntimeError):
        pass

    def launch(*args, **kwargs):
        assert not kwargs["native_conversion"]
        calls.append("triton")
        raise UnsupportedKernel

    def reference(activation, *_args, context, **_kwargs):
        assert activation is x
        assert caps.check_launch(context)
        calls.append("protected_pytorch")
        return expected

    def project():
        return matmul.nvfp4_native_linear(
            x, weight, grid, scale, None, module=module, fallback=lambda _: pytest.fail("unexpected decode")
        )

    stream = SimpleNamespace(synchronize=lambda: calls.append("synchronize"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda ordinal: stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda ordinal: stream)
    # Stub CUDA execution at the launch boundary while retaining live admission, selection and recovery.
    strategy = matmul._TritonStrategy()
    monkeypatch.setattr(strategy, "_launch", launch)
    monkeypatch.setattr(matmul, "_triton_strategy", strategy)
    monkeypatch.setattr(matmul, "_select_fused_kernels", lambda *_: object())
    monkeypatch.setattr(
        matmul, "_load_triton_matmul", lambda: SimpleNamespace(UnsupportedTritonNVFP4Error=UnsupportedKernel)
    )
    monkeypatch.setattr(matmul, "_launch_scaled_mm", reference)

    assert project() is expected
    assert calls == ["triton", "synchronize", "protected_pytorch"]
    assert health.matmul_health.fallback_counts()["triton_unsupported_variant"] == 1

    calls.clear()
    stack.driver = newer_driver
    caps._device_identity.cache_clear()
    assert project() is expected
    assert calls == ["protected_pytorch"]
    assert [context.driver for context in stack.probes] == [initial_driver, newer_driver]

    calls.clear()
    stack.driver = retry_driver
    caps._device_identity.cache_clear()
    assert project() is expected
    # Returning to the same stack retains its unsupported variant verdict.
    assert calls == (
        ["protected_pytorch"] if retry_driver == initial_driver else ["triton", "synchronize", "protected_pytorch"]
    )
