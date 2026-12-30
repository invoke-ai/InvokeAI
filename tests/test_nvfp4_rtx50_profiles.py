"""Desktop RTX 50 benchmark eligibility and selector routing without live CUDA."""

import platform
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_health as health
from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization import nvfp4_tuning as tuning
from scripts import nvfp4_rtx50_profiles as candidates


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
        driver="620.70.06",
        distribution="triton",
        triton="3.8.0",
        stream=0,
        count=1,
        probes=[],
    )
    monkeypatch.setattr(platform, "system", lambda: stack.system)
    monkeypatch.setattr(platform, "machine", lambda: stack.machine)
    monkeypatch.setattr(platform, "release", lambda: "6.8.0-generic")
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


@pytest.mark.parametrize(
    ("name", "system", "machine", "driver", "distribution", "triton"),
    [
        ("RTX 5080", "Linux", "x86_64", "620.70.06", "triton", "3.8.0"),
        ("RTX 5090", "Linux", "x86_64", "620.85.02", "triton", "3.8.0"),
        ("RTX 5090", "Windows", "AMD64", "621.47", "triton-windows", "3.8.0.post29"),
    ],
    ids=["linux-5080", "linux-5090", "windows-5090"],
)
def test_require_stack_runs_native_qualification(hardware, name, system, machine, driver, distribution, triton):
    device, gpu, stack = hardware
    gpu.name = f"NVIDIA GeForce {name}"
    stack.system, stack.machine, stack.driver, stack.distribution, stack.triton = (
        system,
        machine,
        driver,
        distribution,
        triton,
    )

    admitted = candidates.require_stack(device)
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
    prior_profiles = tuning._PROFILES
    with candidates.candidate_profiles(admitted):
        assert tuning.has_triton_profiles("group", context=context)
    assert tuning._PROFILES is prior_profiles


def test_stack_mismatches_do_not_launch_a_probe(hardware, monkeypatch):
    device, gpu, stack = hardware
    for owner, name, value in (
        (stack, "count", 2),
        (stack, "stream", 1),
        (stack, "driver", "620.70.07"),
        (stack, "triton", "3.8.1"),
        (stack, "triton", None),
        (gpu, "name", "NVIDIA GeForce RTX 5070"),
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
            with pytest.raises(RuntimeError, match="exact screened desktop RTX 50 stack"):
                candidates.require_stack(device)
            assert stack.probes == []

    caps._device_identity.cache_clear()
    tuning.stack_fingerprint.cache_clear()
    admitted = candidates.require_stack(device)
    assert admitted.driver == "620.70.06"

    with monkeypatch.context() as scoped:
        scoped.setattr(stack, "stream", 1)
        with pytest.raises(RuntimeError, match="non-default stream"):
            candidates.require_stack(device)
    assert candidates.require_stack(device) == admitted
    assert len(stack.probes) == 1


def test_cpu_unsupported_torch_and_disabled_compute_refuse_before_cuda(hardware, monkeypatch):
    device, _, _ = hardware
    monkeypatch.setattr(
        torch.cuda, "is_available", lambda: pytest.fail("queried CUDA before the device or build check")
    )
    with pytest.raises(RuntimeError, match="Native NVFP4 is unavailable"):
        candidates.require_stack(torch.device("cpu"))
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    with pytest.raises(RuntimeError, match="Native NVFP4 is unavailable"):
        candidates.require_stack(device)
    monkeypatch.setattr(matmul, "_nvfp4_compute_override", False)
    with pytest.raises(RuntimeError, match="Enable native NVFP4 compute"):
        candidates.require_stack(device)


def test_matching_fingerprint_refuses_failed_native_probe(hardware, monkeypatch):
    device, _, _ = hardware

    def rejected(_):
        raise caps._ProbeUnsupported("simulated scaled_mm refusal")

    monkeypatch.setattr(caps, "_probe_native_compute", rejected)
    with pytest.raises(RuntimeError, match="Native NVFP4 qualification failed"):
        candidates.require_stack(device)


def test_candidate_scope_routes_only_screened_shapes_and_restores_after_failure(hardware):
    device, _, _ = hardware
    prior_profiles = tuning._PROFILES
    stack = candidates.require_stack(device)
    context = caps._capability_key_for(device, torch.bfloat16)
    shapes = {
        "z-image-2048-joint-text512-ff-in": (16896, 10240, 4128, False, 1, 3),
        "z-image-1024-joint-text512-w1-w3": (4608, 10240, 4128, False, 2, 3),
        "z-image-2048-joint-text512-w1-w3": (16896, 10240, 4128, False, 2, 3),
        "z-image-2048-image-refiner-w1-w3": (16384, 10240, 4128, False, 2, 3),
        "trace-001": (4224, 3840, 2960, True, 3, 2),
        "trace-002": (4224, 10240, 4128, True, 2, 3),
    }
    assert candidates.STAGES.keys() == shapes.keys()
    for single_only in (False, True):
        with (
            pytest.raises(ValueError, match="arm failed"),
            candidates.candidate_profiles(stack, single_only=single_only),
        ):
            for label, (rows, n, chunk, calibrated, arity, stages) in shapes.items():
                x = torch.empty((rows, 3840), dtype=torch.bfloat16, device=device)
                weight = torch.empty((n, 1920), dtype=torch.uint8, device=device)
                scale = torch.empty((), device=device)
                projection = matmul._Projection(
                    x, ((weight, scale, scale, None),) * arity, context, scale if calibrated else None
                )
                kind = "group" if arity > 1 else "single"
                stage = (kind, (tuning.ProjectionShape(rows, n, 3840, chunk, False, calibrated),) * arity, ())
                assert candidates.STAGES[label] == stage
                active = not single_only or arity == 1
                assert matmul.has_nvfp4_image_group_profile(x, n, arity, calibrated=calibrated) is (
                    active and arity > 1
                )
                selected = matmul._select_triton_stage(projection)
                if active:
                    assert selected is not None
                    assert selected.tiles == ((128, 128, 128, 4, stages),) * arity
                    assert not tuning._uses_native_packing(context, stage, selected.tiles)
                else:
                    assert selected is None
                assert matmul._select_triton_stage(projection, order=tuple(reversed(range(arity)))) is None
                assert matmul._select_triton_stage(projection._replace(x=x[:-1])) is None
            raise ValueError("arm failed")
        assert tuning._PROFILES is prior_profiles

    with pytest.raises(RuntimeError, match="exact screened desktop RTX 50 stack"):
        with candidates.candidate_profiles(stack._replace(driver="620.70.07")):
            pytest.fail("an unsupported stack entered the benchmark override")
    assert tuning._PROFILES is prior_profiles
