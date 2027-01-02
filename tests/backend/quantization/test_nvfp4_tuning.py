from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from invokeai.backend.quantization import nvfp4_capability as caps
from invokeai.backend.quantization import nvfp4_matmul as matmul
from invokeai.backend.quantization import nvfp4_tuning as tuning
from invokeai.backend.quantization import torch_builds
from invokeai.backend.quantization.nvfp4_capability import _CapabilityKey
from scripts import benchmark_nvfp4 as bench

_NATIVE_PACK_CASES = (
    "krea2-attention-out",
    "krea2-1024-joint-text512-kv",
    "z-image-1024-joint-text512-ff-out",
    "z-image-1024-joint-text512-qkv",
    "z-image-2048-attention-out",
    "z-image-2048-joint-text512-attention",
    "z-image-2048-joint-text512-ff-out",
    "z-image-2048-joint-text512-qkv",
    "z-image-2048-joint-text512-w1-w3",
    "z-image-2048-image-refiner-qkv",
    "ltx-33-video-ff-out",
)
_SQUARE_TILE = (128, 128, 128, 4, 3)
_QWEN_IMAGE_GROUP = ("group", (tuning.ProjectionShape(4096, 3072, 3072, 2144, True, True),) * 3, ())
_GB10_Z_GROUPS = {
    ("group", (tuning.ProjectionShape(rows, n, 3840, chunk, False, True),) * count, ()): (_SQUARE_TILE,) * count
    for rows, n, chunk, count in (
        (4224, 3840, 2960, 3),
        (4224, 10240, 4128, 2),
        (3200, 3840, 2960, 3),
        (3200, 10240, 3200, 2),
    )
}
_N1X_Z_GROUPS = _GB10_Z_GROUPS | {
    ("group", (tuning.ProjectionShape(4224, 10240, 3840, 4128, False, True),) * 2, ()): ((128, 128, 128, 4, 2),) * 2
}
_GB10_Z_SINGLES = {
    ("single", (tuning.ProjectionShape(rows, n, k, chunk, False, True),), ()): (_SQUARE_TILE,)
    for rows, n, k, chunk in (
        (4224, 3840, 3840, 2960),
        (4224, 10240, 3840, 4128),
        (4224, 3840, 10240, 3680),
        (3200, 3840, 3840, 2960),
        (3200, 10240, 3840, 3200),
        (3200, 3840, 10240, 3200),
    )
}
_N1X_Z_SINGLES = {
    ("single", (tuning.ProjectionShape(rows, n, k, chunk, False, True),), ()): (tile,)
    for rows, n, k, chunk, tile in (
        (4224, 3840, 3840, 2960, _SQUARE_TILE),
        (4224, 10240, 3840, 4128, (128, 128, 128, 4, 2)),
        (4224, 3840, 10240, 3680, (64, 128, 128, 4, 3)),
        (3200, 3840, 3840, 2960, _SQUARE_TILE),
        (3200, 3840, 10240, 3200, _SQUARE_TILE),
    )
}
_QWEN_SINGLE_PROFILES = (
    (tuning.ProjectionShape(512, 12288, 4096, 512, False, False), ((64, 128, 128, 4, 3),)),
    (tuning.ProjectionShape(4096, 3072, 3072, 2144, True, True), ((128, 128, 128, 4, 3),)),
    (tuning.ProjectionShape(4096, 12288, 3072, 3856, True, True), ((128, 128, 128, 4, 3),)),
)


@pytest.fixture
def profiled_stack(monkeypatch):
    monkeypatch.setattr(tuning.platform, "system", lambda: "Linux")
    monkeypatch.setattr(tuning.platform, "machine", lambda: "aarch64")
    monkeypatch.setattr(tuning.platform, "release", lambda: "6.8.0-52-generic")
    monkeypatch.setattr(torch_builds, "_has_wsl_gpu_bridge", lambda: False)
    monkeypatch.setattr(torch.version, "git_version", "torch-commit")
    monkeypatch.setattr(tuning, "version", lambda name: {"triton": "3.8.0"}[name])
    tuning.stack_fingerprint.cache_clear()
    monkeypatch.setattr(tuning, "_logged_unmatched_release_stacks", set())
    context = _CapabilityKey(
        "2.14.1+cu130",
        torch.device("cuda:0"),
        torch.bfloat16,
        "single-device default stream",
        "13.0",
        ("GPU", "uuid"),
        (12, 1),
        "580.178.04",
    )
    fingerprint = tuning.stack_fingerprint(context)
    yield context, fingerprint
    tuning.stack_fingerprint.cache_clear()


def test_empty_profile_reads_no_device_or_package_information(monkeypatch):
    monkeypatch.setattr(tuning, "_PROFILES", {})

    def unexpected(_):
        pytest.fail("the selector consulted the stack with no qualified profiles")

    monkeypatch.setattr(tuning, "stack_fingerprint", unexpected)
    assert not tuning.has_triton_profiles("cross")
    assert tuning.select_triton_tiles(None, "single", ()) is None


def test_selector_matches_the_entire_ordered_stage(monkeypatch, profiled_stack):
    context, fingerprint = profiled_stack
    q = tuning.ProjectionShape(1920, 2048, 4096, 1760, True, False)
    kv = tuning.ProjectionShape(34, 2048, 2048, 34, True, False)
    projections = (q, kv, kv)
    order = (0, 1, 2)
    tile = (64, 128, 128, 4, 2)
    tiles = (tile, (16, 64, 128, 4, 2), tile)
    monkeypatch.setattr(tuning, "_PROFILES", {"cross": {fingerprint: {("cross", projections, order): tiles}}})
    assert tuning.has_triton_profiles("cross")
    assert tuning.has_triton_profiles("cross", context=context)
    assert not tuning.has_triton_profiles("cross", context=replace(context, driver="different"))
    assert not tuning.has_triton_profiles("group")
    assert tuning.select_triton_tiles(context, "cross", projections, order=order) == tiles
    assert tuning.select_triton_tiles(context, "group", projections) is None
    assert tuning.select_triton_tiles(context, "cross", projections, order=(2, 0, 1)) is None
    assert tuning.select_triton_tiles(context, "cross", (kv, q, kv), order=order) is None
    for changed in (
        q._replace(rows=1904),
        q._replace(n=4096),
        q._replace(k=2048),
        q._replace(chunk_rows=1744),
        q._replace(bias=False),
        q._replace(calibrated=True),
    ):
        assert tuning.select_triton_tiles(context, "cross", (changed, kv, kv), order=order) is None


def test_only_exact_installed_stack_reuses_profile(monkeypatch, profiled_stack):
    context, fingerprint = profiled_stack
    projections = (tuning.ProjectionShape(19, 128, 64, 19, False, False),)
    tiles = ((32, 64, 64, 4, 2),)
    monkeypatch.setattr(tuning, "_PROFILES", {"single": {fingerprint: {("single", projections, ()): tiles}}})
    assert tuning.select_triton_tiles(context, "single", projections) == tiles
    assert tuning.select_triton_tiles(replace(context, identity=("GPU", "uuid2")), "single", projections) == tiles
    for changed in (
        replace(context, identity=("different GPU", "uuid")),
        replace(context, capability=(12, 0)),
        replace(context, driver="580.178.05"),
        replace(context, runtime="13.1"),
        replace(context, build="2.14.2+cu130"),
    ):
        assert tuning.select_triton_tiles(changed, "single", projections) is None
    monkeypatch.setattr(torch.version, "git_version", "different-commit")
    tuning.stack_fingerprint.cache_clear()
    assert tuning.select_triton_tiles(context, "single", projections) is None
    monkeypatch.setattr(torch.version, "git_version", "torch-commit")
    monkeypatch.setattr(tuning, "version", lambda name: "3.8.0.post1")
    tuning.stack_fingerprint.cache_clear()
    assert tuning.select_triton_tiles(context, "single", projections) is None


@pytest.fixture
def gb10_build(monkeypatch, profiled_stack):
    context, _ = profiled_stack
    monkeypatch.setattr(torch, "__version__", context.build)
    monkeypatch.setattr(torch.version, "cuda", context.runtime)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "git_version", tuning._GB10_STACK.torch_commit)
    tuning.stack_fingerprint.cache_clear()
    return replace(context, identity=("NVIDIA GB10", "uuid"))


@pytest.mark.parametrize(
    ("machine", "native_gpu", "native_sm", "native_driver"),
    [
        pytest.param("aarch64", "NVIDIA GB10", (12, 1), "580.178.04", id="spark-n1x"),
        pytest.param("x86_64", "NVIDIA GeForce RTX 5090", (12, 0), "620.85.02", id="rtx-5090"),
    ],
)
@pytest.mark.parametrize(
    ("release", "gpu_bridge"),
    [
        pytest.param("6.18.58.1-microsoft-standard-WSL2", False, id="standard"),
        pytest.param("6.18.58.1-custom-WSL2", False, id="custom-marker"),
        pytest.param("6.18.58.1-custom", True, id="dxg-only"),
    ],
)
def test_wsl2_does_not_inherit_native_release_profiles(
    monkeypatch, gb10_build, machine, native_gpu, native_sm, native_driver, release, gpu_bridge
):
    monkeypatch.setattr(tuning.platform, "machine", lambda: machine)
    monkeypatch.setattr(tuning, "_device_identity", lambda _: pytest.fail("release profile check queried a device"))
    native = replace(gb10_build, identity=(native_gpu, "uuid"), capability=native_sm, driver=native_driver)
    native_profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", native_profiles)
    monkeypatch.setattr(tuning, "_PROFILES", native_profiles)
    assert tuning.has_triton_profiles("single", context=native)
    assert tuning.has_calibrated_qwen_group() is (machine == "aarch64")

    monkeypatch.setattr(tuning.platform, "release", lambda: release)
    monkeypatch.setattr(torch_builds, "_has_wsl_gpu_bridge", lambda: gpu_bridge)
    wsl_profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", wsl_profiles)
    monkeypatch.setattr(tuning, "_PROFILES", wsl_profiles)
    assert not tuning.has_calibrated_qwen_group()
    assert not any(tuning.has_triton_profiles(stage) for stage in ("single", "group", "cross"))


def test_gb10_release_profile_selects_only_the_measured_variant(monkeypatch, gb10_build):
    context = gb10_build
    monkeypatch.setattr(tuning, "_PROFILES", tuning._release_profiles())
    joint_attention = tuning.ProjectionShape(4608, 3840, 3840, 2960, False, False)

    assert tuning.select_triton_tiles(context, "single", (joint_attention,)) == ((128, 128, 128, 4, 2),)
    assert not tuning.has_triton_stage(("single", (joint_attention._replace(rows=4640),), ()))
    assert tuning.select_triton_tiles(replace(context, driver="580.178.05"), "single", (joint_attention,)) is None
    monkeypatch.setattr(tuning, "version", lambda name: "3.8.1")
    assert not tuning._release_profiles()


def test_shipped_profile_mismatch_logs_once_per_live_stack(monkeypatch, caplog, gb10_build):
    profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_PROFILES", profiles)
    caplog.set_level("INFO", logger=tuning.__name__)
    joint_attention = tuning.ProjectionShape(4608, 3840, 3840, 2960, False, False)

    assert tuning.has_triton_profiles("single", context=gb10_build)
    assert tuning.select_triton_tiles(gb10_build, "single", (joint_attention,)) == ((128, 128, 128, 4, 2),)
    assert tuning.select_triton_tiles(gb10_build, "single", (joint_attention._replace(rows=4609),)) is None
    assert not caplog.records

    newer_driver = replace(gb10_build, driver="580.180.01")
    assert tuning.stack_fingerprint(newer_driver).driver == "580.180.01"
    with monkeypatch.context() as screening:
        screening.setattr(tuning, "_PROFILES", profiles.copy())
        assert not tuning.has_triton_profiles("single", context=newer_driver)
    assert not caplog.records

    same_stack = replace(newer_driver, identity=("NVIDIA GB10", "second-device-uuid"))
    logging_started = Event()
    resume_logging = Event()
    log_info = tuning.logger.info

    def pause_first_notice(message):
        log_info(message)
        if not logging_started.is_set():
            logging_started.set()
            assert resume_logging.wait(timeout=10)

    monkeypatch.setattr(tuning.logger, "info", pause_first_notice)
    with ThreadPoolExecutor(max_workers=1) as worker:
        first = worker.submit(tuning.has_triton_profiles, "single", context=newer_driver)
        try:
            assert logging_started.wait(timeout=10)
            assert not tuning.has_triton_profiles("group", context=same_stack)
        finally:
            resume_logging.set()
        assert not first.result(timeout=10)

    assert tuning.select_triton_tiles(newer_driver, "single", (joint_attention,)) is None
    assert len(caplog.records) == 1
    assert "580.180.01" in caplog.records[0].message
    assert "protected PyTorch" in caplog.records[0].message


@pytest.mark.parametrize(("shape", "tiles"), _QWEN_SINGLE_PROFILES)
def test_gb10_qwen_single_profiles_require_the_exact_software_packed_stage(monkeypatch, gb10_build, shape, tiles):
    context = gb10_build
    profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_PROFILES", profiles)
    assert tuning.select_triton_tiles(context, "single", (shape,)) == tiles
    assert not tuning._uses_native_packing(context, ("single", (shape,), ()), tiles)

    for variant in (
        shape._replace(bias=not shape.bias),
        shape._replace(calibrated=not shape.calibrated),
        shape._replace(rows=shape.rows + 1),
        shape._replace(chunk_rows=shape.chunk_rows - 16),
    ):
        assert tuning.select_triton_tiles(context, "single", (variant,)) is None
    assert tuning.select_triton_tiles(replace(context, driver="580.178.05"), "single", (shape,)) is None
    assert tuning.select_triton_tiles(context, "single", (shape,)) == tiles


def test_release_native_packing_matches_only_rechecked_reachable_stages(monkeypatch, gb10_build):
    context = gb10_build
    profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_PROFILES", profiles)
    cases = bench._cases() | bench._shared_cases()
    expected = {cases[label] for label in _NATIVE_PACK_CASES} | _GB10_Z_GROUPS.keys() | _GB10_Z_SINGLES.keys()
    expected.add(_QWEN_IMAGE_GROUP)
    assert len(expected) == 22
    assert {
        stage
        for by_stack in profiles.values()
        for stage, tiles in by_stack[tuning._GB10_STACK].items()
        if tuning._uses_native_packing(context, stage, tiles)
    } == expected

    stage = cases["z-image-2048-joint-text512-qkv"]
    kind, shapes, order = stage
    tiles = tuning.select_triton_tiles(context, kind, shapes, order=order)
    assert tiles is not None and tuning._uses_native_packing(context, stage, tiles)
    assert not tuning._uses_native_packing(context, stage, ((128, 128, 128, 4, 2),) + tiles[1:])
    assert not tuning._uses_native_packing(context, (kind, shapes, (2, 0, 1)), tiles)
    assert not tuning._uses_native_packing(context, (kind, (shapes[0]._replace(rows=16928),) * 3, order), tiles)
    for unqualified in (replace(context, driver="580.178.05"), replace(context, identity=("Other SM 12.1 GPU", "id"))):
        assert not tuning._uses_native_packing(unqualified, stage, tiles)

    with monkeypatch.context() as screening:
        screening.setattr(tuning, "_PROFILES", profiles.copy())
        assert tuning.select_triton_tiles(context, kind, shapes, order=order) == tiles
        assert not tuning._uses_native_packing(context, stage, tiles)
    assert tuning._uses_native_packing(context, stage, tiles)


@pytest.fixture
def uncached_device_fingerprint():
    tuning._device_fingerprint.cache_clear()
    yield
    tuning._device_fingerprint.cache_clear()


@pytest.mark.parametrize(("build_fixture", "count"), [("gb10_build", 2), ("n1x_build", 3)])
def test_image_group_profiles_admit_only_the_exact_group_on_their_stack(
    monkeypatch, request, uncached_device_fingerprint, build_fixture, count
):
    context = request.getfixturevalue(build_fixture)
    fingerprint = tuning.stack_fingerprint(context)
    assert fingerprint in (tuning._GB10_STACK, tuning._N1X_STACK)
    exact = tuning.ProjectionShape(4608, 3840, 3840, 2960, False, False)
    stage = ("group", (exact,) * count, ())
    tiles = ((128, 128, 128, 4, 2),) * count
    group = {}
    monkeypatch.setattr(tuning, "_PROFILES", {"group": {fingerprint: group}})
    monkeypatch.setattr(tuning, "_device_identity", lambda _: (context.identity, context.capability, context.driver))

    with FakeTensorMode():
        x = torch.empty((1, 4608, 3840), device="cuda:0", dtype=torch.bfloat16)
        wrong_rows = torch.empty((1, 4607, 3840), device="cuda:0", dtype=torch.bfloat16)
        wrong_k = torch.empty((1, 4608, 3776), device="cuda:0", dtype=torch.bfloat16)
        wrong_dtype = torch.empty((1, 4608, 3840), device="cuda:0", dtype=torch.float32)
    assert not matmul.has_nvfp4_image_group_profile(x, 3840, count)
    group[stage] = tiles
    assert matmul.has_nvfp4_image_group_profile(x, 3840, count)
    with matmul.use_nvfp4_reference_strategy():
        assert not matmul.has_nvfp4_image_group_profile(x, 3840, count)
    other_count = 3 if count == 2 else 2
    assert not matmul.has_nvfp4_image_group_profile(x, 3840, other_count)
    assert not matmul.has_nvfp4_image_group_profile(x, 10240, count)
    for activation in (wrong_rows, wrong_k, wrong_dtype):
        assert not matmul.has_nvfp4_image_group_profile(activation, 3840, count)

    for device_identity in (
        (("Other GPU", "uuid"), (12, 1), context.driver),
        (context.identity, (12, 0), context.driver),
        (context.identity, (12, 1), "580.178.03"),
    ):
        tuning._device_fingerprint.cache_clear()
        monkeypatch.setattr(tuning, "_device_identity", lambda _, value=device_identity: value)
        assert not matmul.has_nvfp4_image_group_profile(x, 3840, count)

    tuning._device_fingerprint.cache_clear()
    monkeypatch.setattr(tuning, "_device_identity", lambda _: (context.identity, context.capability, context.driver))
    with monkeypatch.context() as different_build:
        different_build.setattr(torch.version, "git_version", "different-commit")
        assert not matmul.has_nvfp4_image_group_profile(x, 3840, count)

    other_stack = tuning._N1X_STACK if fingerprint == tuning._GB10_STACK else tuning._GB10_STACK
    tuning._device_fingerprint.cache_clear()
    monkeypatch.setattr(tuning, "_PROFILES", {"group": {other_stack: group}})
    assert not matmul.has_nvfp4_image_group_profile(x, 3840, count)


def test_biased_calibrated_qwen_group_matches_the_exact_profile(monkeypatch, gb10_build, uncached_device_fingerprint):
    monkeypatch.setattr(tuning, "_PROFILES", tuning._release_profiles())
    context = gb10_build
    monkeypatch.setattr(tuning, "_device_identity", lambda _: (context.identity, context.capability, context.driver))
    with FakeTensorMode():
        x = torch.empty((1, 4096, 3072), device="cuda:0", dtype=torch.bfloat16)

    assert matmul.has_nvfp4_image_group_profile(x, 3072, 3, calibrated=True, bias=True)
    assert not matmul.has_nvfp4_image_group_profile(x, 3072, 3, calibrated=True, bias=False)


def test_image_group_preflight_matches_the_stage_on_each_release_stack(
    monkeypatch, gb10_build, uncached_device_fingerprint
):
    first = tuning.ProjectionShape(4608, 3840, 3840, 2960, False, False)
    second = first._replace(rows=4096)
    tile = (_SQUARE_TILE,) * 3
    fingerprint = tuning._GB10_STACK
    other_driver = "580.178.05"
    profiles = {
        "group": {
            fingerprint._replace(driver=other_driver): {
                ("group", (first,) * 3, ()): tile,
                ("group", (second,) * 3, (2, 0, 1)): tile,
            },
            fingerprint: {
                ("group", (first,) * 3, (2, 0, 1)): tile,
                ("group", (second,) * 3, ()): tile,
            },
        },
    }
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_PROFILES", profiles)
    with FakeTensorMode():
        first_x = torch.empty((first.rows, first.k), device="cuda:0", dtype=torch.bfloat16)
        second_x = torch.empty((second.rows, second.k), device="cuda:0", dtype=torch.bfloat16)
        absent_x = torch.empty((first.rows + 1, first.k), device="cuda:0", dtype=torch.bfloat16)

    with monkeypatch.context() as absent:
        absent.setattr(tuning, "_device_identity", lambda _: pytest.fail("read device identity for an absent stage"))
        assert not matmul.has_nvfp4_image_group_profile(absent_x, first.n, 3)

    for driver in (fingerprint.driver, other_driver):
        tuning._device_fingerprint.cache_clear()
        monkeypatch.setattr(
            tuning, "_device_identity", lambda _, driver=driver: (gb10_build.identity, gb10_build.capability, driver)
        )
        assert matmul.has_nvfp4_image_group_profile(first_x, first.n, 3) is (driver == other_driver)
        assert matmul.has_nvfp4_image_group_profile(second_x, second.n, 3) is (driver == fingerprint.driver)


def test_image_group_declines_bias_calibration_other_order_and_missing_triton(
    monkeypatch, gb10_build, uncached_device_fingerprint
):
    exact = tuning.ProjectionShape(4608, 3840, 3840, 2960, False, False)
    exact_stage = ("group", (exact,) * 3, ())
    tile = ((128, 128, 128, 4, 2),) * 3
    by_stack = {
        tuning._GB10_STACK: {
            ("group", (exact, exact._replace(bias=True), exact), ()): tile,
            ("group", (exact._replace(calibrated=True),) * 3, ()): tile,
            ("group", (exact._replace(chunk_rows=2944),) * 3, ()): tile,
            ("group", (exact,) * 3, (2, 0, 1)): tile,
        },
    }
    with FakeTensorMode():
        x = torch.empty((1, 4608, 3840), device="cuda:0", dtype=torch.bfloat16)
    monkeypatch.setattr(tuning, "_PROFILES", {"group": by_stack})
    monkeypatch.setattr(tuning, "_device_identity", lambda _: pytest.fail("read device identity without a profile"))
    assert not matmul.has_nvfp4_image_group_profile(x, 3840, 3)

    def missing_triton(name):
        raise tuning.PackageNotFoundError(name)

    monkeypatch.setattr(tuning, "version", missing_triton)
    context = gb10_build
    monkeypatch.setattr(tuning, "_device_identity", lambda _: (context.identity, context.capability, context.driver))
    by_stack[tuning._GB10_STACK][exact_stage] = tile
    assert not matmul.has_nvfp4_image_group_profile(x, 3840, 3)


@pytest.fixture
def n1x_build(monkeypatch):
    monkeypatch.setattr(tuning.platform, "system", lambda: "Windows")
    monkeypatch.setattr(tuning.platform, "machine", lambda: "ARM64")
    monkeypatch.setattr(torch, "__version__", "2.14.0+cu134")
    monkeypatch.setattr(torch.version, "cuda", "13.4")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.version, "git_version", tuning._N1X_STACK.torch_commit)
    monkeypatch.setattr(tuning, "version", lambda name: {"triton-windows": "3.8.0.post29"}[name])
    stack = tuning._N1X_STACK
    return _CapabilityKey(
        stack.torch_build,
        torch.device("cuda:0"),
        torch.bfloat16,
        "single-device default stream",
        stack.cuda,
        (stack.gpu, "uuid"),
        stack.capability,
        stack.driver,
    )


def test_n1x_bias_rounding_uses_the_exact_padded_multiply_shape(monkeypatch, n1x_build):
    monkeypatch.setattr(tuning, "_N1X_BIAS_ROUNDING", tuning._n1x_bias_rounding())
    assert tuning.separate_bias_rounding(112, 2048, 2048) is True
    assert tuning.separate_bias_rounding(912, 2048, 2048) is False
    assert tuning.separate_bias_rounding(320, 2048, 4096) is True
    assert tuning.separate_bias_rounding(320, 4096, 2048) is False
    assert tuning.separate_bias_rounding(34, 2048, 2048) is None
    assert tuning.separate_bias_rounding(64, 2048, 2048) is None


@pytest.mark.parametrize("different_build", ["torch", "triton"])
def test_n1x_on_unmeasured_software_declines_rounding_and_release_profiles(monkeypatch, n1x_build, different_build):
    if different_build == "torch":
        monkeypatch.setattr(torch.version, "git_version", "different-commit")
    else:
        monkeypatch.setattr(tuning, "version", lambda name: "3.8.0.post28")
    monkeypatch.setattr(tuning, "_N1X_BIAS_ROUNDING", tuning._n1x_bias_rounding())
    assert tuning.separate_bias_rounding(112, 2048, 2048) is None
    assert not tuning._release_profiles()


def test_n1x_release_selects_only_screened_ltx_stages(monkeypatch, n1x_build):
    monkeypatch.setattr(tuning, "_N1X_BIAS_ROUNDING", tuning._n1x_bias_rounding())
    monkeypatch.setattr(tuning, "_PROFILES", tuning._release_profiles())
    context = n1x_build
    audio_9 = tuning.ProjectionShape(9, 2048, 2048, 9, True, False)
    video_9 = tuning.ProjectionShape(320, 2048, 4096, 320, True, False)
    audio = tuning.ProjectionShape(34, 2048, 2048, 34, True, False)
    text = tuning.ProjectionShape(1024, 2048, 2048, 912, True, False)
    video = tuning.ProjectionShape(1920, 2048, 4096, 1760, True, False)
    square_tile = (128, 128, 128, 4, 3)
    audio_tile = (32, 128, 128, 4, 2)
    short_audio_tile = (16, 64, 128, 4, 2)
    short_video_tile = (64, 128, 128, 4, 3)

    video_ff_out = tuning.ProjectionShape(320, 4096, 16384, 320, False, False)
    assert tuning.select_triton_tiles(context, "single", (video_ff_out,)) == ((128, 64, 256, 4, 2),)
    for shape, _ in _QWEN_SINGLE_PROFILES:
        assert tuning.select_triton_tiles(context, "single", (shape,)) is None
    assert tuning.select_triton_tiles(context, "group", (audio,) * 3) == (audio_tile,) * 3
    for projections, tiles in (
        ((audio_9, video_9, video_9), (audio_tile, short_video_tile, short_video_tile)),
        ((audio_9, text, text), (short_audio_tile, square_tile, square_tile)),
        ((video_9, audio_9, audio_9), (short_video_tile, short_audio_tile, short_audio_tile)),
        ((audio, text, text), ((64, 128, 128, 4, 3), square_tile, square_tile)),
        ((audio, video, video), ((64, 64, 128, 4, 3), square_tile, square_tile)),
        ((video, audio, audio), ((128, 128, 128, 4, 2), audio_tile, audio_tile)),
    ):
        assert tuning.select_triton_tiles(context, "cross", projections, order=(2, 0, 1)) == tiles
        assert tuning.select_triton_tiles(context, "cross", projections, order=(0, 1, 2)) is None
    assert tuning.select_triton_tiles(replace(context, driver="622.03"), "group", (audio,) * 3) is None
    assert tuning.select_triton_tiles(replace(context, identity=("NVIDIA GB10", "uuid")), "group", (audio,) * 3) is None

    assert not tuning.has_triton_stage(("group", (audio_9,) * 3, ()))
    assert tuning.select_triton_tiles(context, "group", (audio_9,) * 3) is None
    for audio_shape in (audio_9, audio):
        for bias in (False, True):
            shape = audio_shape._replace(bias=bias)
            assert not tuning.has_triton_stage(("single", (shape,), ()))
            assert tuning.select_triton_tiles(context, "single", (shape,)) is None
    video_self = video._replace(n=4096, chunk_rows=1920)
    assert tuning.select_triton_tiles(context, "group", (video_self,) * 3) is None


@pytest.mark.parametrize("build_fixture", ["gb10_build", "n1x_build"])
def test_release_enables_only_rechecked_image_groups(monkeypatch, request, build_fixture):
    context = request.getfixturevalue(build_fixture)
    monkeypatch.setattr(tuning, "_N1X_BIAS_ROUNDING", tuning._n1x_bias_rounding())
    fingerprint = tuning.stack_fingerprint(context)
    profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_PROFILES", profiles)
    shipped = profiles["group"][fingerprint]
    excluded = {"z-image-context-refiner-text512-qkv", "z-image-context-refiner-text512-w1-w3"}
    if fingerprint == tuning._N1X_STACK:
        excluded.add("z-image-1024-image-refiner-w1-w3")
    tile = (128, 128, 128, 4, 3)
    expected = {stage: (tile,) * len(stage[1]) for name, stage in bench._shared_cases().items() if name not in excluded}
    expected.update(_GB10_Z_GROUPS if fingerprint == tuning._GB10_STACK else _N1X_Z_GROUPS)
    assert {stage: tiles for stage, tiles in shipped.items() if not any(shape.bias for shape in stage[1])} == expected


@pytest.mark.parametrize("build_fixture", ["gb10_build", "n1x_build"])
def test_calibrated_z_profiles_require_exact_stack_shapes_and_tiles(monkeypatch, request, build_fixture):
    context = request.getfixturevalue(build_fixture)
    monkeypatch.setattr(tuning, "_N1X_BIAS_ROUNDING", tuning._n1x_bias_rounding())
    fingerprint = tuning.stack_fingerprint(context)
    profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_PROFILES", profiles)
    expected = _GB10_Z_GROUPS | _GB10_Z_SINGLES if fingerprint == tuning._GB10_STACK else _N1X_Z_GROUPS | _N1X_Z_SINGLES
    assert {
        stage: tiles
        for table in profiles.values()
        for stage, tiles in table.get(fingerprint, {}).items()
        if all(shape.calibrated and not shape.bias for shape in stage[1])
    } == expected
    if fingerprint == tuning._N1X_STACK:
        assert {
            stage
            for table in profiles.values()
            for stage, tiles in table.get(fingerprint, {}).items()
            if tuning._uses_native_packing(context, stage, tiles)
        } == expected.keys()
    for stage, tiles in expected.items():
        kind, shapes, order = stage
        shape = shapes[0]
        assert tuning.select_triton_tiles(context, kind, shapes, order=order) == tiles
        assert tuning._uses_native_packing(context, stage, tiles)
        assert not tuning._uses_native_packing(context, stage, ((32, 64, 64, 4, 2),) * len(shapes))
        assert tuning.select_triton_tiles(replace(context, driver="different"), kind, shapes, order=order) is None
        for variant in (
            shape._replace(rows=shape.rows - 16),
            shape._replace(chunk_rows=shape.chunk_rows - 16),
            shape._replace(bias=True),
            shape._replace(calibrated=False),
        ):
            assert tuning.select_triton_tiles(context, kind, (variant,) + shapes[1:], order=order) is None


@pytest.mark.parametrize("build_fixture", ["gb10_build", "n1x_build"])
def test_new_qwen_and_ltx_stages_select_only_on_gb10(monkeypatch, request, build_fixture):
    context = request.getfixturevalue(build_fixture)
    monkeypatch.setattr(tuning, "_N1X_BIAS_ROUNDING", tuning._n1x_bias_rounding())
    fingerprint = tuning.stack_fingerprint(context)
    profiles = tuning._release_profiles()
    monkeypatch.setattr(tuning, "_RELEASE_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_PROFILES", profiles)
    monkeypatch.setattr(tuning, "_device_identity", lambda _: pytest.fail("load-time profile check queried a device"))
    gb10 = fingerprint == tuning._GB10_STACK
    assert tuning.has_calibrated_qwen_group() is gb10
    if gb10:
        assert sum(len(table[fingerprint]) for table in profiles.values()) == 44
    stages = {
        _QWEN_IMAGE_GROUP: (_SQUARE_TILE,) * 3,
        ("single", (tuning.ProjectionShape(1920, 4096, 16384, 1920, False, False),), ()): (_SQUARE_TILE,),
        ("group", (tuning.ProjectionShape(18, 2048, 2048, 18, True, False),) * 3, ()): ((128, 64, 256, 4, 2),) * 3,
        ("group", (tuning.ProjectionShape(1024, 2048, 2048, 912, True, False),) * 2, ()): ((64, 128, 128, 4, 3),) * 2,
    }
    for (kind, shapes, order), tiles in stages.items():
        assert tuning.select_triton_tiles(context, kind, shapes, order=order) == (tiles if gb10 else None)
        shape = shapes[0]
        for variant in (
            shape._replace(bias=not shape.bias),
            shape._replace(calibrated=not shape.calibrated),
            shape._replace(chunk_rows=shape.chunk_rows - 1),
        ):
            assert tuning.select_triton_tiles(context, kind, (variant,) * len(shapes), order=order) is None
        assert tuning.select_triton_tiles(replace(context, driver="different"), kind, shapes, order=order) is None


def test_other_platforms_keep_fused_bias_rounding(monkeypatch, profiled_stack):
    monkeypatch.setattr(tuning, "_N1X_BIAS_ROUNDING", tuning._n1x_bias_rounding())
    assert tuning.separate_bias_rounding(112, 2048, 2048) is False
    assert tuning.separate_bias_rounding(34, 2048, 2048) is False


@pytest.mark.slow
@torch.inference_mode()
def test_shipped_profiles_match_protected_pytorch_on_hardware(monkeypatch):
    if not tuning._PROFILES:
        pytest.skip("This build has no shipped NVFP4 Triton profiles")
    device = torch.device("cuda:0")
    if refusal := caps.static_refusal_reason(device):
        pytest.skip(refusal)
    context = caps._capability_key_for(device, torch.bfloat16)
    fingerprint = tuning.stack_fingerprint(context)
    stages = [stage for by_stack in tuning._PROFILES.values() for stage in by_stack.get(fingerprint, ())]
    if not stages:
        pytest.skip("This exact device and software stack has no shipped NVFP4 Triton profiles")

    from invokeai.backend.quantization import nvfp4_matmul_kernels as kernels

    assert caps._native_compute_available(context)
    monkeypatch.setattr(matmul, "_nvfp4_compute_override", True)
    rng = torch.Generator(device=device).manual_seed(10729)
    cases = bench._cases() | bench._shared_cases()
    if fingerprint == tuning._GB10_STACK:
        native_stages = (
            {cases[label] for label in _NATIVE_PACK_CASES}
            | _GB10_Z_GROUPS.keys()
            | _GB10_Z_SINGLES.keys()
            | {_QWEN_IMAGE_GROUP}
        )
    elif fingerprint == tuning._N1X_STACK:
        native_stages = _N1X_Z_GROUPS.keys() | _N1X_Z_SINGLES.keys()
    else:
        native_stages = set()

    def check_stage(stage):
        fixture = bench._fixture(stage, device, rng)
        shape = stage[1][0]
        image_group = stage[0] == "group" and (not shape.bias or stage == _QWEN_IMAGE_GROUP)
        dynamic_image_group = image_group and not bench._calibrated_group(stage)
        if image_group:
            assert matmul.has_nvfp4_image_group_profile(
                fixture.query, shape.n, len(stage[1]), calibrated=shape.calibrated, bias=shape.bias
            )

        def candidate(f):
            return bench._stage_call(stage, f)

        def reference(f):
            return tuple(module(f.query) for module in f.modules) if dynamic_image_group else candidate(f)

        initial_fallbacks = matmul.health.matmul_health.fallback_counts()

        with monkeypatch.context() as protected:
            protected.setattr(tuning, "_PROFILES", {})
            (expected,), _ = bench._first_fixture_sweep(reference, (fixture,), device)
        assert matmul.health.matmul_health.fallback_counts() == initial_fallbacks, (stage, "reference first use")
        (actual,), _ = bench._first_fixture_sweep(candidate, (fixture,), device)
        assert matmul.health.matmul_health.fallback_counts() == initial_fallbacks, (stage, "candidate first use")
        assert all(
            a.dtype == torch.bfloat16 and bench._same_bits(a, b) for a, b in zip(actual, expected, strict=True)
        ), stage
        del actual, expected

        with monkeypatch.context() as protected:
            protected.setattr(tuning, "_PROFILES", {})
            if dynamic_image_group:
                for module, shape in zip(fixture.modules, stage[1], strict=True):
                    bench._verify_warm_route(
                        lambda f, linear=module: linear(f.query), (fixture,), ("single", (shape,), ()), custom=False
                    )
            else:
                bench._verify_warm_route(reference, (fixture,), stage, custom=False)
        assert matmul.health.matmul_health.fallback_counts() == initial_fallbacks, (stage, "warm reference")
        pack_modes = []
        kernel = kernels._pack_activation_kernel
        launch = kernel.run
        status_index = kernel.arg_names.index("STATUS")
        native_index = kernel.arg_names.index("NATIVE_CONVERSION")
        pack = kernels._pack_activation

        def observe_pack(*args, **kwargs):
            result = launch(*args, **kwargs)
            if args[status_index] is not None:
                pack_modes.append(args[native_index])
            return result

        with monkeypatch.context() as warm:
            warm.setattr(kernel, "run", observe_pack)
            route = bench._verify_warm_route(candidate, (fixture,), stage, custom=True)
        expected_chunks = route["guarded_pack_activation"]
        assert expected_chunks and pack_modes == [stage in native_stages] * expected_chunks, stage
        assert matmul.health.matmul_health.fallback_counts() == initial_fallbacks, (stage, "warm candidate")

        if stage in native_stages:
            pack_modes.clear()

            def compare_pack(x, scale, status, *, native_conversion=False):
                assert native_conversion and status is not None
                packed, grid = pack(x, scale, status, native_conversion=True)
                software_packed, software_grid = pack(x, scale, status, native_conversion=False)
                assert torch.equal(packed, software_packed), (stage, x.shape, "packed bytes")
                assert torch.equal(grid, software_grid), (stage, x.shape, "scale grid")
                return packed, grid

            with monkeypatch.context() as parity:
                parity.setattr(kernel, "run", observe_pack)
                parity.setattr(kernels, "_pack_activation", compare_pack)
                candidate(fixture)
            assert pack_modes == [True, False] * expected_chunks, stage
            assert matmul.health.matmul_health.fallback_counts() == initial_fallbacks, (stage, "full pack parity")

    for stage in stages:
        check_stage(stage)
