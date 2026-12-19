"""nvfp4 compute: the dispatch gates and the decode fallback behind `NVFP4Linear` (`backend.quantization.nvfp4_matmul`).

With `nvfp4_compute` off, on a build or device the native path does not cover, or for an input the
per-forward checks refuse, `NVFP4Linear.forward` must produce exactly what the dequantized path produces:
decode to the compute dtype, `F.linear`, drop the temporary, bias applied once, packed buffers untouched.
Where native compute is enabled and eligible, the seam owns the failure contract (checklist lines
174-184, 226): a recoverable launch failure releases its partial output, logs once per device and falls
back with the original input; out of memory, cancellation, corrupt input and fatal device faults
propagate -- an OOM is inconclusive evidence of device support.

The CPU tests run everywhere, in float32: no CPU bf16 matmul (the fake-state fixtures widen the accepted
dtypes the way `test_int8_matmul`'s fake kernels do, so what runs is the policy and the routing, not a
GEMM). A faked build gate and device capability stand in for the validated torch 2.14.1+ build and a
Blackwell GPU. The launch-body tests fake the kernel itself and the probe tests mock the probe body --
hardware qualification is phase (c)'s, and native execution is UNVERIFIED by these CPU tests. The
fakes establish policy and routing, not kernel arithmetic.

The file also carries the phase-(c) instrument -- `TestOnNvidiaGpu` at the end, the slow mark and a
gating skipif: the real probe, the real packer and the real kernel on Blackwell hardware, where the
fakes above do not reach.
"""

import logging
import weakref
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import invokeai.backend.quantization.nvfp4 as nvfp4_module
import invokeai.backend.quantization.nvfp4_matmul as nvfp4_matmul
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_dequantizing_linear import (
    CustomNVFP4Linear,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.patches.layer_patcher import LayerPatcher
from invokeai.backend.patches.layers.dora_layer import DoRALayer
from invokeai.backend.patches.layers.lora_layer import LoRALayer
from invokeai.backend.patches.model_patch_raw import ModelPatchRaw
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear
from invokeai.backend.quantization.nvfp4 import (
    _E2M1_VALUES,
    NVFP4Linear,
    NVFP4Payload,
    dequantize_nvfp4_weight,
    quantize_dense_to_nvfp4,
)
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors

CPU = torch.device("cpu")
# Added to the faked native output: a result the dequantized fallback cannot produce, so a test can tell
# which path an output came from.
MARK = 0.01
# The smallest nvfp4 layer: a whole tile row of 64 logical columns.
ROWS, COLS = 128, 64


class CancellationRequested(Exception):
    """Whatever cancellation signal M07's launch body may raise; the contract is that only a
    `_RecoverableLaunchFailure` falls back."""


def _packed_layer(bias: bool = True) -> tuple[NVFP4Linear, torch.Tensor]:
    """An NVFP4Linear whose every weight is exactly +0.5 or -0.5, and that expected weight."""
    tensors, dense = nvfp4_signed_tensors("proj", torch.rand(ROWS, COLS) > 0.5)
    module = NVFP4Linear(
        tensors["proj.weight"],
        tensors["proj.weight_scale"],
        tensors["proj.weight_scale_2"],
        bias=torch.randn(ROWS) if bias else None,
    )
    return module, dense


def _dequantized(layer: NVFP4Linear, x: torch.Tensor) -> torch.Tensor:
    """The dequantized path's output."""
    return DequantizingLinear.forward(layer, x)


def _dora_delta(w: torch.Tensor, layer: DoRALayer) -> torch.Tensor:
    """DoRA update written from the paper, independently of DoRALayer: m * (W + dW) / ||W + dW|| - W."""
    direction = w + layer.up @ layer.down
    norm = torch.sqrt((direction**2).sum(dim=0, keepdim=True))
    return layer.dora_scale * direction / norm - w


class FakeLaunch:
    """Stands in for the `scaled_mm` launch body: records each call (and the activation scale it was
    given), returns the dequantized result plus `MARK`, or raises the exception `error` builds -- after
    allocating a partial output in its own frame, held alive only by the exception's traceback, so a
    test can pin when it is released. The error is a factory because the real launch body raises a fresh
    exception and keeps no reference to it: a fake that held the instance would keep its traceback --
    and the partial tensors with it -- alive through the fallback, which is exactly what the seam must
    not do."""

    def __init__(self, error: Callable[[], Exception] | None = None):
        self.calls = 0
        self.error = error
        self.partials: list[weakref.ref] = []
        self.input_scales: list[torch.Tensor | None] = []

    def __call__(self, x, weight, weight_scale, weight_scale_2, bias, *, input_scale=None):
        self.calls += 1
        self.input_scales.append(input_scale)
        if self.error is not None:
            partial = torch.empty(x.shape[:-1] + (weight.shape[0],), dtype=x.dtype, device=x.device)
            self.partials.append(weakref.ref(partial))
            raise self.error()
        dense = dequantize_nvfp4_weight(weight, weight_scale.view(torch.float8_e4m3fn), weight_scale_2, x.dtype)
        return F.linear(x, dense, bias) + MARK


@pytest.fixture
def nvfp4_compute(monkeypatch):
    """nvfp4 compute switched on, with fresh once-only state (mirrors test_int8_matmul's override fixture)."""
    monkeypatch.setattr(nvfp4_matmul, "_capability", {})
    monkeypatch.setattr(nvfp4_matmul, "_logged_recoverable_failures", set())
    nvfp4_matmul.set_nvfp4_compute_enabled(True)
    yield
    nvfp4_matmul.set_nvfp4_compute_enabled(None)


@pytest.fixture
def native_reachable(monkeypatch, nvfp4_compute):
    """The build gate and the device capability faked to pass, and the accepted dtypes widened to
    float32 (no CPU bf16 GEMM): a float32 forward is eligible, so the per-forward checks -- or the seam
    -- decide. The launch body is NOT faked here: the real body's recoverable precheck failure is
    policy, and the tests that reach the kernel fake the kernel itself."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul, "_HALF_PRECISION", (torch.float32,))


@pytest.fixture
def past_the_gates(monkeypatch, nvfp4_compute):
    """The build gate and the device capability faked to pass, with the real dtype set kept: the
    per-forward checks decide, and bf16 inputs are metadata only (no matmul runs)."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_native_compute_available", lambda key: True)


@pytest.fixture
def blackwell(monkeypatch, nvfp4_compute):
    """A gate-passing build on ONE Blackwell device: the capability path proceeds to the probe.
    Every hardware read is faked -- the probe machinery is decided on any machine."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (10, 0))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)


@pytest.fixture
def probe(monkeypatch):
    """Stands in for the qualification probe (it is hardware qualification): records each key asked,
    qualifies by default. Patching a missing attribute is the RED: the probe does not exist yet."""
    calls: list[nvfp4_matmul._CapabilityKey] = []

    def fake_probe(key: nvfp4_matmul._CapabilityKey) -> None:
        calls.append(key)

    monkeypatch.setattr(nvfp4_matmul, "_probe_native_compute", fake_probe)
    return calls


# ---------------------------------------------------------------------------------------
# 1. Compute off: the decode contract.


def test_with_compute_off_the_forward_decodes_runs_the_linear_and_drops_its_temporary():
    """Checklist line 52: packed weights stay in the cache; each forward decodes to the compute dtype,
    multiplies, and drops the temporary. Bias applied exactly once; packed buffers untouched."""
    assert nvfp4_matmul.is_nvfp4_compute_enabled() is False  # the default outside a configured app
    torch.manual_seed(0)
    module, dense = _packed_layer()
    bias = module.bias
    packed = {name: buffer.clone() for name, buffer in module.named_buffers()}
    attributes = set(vars(module))
    x = torch.randn(3, COLS)
    temporaries: list[weakref.ref] = []
    original_decode = module._dequantized_weight

    def spy_decode(device, dtype):
        weight = original_decode(device, dtype)
        temporaries.append(weakref.ref(weight))
        return weight

    module._dequantized_weight = spy_decode
    try:
        out = module(x)
    finally:
        del module._dequantized_weight

    assert torch.equal(out, F.linear(x, dense, bias))  # decode + linear, bias exactly once
    assert not torch.equal(out, F.linear(x, dense))  # the bias is in it
    for name, buffer in module.named_buffers():
        assert torch.equal(buffer, packed[name])  # the packed payload is untouched
    assert set(vars(module)) == attributes  # no new attribute holds the dense weight
    assert temporaries and all(ref() is None for ref in temporaries)  # the temporary is dropped


# ---------------------------------------------------------------------------------------
# 2. Config on, but the build or the device cannot run native: decode, explained once.


def test_the_torch_2_13_build_gate_rejects_and_says_why_once(monkeypatch, nvfp4_compute, caplog):
    """A torch 2.13-line build: its CUDA path writes the scale product to one shared device
    allocation, so the build gate rejects every configuration and the layer dequantizes. The version
    is faked so the contract is pinned on ANY build (the gate-before-probe and re-check tests follow
    the same pattern). No shipped-build assertion rides here: what each lane's torch pin is is a
    dependency fact, and the bands' wording is pinned by the version-faked gate tests --
    test_the_build_gate for the admit/reject decision per band,
    test_the_2_14_0_line_is_rejected_as_unvalidated_not_by_the_hazard for the 2.14.0 wording."""
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu130")
    caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)
    torch.manual_seed(1)
    module, dense = _packed_layer()
    x = torch.randn(3, COLS)

    outputs = [module(x) for _ in range(3)]

    assert all(torch.equal(out, _dequantized(module, x)) for out in outputs)
    records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
    assert len(records) == 1 and records[0].levelno == logging.INFO
    # The explanation names the dtype of the decision (the cache key's dimension) and the build.
    assert "nvfp4_compute is enabled, but not used for torch.float32 on cpu" in records[0].message
    assert "2.13.0+cu130" in records[0].message
    # Below the 2.14 line the reason IS the hazard: the shared-allocation claim must be there.
    assert "shared device allocation" in records[0].message


def test_a_cpu_device_is_decided_and_explained_once(monkeypatch, nvfp4_compute, caplog):
    """Past the build gate, a non-NVIDIA device falls back -- once per device, then quietly."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)
    torch.manual_seed(2)
    module, dense = _packed_layer()
    x = torch.randn(3, COLS)

    outputs = [module(x) for _ in range(3)]

    assert all(torch.equal(out, _dequantized(module, x)) for out in outputs)
    records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
    assert len(records) == 1 and records[0].levelno == logging.INFO
    assert "NVIDIA GPUs only" in records[0].message


@pytest.mark.parametrize("capability", [(8, 6), (9, 0)], ids=["ampere", "hopper"])
def test_a_gpu_below_blackwell_is_decided_and_explained_once(monkeypatch, nvfp4_compute, caplog, capability):
    """Native FP4 arithmetic needs Blackwell (compute capability 10.0+); a lower GPU falls back, and
    says why once. The device is faked: no CUDA is needed to decide."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)
    key = nvfp4_matmul._CapabilityKey(
        build=torch.__version__,
        device=torch.device("cuda", 0),
        dtype=torch.bfloat16,
        concurrency_mode=nvfp4_matmul._CONCURRENCY_MODE,
    )

    assert [nvfp4_matmul._native_compute_available(key) for _ in range(2)] == [False, False]
    records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
    assert len(records) == 1 and records[0].levelno == logging.INFO
    assert f"compute capability 10.0 or newer, this GPU has {capability[0]}.{capability[1]}" in records[0].message


# ---------------------------------------------------------------------------------------
# 3. Ineligible per-forward inputs: the decode path, never a raise.


class TestPerForwardChecks:
    """Branches of `can_use_nvfp4_matmul` past the gates. Every condition falls back rather than
    raising: a mid-generation failure is far worse than losing the speedup."""

    def test_a_half_precision_input_of_the_right_width_qualifies(self, past_the_gates):
        assert nvfp4_matmul.can_use_nvfp4_matmul(torch.randn(3, COLS, dtype=torch.bfloat16), COLS)

    def test_a_float32_forward_gets_the_dequantized_path(self, past_the_gates):
        """The dtype check, pinned through a forward: no CPU bf16 matmul runs, and the fallback must
        equal the decode path."""
        assert not nvfp4_matmul.can_use_nvfp4_matmul(torch.randn(3, COLS), COLS)
        torch.manual_seed(3)
        module, dense = _packed_layer()
        x = torch.randn(3, COLS)

        assert torch.equal(module(x), _dequantized(module, x))

    @pytest.mark.parametrize("case", ["wrong-width", "strided-columns", "empty", "requires-grad", "autocast"])
    def test_inputs_the_native_path_cannot_take_fall_back(self, past_the_gates, case):
        """A width mismatch is F.linear's to report (int8's comment), so it is pinned at the gate only;
        autocast runs as metadata here -- entering it would cast the forward to a CPU bf16 GEMM."""
        x = torch.randn(3, COLS, dtype=torch.bfloat16)
        if case == "requires-grad":
            x.requires_grad_(True)
        elif case == "wrong-width":
            x = torch.randn(3, 96, dtype=torch.bfloat16)
        elif case == "strided-columns":
            x = torch.randn(COLS, 3, dtype=torch.bfloat16).t()
        elif case == "empty":
            x = x[:0]

        if case == "autocast":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                assert not nvfp4_matmul.can_use_nvfp4_matmul(x, COLS)
        else:
            assert not nvfp4_matmul.can_use_nvfp4_matmul(x, COLS)

    @pytest.mark.parametrize("case", ["empty", "requires-grad", "strided-columns"])
    def test_an_ineligible_forward_gets_the_dequantized_path(self, native_reachable, case):
        """The float32 world: an input the checks refuse comes back as the decode path's output."""
        torch.manual_seed(4)
        module, dense = _packed_layer()
        x = torch.randn(3, COLS)
        if case == "empty":
            x = x[:0]
        elif case == "requires-grad":
            x.requires_grad_(True)
        elif case == "strided-columns":
            x = torch.randn(COLS, 3).t()

        assert torch.equal(module(x), _dequantized(module, x))


# ---------------------------------------------------------------------------------------
# The layer's own dispatch: the producer's full-precision hint, and the static activation scale's
# ride to the launch body.


class TestTheLayerDispatch:
    def test_a_full_precision_hint_decodes_silently(self, native_reachable, caplog, monkeypatch):
        """The hint is checked in NVFP4Linear.forward BEFORE can_use: with the hint set, an
        otherwise-eligible forward decodes -- silently (no capability decision, no log) and the seam
        is never reached. Compute on does not override the producer's hint."""
        caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)
        torch.manual_seed(38)
        tensors, dense = nvfp4_signed_tensors("proj", torch.rand(ROWS, COLS) > 0.5)
        module = NVFP4Linear(
            tensors["proj.weight"],
            tensors["proj.weight_scale"],
            tensors["proj.weight_scale_2"],
            bias=torch.randn(ROWS),
            full_precision_matmul=True,
        )
        launch = FakeLaunch()
        monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
        consulted: list[torch.Tensor] = []
        real_can_use = nvfp4_module.can_use_nvfp4_matmul

        def counting_can_use(x, in_features):
            consulted.append(x)
            return real_can_use(x, in_features)

        monkeypatch.setattr(nvfp4_module, "can_use_nvfp4_matmul", counting_can_use)
        x = torch.randn(3, COLS)

        out = module(x)

        assert consulted == []  # the hint decided before can_use was consulted
        assert launch.calls == 0  # and the seam was never reached
        assert torch.equal(out, _dequantized(module, x))
        assert not [r for r in caplog.records if r.name == nvfp4_matmul.__name__]  # silent

    def test_the_static_input_scale_reaches_the_launch_body(self, native_reachable, monkeypatch):
        """The layer's captured input_scale buffer rides the seam to the launch body (checklist
        line 217's capture, consumed by the native path)."""
        torch.manual_seed(39)
        tensors, dense = nvfp4_signed_tensors("proj", torch.rand(ROWS, COLS) > 0.5)
        module = NVFP4Linear(
            tensors["proj.weight"],
            tensors["proj.weight_scale"],
            tensors["proj.weight_scale_2"],
            bias=None,
            input_scale=torch.tensor(0.5),
        )
        launch = FakeLaunch()
        monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
        x = torch.randn(3, COLS)

        out = module(x)

        assert launch.calls == 1
        assert len(launch.input_scales) == 1
        assert torch.equal(launch.input_scales[0], module.input_scale)
        torch.testing.assert_close(out, F.linear(x, dense) + MARK)


# ---------------------------------------------------------------------------------------
# 7. The gates themselves: config, the version parse, the build gate, the capability cache.


class TestTheGates:
    def test_the_config_gate_comes_first(self, monkeypatch):
        """Cheap-first, observable: with the setting off, nothing else is consulted -- not the build
        gate, not the capability cache."""
        monkeypatch.setattr(nvfp4_matmul, "_capability", {})
        nvfp4_matmul.set_nvfp4_compute_enabled(False)
        try:
            assert not nvfp4_matmul.can_use_nvfp4_matmul(torch.randn(3, COLS, dtype=torch.bfloat16), COLS)
            assert nvfp4_matmul._capability == {}
        finally:
            nvfp4_matmul.set_nvfp4_compute_enabled(None)

    @pytest.mark.parametrize(
        "version, release",
        [
            ("2.13.0+cu130", (2, 13, 0)),
            ("2.14.1", (2, 14, 1)),
            ("2.14", (2, 14, 0)),
            ("2.14.0rc2", (2, 14, 0)),  # a prerelease reads as the release it precedes
            ("2.14.1.dev20260601", (2, 14, 1)),  # ...and a dev build carries its release's fix
            ("not a version", None),
        ],
        ids=["cu130-local-tag", "plain", "two-components", "rc", "dev", "unparseable"],
    )
    def test_the_version_parse(self, version, release):
        assert nvfp4_matmul._torch_release(version) == release

    @pytest.mark.parametrize(
        "version, safe",
        [
            ("2.13.0+cu130", False),
            ("2.14.0", False),
            ("2.14.0rc2", False),
            ("2.14.1", True),
            ("2.14.1.dev20260601", True),
            ("2.15.0", True),
        ],
        ids=["branch-build", "2.14.0", "rc-below-the-gate", "2.14.1", "dev-of-the-fixed-release", "newer"],
    )
    def test_the_build_gate(self, monkeypatch, version, safe):
        monkeypatch.setattr(nvfp4_matmul.platform, "system", lambda: "Linux")
        monkeypatch.setattr(torch, "__version__", version)
        assert nvfp4_matmul.safe_nvfp4_execution_context() is safe

    def test_only_the_measured_windows_arm64_build_bypasses_the_general_floor(self, monkeypatch):
        monkeypatch.setattr(nvfp4_matmul.platform, "system", lambda: "Windows")
        monkeypatch.setattr(nvfp4_matmul.platform, "machine", lambda: "ARM64")
        monkeypatch.setattr(torch, "__version__", "2.14.0+cu134")
        monkeypatch.setattr(torch.version, "cuda", "13.4")
        monkeypatch.setattr(torch.version, "hip", None)
        assert nvfp4_matmul.safe_nvfp4_execution_context()

        monkeypatch.setattr(torch, "__version__", "2.14.0rc2+cu134")
        assert not nvfp4_matmul.safe_nvfp4_execution_context()
        monkeypatch.setattr(torch, "__version__", "2.14.0+cu134")
        monkeypatch.setattr(nvfp4_matmul.platform, "machine", lambda: "AMD64")
        assert not nvfp4_matmul.safe_nvfp4_execution_context()

    @pytest.mark.parametrize(
        "system, machine, version, cuda, device_name, expected",
        [
            (
                "Windows",
                "ARM64",
                "2.14.0+cu134",
                "13.0",
                "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
                "needs torch 2.14.1 or newer (the validated build gate)",
            ),
            (
                "Windows",
                "ARM64",
                "2.14.0+cu134",
                "13.4",
                "NVIDIA RTX",
                "needs the exact NVIDIA RTX Spark N1X device",
            ),
            (
                "Windows",
                "ARM64",
                "2.14.0+cu134",
                "13.4",
                "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
                None,
            ),
            (
                "Windows",
                "AMD64",
                "2.14.0+cu134",
                "13.4",
                "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
                "needs torch 2.14.1 or newer (the validated build gate)",
            ),
        ],
    )
    def test_gpu_test_gate_admits_only_the_validated_build_or_exact_n1x(
        self, monkeypatch, system, machine, version, cuda, device_name, expected
    ):
        monkeypatch.setattr(nvfp4_matmul.platform, "system", lambda: system)
        monkeypatch.setattr(nvfp4_matmul.platform, "machine", lambda: machine)
        monkeypatch.setattr(torch, "__version__", version)
        monkeypatch.setattr(torch.version, "cuda", cuda)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(name=device_name),
        )
        assert _nvidia_gpu_unavailable_reason() == expected

    @pytest.mark.parametrize(
        "device_name, device_count, expected",
        [
            ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", 1, None),
            ("NVIDIA RTX", 1, "not qualified"),
            ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", 2, "multi-device"),
        ],
    )
    def test_windows_native_profile_keeps_device_and_process_gates(
        self, monkeypatch, device_name, device_count, expected
    ):
        monkeypatch.setattr(nvfp4_matmul.platform, "system", lambda: "Windows")
        monkeypatch.setattr(nvfp4_matmul.platform, "machine", lambda: "ARM64")
        monkeypatch.setattr(torch, "__version__", "2.14.0+cu134")
        monkeypatch.setattr(torch.version, "cuda", "13.4")
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 1))
        monkeypatch.setattr(torch.cuda, "device_count", lambda: device_count)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(name=device_name),
        )
        monkeypatch.setattr(nvfp4_matmul, "_probe_native_compute", lambda key: None)
        key = nvfp4_matmul._CapabilityKey(
            build=torch.__version__, device=torch.device("cuda"), dtype=torch.bfloat16, concurrency_mode="serial"
        )
        unavailable = nvfp4_matmul._unavailable_reason(key)
        if expected is None:
            assert unavailable is None
        else:
            assert unavailable is not None and expected in unavailable[0]

    @pytest.mark.parametrize("version", ["2.14.0", "2.14.0rc2", "2.14.0+cu134"], ids=["plain", "rc", "win-arm64-pin"])
    def test_the_2_14_0_line_is_rejected_as_unvalidated_not_by_the_hazard(self, monkeypatch, version):
        """The 2.14.0 line carries the per-call-pointer scaled_mm path (checklist line 219's v2.14.0
        citation), so it does NOT have the 2.13 shared-allocation hazard. It is rejected by the
        validated-combinations policy (line 195 names 2.14.1 as the validated upgrade; line 220
        requires validated combinations). The reason must name the actual version and the 2.14.1
        requirement -- and must not claim a hazard the build does not have."""
        monkeypatch.setattr(nvfp4_matmul.platform, "system", lambda: "Linux")
        monkeypatch.setattr(torch, "__version__", version)
        reason = nvfp4_matmul._build_gate_reason()
        assert reason is not None
        assert version in reason  # names the actual build
        assert "2.14.1" in reason  # names the requirement
        assert "validated" in reason
        assert "shared device" not in reason  # no hazard claim: the 2.14 line is per-call-pointer

    def test_the_capability_cache_is_false_on_cpu_and_says_why_once(self, monkeypatch, nvfp4_compute, caplog):
        monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
        caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)
        key = nvfp4_matmul._CapabilityKey(
            build=torch.__version__, device=CPU, dtype=torch.float32, concurrency_mode=nvfp4_matmul._CONCURRENCY_MODE
        )

        assert [nvfp4_matmul._native_compute_available(key) for _ in range(2)] == [False, False]
        assert len([r for r in caplog.records if r.name == nvfp4_matmul.__name__]) == 1

    def test_the_capability_log_distinguishes_the_dtype_decision(self, monkeypatch, nvfp4_compute, caplog):
        """The cache key carries the dtype (checklist line 220), so fp32 and bf16 on one device are
        two decisions -- and the explanation must say so: two lines, each naming its dtype, not two
        copies of one identical line (reviewer 2/3's M-2)."""
        monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
        caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)

        def key(dtype):
            return nvfp4_matmul._CapabilityKey(
                build=torch.__version__, device=CPU, dtype=dtype, concurrency_mode=nvfp4_matmul._CONCURRENCY_MODE
            )

        assert nvfp4_matmul._native_compute_available(key(torch.float32)) is False
        assert nvfp4_matmul._native_compute_available(key(torch.bfloat16)) is False

        assert len(nvfp4_matmul._capability) == 2  # the dtype dimension is real
        messages = [r.message for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(messages) == 2
        assert messages[0] != messages[1]  # each decision explained distinctly
        assert "torch.float32" in messages[0] and "torch.bfloat16" in messages[1]

    def test_the_build_gate_is_checked_before_the_device_probe(self, monkeypatch, nvfp4_compute):
        """Checklist line 219: the gate runs before the probe. The build is faked to the 2.13 line,
        which the REAL gate rejects, so the ordering contract is pinned on ANY build: on a
        gate-passing build the probe runs legitimately, and a version-pinned test here would fail
        post-M07 with a misleading 'probed before the build gate' message."""

        def probe(*args, **kwargs):
            raise AssertionError("the device was probed before the build gate")

        monkeypatch.setattr(torch, "__version__", "2.13.0+cu130")
        monkeypatch.setattr(torch.cuda, "get_device_capability", probe)
        monkeypatch.setattr(torch.version, "hip", None)
        key = nvfp4_matmul._CapabilityKey(
            build=torch.__version__,
            device=torch.device("cuda", 0),
            dtype=torch.float32,
            concurrency_mode=nvfp4_matmul._CONCURRENCY_MODE,
        )

        assert nvfp4_matmul._native_compute_available(key) is False


# ---------------------------------------------------------------------------------------
# The qualification probe: the capability decision's hardware half.


class TestTheQualificationProbe:
    """The build gate and the compute capability are static facts; whether THIS build's scaled_mm on
    THIS device agrees with the decode path is measured -- the first eligible decision per key runs
    one small real multiply through the real packer and launch body. The probe BODY is mocked here
    (hardware qualification): these tests pin the machinery around it -- once per key, the
    device-class decision cached and explained once. OOMs propagate without a cache entry.
    The probe's numerics are verified on real hardware (phase (c)'s TestOnNvidiaGpu)."""

    @staticmethod
    def _key(
        device: torch.device = torch.device("cuda", 0), dtype: torch.dtype = torch.bfloat16
    ) -> nvfp4_matmul._CapabilityKey:
        return nvfp4_matmul._CapabilityKey(
            build=torch.__version__, device=device, dtype=dtype, concurrency_mode=nvfp4_matmul._CONCURRENCY_MODE
        )

    def test_the_probe_runs_once_per_key_and_its_success_is_cached(self, blackwell, probe, monkeypatch):
        key = self._key()

        assert nvfp4_matmul._native_compute_available(key) is True
        assert nvfp4_matmul._native_compute_available(key) is True
        assert probe == [key]  # the second decision is the cache: one probe per key
        monkeypatch.setattr(torch, "__version__", "2.15.0")  # a different build is a different key
        other = self._key()

        assert nvfp4_matmul._native_compute_available(other) is True
        assert probe == [key, other]

    def test_a_probe_failure_caches_false_and_logs_once(self, blackwell, probe, caplog, monkeypatch):
        def failing(key: nvfp4_matmul._CapabilityKey) -> None:
            raise RuntimeError("the kernel returned garbage")

        monkeypatch.setattr(nvfp4_matmul, "_probe_native_compute", failing)
        caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)
        key = self._key()

        assert nvfp4_matmul._native_compute_available(key) is False
        assert nvfp4_matmul._native_compute_available(key) is False  # cached: no re-probe, no second log
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1 and records[0].levelno == logging.WARNING
        assert "probe" in records[0].message
        assert "the kernel returned garbage" in records[0].message  # the failure travels by name

    def test_an_unreadable_capability_never_raises_from_the_capability_path(
        self, blackwell, probe, caplog, monkeypatch
    ):
        """M-1: get_device_capability is guarded -- an unreadable device is decided unavailable, not
        raised into the caller's forward."""

        def unreadable(device=None):
            raise RuntimeError("cuda error: no device")

        monkeypatch.setattr(torch.cuda, "get_device_capability", unreadable)
        caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)

        assert nvfp4_matmul._native_compute_available(self._key()) is False
        assert probe == []  # the probe never ran
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1
        assert "compute capability" in records[0].message

    def test_an_unreadable_device_count_never_raises(self, blackwell, probe, monkeypatch):
        def unreadable():
            raise RuntimeError("cuda error")

        monkeypatch.setattr(torch.cuda, "device_count", unreadable)

        assert nvfp4_matmul._native_compute_available(self._key()) is False
        assert probe == []

    def test_a_multi_device_process_is_not_qualified_and_the_probe_never_runs(
        self, blackwell, probe, caplog, monkeypatch
    ):
        """Checklist lines 221-222: until concurrency is qualified (M07), native compute is decided
        for serial single-device processes only -- a multi-device process falls back, explained once."""
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
        caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)
        key = self._key()

        assert nvfp4_matmul._native_compute_available(key) is False
        assert nvfp4_matmul._native_compute_available(key) is False
        assert probe == []
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1
        assert "multi-device" in records[0].message

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_a_non_bfloat16_key_is_decided_before_the_probe(self, blackwell, probe, caplog, dtype):
        """Phase (b) qualifies bfloat16 only: unsupported dtypes decide False without probing."""
        caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)
        key = self._key(dtype=dtype)

        assert nvfp4_matmul._native_compute_available(key) is False
        assert nvfp4_matmul._native_compute_available(key) is False
        assert probe == []
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1
        assert "bfloat16" in records[0].message

    @pytest.mark.parametrize("failure_point", ["capability", "device_count", "probe"])
    @pytest.mark.parametrize(
        "error",
        [
            torch.cuda.OutOfMemoryError("out of memory"),
            RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 100 bytes"),
            MemoryError("out of memory"),
        ],
    )
    def test_an_oom_is_propagated_without_caching_and_retried(
        self, blackwell, probe, monkeypatch, failure_point, error
    ):
        key = self._key()

        def fail(*args, **kwargs):
            raise error

        with monkeypatch.context() as patch:
            if failure_point == "capability":
                patch.setattr(torch.cuda, "get_device_capability", fail)
            elif failure_point == "device_count":
                patch.setattr(torch.cuda, "device_count", fail)
            else:
                patch.setattr(nvfp4_matmul, "_probe_native_compute", fail)

            with pytest.raises(type(error)):
                nvfp4_matmul._native_compute_available(key)
        assert key not in nvfp4_matmul._capability
        assert nvfp4_matmul._native_compute_available(key) is True
        assert probe == [key]

    def test_a_cpu_key_is_decided_before_the_probe(self, nvfp4_compute, probe, caplog, monkeypatch):
        """The device family is decided before the probe: a CPU key never reaches hardware."""
        monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
        caplog.set_level(logging.INFO, logger=nvfp4_matmul.__name__)

        assert nvfp4_matmul._native_compute_available(self._key(device=CPU)) is False
        assert probe == []
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1 and "NVIDIA GPUs only" in records[0].message


# ---------------------------------------------------------------------------------------
# 4 + 5. The seam's failure contract.


class TestTheFailureContract:
    def test_an_unsafe_scale_product_falls_back_and_says_why_once(self, native_reachable, caplog):
        """The seam's recoverable contract through the REAL launch body: a global-scale product the
        FP4 multiply cannot carry fails recoverably, so the layer dequantizes with the original input
        and says why, once per device. (This test used to pin the deferred launch body's
        named-reason failure; the body is real now, and the same seam contract -- fallback with the
        original input, once-per-device log, no retirement -- rides the precheck's trigger.)"""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(5)
        module, dense = _layer_with_scales(1e25, 1e25)  # valid factors, overflowing FP32 product
        x = torch.randn(3, COLS)

        outputs = [module(x), module(x)]

        assert all(torch.equal(out, _dequantized(module, x)) for out in outputs)
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1 and records[0].levelno == logging.WARNING
        assert f"nvfp4_compute failed on {x.device}" in records[0].message
        assert "global scale" in records[0].message  # the named reason travels with the fallback
        # The message must not imply native stops being tried: the capability stays cached and every
        # later eligible forward re-enters the seam (only the log is suppressed). What is true: the
        # outputs dequantize, later forwards still attempt native, and the config switch stops the
        # attempts. No retirement exists (checklist line 224 forbids caching input-dependent
        # failures as device failures; retirement is an M07 decision).
        assert "until restart" not in records[0].message
        assert "still attempted" in records[0].message
        assert "nvfp4_compute: false" in records[0].message

    def test_the_call_time_recheck_rejects_before_any_launch(self, nvfp4_compute, monkeypatch, caplog):
        """Checklist line 219: the safe execution context is checked again at every native call -- a
        decision does not outlive the moment it is made. The build is faked to the 2.13 line, which
        the REAL gate rejects, so a direct seam call never reaches the launch body: it logs the
        named reason once and dequantizes with the original input. VERSION-INDEPENDENT: the
        re-check contract must survive whatever build a lane ships -- the faked version stands in
        for any rejected band, and the bands themselves are pinned by the version-faked gate
        tests."""
        monkeypatch.setattr(torch, "__version__", "2.13.0+cu130")
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(12)
        module, dense = _packed_layer()
        x = torch.randn(3, COLS)
        launch = FakeLaunch()
        monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
        seen: list[torch.Tensor] = []

        def fallback(fallback_x):
            seen.append(fallback_x)
            return _dequantized(module, fallback_x)

        out = nvfp4_matmul.nvfp4_native_linear(
            x, module.weight, module.weight_scale, module.weight_scale_2, module.bias, fallback=fallback
        )

        assert launch.calls == 0  # the gate rejected before any launch
        assert seen == [x]  # the fallback got the original input, unchanged
        assert torch.equal(out, _dequantized(module, x))
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1 and records[0].levelno == logging.WARNING
        assert "2.13.0+cu130" in records[0].message  # the named reason travels with the fallback
        assert "shared device allocation" in records[0].message  # the 2.13-line reason IS the hazard

    def test_a_recoverable_failure_releases_the_partial_output_before_the_fallback(self, native_reachable, monkeypatch):
        """Checklist lines 174-177: release the partial output and activation, log once, fall back with
        the ORIGINAL input. The exception's traceback must not hold the launch's partial tensors alive
        through the fallback (int8_linear's lesson)."""
        torch.manual_seed(6)
        module, dense = _packed_layer()
        x = torch.randn(3, COLS)
        launch = FakeLaunch(error=lambda: nvfp4_matmul._RecoverableLaunchFailure("the launch failed mid-flight"))
        monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
        released: list[bool] = []

        def fallback(fallback_x):
            released.append(all(ref() is None for ref in launch.partials))
            assert fallback_x is x  # the original input, not a copy or a slice
            return _dequantized(module, fallback_x)

        out = nvfp4_matmul.nvfp4_native_linear(
            x, module.weight, module.weight_scale, module.weight_scale_2, module.bias, fallback=fallback
        )

        assert released == [True]
        assert torch.equal(out, _dequantized(module, x))
        assert launch.partials and all(ref() is None for ref in launch.partials)

    @pytest.mark.parametrize(
        "error",
        [
            torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB"),
            CancellationRequested(),
            ValueError("corrupt input: the activation scale is not finite"),
            RuntimeError("CUDA error: an illegal memory access was encountered"),
        ],
        ids=["out-of-memory", "cancellation", "corrupt-input", "fatal-device-fault"],
    )
    def test_a_fatal_failure_propagates_instead_of_falling_back(self, native_reachable, monkeypatch, caplog, error):
        """Checklist line 226: an OOM is inconclusive evidence of device support, and the fallback
        would not fit either; cancellation, corrupt input and fatal device faults are not the layer's
        to absorb. None of them may be swallowed into a log or a fallback."""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(7)
        module, dense = _packed_layer()
        x = torch.randn(3, COLS)
        monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", FakeLaunch(error=lambda: error))

        with pytest.raises(type(error)):
            module(x)
        assert not [r for r in caplog.records if r.name == nvfp4_matmul.__name__]


# ---------------------------------------------------------------------------------------
# The scale-product precheck (checklist line 224) and the real launch body (lines 223-225).


def _layer_with_scales(input_scale: float | None, weight_scale_2: float) -> tuple[NVFP4Linear, torch.Tensor]:
    """A packed layer with a given captured activation scale and weight global scale."""
    tensors, dense = nvfp4_signed_tensors("proj", torch.rand(ROWS, COLS) > 0.5)
    module = NVFP4Linear(
        tensors["proj.weight"],
        tensors["proj.weight_scale"],
        torch.tensor(weight_scale_2),
        bias=torch.randn(ROWS),
        input_scale=None if input_scale is None else torch.tensor(input_scale),
    )
    return module, dense


class TestTheScaleProductPrecheck:
    """Invalid individual scales propagate; unsafe products of valid scales decode and retry."""

    @pytest.mark.parametrize(
        "weight_scale_2", [0.0, -1.0, float("nan"), float("inf")], ids=["zero", "negative", "nan", "inf"]
    )
    def test_an_invalid_weight_global_scale_raises_rather_than_silently_decoding(
        self, native_reachable, caplog, weight_scale_2
    ):
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(20)
        module, _ = _packed_layer()
        module.weight_scale_2 = torch.tensor(weight_scale_2)
        x = torch.randn(3, COLS)

        with pytest.raises(ValueError, match=r"weight_scale_2.*positive and finite"):
            module(x)
        assert not [r for r in caplog.records if r.name == nvfp4_matmul.__name__]

    @pytest.mark.parametrize(
        ("input_scale", "weight_scale_2"),
        [(1e25, 1e25), (1e-20, 1e-20), (1e-30, 1e-30)],
        ids=["overflow", "subnormal", "zero"],
    )
    def test_an_unsafe_product_of_valid_scales_falls_back(
        self, native_reachable, caplog, input_scale: float, weight_scale_2: float
    ):
        """Both factors are valid -- positive and finite -- but their FP32 product is zero,
        subnormal or overflowing: the reference's safe_scale_product boundary, on the production
        side of the seam."""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(21)
        module, _ = _layer_with_scales(input_scale, weight_scale_2)
        x = torch.randn(3, COLS)

        out = module(x)

        torch.testing.assert_close(out, _dequantized(module, x), rtol=1e-5, atol=1e-5, equal_nan=True)
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1 and records[0].levelno == logging.WARNING
        assert "global scale" in records[0].message

    @pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")], ids=["inf", "negative-inf", "nan"])
    def test_nonfinite_input_with_static_scale_raises_without_fallback(self, native_reachable, caplog, value):
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        module, _ = _layer_with_scales(0.5, 0.25)
        x = torch.randn(3, COLS)
        x[-1, -1] = value

        with pytest.raises(ValueError, match="activation values must be finite"):
            module(x)
        assert not [r for r in caplog.records if r.name == nvfp4_matmul.__name__]

    def test_a_dynamic_pair_whose_product_subnormalizes_falls_back(self, native_reachable, caplog):
        """The all-zero activation floors the derived global at fp32 tiny; times a modest weight
        scale the product lands below fp32 tiny -- subnormal, hence recoverable, not fatal."""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(22)
        module, _ = _packed_layer()
        x = torch.zeros(3, COLS)

        out = module(x)

        torch.testing.assert_close(out, _dequantized(module, x), rtol=1e-5, atol=1e-5)
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1 and "global scale" in records[0].message

    @pytest.mark.parametrize("activation_scale", [0.0, -1.0, float("nan"), float("inf")])
    def test_an_invalid_derived_activation_scale_propagates(self, activation_scale: float):
        with pytest.raises(ValueError, match="activation global scale must be positive and finite"):
            nvfp4_matmul._check_global_scale_pair(torch.tensor(activation_scale), torch.tensor(0.5))

    def test_a_static_pair_is_checked_before_any_packing(self, native_reachable, caplog, monkeypatch):
        """The static pair is known host-side: the check runs before the packer's amax reduction --
        scalar reads are fine, a full amax reduction for a doomed forward is not (line 224)."""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        monkeypatch.delattr(torch.nn.functional, "ScalingType", raising=False)
        monkeypatch.delattr(torch.nn.functional, "SwizzleType", raising=False)
        monkeypatch.delattr(torch.nn.functional, "scaled_mm", raising=False)
        torch.manual_seed(23)
        module, _ = _layer_with_scales(1e25, 1e25)  # valid factors, overflowing product
        packed = []
        real_pack = nvfp4_matmul._pack_activation

        def counting_pack(*args, **kwargs):
            packed.append(1)
            return real_pack(*args, **kwargs)

        monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counting_pack)
        x = torch.randn(3, COLS)

        out = module(x)

        assert packed == []  # the static check refused before the packer ran
        torch.testing.assert_close(out, _dequantized(module, x), rtol=1e-5, atol=1e-5)
        assert "global scale" in [r.message for r in caplog.records if r.name == nvfp4_matmul.__name__][0]

    def test_an_unsafe_product_is_retried_per_forward_and_logged_once(self, native_reachable, caplog, monkeypatch):
        """Line 224: the decision is input-dependent -- NOT cached as a device failure. Every later
        eligible forward attempts native again (the packer runs again for a dynamic pair); only the
        log is suppressed (the seam's once-per-device wording already says native is still
        attempted)."""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(24)
        module, _ = _packed_layer()  # dynamic: weight_scale_2 = 0.25, the zero input floors g at tiny
        packed = []
        real_pack = nvfp4_matmul._pack_activation

        def counting_pack(*args, **kwargs):
            packed.append(1)
            return real_pack(*args, **kwargs)

        monkeypatch.setattr(nvfp4_matmul, "_pack_activation", counting_pack)
        x = torch.zeros(3, COLS)

        first = module(x)
        second = module(x)

        assert len(packed) == 2  # native was attempted on both forwards, not retired after the first
        assert torch.equal(first, _dequantized(module, x))
        assert torch.equal(second, first)
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1  # but the explanation is logged once per device


def _fp4_recipe_surface_missing() -> bool:
    """True where torch lacks the two-level recipe's surface (the macOS lane's 2.7.1 carries none
    of it, unverified). The build gate rejects those builds before any launch body runs, so a lane
    without the surface exercises policy, not the body: the launch-body tests skip there."""
    try:
        from torch.nn.functional import ScalingType, SwizzleType, scaled_mm  # noqa: F401
    except ImportError:
        return True
    return False


@pytest.mark.skipif(_fp4_recipe_surface_missing(), reason="the two-level recipe surface is not on this torch build")
class TestTheLaunchBody:
    """The real launch body against a FAKED kernel: the kernel is unavailable hardware (no FP4
    tensor cores here), and mocking it is how the policy around it is pinned -- the recipe values,
    the operand views, bias-once, the padding the kernel sees and the shape the caller gets back.
    The numerics under test -- the packing -- are pinned byte-exact against the reference oracle in
    test_nvfp4_activation_packer.py, not here; the kernel's own arithmetic is phase (c)'s."""

    @pytest.fixture
    def kernel(self, monkeypatch):
        """Records each scaled_mm call and returns zeros in the requested output dtype. The
        expected recipe/layout ride along as attributes so a test states them once."""
        from torch.nn.functional import ScalingType, SwizzleType  # the surface exists (the class skipped without it)

        class Calls(list):
            recipe = [ScalingType.BlockWise1x16, ScalingType.TensorWise]
            layout = [SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE]

        calls = Calls()

        def fake(
            mat_a,
            mat_b,
            scale_a,
            scale_recipe_a,
            scale_b,
            scale_recipe_b,
            *,
            swizzle_a=None,
            swizzle_b=None,
            bias=None,
            output_dtype=None,
        ):
            calls.append(
                {
                    "mat_a": mat_a,
                    "mat_b": mat_b,
                    "scale_a": scale_a,
                    "recipe_a": scale_recipe_a,
                    "scale_b": scale_b,
                    "recipe_b": scale_recipe_b,
                    "swizzle_a": swizzle_a,
                    "swizzle_b": swizzle_b,
                    "bias": bias,
                    "output_dtype": output_dtype,
                }
            )
            return torch.zeros(mat_a.shape[0], mat_b.shape[1], dtype=output_dtype)

        monkeypatch.setattr(torch.nn.functional, "scaled_mm", fake)
        return calls

    def test_the_kernel_receives_the_reference_two_level_recipe(self, native_reachable, kernel):
        torch.manual_seed(30)
        module, _ = _packed_layer(bias=False)
        x = torch.randn(3, COLS)

        out = module(x)

        assert len(kernel) == 1
        call = kernel[0]
        assert call["recipe_a"] == kernel.recipe and call["recipe_b"] == kernel.recipe
        assert call["swizzle_a"] == kernel.layout and call["swizzle_b"] == kernel.layout
        assert call["mat_a"].dtype is torch.float4_e2m1fn_x2 and call["mat_a"].shape == (16, COLS // 2)
        assert call["mat_b"].dtype is torch.float4_e2m1fn_x2 and call["mat_b"].shape == (COLS // 2, ROWS)
        assert call["output_dtype"] is torch.float32  # the input's compute dtype
        assert torch.equal(out, torch.zeros(3, ROWS))  # the crop of the padded rows, leading dims restored

    def test_the_packed_operands_are_views_of_the_packed_buffers_with_the_weight_transposed(
        self, native_reachable, kernel
    ):
        """The weight is passed as its packed [N, K/2] buffer transposed -- a temporary VIEW of the
        resident buffer, never a second copy (line 229: avoid a second resident weight copy)."""
        torch.manual_seed(31)
        module, _ = _packed_layer(bias=False)
        x = torch.randn(3, COLS)

        module(x)

        call = kernel[0]
        assert call["mat_a"].untyped_storage().data_ptr() != call["mat_b"].untyped_storage().data_ptr()
        # The transposed operand shares the layer's packed buffer's storage: transposing did not copy.
        assert call["mat_b"].t().untyped_storage().data_ptr() == module.weight.untyped_storage().data_ptr()

    @pytest.mark.parametrize("rows", [3, 129], ids=["below-a-tile", "past-a-tile"])
    def test_the_data_rows_pad_to_the_gemm_alignment_and_the_padding_is_cropped(self, native_reachable, kernel, rows):
        """scaled_mm's GEMM dimensions are multiples of 16; the scale grid pads to whole 128-row
        tiles; the result's data padding is cropped and the leading dimensions restored."""
        torch.manual_seed(32)
        module, _ = _packed_layer(bias=False)
        x = torch.randn(rows, COLS)

        out = module(x)

        call = kernel[0]
        data_rows = -(-rows // 16) * 16
        grid_rows = -(-rows // 128) * 128
        assert call["mat_a"].shape == (data_rows, COLS // 2)
        assert call["scale_a"][0].shape == (grid_rows, COLS // 16)
        assert call["scale_a"][0].dtype is torch.float8_e4m3fn
        assert out.shape == (rows, ROWS)

    def test_the_leading_dimensions_are_restored(self, native_reachable, kernel):
        torch.manual_seed(33)
        module, _ = _packed_layer(bias=False)
        x = torch.randn(2, 3, COLS)

        out = module(x)

        assert kernel[0]["mat_a"].shape == (
            16,
            COLS // 2,
        )  # the batch flattened to 6 rows, padded to the 16-row GEMM alignment
        assert out.shape == (2, 3, ROWS)

    def test_bias_reaches_the_kernel_exactly_once(self, native_reachable, kernel):
        """The kernel's own bias argument (line 187/225): passed as-is, and the output is exactly
        what the kernel returned -- the body adds nothing on top, and the fallback is not in play
        (a successful launch does not fall back). Double-adding would show up as bias in the output."""
        torch.manual_seed(34)
        module, dense = _packed_layer()  # bias=True
        x = torch.randn(3, COLS)

        out = module(x)

        call = kernel[0]
        assert call["bias"] is not None
        torch.testing.assert_close(call["bias"], module.bias)
        assert torch.equal(out, torch.zeros(3, ROWS))  # the kernel's zeros come back unchanged: no bias added
        assert not torch.equal(out, module.bias.expand(3, ROWS))  # and the decode fallback did not run

    def test_a_layer_without_a_bias_passes_none(self, native_reachable, kernel):
        torch.manual_seed(35)
        module, _ = _packed_layer(bias=False)
        x = torch.randn(3, COLS)

        module(x)

        assert kernel[0]["bias"] is None

    def test_both_global_scales_reach_the_kernel_as_single_element_fp32_tensors(self, native_reachable, kernel):
        """Each operand's scale list is [tiled block grid, global scale]: the grid viewed as E4M3FN
        and one FP32 scalar. The dynamic activation global is the packer's derived scale, passed
        through unchanged; the weight global is the layer's."""
        torch.manual_seed(36)
        module, _ = _packed_layer(bias=False)
        x = torch.randn(3, COLS)

        module(x)

        call = kernel[0]
        expected_g = nvfp4_matmul._pack_activation(x, None)[2]
        assert call["scale_a"][1].dtype is torch.float32 and call["scale_a"][1].shape == (1,)
        assert torch.equal(call["scale_a"][1], expected_g.reshape(1))
        assert call["scale_b"][1].dtype is torch.float32 and call["scale_b"][1].shape == (1,)
        torch.testing.assert_close(call["scale_b"][1], module.weight_scale_2.reshape(1))

    def test_a_static_input_scale_reaches_the_kernel_as_the_activation_global(self, native_reachable, kernel):
        torch.manual_seed(37)
        module, _ = _layer_with_scales(0.5, 0.25)
        x = torch.randn(3, COLS)

        module(x)

        call = kernel[0]
        assert torch.equal(call["scale_a"][1], torch.tensor([0.5], dtype=torch.float32))


class TestImportBoundaries:
    """The one-way dependency rule (M05) and the macOS lane's torch 2.7.1: the nvfp4 back-import
    and the whole kernel surface (ScalingType, SwizzleType, scaled_mm) resolve at FUNCTION level
    inside the launch body / packer, never at module level."""

    @pytest.mark.platform_independent
    def test_the_nvfp4_back_import_and_the_kernel_surface_stay_function_level(self):
        import ast
        import inspect

        tree = ast.parse(inspect.getsource(nvfp4_matmul))
        in_function: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                in_function.update(id(child) for child in ast.walk(node))
        forbidden = ("invokeai.backend.quantization.nvfp4", "torch.nn.functional")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            if id(node) in in_function:
                continue
            for module in modules:
                assert not any(module == banned or module.startswith(banned + ".") for banned in forbidden), (
                    f"module-level import of {module!r}: the one-way rule and the 2.7.1 lane need it function-level"
                )


# ---------------------------------------------------------------------------------------
# 6 + 8. The override is reached through the bare layer and through the cache's wrapper.


def test_the_bare_layer_reaches_the_seam(monkeypatch, nvfp4_compute):
    """Checklist line 218: the override itself decides per forward; with the gates faked to pass and a
    fake launch, the output is the native route's, not the decode's."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul, "_HALF_PRECISION", (torch.float32,))
    launch = FakeLaunch()
    monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
    torch.manual_seed(8)
    module, dense = _packed_layer()
    x = torch.randn(3, COLS)

    out = module(x)

    assert launch.calls == 1
    torch.testing.assert_close(out, F.linear(x, dense, module.bias) + MARK)


def test_the_wrapper_reaches_the_override_without_a_patch(monkeypatch, nvfp4_compute):
    """`CustomDequantizingLinear._autocast_forward` runs the next forward in the MRO: the override."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul, "_HALF_PRECISION", (torch.float32,))
    launch = FakeLaunch()
    monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
    torch.manual_seed(9)
    module, dense = _packed_layer()
    model = torch.nn.Module()
    model.proj = module
    apply_custom_layers_to_model(model)
    assert isinstance(model.proj, CustomNVFP4Linear)
    x = torch.randn(3, COLS)

    out = model.proj(x)

    assert launch.calls == 1
    torch.testing.assert_close(out, F.linear(x, dense, module.bias) + MARK)


def test_the_wrapper_reaches_the_override_under_a_dora_sidecar(monkeypatch, nvfp4_compute):
    """A value-reading patch (DoRA) cannot be written into packed buffers: it decodes the weight itself
    via `_dequantized_weight`, the base multiply rides the override, and the residual is added in
    activation space."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul, "_HALF_PRECISION", (torch.float32,))
    launch = FakeLaunch()
    monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
    torch.manual_seed(10)
    module, dense = _packed_layer(bias=False)
    model = torch.nn.Module()
    model.proj = module
    apply_custom_layers_to_model(model)
    decoded: list[torch.Tensor] = []
    original_decode = model.proj._dequantized_weight

    def spy_decode(device, dtype):
        weight = original_decode(device, dtype)
        decoded.append(weight)
        return weight

    model.proj._dequantized_weight = spy_decode
    dora = DoRALayer(
        up=torch.randn(ROWS, 3) * 0.3,
        down=torch.randn(3, COLS) * 0.3,
        dora_scale=(torch.rand(1, COLS) + 0.5) * 3,
        alpha=None,
        bias=None,
        magnitude_is_out_dim=False,
    )
    patch = ModelPatchRaw(layers={"lora-proj": dora})
    x = torch.randn(3, COLS)

    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(patch, 0.8)], prefix="lora-", dtype=torch.float32, force_sidecar_patching=True,
    ):  # fmt: skip
        patched = model.proj(x)
    del model.proj._dequantized_weight

    assert launch.calls == 1  # the base multiply went through the override's seam
    torch.testing.assert_close(patched, F.linear(x, dense + 0.8 * _dora_delta(dense, dora)) + MARK)
    # The patch received the decoded weight: the sidecar decoded it once (the base went through the
    # fake launch, not through the module's decoder).
    assert len(decoded) == 1 and torch.equal(decoded[0], dense)


def test_the_wrapper_reaches_the_seam_under_a_lora_sidecar(monkeypatch, nvfp4_compute):
    """Checklist line 218, with and without LoRA: the sidecar's residual rides in activation space on
    top of the override's output."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul, "_HALF_PRECISION", (torch.float32,))
    launch = FakeLaunch()
    monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
    torch.manual_seed(11)
    module, dense = _packed_layer()
    model = torch.nn.Module()
    model.proj = module
    apply_custom_layers_to_model(model)
    down, up = torch.randn(4, COLS) * 0.1, torch.randn(ROWS, 4) * 0.1
    patch = ModelPatchRaw(layers={"lora-proj": LoRALayer(up=up, mid=None, down=down, alpha=None, bias=None)})
    x = torch.randn(3, COLS)

    plain = model.proj(x)
    with LayerPatcher.apply_smart_model_patches(
        model=model, patches=[(patch, 0.5)], prefix="lora-", dtype=torch.float32, force_sidecar_patching=True,
    ):  # fmt: skip
        patched = model.proj(x)

    assert launch.calls == 2
    torch.testing.assert_close(plain, F.linear(x, dense, module.bias) + MARK)
    torch.testing.assert_close(patched, plain + 0.5 * F.linear(F.linear(x, down), up))


# ---------------------------------------------------------------------------------------
# The phase-(c) instrument: the real hardware contract. Everything above fakes the gates, the kernel
# or the probe; this class fakes nothing -- it is the codified verification the CPU tests hand off to
# a Blackwell machine (runs only with `-m ""`; the slow mark excludes it by default and in CI).


def _nvidia_gpu_unavailable_reason() -> str | None:
    """Why `TestOnNvidiaGpu` cannot run on this machine, and why; None where it can.

    The hardware prerequisites (tests/AGENTS.md: state them; CPU or mocked passes do not prove
    CUDA behavior): an NVIDIA GPU -- not ROCm/HIP -- with FP4 tensor cores (compute capability
    10.0 or newer, Blackwell and beyond), and either the validated torch line (2.14.1 or newer) or
    the exact Windows ARM64 RTX Spark N1X build and device. Mirrors `test_int8_matmul`'s
    `_cuda_unavailable_reason` shape.
    """
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return "needs an NVIDIA GPU"
    if torch.cuda.get_device_capability(0) < (10, 0):
        return "needs compute capability 10.0 or newer (Blackwell)"
    release = nvfp4_matmul._torch_release(torch.__version__)
    if release is None:
        return "needs torch 2.14.1 or newer (the validated build gate)"
    if release < (2, 14, 1):
        if not nvfp4_matmul._is_windows_n1x_build():
            return "needs torch 2.14.1 or newer (the validated build gate)"
        name = torch.cuda.get_device_properties(0).name
        if name != "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)":
            return "needs the exact NVIDIA RTX Spark N1X device"
    return None


def _relative(actual: torch.Tensor, expected: torch.Tensor) -> float:
    """The relative L2 the agreement margins are stated in (`test_int8_matmul`'s helper)."""
    return ((actual.double() - expected.double()).norm() / expected.double().norm()).item()


def _exactly_representable(rows: int, device: torch.device) -> torch.Tensor:
    """The probe's data convention, test-side: E2M1 levels with one +-6 in every 16-block (the
    block's peak) and signs cycling every 8 columns. Deterministic -- no RNG state is touched --
    and every value lands exactly on the grid the packer and the kernel share, so the activation
    quantizes to itself and the comparison against the independently decoded product isolates the
    kernel's arithmetic from the quantizer's (the packer tests pin the quantizer byte-exact)."""
    levels = _E2M1_VALUES[:8].to(device)  # [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    index = torch.arange(rows * COLS, device=device).reshape(rows, COLS)
    values = levels[index % 7]  # 0 .. 4, cycling (never a block's peak)
    values = torch.where(index % 16 == 0, levels[7], values)
    return values * torch.where((index // 8) % 2 == 0, 1.0, -1.0)


@pytest.mark.slow
@pytest.mark.skipif(_nvidia_gpu_unavailable_reason() is not None, reason=str(_nvidia_gpu_unavailable_reason()))
class TestOnNvidiaGpu:
    """The native path's contracts on REAL Blackwell hardware -- nothing in this class is faked.

    The CPU tests above establish policy and routing with fakes for the build gate, the capability
    decision and the kernel; what they cannot prove is the kernel's arithmetic, the probe's
    agreement margin, and the bias-once contract as the kernel experiences it. Those are proven
    here, on the exactly-representable data convention (the probe's), against the independently
    decoded product, at the probe's margin (`_PROBE_TOLERANCE`). The file's `_packed_layer` /
    `_dequantized` helpers do NOT fit this class: they feed the comparison a full-precision
    activation, and the native path quantizes the activation -- the mismatch would fold the
    quantizer's own error into every kernel comparison."""

    DEVICE = torch.device("cuda:0")

    @staticmethod
    def _encoded_weight() -> tuple[NVFP4Payload, torch.Tensor]:
        """The probe's weight convention: a [128, 64] synthetic weight -- the encoder's minimum
        shape -- through the REAL weight encoder, plus the weight independently decoded (the
        comparison's reference side)."""
        weight = _exactly_representable(ROWS, TestOnNvidiaGpu.DEVICE)
        payload = quantize_dense_to_nvfp4(weight, "nvfp4-hardware-test")
        decoded = dequantize_nvfp4_weight(payload.weight, payload.weight_scale, payload.weight_scale_2, torch.float32)
        return payload, decoded

    def test_the_real_probe_qualifies_this_device(self, monkeypatch):
        """The machinery tests mock the probe body (hardware qualification); this runs the REAL
        one. The probe body raises if its result deviates from the independently decoded product
        by the probe margin, so its None return IS the probe's agreement margin verified on a
        real kernel (handoff §4's item 5); the decision chain then qualifies the device for real
        -- every gate, the probe, and the once-per-key cache -- with no fake anywhere (item 1's
        probe half)."""
        if torch.cuda.device_count() > 1:
            pytest.skip(
                "a multi-device process is not qualified for native compute until concurrency is "
                "qualified (M07); this test's premise is a single-device process"
            )
        monkeypatch.setattr(nvfp4_matmul, "_capability", {})  # a fresh decision: the probe must run
        key = nvfp4_matmul._capability_key(torch.zeros(16, COLS, device=self.DEVICE, dtype=torch.bfloat16))

        assert nvfp4_matmul._native_compute_available(key) is True  # the whole chain, for real
        assert nvfp4_matmul._capability[key] is True  # the device-class decision, cached
        assert nvfp4_matmul._probe_native_compute(key) is None  # the body itself: the margin held

    @pytest.mark.parametrize(
        "rows", [1, 31, 128, 129, 255], ids=["single-row", "below-a-tile", "a-tile", "past-a-tile", "two-tiles-plus"]
    )
    def test_the_real_launch_agrees_with_the_decoded_product(self, rows):
        """Real packer + real scaled_mm on every arbitrary-M shape the launch body must pad, crop
        and restore (item 1's launch half): the activation quantizes to itself on this data, so
        the margin isolates the kernel -- the operand views, scale reads, the padding the
        kernel sees, the crop, the accumulation -- against the independently decoded product."""
        x = _exactly_representable(rows, self.DEVICE).to(torch.bfloat16)
        payload, decoded = self._encoded_weight()

        out = nvfp4_matmul._launch_scaled_mm(x, payload.weight, payload.weight_scale, payload.weight_scale_2, None)

        expected = x.float() @ decoded.t()
        assert out.shape == expected.shape and out.dtype is torch.bfloat16  # output_dtype = x.dtype, for real
        assert _relative(out.float(), expected) < nvfp4_matmul._PROBE_TOLERANCE

    def test_a_biased_layer_adds_its_bias_exactly_once(self):
        """The CPU tests pin bias-once structurally -- the kernel's own bias argument, the output
        exactly the fake's return. Only real hardware proves the kernel adds the bias once (item
        2): the native output equals the independently decoded reference INCLUDING the bias. A
        dropped bias would leave its negation in the error; a double-added one, its own magnitude
        -- both far beyond the margin."""
        x = _exactly_representable(16, self.DEVICE).to(torch.bfloat16)
        payload, decoded = self._encoded_weight()
        bias_indices = torch.arange(ROWS, device=self.DEVICE)
        bias = torch.where(bias_indices % 2 == 0, 32.0, -32.0).to(torch.bfloat16)

        out = nvfp4_matmul._launch_scaled_mm(x, payload.weight, payload.weight_scale, payload.weight_scale_2, bias)

        expected = x.float() @ decoded.t() + bias.float()
        assert _relative(out.float(), expected) < nvfp4_matmul._PROBE_TOLERANCE
        assert _relative((out - bias).float(), expected) > nvfp4_matmul._PROBE_TOLERANCE
        assert _relative((out + bias).float(), expected) > nvfp4_matmul._PROBE_TOLERANCE

    def test_both_operands_in_invoke_order_agree_and_a_one_sided_swap_corrupts(self):
        """Checklist line 229's both-same-order invariant on the real kernel, transposed to
        tensors from the reference `check_boundaries` (item 3): both operands packed in Invoke's
        order produce the true dot product; swapping BOTH operands' nibbles leaves every pair's
        products unchanged -- commuted, not lost -- so the product is unchanged within the
        margin; swapping ONE operand's alone corrupts it beyond the margin. The kernel's own
        decode must show it: the CPU tests pin the packing bytes, not the kernel's reading of
        them. The operand construction below is the launch body's, verbatim -- real recipe, real
        swizzle, real kernel."""
        from torch.nn.functional import ScalingType, SwizzleType, scaled_mm

        x = _exactly_representable(16, self.DEVICE).to(torch.bfloat16)
        packed, grid, g = nvfp4_matmul._pack_activation(x, None)
        payload, decoded = self._encoded_weight()
        expected = x.float() @ decoded.t()

        def launch(packed_a: torch.Tensor, packed_b: torch.Tensor) -> torch.Tensor:
            return scaled_mm(
                packed_a.view(torch.float4_e2m1fn_x2),
                packed_b.view(torch.float4_e2m1fn_x2).t(),
                [grid.view(torch.float8_e4m3fn), g.reshape(1)],
                [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                [payload.weight_scale.view(torch.float8_e4m3fn), payload.weight_scale_2.float().reshape(1)],
                [ScalingType.BlockWise1x16, ScalingType.TensorWise],
                swizzle_a=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
                swizzle_b=[SwizzleType.SWIZZLE_32_4_4, SwizzleType.NO_SWIZZLE],
                bias=None,
                output_dtype=x.dtype,
            )

        def swap_nibbles(packed: torch.Tensor) -> torch.Tensor:
            return (packed >> 4) | ((packed & 0x0F) << 4)

        baseline = launch(packed, payload.weight)
        assert _relative(baseline.float(), expected) < nvfp4_matmul._PROBE_TOLERANCE
        both_swapped = launch(swap_nibbles(packed), swap_nibbles(payload.weight))
        # The pair's products commute; only the accumulation order within fp32 can move the last ulp.
        assert _relative(both_swapped.float(), baseline.float()) < nvfp4_matmul._PROBE_TOLERANCE
        one_sided = launch(packed, swap_nibbles(payload.weight))
        assert _relative(one_sided.float(), expected) >= nvfp4_matmul._PROBE_TOLERANCE  # corrupt

    def test_a_static_input_scale_replaces_the_derived_global_within_the_margin(self):
        """The reading recorded for phase (c) (item 4): a layer carrying a calibrated static scale
        uses it as the activation global IN PLACE OF the derivation -- the per-block scales still
        round peak / (6 g). On the exactly-representable data a 0.5 global keeps the quantization
        exact (a block peak of 6 gives 6 / (6 * 0.5) = 2.0, an exact E4M3FN value, effective
        scale 1.0), so the real kernel's output stays within the probe margin of the independently
        decoded product -- the static-scale convention verified against a real producer-scale
        shape, not just against the derivation it replaces."""
        x = _exactly_representable(16, self.DEVICE).to(torch.bfloat16)
        payload, decoded = self._encoded_weight()

        out = nvfp4_matmul._launch_scaled_mm(
            x, payload.weight, payload.weight_scale, payload.weight_scale_2, None, input_scale=torch.tensor(0.5)
        )

        expected = x.float() @ decoded.t()
        assert _relative(out.float(), expected) < nvfp4_matmul._PROBE_TOLERANCE
