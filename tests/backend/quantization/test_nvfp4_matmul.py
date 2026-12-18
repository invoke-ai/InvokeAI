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
GEMM). A faked build gate and device capability stand in for the validated torch 2.14.1+ build and the
Blackwell GPU; this branch ships torch 2.13 and no sm_100 device, so the native launch body is deferred
to M07 and native execution is UNVERIFIED here. The fakes establish policy and routing, not kernel
arithmetic.
"""

import logging
import weakref
from collections.abc import Callable

import pytest
import torch
import torch.nn.functional as F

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
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, dequantize_nvfp4_weight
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
    """Stands in for the deferred `scaled_mm` launch body: records each call, returns the dequantized
    result plus `MARK`, or raises the exception `error` builds -- after allocating a partial output in
    its own frame, held alive only by the exception's traceback, so a test can pin when it is released.
    The error is a factory because the real launch body raises a fresh exception and keeps no reference
    to it: a fake that held the instance would keep its traceback -- and the partial tensors with it --
    alive through the fallback, which is exactly what the seam must not do."""

    def __init__(self, error: Callable[[], Exception] | None = None):
        self.calls = 0
        self.error = error
        self.partials: list[weakref.ref] = []

    def __call__(self, x, weight, weight_scale, weight_scale_2, bias):
        self.calls += 1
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
    -- decide. The launch body is NOT faked here: the deferred body's recoverable failure is policy."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul, "_HALF_PRECISION", (torch.float32,))


@pytest.fixture
def past_the_gates(monkeypatch, nvfp4_compute):
    """The build gate and the device capability faked to pass, with the real dtype set kept: the
    per-forward checks decide, and bf16 inputs are metadata only (no matmul runs)."""
    monkeypatch.setattr(nvfp4_matmul, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_native_compute_available", lambda key: True)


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
    the same pattern); the shipped-build tripwire lives in
    test_the_real_build_of_this_branch_is_rejected_with_a_named_reason."""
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
        dtype=torch.float32,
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
        monkeypatch.setattr(torch, "__version__", version)
        assert nvfp4_matmul.safe_nvfp4_execution_context() is safe

    @pytest.mark.parametrize("version", ["2.14.0", "2.14.0rc2", "2.14.0+cu134"], ids=["plain", "rc", "win-arm64-pin"])
    def test_the_2_14_0_line_is_rejected_as_unvalidated_not_by_the_hazard(self, monkeypatch, version):
        """The 2.14.0 line carries the per-call-pointer scaled_mm path (checklist line 219's v2.14.0
        citation), so it does NOT have the 2.13 shared-allocation hazard. It is rejected by the
        validated-combinations policy (line 195 names 2.14.1 as the validated upgrade; line 220
        requires validated combinations). The reason must name the actual version and the 2.14.1
        requirement -- and must not claim a hazard the build does not have."""
        monkeypatch.setattr(torch, "__version__", version)
        reason = nvfp4_matmul._build_gate_reason()
        assert reason is not None
        assert version in reason  # names the actual build
        assert "2.14.1" in reason  # names the requirement
        assert "validated" in reason
        assert "shared device" not in reason  # no hazard claim: the 2.14 line is per-call-pointer

    def test_the_real_build_of_this_branch_is_rejected_with_a_named_reason(self):
        """The branch as shipped, ON WHATEVER PLATFORM RUNS THIS TEST: every CI lane's torch is
        below the (2,14,1) gate -- linux/win-x64 2.13.0 (pyproject.toml:169), macOS +
        linux-aarch64 2.7.1 (:77, :174), win-ARM64 2.14.0+cu134 (:80, every extra) -- so the real
        build is rejected here and the reason names the 2.14.1 requirement on every lane. The
        assertions stay PLATFORM-AGNOSTIC on purpose: per-band WORDING is pinned independently by
        the version-faked tests -- test_the_torch_2_13_build_gate_rejects_and_says_why_once (hazard
        wording for the 2.13 line) and
        test_the_2_14_0_line_is_rejected_as_unvalidated_not_by_the_hazard (validated wording for
        the 2.14.0 line) -- so no contract rides on the lane's pin, and a lane moving between pins
        cannot break this test.
        VERSION-PINNED TRIPWIRE: fails by design when a lane's torch moves past the gate (M07).
        Per §0's "standard CUDA build only" scope, win-ARM64 stays at 2.14.0 post-M07 and keeps
        rejecting; the trip fires on the lanes the upgrade lands (the CUDA lanes)."""
        assert nvfp4_matmul.safe_nvfp4_execution_context() is False
        reason = nvfp4_matmul._build_gate_reason()
        assert reason is not None
        assert "2.14.1" in reason  # every rejection band names the requirement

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
# 4 + 5. The seam's failure contract.


class TestTheFailureContract:
    def test_the_deferred_launch_body_falls_back_and_says_why_once(self, native_reachable, caplog):
        """On this branch every native call that reaches the seam meets the deferred launch body: its
        named-reason failure is recoverable, so the layer dequantizes with the original input and says
        why, once per device."""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(5)
        module, dense = _packed_layer()
        x = torch.randn(3, COLS)

        outputs = [module(x), module(x)]

        assert all(torch.equal(out, _dequantized(module, x)) for out in outputs)
        records = [r for r in caplog.records if r.name == nvfp4_matmul.__name__]
        assert len(records) == 1 and records[0].levelno == logging.WARNING
        assert f"nvfp4_compute failed on {x.device}" in records[0].message
        assert "deferred" in records[0].message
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
        re-check contract must survive an M07 upgrade; the shipped-build tripwire lives in
        test_the_real_build_of_this_branch_is_rejected_with_a_named_reason."""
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
