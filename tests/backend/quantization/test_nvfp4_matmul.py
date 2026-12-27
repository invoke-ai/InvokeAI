"""NVFP4 forward dispatch, packed streaming, chunking, and failure ownership.

CPU tests use FP32 and substitute the unavailable native kernel. TestOnNvidiaGpu requires a
fully qualified NVIDIA device and runs the real probe and BF16 launch with the slow marker.
"""

import logging
import platform
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

import invokeai.backend.quantization.nvfp4 as nvfp4_module
import invokeai.backend.quantization.nvfp4_capability as caps
import invokeai.backend.quantization.nvfp4_health as health
import invokeai.backend.quantization.nvfp4_matmul as nvfp4_matmul
import invokeai.backend.util.cast_to_device as cast_to_device_module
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
from invokeai.backend.quantization.torch_builds import (
    is_windows_n1x_build,
    is_windows_rtx5090_build,
)
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors

# Added to the faked native output: a result the dequantized fallback cannot produce, so a test can tell
# which path an output came from.
MARK = 0.01
# The smallest nvfp4 layer: a whole tile row of 64 logical columns.
ROWS, COLS = 128, 64
_WINDOWS_RTX5090_EXPERIMENTAL_PROFILE = ("NVIDIA GeForce RTX 5090", (12, 0), "621.47")


class CancellationRequested(Exception):
    """A cancellation signal raised by a kernel caller."""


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
    """Mark the successful native route so adapter and dispatch tests can distinguish decoding."""

    def __init__(self):
        self.calls = 0
        self.input_scales: list[torch.Tensor | None] = []

    def __call__(self, x, weight, weight_scale, weight_scale_2, bias, *, context, input_scale, use_fused_activation):
        self.calls += 1
        self.input_scales.append(input_scale)
        dense = dequantize_nvfp4_weight(weight, weight_scale.view(torch.float8_e4m3fn), weight_scale_2, x.dtype)
        return F.linear(x, dense, bias) + MARK


@pytest.fixture
def nvfp4_compute(monkeypatch):
    """nvfp4 compute switched on, with fresh once-only state (mirrors test_int8_matmul's override fixture)."""
    monkeypatch.setattr(caps, "_capability", {})
    monkeypatch.setattr(nvfp4_matmul, "_logged_recoverable_failures", set())
    monkeypatch.setattr(health, "matmul_health", health.NVFP4MatmulHealth())
    nvfp4_matmul.set_nvfp4_compute_enabled(True)
    yield
    nvfp4_matmul.set_nvfp4_compute_enabled(None)


@pytest.fixture
def native_reachable(monkeypatch, nvfp4_compute):
    """The build gate and the device capability faked to pass, and the accepted dtypes widened to
    float32 (no CPU bf16 GEMM): a float32 forward is eligible, so the per-forward checks -- or the seam
    -- decide. The launch body is NOT faked here: the real body's recoverable precheck failure is
    policy, and the tests that reach the kernel fake the kernel itself."""
    monkeypatch.setattr(caps, "check_launch", lambda key: True)
    monkeypatch.setattr(caps, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_matmul, "_NATIVE_DTYPES", (torch.float32,))


@pytest.fixture
def past_the_gates(monkeypatch, nvfp4_compute):
    """The build gate and the device capability faked to pass, with the real dtype set kept: the
    per-forward checks decide, and bf16 inputs are metadata only (no matmul runs)."""
    monkeypatch.setattr(caps, "check_launch", lambda key: True)
    monkeypatch.setattr(caps, "_native_compute_available", lambda key: True)


# ---------------------------------------------------------------------------------------
# 1. Compute off: the decode contract.


def test_with_compute_off_the_forward_decodes_runs_the_linear_and_drops_its_temporary():
    """Packed weights stay in the cache; each forward decodes to the compute dtype,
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
    allocation, so the build gate rejects every configuration and the layer dequantizes."""
    monkeypatch.setattr(torch, "__version__", "2.13.0+cu130")
    monkeypatch.setattr(nvfp4_matmul, "_NATIVE_DTYPES", (torch.float32,))
    caplog.set_level(logging.INFO, logger=caps.__name__)
    torch.manual_seed(1)
    module, dense = _packed_layer()
    x = torch.randn(3, COLS)

    outputs = [module(x) for _ in range(3)]

    assert all(torch.equal(out, _dequantized(module, x)) for out in outputs)
    records = [r for r in caplog.records if r.name == caps.__name__]
    assert len(records) == 1 and records[0].levelno == logging.INFO
    # The explanation names the dtype of the decision (the cache key's dimension) and the build.
    assert "torch.float32" in records[0].message and "cpu" in records[0].message
    assert "2.13.0+cu130" in records[0].message
    # Below the 2.14 line the reason IS the hazard: the shared-allocation claim must be there.
    assert "shared device" in records[0].message


def test_a_cpu_device_is_decided_and_explained_once(monkeypatch, nvfp4_compute, caplog):
    """Past the build gate, a non-NVIDIA device falls back -- once per device, then quietly."""
    monkeypatch.setattr(caps, "_build_gate_reason", lambda: None)
    monkeypatch.setattr(nvfp4_matmul, "_NATIVE_DTYPES", (torch.float32,))
    caplog.set_level(logging.INFO, logger=caps.__name__)
    torch.manual_seed(2)
    module, dense = _packed_layer()
    x = torch.randn(3, COLS)

    outputs = [module(x) for _ in range(3)]

    assert all(torch.equal(out, _dequantized(module, x)) for out in outputs)
    records = [r for r in caplog.records if r.name == caps.__name__]
    assert len(records) == 1 and records[0].levelno == logging.INFO
    assert "NVIDIA GPUs only" in records[0].message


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
        """The hint is checked in NVFP4Linear.forward before device qualification: with the hint set, an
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
        monkeypatch.setattr(
            nvfp4_module, "nvfp4_native_linear", lambda *args, **kwargs: pytest.fail("consulted native compute")
        )
        x = torch.randn(3, COLS)

        out = module(x)

        assert launch.calls == 0  # and the seam was never reached
        assert torch.equal(out, _dequantized(module, x))
        assert not [r for r in caplog.records if r.name == nvfp4_matmul.__name__]  # silent

    def test_the_static_input_scale_reaches_the_launch_body(self, native_reachable, monkeypatch):
        """The layer's captured input_scale buffer reaches the native launch body."""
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
        monkeypatch.setattr(caps, "_capability", {})
        nvfp4_matmul.set_nvfp4_compute_enabled(False)
        try:
            assert not nvfp4_matmul.can_use_nvfp4_matmul(torch.randn(3, COLS, dtype=torch.bfloat16), COLS)
            assert caps._capability == {}
        finally:
            nvfp4_matmul.set_nvfp4_compute_enabled(None)

    @pytest.mark.parametrize(
        "system, machine, version, cuda, device_name, device_capability, expected",
        [
            (
                "Windows",
                "ARM64",
                "2.14.0+cu134",
                "13.0",
                "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
                (12, 1),
                "needs a qualified NVFP4 build",
            ),
            (
                "Windows",
                "ARM64",
                "2.14.0+cu134",
                "13.4",
                "NVIDIA RTX",
                (12, 1),
                "needs the exact NVIDIA RTX Spark N1X device",
            ),
            (
                "Windows",
                "ARM64",
                "2.14.0+cu134",
                "13.4",
                "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
                (12, 1),
                None,
            ),
            (
                "Windows",
                "AMD64",
                "2.14.0+cu134",
                "13.4",
                "NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",
                (12, 1),
                "needs a qualified NVFP4 build",
            ),
            (
                "Windows",
                "AMD64",
                "2.14.1+cu130",
                "13.0",
                "NVIDIA GeForce RTX 5090",
                (12, 0),
                None,
            ),
            (
                "Windows",
                "AMD64",
                "2.14.1+cu130",
                "13.0",
                "NVIDIA GeForce RTX 5080",
                (12, 0),
                "needs the exact NVIDIA GeForce RTX 5090 device",
            ),
            (
                "Windows",
                "AMD64",
                "2.14.1+cu130",
                "13.0",
                "NVIDIA GeForce RTX 5090",
                (12, 1),
                "needs compute capability 12.0",
            ),
            (
                "Windows",
                "ARM64",
                "2.14.1+cu130",
                "13.0",
                "NVIDIA GeForce RTX 5090",
                (12, 0),
                "needs a qualified NVFP4 build",
            ),
        ],
    )
    def test_gpu_test_gate_admits_only_the_validated_build_or_exact_device(
        self, monkeypatch, system, machine, version, cuda, device_name, device_capability, expected
    ):
        monkeypatch.setattr(platform, "system", lambda: system)
        monkeypatch.setattr(platform, "machine", lambda: machine)
        monkeypatch.setattr(torch, "__version__", version)
        monkeypatch.setattr(torch.version, "cuda", cuda)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: device_capability)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(name=device_name),
        )
        assert _nvidia_gpu_unavailable_reason() == expected


# ---------------------------------------------------------------------------------------
# 4 + 5. The seam's failure contract.


class TestTheFailureContract:
    def test_an_unsafe_scale_product_falls_back_and_says_why_once(self, native_reachable, caplog):
        """The seam's recoverable contract through the REAL launch body: a global-scale product the
        FP4 multiply cannot carry fails recoverably, so the layer dequantizes with the original input
        and says why once per device."""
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
        # This input cannot retire a device or variant.
        assert "until restart" not in records[0].message
        assert "still attempted" in records[0].message
        assert "nvfp4_compute: false" in records[0].message

    def test_the_call_time_recheck_rejects_before_any_launch(self, nvfp4_compute, monkeypatch, caplog):
        """The safe execution context is checked again at every native call -- a
        decision does not outlive the moment it is made. The build is faked to the 2.13 line, which
        the REAL gate rejects, so a direct seam call never reaches the launch body: it logs the
        named reason once and dequantizes with the original input. VERSION-INDEPENDENT: the
        re-check contract must survive whatever build a lane ships -- the faked version stands in
        for any rejected band, and the bands themselves are pinned by the version-faked gate
        tests."""
        monkeypatch.setattr(torch, "__version__", "2.13.0+cu130")
        monkeypatch.setattr(nvfp4_matmul, "_NATIVE_DTYPES", (torch.float32,))
        caplog.set_level(logging.INFO, logger=caps.__name__)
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
        records = [r for r in caplog.records if r.name == caps.__name__]
        assert len(records) == 1 and records[0].levelno == logging.INFO
        assert "2.13.0+cu130" in records[0].message  # the named reason travels with the fallback
        assert "shared device" in records[0].message  # the 2.13-line reason IS the hazard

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
        """An OOM is inconclusive evidence of device support, and the fallback
        would not fit either; cancellation, corrupt input and fatal device faults are not the layer's
        to absorb. None of them may be swallowed into a log or a fallback."""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(7)
        module, _ = _packed_layer()
        x = torch.randn(3, COLS)
        launches = 0

        def launch(*args):
            nonlocal launches
            launches += 1
            if launches == 2:
                raise error
            return _cpu_scaled_mm(*args)

        monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k: 2)
        monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", launch)
        with pytest.raises(type(error)):
            module(x)
        assert launches == 2
        assert not health.matmul_health.is_retired(x.device)
        assert not [r for r in caplog.records if r.name == nvfp4_matmul.__name__]


# ---------------------------------------------------------------------------------------
# The scale-product precheck and real launch body.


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
        """The full-input finiteness check and scale guard must run before any packing or kernel import."""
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
        eligible forward attempts native again (the global guard runs again for a dynamic pair); only the
        log is suppressed (the seam's once-per-device wording already says native is still
        attempted)."""
        caplog.set_level(logging.WARNING, logger=nvfp4_matmul.__name__)
        torch.manual_seed(24)
        module, _ = _packed_layer()  # dynamic: weight_scale_2 = 0.25, the zero input floors g at tiny
        checked = []
        real_check = nvfp4_matmul._check_global_scale_pair

        def counting_check(*args, **kwargs):
            checked.append(1)
            return real_check(*args, **kwargs)

        monkeypatch.setattr(nvfp4_matmul, "_check_global_scale_pair", counting_check)
        x = torch.zeros(3, COLS)

        first = module(x)
        second = module(x)

        assert len(checked) == 2  # native was attempted on both forwards, not retired after the first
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
    test_nvfp4_activation_packer.py, not here; the kernel's own arithmetic is covered on supported hardware."""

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
            result = _cpu_scaled_mm(
                mat_a.view(torch.uint8),
                scale_a[0].view(torch.uint8),
                scale_a[1],
                mat_b.t().view(torch.uint8),
                scale_b[0].view(torch.uint8),
                scale_b[1],
                bias,
                output_dtype,
            )
            calls[-1]["output"] = result
            return result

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
        assert torch.equal(out, call["output"][:3])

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
        assert torch.equal(out, call["output"][:3])  # no second bias added
        assert not torch.equal(out, _dequantized(module, x))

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
    """The one-way dependency rule and the macOS lane's torch 2.7.1: the nvfp4 back-import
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


def test_the_bare_layer_reaches_the_seam(monkeypatch, native_reachable):
    """The override itself decides per forward; with the gates faked to pass and a
    fake launch, the output is the native route's, not the decode's."""
    launch = FakeLaunch()
    monkeypatch.setattr(nvfp4_matmul, "_launch_scaled_mm", launch)
    torch.manual_seed(8)
    module, dense = _packed_layer()
    x = torch.randn(3, COLS)

    out = module(x)

    assert launch.calls == 1
    torch.testing.assert_close(out, F.linear(x, dense, module.bias) + MARK)


def test_the_wrapper_reaches_the_override_without_a_patch(monkeypatch, native_reachable):
    """`CustomDequantizingLinear._autocast_forward` runs the next forward in the MRO: the override."""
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


def test_the_wrapper_reaches_the_override_under_a_dora_sidecar(monkeypatch, native_reachable):
    """A value-reading patch (DoRA) cannot be written into packed buffers: it decodes the weight itself
    via `_dequantized_weight`, the base multiply rides the override, and the residual is added in
    activation space."""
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


def test_the_wrapper_reaches_the_seam_under_a_lora_sidecar(monkeypatch, native_reachable):
    """With and without LoRA, the sidecar's residual rides in activation space on
    top of the override's output."""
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
# The real hardware contract. Everything above fakes the gates, the kernel
# or the probe; this class fakes nothing -- it is the codified verification the CPU tests hand off to
# a Blackwell machine (runs only with `-m ""`; the slow mark excludes it by default and in CI).


def _nvidia_gpu_unavailable_reason() -> str | None:
    """Why `TestOnNvidiaGpu` cannot run on this machine, and why; None where it can.

    The hardware prerequisites (tests/AGENTS.md: state them; CPU or mocked passes do not prove
    CUDA behavior): an NVIDIA GPU -- not ROCm/HIP -- with FP4 tensor cores (compute capability
    10.0 or newer) and a qualified build. Check the exact device and driver in the fixture.
    """
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return "needs an NVIDIA GPU"
    if torch.cuda.get_device_capability(0) < (10, 0):
        return "needs compute capability 10.0 or newer (Blackwell)"
    if is_windows_rtx5090_build():
        name = torch.cuda.get_device_properties(0).name
        if name != _WINDOWS_RTX5090_EXPERIMENTAL_PROFILE[0]:
            return f"needs the exact {_WINDOWS_RTX5090_EXPERIMENTAL_PROFILE[0]} device"
        if torch.cuda.get_device_capability(0) != _WINDOWS_RTX5090_EXPERIMENTAL_PROFILE[1]:
            return f"needs compute capability {_WINDOWS_RTX5090_EXPERIMENTAL_PROFILE[1][0]}.{_WINDOWS_RTX5090_EXPERIMENTAL_PROFILE[1][1]}"
        return None  # This opt-in test is the raw qualification lane; production dispatch stays closed.
    if not caps.safe_nvfp4_execution_context():
        return "needs a qualified NVFP4 build"
    if is_windows_n1x_build():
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
    decoded product, within 1% relative L2. The file's `_packed_layer` /
    `_dequantized` helpers do NOT fit this class: they feed the comparison a full-precision
    activation, and the native path quantizes the activation -- the mismatch would fold the
    quantizer's own error into every kernel comparison."""

    DEVICE = torch.device("cuda:0")

    @pytest.fixture(autouse=True)
    def qualified_device(self, nvfp4_compute, monkeypatch):
        if is_windows_rtx5090_build():
            monkeypatch.setattr(caps, "_build_device_profile", lambda: _WINDOWS_RTX5090_EXPERIMENTAL_PROFILE)
        x = torch.empty((1, COLS), device=self.DEVICE, dtype=torch.bfloat16)
        key = caps._capability_key(x)
        if refusal := caps._unavailable_reason(key):
            pytest.skip(refusal[0])
        assert caps._native_compute_available(key)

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
        """The machinery tests mock the probe body (hardware qualification); this runs the real
        one. The probe body raises if its result deviates from the independently decoded product
        by the probe margin, so its None return IS the probe's agreement margin verified on a
        real kernel; the decision chain then qualifies the device through every gate, the probe,
        and the once-per-key cache."""
        monkeypatch.setattr(caps, "_capability", {})  # a fresh decision: the probe must run
        key = caps._capability_key(torch.zeros(16, COLS, device=self.DEVICE, dtype=torch.bfloat16))

        assert caps._native_compute_available(key) is True  # the whole chain, for real
        assert caps._capability[key] is True  # the device-class decision, cached
        assert caps._probe_native_compute(key) is None  # the body itself: the margin held

    @pytest.mark.parametrize(
        "rows", [1, 31, 128, 129, 255], ids=["single-row", "below-a-tile", "a-tile", "past-a-tile", "two-tiles-plus"]
    )
    def test_the_real_launch_agrees_with_the_decoded_product(self, rows):
        """Real packer + real scaled_mm on every arbitrary-M shape the launch body must pad, crop
        and restore: the activation quantizes to itself on this data, so
        the margin isolates the kernel -- the operand views, scale reads, the padding the
        kernel sees, the crop, the accumulation -- against the independently decoded product."""
        x = _exactly_representable(rows, self.DEVICE).to(torch.bfloat16)
        payload, decoded = self._encoded_weight()

        out = nvfp4_matmul.nvfp4_native_linear(
            x,
            payload.weight,
            payload.weight_scale,
            payload.weight_scale_2,
            None,
            fallback=lambda _: pytest.fail("decoded"),
        )

        expected = x.float() @ decoded.t()
        assert out.shape == expected.shape and out.dtype is torch.bfloat16  # output_dtype = x.dtype, for real
        assert _relative(out.float(), expected) < 0.01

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

        out = nvfp4_matmul.nvfp4_native_linear(
            x,
            payload.weight,
            payload.weight_scale,
            payload.weight_scale_2,
            bias,
            fallback=lambda _: pytest.fail("decoded"),
        )

        expected = x.float() @ decoded.t() + bias.float()
        assert _relative(out.float(), expected) < 0.01
        assert _relative((out - bias).float(), expected) > 0.01
        assert _relative((out + bias).float(), expected) > 0.01

    def test_both_operands_in_invoke_order_agree_and_a_one_sided_swap_corrupts(self):
        """Both operands are packed in Invoke's order. On the real kernel,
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
        assert _relative(baseline.float(), expected) < 0.01
        both_swapped = launch(swap_nibbles(packed), swap_nibbles(payload.weight))
        # The pair's products commute; only the accumulation order within fp32 can move the last ulp.
        assert _relative(both_swapped.float(), baseline.float()) < 0.01
        one_sided = launch(packed, swap_nibbles(payload.weight))
        assert _relative(one_sided.float(), expected) >= 0.01  # corrupt

    def test_a_static_input_scale_replaces_the_derived_global_within_the_margin(self):
        """A layer carrying a calibrated static scale
        uses it as the activation global IN PLACE OF the derivation -- the per-block scales still
        round peak / (6 g). On the exactly-representable data a 0.5 global keeps the quantization
        exact (a block peak of 6 gives 6 / (6 * 0.5) = 2.0, an exact E4M3FN value, effective
        scale 1.0), so the real kernel's output stays within the probe margin of the independently
        decoded product -- the static-scale convention verified against a real producer-scale
        shape, not just against the derivation it replaces."""
        x = _exactly_representable(16, self.DEVICE).to(torch.bfloat16)
        payload, decoded = self._encoded_weight()

        out = nvfp4_matmul.nvfp4_native_linear(
            x,
            payload.weight,
            payload.weight_scale,
            payload.weight_scale_2,
            None,
            input_scale=torch.tensor(0.5),
            fallback=lambda _: pytest.fail("decoded"),
        )

        expected = x.float() @ decoded.t()
        assert _relative(out.float(), expected) < 0.01


def _cpu_scaled_mm(packed, grid, g, weight, weight_scale, weight_scale_2, bias, dtype):
    """Small CPU stand-in for the unavailable kernel, multiplying the actual packed operands."""
    grid_rows = len(grid)
    padded = F.pad(packed, (0, 0, 0, grid_rows - len(packed)))
    activation = dequantize_nvfp4_weight(padded, grid.view(torch.float8_e4m3fn), g, torch.float32)
    dense = dequantize_nvfp4_weight(weight, weight_scale.view(torch.float8_e4m3fn), weight_scale_2, torch.float32)
    return F.linear(activation[: len(packed)], dense, bias).to(dtype)


@pytest.mark.parametrize("calibrated", [True, False])
def test_chunked_launch_uses_complete_input_scale_and_validates_each_tail_once(
    native_reachable, monkeypatch, calibrated
):
    torch.manual_seed(42)
    layer, _ = _layer_with_scales(0.5 if calibrated else None, 0.25)
    x = torch.randn(3, 5, COLS).transpose(0, 1)
    x[-1, -1, -1] = 64
    calls = []
    validated = []
    reductions = []
    expected_g = torch.tensor(0.5 if calibrated else 64.0 / 2688.0)
    expected_packed, expected_grid, _ = nvfp4_matmul._pack_activation(x.reshape(-1, COLS), expected_g)

    def launch(packed, grid, g, *args):
        calls.append(packed)
        torch.testing.assert_close(g.reshape(()), expected_g, rtol=0, atol=0)
        return _cpu_scaled_mm(packed, grid, g, *args)

    validate = nvfp4_matmul.validation.validate_nvfp4_result
    check_global = nvfp4_matmul.validation.validate_nvfp4_global_scale

    def check_result(**kwargs):
        validated.append(len(kwargs["x"]))
        validate(**kwargs)

    def check_reduction(**kwargs):
        reductions.append(kwargs["x"].shape)
        check_global(**kwargs)

    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", launch)
    monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k: 6)
    monkeypatch.setattr(nvfp4_matmul.validation, "validate_nvfp4_result", check_result)
    monkeypatch.setattr(nvfp4_matmul.validation, "validate_nvfp4_global_scale", check_reduction)
    first = layer(x)
    second = layer(x)
    assert first.shape == (*x.shape[:-1], ROWS)
    assert torch.equal(first, second)
    expected = _cpu_scaled_mm(
        expected_packed,
        expected_grid,
        expected_g,
        layer.weight,
        layer.weight_scale,
        layer.weight_scale_2,
        layer.bias,
        x.dtype,
    )
    torch.testing.assert_close(first, expected[:15].reshape(*x.shape[:-1], ROWS))
    assert len(calls) == 6
    for attempt in (calls[:3], calls[3:]):
        assert torch.equal(torch.cat([a[:m] for a, m in zip(attempt, (6, 6, 3), strict=True)]), expected_packed[:15])
    assert validated == [6, 3]
    assert reductions == [x.shape]


@pytest.mark.parametrize("failure", ["validation", "unsupported", "backend", "mode"])
def test_late_failure_discards_every_chunk_and_falls_back_with_original_input(native_reachable, monkeypatch, failure):
    layer, _ = _packed_layer()
    x = torch.randn(2, 3, COLS)
    old = x.clone()
    partials = []
    allocations = []
    calls = 0
    new_empty = torch.Tensor.new_empty

    def track_partial(t, shape, *args, **kwargs):
        result = new_empty(t, shape, *args, **kwargs)
        if shape == (6, ROWS):
            allocations.append(weakref.ref(result))
        return result

    monkeypatch.setattr(torch.Tensor, "new_empty", track_partial)

    def launch(*args):
        nonlocal calls
        calls += 1
        result = _cpu_scaled_mm(*args)
        partials.append(weakref.ref(result))
        if calls == 2:
            if failure == "unsupported":
                raise RuntimeError("CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling cublasLtMatmul")
            if failure == "backend":
                raise RuntimeError("CUDA error: CUBLAS_STATUS_ARCH_MISMATCH when calling cublasLtMatmul")
            result[0, 0] = float("nan")
        return result

    def fallback(original):
        assert original is x and torch.equal(original, old)
        assert partials and all(ref() is None for ref in partials)
        assert len(allocations) == 1 and allocations[0]() is None
        return torch.full((2, 3, ROWS), 42.0)

    monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k: 4)
    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", launch)
    if failure == "mode":
        monkeypatch.setattr(nvfp4_matmul.caps, "check_launch", lambda key: calls == 0)
    result = nvfp4_matmul.nvfp4_native_linear(
        x, layer.weight, layer.weight_scale, layer.weight_scale_2, layer.bias, fallback=fallback
    )
    assert torch.equal(result, torch.full_like(result, 42.0))
    assert calls == (1 if failure == "mode" else 2)
    assert nvfp4_matmul.health.matmul_health.is_retired(x.device) == (failure in ("validation", "backend"))


def test_inadequate_scratch_declines_before_copy_or_launch(native_reachable, monkeypatch):
    layer, _ = _packed_layer()
    x = torch.randn(2, COLS)
    monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k: 0)
    monkeypatch.setattr(nvfp4_matmul, "cast_to_device", lambda *a, **kw: pytest.fail("streamed too early"))
    assert torch.equal(layer(x), _dequantized(layer, x))


def test_fused_cache_failure_restarts_with_fresh_operands_from_row_zero(native_reachable, monkeypatch):
    layer, _ = _packed_layer()
    x = torch.randn(7, COLS)
    streamed = []
    packed_rows = []
    real_pack = nvfp4_matmul._pack_activation

    def copy(t, device, **kwargs):
        result = t.to(device=device, **kwargs, copy=True)
        streamed.append(weakref.ref(result))
        return result

    def fused(rows, g, **kwargs):
        packed_rows.append(("fused", rows.clone()))
        if len(packed_rows) == 2:
            raise PermissionError("Triton cache write failed")
        return real_pack(rows, g)

    def eager(rows, g, **kwargs):
        if len(packed_rows) >= 2:
            assert all(ref() is None for ref in streamed[:4])
            packed_rows.append(("eager", rows.clone()))
        return real_pack(rows, g)

    def scale_and_check(minimum, maximum, weight_scale_2, input_scale=None):
        if input_scale is not None:
            return input_scale, 0
        peak = torch.maximum(minimum.float().abs(), maximum.float().abs())
        return (peak / 2688.0).clamp_min(torch.finfo(torch.float32).tiny), 0

    monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k, *, fused=False: 6 if fused else 4)
    monkeypatch.setattr(nvfp4_matmul, "cast_to_device", copy)
    monkeypatch.setattr(nvfp4_matmul, "_fused_pack_health", nvfp4_matmul.TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks", {})
    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", _cpu_scaled_mm)
    monkeypatch.setattr(nvfp4_matmul, "_pack_activation", eager)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_supported", lambda x: True)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda x: True)
    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        lambda: SimpleNamespace(fused_activation=fused, global_scale_and_check=scale_and_check),
    )
    output = layer(x)
    assert [packer for packer, _ in packed_rows] == ["fused", "fused", "eager", "eager"]
    assert [len(rows) for _, rows in packed_rows] == [6, 1, 4, 3]
    assert torch.equal(torch.cat([rows for _, rows in packed_rows[2:]]), x)
    assert len(streamed) == 8 and all(ref() is None for ref in streamed)
    packed, grid, g = real_pack(x, None)
    expected = _cpu_scaled_mm(
        packed, grid, g, layer.weight, layer.weight_scale, layer.weight_scale_2, layer.bias, x.dtype
    )
    torch.testing.assert_close(output, expected[: len(x)])


def test_fused_scale_check_cache_failure_retries_with_eager_guard(native_reachable, monkeypatch):
    layer, _ = _packed_layer()
    x = torch.randn(3, COLS)
    checks = []

    def scale_and_check(*args):
        checks.append(1)
        raise PermissionError("Triton cache write failed")

    def fused(*args, **kwargs):
        pytest.fail("packing started before the scale check completed")

    monkeypatch.setattr(nvfp4_matmul, "_fused_pack_health", nvfp4_matmul.TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda _: True)
    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        lambda: SimpleNamespace(fused_activation=fused, global_scale_and_check=scale_and_check),
    )
    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", _cpu_scaled_mm)

    output = layer(x)

    packed, grid, g = nvfp4_matmul._pack_activation(x, None)
    expected = _cpu_scaled_mm(
        packed, grid, g, layer.weight, layer.weight_scale, layer.weight_scale_2, layer.bias, x.dtype
    )
    assert checks == [1]
    torch.testing.assert_close(output, expected[: len(x)])


def test_wrong_finite_fused_global_scale_retries_eager_without_retiring_native(native_reachable, monkeypatch):
    layer, _ = _packed_layer()
    x = torch.randn(3, COLS)
    real_pack = nvfp4_matmul._pack_activation
    fused_calls = []

    def scale_and_check(minimum, maximum, weight_scale_2, input_scale=None):
        correct_g = real_pack(x, None)[2]
        return correct_g * 2, 0

    def fused(rows, g, **kwargs):
        fused_calls.append(len(rows))
        return real_pack(rows, g, **kwargs)

    monkeypatch.setattr(nvfp4_matmul, "_fused_pack_health", nvfp4_matmul.TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks", {})
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_supported", lambda _: True)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda _: True)
    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        lambda: SimpleNamespace(fused_activation=fused, global_scale_and_check=scale_and_check),
    )
    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", _cpu_scaled_mm)

    output = layer(x)

    packed, grid, g = real_pack(x, None)
    expected = _cpu_scaled_mm(
        packed, grid, g, layer.weight, layer.weight_scale, layer.weight_scale_2, layer.bias, x.dtype
    )
    assert fused_calls == [len(x)]
    assert nvfp4_matmul._fused_pack_health.is_retired(x.device)
    assert not health.matmul_health.is_retired(x.device)
    torch.testing.assert_close(output, expected[: len(x)])


@pytest.mark.parametrize("rejection", ["execution-mode", "fused-retired"])
def test_fused_scale_check_rechecks_launch_and_health_before_scalar_kernel(native_reachable, monkeypatch, rejection):
    layer, _ = _packed_layer()
    x = torch.randn(3, COLS)
    fallback_inputs = []
    scale_checks = []
    pack_calls = []

    def scale_and_check(*args):
        scale_checks.append(1)
        return torch.tensor(1.0), 0

    def fused(*args, **kwargs):
        pack_calls.append(1)
        return nvfp4_matmul._pack_activation(args[0], args[1])

    monkeypatch.setattr(nvfp4_matmul, "_fused_pack_health", nvfp4_matmul.TritonKernelHealth())
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_supported", lambda _: True)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda _: True)

    def load_kernels():
        if rejection == "fused-retired":
            nvfp4_matmul._fused_pack_health.record_failure(x.device, RuntimeError("retired during prep"))
        return SimpleNamespace(fused_activation=fused, global_scale_and_check=scale_and_check)

    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        load_kernels,
    )
    monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k, *, fused=False: 4 if fused else 0)
    if rejection == "execution-mode":
        monkeypatch.setattr(nvfp4_matmul.caps, "check_launch", lambda _: False)

    output = nvfp4_matmul.nvfp4_native_linear(
        x,
        layer.weight,
        layer.weight_scale,
        layer.weight_scale_2,
        layer.bias,
        fallback=lambda original: fallback_inputs.append(original) or torch.full((len(original), ROWS), 42.0),
    )

    assert fallback_inputs == [x]
    assert torch.equal(output, torch.full_like(output, 42.0))
    assert scale_checks == []
    assert pack_calls == []


def test_lazy_negative_weight_scale_never_reaches_raw_triton_pointer(native_reachable, monkeypatch):
    if not hasattr(torch, "_neg_view"):
        pytest.skip("this torch build does not expose negative views")
    layer, _ = _packed_layer()
    layer.weight_scale_2 = torch._neg_view(torch.tensor(0.25))
    x = torch.randn(3, COLS)
    monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda _: True)
    monkeypatch.setattr(
        nvfp4_matmul,
        "_load_fused_activation_kernels",
        lambda: pytest.fail("raw Triton must not read a lazy negative scale view"),
    )

    with pytest.raises(ValueError, match="weight_scale_2.*positive and finite"):
        layer(x)


@pytest.mark.parametrize(("activation_scale", "weight_scale"), [(None, 1.0), (0.5, 1.0), (1e-20, 1e-20), (1e25, 1e25)])
def test_nonfinite_tail_rejected_before_first_chunk(native_reachable, monkeypatch, activation_scale, weight_scale):
    layer, _ = _layer_with_scales(activation_scale, weight_scale)
    x = torch.ones(5, COLS)
    x[-1, -1] = torch.nan
    monkeypatch.setattr(nvfp4_matmul, "nvfp4_chunk_rows", lambda n, k: 4)
    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", lambda *args: pytest.fail("launched an invalid input"))
    with pytest.raises(ValueError, match="finite"):
        layer(x)
    assert not health.matmul_health.is_retired(x.device)


# ---------------------------------------------------------------------------------------
# Runtime reporting: what ran, what was streamed and what the log said, across layers and forwards.


class TestRuntimeCountsAndLogs:
    """Three layers, three forwards each. Counts come from the existing seams: the kernel double behind
    `_scaled_mm`, the real copy inside `cast_to_device`, the decode, and `matmul_health.fallback_counts()`."""

    LAYERS, FORWARDS = 3, 3
    TINY = 1e-36  # the dynamic activation scale times the weight's global scale underflows in FP32

    @pytest.fixture
    def run(self, native_reachable, monkeypatch, caplog):
        """Run every layer through every forward and report the counts.

        ``resident`` says which layers' packed weights already sit on the input's device. A CPU-only host cannot
        have a weight on another device, so for the others the transfer decision (`device_matches` inside the real
        `cast_to_device`) is made to say "elsewhere", and the real copy is counted. ``tiny`` lists forwards whose
        input makes the scale product unsafe.
        """
        caplog.set_level(logging.INFO)

        def go(
            *,
            failure: str | None = None,
            resident: tuple[bool, ...] = (True, True, True),
            tiny: tuple[int, ...] = (),
        ):
            torch.manual_seed(7)
            layers = [_packed_layer()[0] for _ in range(self.LAYERS)]
            inputs = [torch.randn(3, COLS) * (self.TINY if i in tiny else 1.0) for i in range(self.FORWARDS)]
            decoded = [[_dequantized(layer, x) for x in inputs] for layer in layers]
            offloaded = {layer.weight.data_ptr() for layer, home in zip(layers, resident, strict=True) if not home}
            weights = {layer.weight.data_ptr() for layer in layers}
            counts = {"launches": 0, "weight_copies": 0, "decodes": 0}

            def kernel(*args):
                counts["launches"] += 1
                if failure is not None:
                    raise RuntimeError(failure)
                return _cpu_scaled_mm(*args)

            real_copy = cast_to_device_module.copy_weight_to_device

            def copy(tensor, device, *args, **kwargs):
                counts["weight_copies"] += tensor.data_ptr() in weights
                return real_copy(tensor, device, *args, **kwargs)

            real_cast = nvfp4_matmul.cast_to_device

            def cast(tensor, device, *args, **kwargs):
                if tensor.data_ptr() not in offloaded:
                    return real_cast(tensor, device, *args, **kwargs)
                with monkeypatch.context() as elsewhere:
                    elsewhere.setattr(cast_to_device_module, "device_matches", lambda *_: False)
                    return real_cast(tensor, device, *args, **kwargs)

            real_decode = NVFP4Linear._dequantized_weight

            def decode(self, device, dtype):
                counts["decodes"] += 1
                return real_decode(self, device, dtype)

            monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", kernel)
            monkeypatch.setattr(nvfp4_matmul, "cast_to_device", cast)
            monkeypatch.setattr(cast_to_device_module, "copy_weight_to_device", copy)
            monkeypatch.setattr(NVFP4Linear, "_dequantized_weight", decode)
            outputs = [[layer(x) for x in inputs] for layer in layers]
            records = [r for r in caplog.records if r.name in (health.__name__, nvfp4_matmul.__name__)]
            return SimpleNamespace(
                counts=counts,
                outputs=outputs,
                decoded=decoded,
                info=[r for r in records if r.levelno == logging.INFO],
                warnings=[r for r in records if r.levelno == logging.WARNING],
                fallbacks=health.matmul_health.fallback_counts(),
                device=inputs[0].device,
            )

        return go

    @staticmethod
    def _all_decoded(result) -> bool:
        return all(
            torch.equal(out, ref)
            for outs, refs in zip(result.outputs, result.decoded, strict=True)
            for out, ref in zip(outs, refs, strict=True)
        )

    def test_compute_off_decodes_every_call_and_logs_nothing(self, run):
        nvfp4_matmul.set_nvfp4_compute_enabled(False)

        result = run()

        assert result.counts == {"launches": 0, "weight_copies": 0, "decodes": self.LAYERS * self.FORWARDS}
        assert self._all_decoded(result)
        assert not result.info and not result.warnings
        assert result.fallbacks == {"disabled": self.LAYERS * self.FORWARDS}

    def test_native_on_launches_every_call_copies_only_offloaded_weights_and_logs_one_info(self, run):
        result = run(resident=(True, False, False))

        assert result.counts["launches"] == self.LAYERS * self.FORWARDS
        assert result.counts["decodes"] == 0
        # A resident weight is not copied; an offloaded one is moved once per launch.
        assert result.counts["weight_copies"] == 2 * self.FORWARDS
        assert [r.getMessage() for r in result.info] == [f"Native NVFP4 scaled_mm is active on {result.device}."]
        assert not result.warnings
        assert result.fallbacks == {}

    def test_resident_weights_are_never_copied(self, run):
        result = run()

        assert result.counts["launches"] == self.LAYERS * self.FORWARDS
        assert result.counts["weight_copies"] == 0

    def test_a_retiring_failure_decodes_every_result_and_warns_once(self, run):
        result = run(failure="CUDA error: CUBLAS_STATUS_ARCH_MISMATCH when calling cublasLtMatmul")

        # Only the first call reaches the kernel; the device is retired from then on.
        assert result.counts["launches"] == 1
        assert result.counts["decodes"] == self.LAYERS * self.FORWARDS
        assert self._all_decoded(result)
        assert not result.info
        assert len(result.warnings) == 1
        assert f"disabled on {result.device} until restart" in result.warnings[0].getMessage()
        assert result.fallbacks == {"backend_failure": 1, "retired": self.LAYERS * self.FORWARDS - 1}

    def test_a_recoverable_input_failure_decodes_that_forward_warns_once_and_tries_native_again(self, run):
        result = run(tiny=(1,))

        # The unsafe input never reaches the kernel and is decoded in every layer; the other forwards run native.
        assert result.counts["launches"] == self.LAYERS * (self.FORWARDS - 1)
        assert result.counts["decodes"] == self.LAYERS
        for outs, refs in zip(result.outputs, result.decoded, strict=True):
            assert torch.equal(outs[1], refs[1])
        assert len(result.warnings) == 1
        assert f"nvfp4_compute failed on {result.device}" in result.warnings[0].getMessage()
        assert [r.getMessage() for r in result.info] == [f"Native NVFP4 scaled_mm is active on {result.device}."]
        assert result.fallbacks == {"input_range": self.LAYERS}
