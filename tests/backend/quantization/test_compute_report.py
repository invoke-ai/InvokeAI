"""The load-time compute report: setting, device verdict and layer eligibility, never a claim that anything runs.

Native execution itself, and the runtime messages that announce it, are covered with the kernels in
``test_nvfp4_matmul.py`` and ``test_int8_matmul.py``.
"""

import logging

import pytest
import torch

import invokeai.backend.quantization.int8_matmul as int8_matmul
import invokeai.backend.quantization.nvfp4_capability as caps
import invokeai.backend.quantization.nvfp4_health as health
import invokeai.backend.quantization.nvfp4_matmul as nvfp4_matmul
from invokeai.backend.quantization.compute_report import packed_compute_summary, packed_storage_line
from invokeai.backend.quantization.int8_convrot import (
    CONVROT_GROUP_SIZE,
    Int4ConvrotLinear,
    Int8ConvrotLinear,
)
from invokeai.backend.quantization.nvfp4 import NVFP4Linear
from invokeai.backend.util.triton_kernels import TritonKernelHealth
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors, quantize_convrot_int4

CPU = torch.device("cpu")
CUDA0 = torch.device("cuda", 0)
ROWS, COLS = 128, 64


def _nvfp4(*, hinted: bool = False) -> NVFP4Linear:
    tensors, _ = nvfp4_signed_tensors("proj", torch.rand(ROWS, COLS) > 0.5)
    return NVFP4Linear(
        tensors["proj.weight"],
        tensors["proj.weight_scale"],
        tensors["proj.weight_scale_2"],
        full_precision_matmul=hinted,
    )


def _int8(*, convrot: bool = True, hinted: bool = False) -> Int8ConvrotLinear:
    q = torch.randint(-127, 128, (32, CONVROT_GROUP_SIZE), dtype=torch.int8)
    return Int8ConvrotLinear(q, torch.ones(32, 1), convrot=convrot, full_precision_matmul=hinted)


def _model(*layers: torch.nn.Module) -> torch.nn.Module:
    return torch.nn.Sequential(*layers)


@pytest.fixture
def fresh_state(monkeypatch):
    """No cached verdicts, no retired devices, and the compute switches back to their configured value after."""
    monkeypatch.setattr(caps, "_capability", {})
    monkeypatch.setattr(health, "matmul_health", health.NVFP4MatmulHealth())
    monkeypatch.setattr(int8_matmul, "_health", TritonKernelHealth())
    monkeypatch.setattr(int8_matmul, "_available", {})
    yield
    nvfp4_matmul.set_nvfp4_compute_enabled(None)
    int8_matmul.set_int8_compute_enabled(None)


@pytest.fixture
def passes_static_checks(monkeypatch, fresh_state):
    """Both devices pass the static checks, as on a qualified NVIDIA GPU."""
    monkeypatch.setattr(caps, "static_refusal_reason", lambda device: None)
    monkeypatch.setattr(int8_matmul, "static_refusal_reason", lambda device: None)


def test_a_model_without_packed_layers_reports_nothing(fresh_state) -> None:
    nvfp4_matmul.set_nvfp4_compute_enabled(True)
    int8_matmul.set_int8_compute_enabled(True)

    assert packed_compute_summary(_model(torch.nn.Linear(4, 4)), CPU) == []


class TestNvfp4:
    def test_with_compute_off_every_layer_decodes(self, fresh_state) -> None:
        nvfp4_matmul.set_nvfp4_compute_enabled(False)

        assert packed_compute_summary(_model(_nvfp4(), _nvfp4()), CPU) == [
            "nvfp4_compute is off: 2 packed NVFP4 layer(s) decode per forward."
        ]

    def test_a_device_the_build_cannot_use_is_named_with_its_reason(self, fresh_state) -> None:
        nvfp4_matmul.set_nvfp4_compute_enabled(True)

        (sentence,) = packed_compute_summary(_model(_nvfp4(), _nvfp4()), CPU)

        assert sentence.startswith("nvfp4_compute is on, but cpu cannot run native NVFP4 (")
        assert sentence.endswith("): 2 packed NVFP4 layer(s) decode per forward.")
        assert "eligible" not in sentence

    def test_a_non_nvidia_device_past_the_build_gate_is_refused_for_that_reason(self, monkeypatch, fresh_state) -> None:
        monkeypatch.setattr(caps, "_build_gate_reason", lambda: None)
        nvfp4_matmul.set_nvfp4_compute_enabled(True)

        assert packed_compute_summary(_model(_nvfp4()), CPU) == [
            "nvfp4_compute is on, but cpu cannot run native NVFP4 (it runs on NVIDIA GPUs only): "
            "1 packed NVFP4 layer(s) decode per forward."
        ]

    def test_a_qualified_device_makes_unhinted_layers_eligible_without_saying_they_run(
        self, passes_static_checks
    ) -> None:
        nvfp4_matmul.set_nvfp4_compute_enabled(True)

        assert packed_compute_summary(_model(_nvfp4(), _nvfp4()), CUDA0) == [
            "nvfp4_compute is on and cuda:0 passes the static NVFP4 checks: 2 of 2 packed layer(s) are eligible "
            "for native execution with bfloat16 activations once the first-use validation succeeds."
        ]

    def test_mixed_eligibility_counts_each_reason(self, monkeypatch, passes_static_checks) -> None:
        nvfp4_matmul.set_nvfp4_compute_enabled(True)
        hinted = [_nvfp4(hinted=True) for _ in range(2)]
        with monkeypatch.context() as scoped:
            scoped.setattr("invokeai.backend.quantization.nvfp4.nvfp4_chunk_rows", lambda n, k, **kwargs: 0)
            over_workspace = _nvfp4()
        eligible = _nvfp4()
        assert over_workspace.native_ineligibility_reason == "workspace"

        summary = packed_compute_summary(_model(eligible, *hinted, over_workspace), CUDA0)

        assert summary == [
            "nvfp4_compute is on and cuda:0 passes the static NVFP4 checks: 1 of 4 packed layer(s) are eligible "
            "for native execution with bfloat16 activations once the first-use validation succeeds; 3 decode per "
            "forward (2 marked full_precision_matrix_mult, 1 over the validation workspace)."
        ]

    def test_only_hinted_layers_leave_nothing_eligible(self, passes_static_checks) -> None:
        nvfp4_matmul.set_nvfp4_compute_enabled(True)

        assert packed_compute_summary(_model(_nvfp4(hinted=True)), CUDA0) == [
            "nvfp4_compute is on and cuda:0 passes the static NVFP4 checks: none of the 1 packed layer(s) is "
            "eligible for native execution; all decode per forward (1 marked full_precision_matrix_mult)."
        ]

    def test_an_unknown_ineligibility_reason_is_reported_as_it_is_and_never_fails_the_load(
        self, passes_static_checks
    ) -> None:
        nvfp4_matmul.set_nvfp4_compute_enabled(True)
        layer = _nvfp4()
        layer.native_ineligibility_reason = "a_future_reason"

        (sentence,) = packed_compute_summary(_model(layer), CUDA0)

        assert sentence.endswith("all decode per forward (1 a_future_reason).")

    @pytest.mark.parametrize("columns", [16, 32, 48, 96])
    def test_a_width_that_is_not_a_multiple_of_64_cannot_be_installed(self, columns) -> None:
        """So the report needs no width rule: `check_tile_layout` refuses such a layer before it exists."""
        tensors, _ = nvfp4_signed_tensors("proj", torch.rand(ROWS, columns) > 0.5)

        with pytest.raises(ValueError, match="tile layout"):
            NVFP4Linear(tensors["proj.weight"], tensors["proj.weight_scale"], tensors["proj.weight_scale_2"])


class TestInt8:
    def test_with_compute_off_every_layer_decodes_and_the_device_is_not_asked(self, monkeypatch, fresh_state) -> None:
        # Asking imports Triton; an off switch must not pay for that.
        monkeypatch.setattr(int8_matmul, "static_refusal_reason", lambda *_: pytest.fail("asked the device"))
        int8_matmul.set_int8_compute_enabled(False)

        assert packed_compute_summary(_model(_int8(), _int8()), CPU) == [
            "int8_compute is off: 2 packed INT8 layer(s) decode per forward."
        ]

    def test_a_non_nvidia_device_is_refused_for_that_reason(self, fresh_state) -> None:
        int8_matmul.set_int8_compute_enabled(True)

        assert packed_compute_summary(_model(_int8()), CPU) == [
            "int8_compute is on, but cpu cannot run native INT8 (it runs on NVIDIA GPUs only): "
            "1 packed INT8 layer(s) decode per forward."
        ]

    def test_a_qualified_device_counts_hinted_and_unrotated_layers_apart(self, passes_static_checks) -> None:
        int8_matmul.set_int8_compute_enabled(True)
        model = _model(_int8(), _int8(), _int8(hinted=True), _int8(convrot=False))

        assert packed_compute_summary(model, CUDA0) == [
            "int8_compute is on and cuda:0 passes the static INT8 checks: 2 of 4 packed layer(s) are eligible "
            "for native execution with float16 or bfloat16 activations once the first-use validation succeeds; "
            "2 decode per forward (1 marked full_precision_matrix_mult, 1 not rotated in groups of 256)."
        ]

    def test_int4_layers_are_reported_as_decoding_because_there_is_no_native_path(self, fresh_state) -> None:
        int8_matmul.set_int8_compute_enabled(True)
        payload = quantize_convrot_int4(torch.randn(16, CONVROT_GROUP_SIZE))
        model = _model(Int4ConvrotLinear(payload.packed, payload.scale, convrot=True))

        assert packed_compute_summary(model, CPU) == [
            "1 packed INT4 layer(s) decode per forward: INT4 has no native compute path."
        ]


class TestIndexLessDevices:
    """The verdict stores are keyed by `cuda:0`; an accessor handed `cuda` must still find what is stored there."""

    @pytest.fixture
    def one_visible_gpu(self, monkeypatch):
        from invokeai.backend.util.devices import TorchDevice

        monkeypatch.setattr(TorchDevice, "normalize", classmethod(lambda cls, device: torch.device("cuda", 0)))

    def test_a_cached_probe_refusal_recorded_for_cuda_0_is_found(
        self, monkeypatch, fresh_state, one_visible_gpu
    ) -> None:
        monkeypatch.setattr(caps, "_build_gate_reason", lambda: None)
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(caps, "_unavailable_reason", lambda key: None)
        monkeypatch.setattr(caps, "_capability_key_for", lambda device, dtype: ("key", device))
        caps._capability[("key", CUDA0)] = False

        assert "qualification probe already failed" in caps.static_refusal_reason(torch.device("cuda"))

    def test_a_retirement_recorded_for_cuda_0_is_found(self, monkeypatch, fresh_state, one_visible_gpu) -> None:
        monkeypatch.setattr(caps, "_build_gate_reason", lambda: None)
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(caps, "_unavailable_reason", lambda key: None)
        monkeypatch.setattr(health.matmul_health, "is_retired", lambda device: device == CUDA0)

        assert "disabled on this device after a failure" in caps.static_refusal_reason(torch.device("cuda"))

    def test_the_int8_retirement_recorded_for_cuda_0_is_found(self, monkeypatch, fresh_state, one_visible_gpu) -> None:
        monkeypatch.setattr(int8_matmul, "_unavailable_reason", lambda device: None)
        monkeypatch.setattr(int8_matmul._health, "is_retired", lambda device: device == CUDA0)

        assert "disabled on this device after a failure" in int8_matmul.static_refusal_reason(torch.device("cuda"))

    def test_an_unqualified_build_never_normalizes_and_so_never_touches_cuda(self, monkeypatch, fresh_state) -> None:
        from invokeai.backend.util.devices import TorchDevice

        monkeypatch.setattr(caps, "_build_gate_reason", lambda: "unqualified build")
        monkeypatch.setattr(TorchDevice, "normalize", classmethod(lambda cls, device: pytest.fail("initialized CUDA")))

        assert caps.static_refusal_reason(torch.device("cuda")) == "unqualified build"


class TestReportingLaunchesNothing:
    """The report runs once per cold load on any device, so it may read verdicts but never make them."""

    def test_nvfp4_never_probes_caches_or_logs(self, monkeypatch, fresh_state, caplog) -> None:
        caplog.set_level(logging.DEBUG)
        monkeypatch.setattr(caps, "_probe_native_compute", lambda key: pytest.fail("launched the probe"))
        monkeypatch.setattr(caps, "_native_compute_available", lambda key: pytest.fail("decided availability"))
        nvfp4_matmul.set_nvfp4_compute_enabled(True)

        for device in (CPU, CUDA0, torch.device("cuda")):
            caps.static_refusal_reason(device)
            packed_compute_summary(_model(_nvfp4()), device)

        assert caps._capability == {}
        assert not [r for r in caplog.records if r.name in (caps.__name__, health.__name__)]

    def test_a_cached_negative_probe_and_a_retired_device_are_reported(self, monkeypatch, fresh_state) -> None:
        monkeypatch.setattr(caps, "_build_gate_reason", lambda: None)
        monkeypatch.setattr(torch.version, "hip", None, raising=False)
        monkeypatch.setattr(caps, "_unavailable_reason", lambda key: None)
        key = caps._capability_key_for(CUDA0, torch.bfloat16)
        caps._capability[key] = False
        assert "qualification probe already failed" in caps.static_refusal_reason(CUDA0)

        caps._capability.clear()
        monkeypatch.setattr(health.matmul_health, "is_retired", lambda device: True)
        assert "disabled on this device after a failure" in caps.static_refusal_reason(CUDA0)

        monkeypatch.setattr(health.matmul_health, "is_retired", lambda device: False)
        assert caps.static_refusal_reason(CUDA0) is None
        assert caps._capability == {}

    def test_int8_leaves_its_per_device_cache_alone(self, fresh_state, caplog) -> None:
        caplog.set_level(logging.DEBUG)
        int8_matmul.set_int8_compute_enabled(True)

        packed_compute_summary(_model(_int8()), CPU)

        assert int8_matmul._available == {}
        assert not [r for r in caplog.records if r.name == int8_matmul.__name__]


def test_a_storage_line_states_counts_and_reasons_and_no_compute_claim() -> None:
    line = packed_storage_line(
        "Krea-2",
        "int8/int4",
        kept=380,
        marked=400,
        dtype=torch.bfloat16,
        details=("int8_tensorwise checkpoint", "0 int4, 380 int8"),
        converted=12,
        decoded_reason="Dense storage",
    )

    assert line == (
        "Krea-2: kept 380 of 400 marked int8/int4 layer(s) packed (int8_tensorwise checkpoint; 0 int4, 380 int8; "
        "12 converted from dense weights); decoded 20 to bfloat16 (Dense storage)."
    )
    assert packed_storage_line("X", "nvfp4", kept=5, marked=5, dtype=torch.float32, decoded_reason="a reason") == (
        "X: kept 5 of 5 marked nvfp4 layer(s) packed; decoded 0 to float32."
    )
