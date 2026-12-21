import math

import torch

from invokeai.backend.util.vae_decode_diagnostics import (
    allocator_state_summary,
    nonfinite_fraction,
    scan_module_for_nonfinite_weights,
)


class _TinyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.register_buffer("scale", torch.ones(4))
        self.register_buffer("counts", torch.zeros(4, dtype=torch.int64))


def test_scan_clean_module_reports_no_nonfinite():
    scan = scan_module_for_nonfinite_weights(_TinyModule(), "cuda")
    assert scan.clean
    assert scan.nonfinite_names == []
    # linear.weight, linear.bias, scale — the int64 buffer is skipped.
    assert scan.tensors_scanned == 3
    assert "finite" in scan.describe()


def test_scan_finds_and_names_nonfinite_tensor():
    module = _TinyModule()
    module.linear.weight.data[0, 0] = math.nan
    module.scale[1] = math.inf
    scan = scan_module_for_nonfinite_weights(module, "cuda")
    assert not scan.clean
    # Both corrupt tensors live on CPU, and the scan ran with a cuda compute-device type.
    assert scan.nonfinite_on_cpu == 2
    assert scan.nonfinite_on_compute == 0
    assert any(n.startswith("linear.weight@") for n in scan.nonfinite_names)
    assert any(n.startswith("scale@") for n in scan.nonfinite_names)
    assert "linear.weight" in scan.describe()


def test_scan_classifies_compute_device_by_type():
    module = _TinyModule()
    module.linear.weight.data[0, 0] = math.nan
    # Treat CPU as the compute device: the corrupt tensor must be counted on-compute.
    scan = scan_module_for_nonfinite_weights(module, "cpu")
    assert scan.nonfinite_on_compute == 1
    assert scan.nonfinite_on_cpu == 0


def test_scan_counts_tied_tensors_once():
    module = _TinyModule()
    module.tied = torch.nn.Parameter(module.linear.weight)  # same tensor under a second name
    scan = scan_module_for_nonfinite_weights(module, "cuda")
    assert scan.tensors_scanned == 3


def test_nonfinite_fraction():
    t = torch.zeros(10)
    assert nonfinite_fraction(t) == 0.0
    t[0] = math.nan
    t[1] = math.inf
    assert abs(nonfinite_fraction(t) - 0.2) < 1e-9
    assert nonfinite_fraction(torch.zeros(0)) == 0.0


def test_allocator_state_summary_cpu_device_mentions_peer_state():
    summary = allocator_state_summary(torch.device("cpu"))
    assert "peer_generation_device_busy=" in summary
