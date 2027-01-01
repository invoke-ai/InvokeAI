"""NVFP4 working memory is reserved before model placement and independently of residency."""

from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.quantization.dequantizing_linear import DequantizingLinear, peak_dequant_transient_bytes
from invokeai.backend.quantization.nvfp4 import NVFP4Linear


def _layer(n: int, k: int, *, hint: bool = False) -> NVFP4Linear:
    return NVFP4Linear(
        torch.empty(n, k // 2, dtype=torch.uint8, device="meta"),
        torch.empty(n, k // 16, dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((), device="meta"),
        bias=torch.empty(n, dtype=torch.bfloat16, device="meta"),
        input_scale=torch.empty((), dtype=torch.float32, device="meta"),
        full_precision_matmul=hint,
    )


@pytest.mark.parametrize(("n", "k"), [(128, 64), (4096, 4096), (128, 65536), (65536, 64)])
@pytest.mark.parametrize("fused", [False, True])
def test_reservation_bounds_one_partition_and_streamed_decode(n: int, k: int, fused: bool):
    from invokeai.backend.quantization.nvfp4_workspace import nvfp4_chunk_rows

    layer = _layer(n, k)
    model = torch.nn.Sequential(layer, layer)
    reserved = peak_dequant_transient_bytes(model, torch.bfloat16)
    streamed = n * k // 2 + n * k // 16 + 8 + n * 2
    assert reserved == streamed + peak_dequant_transient_bytes(model, torch.bfloat16, include_streamed_weights=False)
    rows = nvfp4_chunk_rows(n, k, fused=fused)
    assert rows > 0
    if fused and n == k == 4096:
        assert rows >= 2048 > nvfp4_chunk_rows(n, k)
    padded = (rows + 15) // 16 * 16
    scales = (rows + 127) // 128 * 128 * k // 16
    # At minimum, a gathered activation, both packed buffers, a padded result and the independent check.
    native = 2 * rows * k + padded * k // 2 + scales + 2 * padded * n + 8 * 2**20 + 2 * n
    fallback = max(33 * n * k // 8, n * k * 2 + n * k // 4 + min(n, 128) * k * 6)
    assert reserved >= streamed + max(native, fallback)
    assert reserved <= streamed + max(128 * 2**20, fallback)


def test_insufficient_minimum_scratch_skips_the_unverified_launch():
    from invokeai.backend.quantization.nvfp4_workspace import nvfp4_chunk_rows

    n, k = 128, 2**24
    assert nvfp4_chunk_rows(n, k) == 0
    assert _layer(n, k).native_ineligibility_reason == "workspace"
    # Very wide layers can still fit the ordinary eager workspace when the independent
    # fused-packer comparison cannot fit a single row of its eager reference.
    assert nvfp4_chunk_rows(n, 2**18, fused=True) == 0
    assert nvfp4_chunk_rows(n, 2**18) > 0


def test_static_eligibility_survives_wrapping_and_does_not_reserve_native_for_a_hint():
    model = torch.nn.Sequential(_layer(128, 64), _layer(128, 64, hint=True))
    apply_custom_layers_to_model(model, device_autocasting_enabled=True)
    assert model[0].native_ineligibility_reason is None
    assert model[1].native_ineligibility_reason == "static_hint"
    assert peak_dequant_transient_bytes(model[1], torch.bfloat16) < peak_dequant_transient_bytes(
        model[0], torch.bfloat16
    )
    assert peak_dequant_transient_bytes(model[1], torch.float32) == peak_dequant_transient_bytes(
        model[0], torch.float32
    )


def test_native_never_consults_capability_for_a_noncanonical_stride(monkeypatch: pytest.MonkeyPatch):
    from invokeai.backend.quantization import nvfp4, nvfp4_health

    weight = torch.zeros(32, 128, dtype=torch.uint8).t()
    layer = NVFP4Linear(weight, torch.ones(128, 4, dtype=torch.float8_e4m3fn), torch.tensor(1.0))
    assert layer.native_ineligibility_reason == "static_layout"
    health = nvfp4_health.NVFP4MatmulHealth()
    monkeypatch.setattr(nvfp4_health, "matmul_health", health)
    monkeypatch.setattr(nvfp4, "nvfp4_native_linear", lambda *args, **kwargs: pytest.fail("probed before static check"))

    assert torch.equal(layer(torch.ones(1, 64)), torch.zeros(1, 128))
    assert health.fallback_counts() == {"static_layout": 1}


def test_only_packed_install_starts_a_new_probe_lifetime(monkeypatch: pytest.MonkeyPatch):
    from invokeai.backend.quantization import nvfp4_capability
    from invokeai.backend.quantization.nvfp4 import install_nvfp4_layers, quantize_dense_to_nvfp4

    calls = []
    monkeypatch.setattr(nvfp4_capability, "begin_nvfp4_load", lambda: calls.append(True))
    payload = quantize_dense_to_nvfp4(torch.ones(128, 64), "test")
    payloads = {"0": payload, "1": payload}
    for dense in [True, False]:
        model = torch.nn.Sequential(*(torch.nn.Linear(64, 128, bias=False) for _ in payloads))
        install_nvfp4_layers(model, {}, payloads, torch.float32, dense=dense)
        assert len(calls) == (0 if dense else 1)


@pytest.mark.parametrize(("k", "fused"), [(64, False), (4096, False), (65536, False), (4096, True)])
def test_real_packing_checks_fit_streamed_reservation(monkeypatch: pytest.MonkeyPatch, k: int, fused: bool):
    """Emulate device copies and a zero-weight kernel. Track actual tensor allocations, including the padded tail."""
    from invokeai.backend.quantization import nvfp4_capability, nvfp4_health, nvfp4_matmul
    from invokeai.backend.quantization.block_scale_tiles import block_scale_grid
    from invokeai.backend.quantization.nvfp4_workspace import nvfp4_chunk_rows
    from invokeai.backend.util.triton_kernels import TritonKernelHealth
    from tests.fixtures.device_allocations import PeakDeviceBytes

    n = 128
    model = torch.nn.Sequential(
        NVFP4Linear(
            torch.zeros(n, k // 2, dtype=torch.uint8),
            torch.ones(n, k // 16, dtype=torch.float8_e4m3fn),
            torch.tensor(1.0),
            bias=torch.arange(n, dtype=torch.float32),
            input_scale=torch.tensor(0.25),
        )
    )
    apply_custom_layers_to_model(model, device_autocasting_enabled=True)
    rows = nvfp4_chunk_rows(n, k, fused=fused)
    x = torch.ones(2, rows + 1, k, dtype=torch.bfloat16).transpose(0, 1)
    launches = []

    def fused_kernel(x, g, **kwargs):
        # All ones with g=0.25 encode to E2M1 6 and E4M3FN 0.6875 in every logical block.
        packed = torch.zeros(len(x) + (-len(x) % 16), k // 2, dtype=torch.uint8)
        packed[: len(x)].fill_(0x77)
        grid = torch.zeros(len(x) + (-len(x) % 128), k // 16, dtype=torch.uint8)
        grid[: len(x)].fill_(0x33)
        return packed, block_scale_grid(grid), g

    def scale_and_check(minimum, maximum, weight_scale_2, input_scale=None):
        assert input_scale is not None
        nvfp4_matmul._check_global_scale_pair(input_scale, weight_scale_2)
        return input_scale, 0

    if fused:
        monkeypatch.setattr(nvfp4_matmul, "_fused_pack_health", TritonKernelHealth())
        monkeypatch.setattr(nvfp4_matmul, "_fused_variant_locks", {})
        monkeypatch.setattr(nvfp4_matmul, "_fused_activation_supported", lambda x: True)
        monkeypatch.setattr(nvfp4_matmul, "_fused_activation_qualified", lambda x: True)
        monkeypatch.setattr(
            nvfp4_matmul,
            "_load_fused_activation_kernels",
            lambda: SimpleNamespace(fused_activation=fused_kernel, global_scale_and_check=scale_and_check),
        )

    def launch(packed, grid, g, weight, weight_scale, weight_scale_2, bias, dtype):
        assert bias.dtype == torch.bfloat16
        launches.append(len(packed))
        return bias.expand(len(packed), -1).clone()

    monkeypatch.setattr(DequantizingLinear, "forward", lambda *args: pytest.fail("unexpected BF16 fallback"))
    monkeypatch.setattr(nvfp4_matmul, "_nvfp4_compute_override", True)
    monkeypatch.setattr(nvfp4_capability, "_native_compute_available", lambda key: True)
    monkeypatch.setattr(nvfp4_capability, "check_launch", lambda key: True)
    monkeypatch.setattr(nvfp4_health, "matmul_health", nvfp4_health.NVFP4MatmulHealth())
    monkeypatch.setattr(nvfp4_matmul, "_scaled_mm", launch)
    monkeypatch.setattr(nvfp4_matmul, "cast_to_device", lambda t, device: t.to(device=device, copy=True))
    with PeakDeviceBytes(x.device) as allocations:
        result = model(x)
    assert launches == [((rows + 15) // 16) * 16] * 2 + [16]
    assert torch.equal(result, model[0].bias.expand_as(result))
    assert allocations.live == result.nbytes
    assert result.nbytes < allocations.peak <= result.nbytes + peak_dequant_transient_bytes(model, x.dtype)
