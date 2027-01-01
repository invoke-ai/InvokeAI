"""Opt-in, fresh-process NVFP4 hardware qualification. From the repository root run

CUDA_VISIBLE_DEVICES=0 INVOKEAI_NVFP4_QUALIFY=native uv run --no-sync pytest -m slow -s \
    tests/backend/quantization/test_nvfp4_qualification.py

Select 'native' for an admitted build, 'raw' to stress a new Blackwell build that production
must reject, or 'decoded' for a negative control without any raw launches (e.g. RTX 4090).
For two Blackwell GPUs specify both device IDs and their respective expectations, e.g.
CUDA_VISIBLE_DEVICES=0,1 INVOKEAI_NVFP4_QUALIFY=raw,raw. Both pair orders run after both singles.
No qualification result is persisted or used to change a production gate.
"""

import ctypes
import os
import platform
import statistics
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from packaging.version import Version
from safetensors.torch import load_file

from invokeai.backend.quantization import nvfp4_matmul as mm
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, quantize_dense_to_nvfp4
from invokeai.backend.util.nvml import driver_version
from tests.fixtures.quantized_payloads import nvfp4_tensors, stored_layout


@pytest.mark.slow
def test_isolated_nvfp4_qualification():
    modes = os.environ.get("INVOKEAI_NVFP4_QUALIFY")
    if not modes:
        pytest.skip("Set INVOKEAI_NVFP4_QUALIFY and CUDA_VISIBLE_DEVICES to qualify one or two NVIDIA GPUs")
    visible = os.environ["CUDA_VISIBLE_DEVICES"]
    ids = visible.split(",")
    workers = list(zip(ids, modes.split(","), strict=True))
    assert len(ids) in (1, 2) and len(set(ids)) == len(ids) and all(ids)
    assert all(mode in {"native", "raw", "decoded"} for _, mode in workers)
    if len(ids) == 2:
        assert "decoded" not in modes, "Both GPUs must support native NVFP4 to test simultaneous launches"
        # Exercise first-device initialization with both GPUs visible in either order.
        workers.extend([(visible, "pair"), (",".join(reversed(ids)), "pair")])
    for devices, mode in workers:
        subprocess.run(
            [sys.executable, "-m", "tests.backend.quantization.test_nvfp4_qualification", mode],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": devices},
            check=True,
            timeout=240,
        )


def _same_bf16(a: torch.Tensor, b: torch.Tensor) -> bool:
    # torch.equal alone ignores both dtype and the sign of zero.
    return a.dtype == b.dtype == torch.bfloat16 and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _operands(device: torch.device, factor: float):
    """Exact E2M1 data with unequal adjacent nibbles. CPU FP32 dot products need no TF32 or decoder."""
    n, k = 512, 1024
    rows, blocks = torch.arange(n)[:, None], torch.arange(k // 16)[None, :]
    scales = torch.exp2(((rows + blocks) % 3).float() - 1)
    x = torch.tensor([6.0, -1.0] * 8).repeat(n, k // 16) * scales.repeat_interleave(16, dim=1)
    x[127] = 0
    positive = (torch.arange(n)[:, None] + torch.arange(k)[None, :]) % 3 != 0
    codes = torch.where(positive, 2, 10).byte()
    weight = torch.where(positive, 1.0, -1.0) * scales.repeat_interleave(16, dim=1)
    g = 0.5 if factor == 1.0 else 4.0
    tensors = nvfp4_tensors("w", codes, block_scale=stored_layout(scales), global_scale=factor / g)
    args = (
        *mm._pack_activation((x * g).to(device, torch.bfloat16), torch.tensor(g, device=device)),
        tensors["w.weight"].to(device),
        tensors["w.weight_scale"].view(torch.uint8).to(device),
        tensors["w.weight_scale_2"].to(device),
        None,
        torch.bfloat16,
    )
    return args, ((x @ weight.T) * factor).bfloat16()


@pytest.mark.parametrize("factor", [1.0, 16.0])
def test_stream_reference_matches_both_decoded_operands(factor):
    from invokeai.backend.quantization.nvfp4 import dequantize_nvfp4_weight

    args, expected = _operands(torch.device("cpu"), factor)
    x = dequantize_nvfp4_weight(args[0], args[1].view(torch.float8_e4m3fn), args[2], torch.float32)
    w = dequantize_nvfp4_weight(args[3], args[4].view(torch.float8_e4m3fn), args[5], torch.float32)
    assert _same_bf16((x @ w.T).bfloat16(), expected)
    assert expected[128].any() and not expected[127].any()


def _disable_peer_access(devices):
    driver = ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1")
    contexts = [ctypes.c_void_p(), ctypes.c_void_p()]
    for device in devices:
        with torch.cuda.device(device):
            torch.cuda.synchronize()
            assert driver.cuCtxGetCurrent(ctypes.byref(contexts[device.index])) == 0
            assert contexts[device.index].value
    for device in devices:
        with torch.cuda.device(device):
            other = 1 - device.index
            if torch.cuda.can_device_access_peer(device.index, other):
                # CUDA_ERROR_PEER_ACCESS_NOT_ENABLED is also a successful precondition.
                status = driver.cuCtxDisablePeerAccess(contexts[other])
                assert status in (0, 705), status


def _stress_streams(devices):
    """Only the test process submits raw multiplies on unqualified streams. No packing sync in the loop."""
    assert Version(torch.__version__) >= Version("2.14.0"), "Older builds have a shared scale pointer"
    assert all(torch.cuda.get_device_capability(d) >= (10, 0) for d in devices)
    streams = [torch.cuda.Stream(device=devices[0]), torch.cuda.Stream(device=devices[-1])]
    operands, serial = [], []
    repeats = 32
    for stream, factor in zip(streams, (1.0, 16.0), strict=True):
        with torch.cuda.stream(stream):
            args, expected = _operands(stream.device, factor)
            operands.append(args)
            result = mm._scaled_mm(*args)
            assert result.dtype == torch.bfloat16 and torch.equal(result.cpu(), expected)
            serial.append(result)
            # Warm each stream's allocator before queuing the batch to avoid a synchronizing cudaMalloc.
            scratch = [torch.empty_like(result) for _ in range(repeats)]
            del scratch

    # Start both batches behind the same short GPU delay. Observe each first completion on
    # the opposite device's clock, since CUDA cannot compare timestamps across devices.
    start = torch.cuda.Stream(device=devices[0])
    with torch.cuda.stream(start):
        torch.cuda._sleep(40_000_000)
        gate = start.record_event()
    first = [torch.cuda.Event() for _ in streams]
    other_started = [torch.cuda.Event(enable_timing=True) for _ in streams]
    last = [torch.cuda.Event(enable_timing=True) for _ in streams]
    results = [[], []]
    for i, stream in enumerate(streams):
        stream.wait_event(gate)
        with torch.cuda.stream(stream):
            results[i].append(mm._scaled_mm(*operands[i]))
            first[i].record()
    for i, stream in enumerate(streams):
        observer = torch.cuda.Stream(device=stream.device)
        observer.wait_event(first[1 - i])
        other_started[i].record(observer)
    for repeat in range(1, repeats):
        for i, stream in enumerate(streams):
            with torch.cuda.stream(stream):
                results[i].append(mm._scaled_mm(*operands[i]))
                if repeat == repeats - 1:
                    last[i].record()
    for device in devices:
        torch.cuda.synchronize(device)
    for i in range(2):
        assert other_started[i].elapsed_time(last[i]) > 0, "No measured overlap between stream batches"
        assert all(_same_bf16(output, serial[i]) for output in results[i])
    print(f"Overlapping streams {devices}, products 1 and 16, {repeats} BF16 launches each matched serial and CPU")


def _published_layer():
    sd = load_file(Path(__file__).parent / "data" / "z_image_turbo_nvfp4_slices.safetensors")
    name = "layers.0.attention.out"
    return NVFP4Linear(
        sd[f"{name}.weight"],
        sd[f"{name}.weight_scale"],
        sd[f"{name}.weight_scale_2"],
        bias=torch.linspace(-1, 1, 128).bfloat16(),
        input_scale=torch.tensor(0.002),
    )


def _profile(layer, x, *, native_chunks: int):
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as trace:
        out = layer(x)
    ops = [event.name for event in trace.events()]
    assert ops.count("aten::_scaled_mm_v2") == native_chunks, set(ops)
    if native_chunks == 0:
        assert "aten::linear" in ops
    return out


def _check_residency(device):
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
        apply_custom_layers_to_model,
    )
    from invokeai.backend.patches.layer_patcher import LayerPatcher
    from invokeai.backend.patches.layers.dora_layer import DoRALayer
    from invokeai.backend.patches.layers.lora_layer import LoRALayer
    from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

    model = torch.nn.Sequential(_published_layer())
    layer = model[0]
    rng = torch.Generator().manual_seed(108)
    x = torch.randn((3, 43, 144), generator=rng).to(device, torch.bfloat16)[..., :128]
    original = {name: t.clone() for name, t in layer.named_buffers()}
    operands = []
    launch = mm._scaled_mm

    def capture(*args):
        operands.append([t.cpu() for t in args if torch.is_tensor(t)])
        return launch(*args)

    with patch.object(mm, "_scaled_mm", capture):
        base = _profile(layer.to(device), x, native_chunks=1)
        layer.weight = layer.weight.cpu()
        assert _same_bf16(_profile(layer, x, native_chunks=1), base)
        assert _same_bf16(_profile(layer.cpu(), x, native_chunks=1), base)
        apply_custom_layers_to_model(model, device_autocasting_enabled=True)
        layer = model[0]
        assert _same_bf16(_profile(layer, x, native_chunks=1), base)
        assert _same_bf16(_profile(layer.to(device), x, native_chunks=1), base)
    assert len(operands) == 5
    for call in operands[1:]:
        assert all(torch.equal(a, b) for a, b in zip(operands[0], call, strict=True))

    up = torch.randn((128, 4), generator=rng).to(device, x.dtype)
    down = torch.randn((4, 128), generator=rng).to(device, x.dtype)
    lora = LoRALayer(up=up, down=down, mid=None, alpha=None, bias=None)
    dora = DoRALayer(up=up, down=down, dora_scale=torch.zeros((1, 128), device=device), alpha=None, bias=None)
    # Zero DoRA magnitude gives exactly -W, independently of the direction's normalization.
    for adapter, residual in (
        (lora, torch.nn.functional.linear(torch.nn.functional.linear(x, down), up)),
        (dora, torch.nn.functional.linear(x, -layer._dequantized_weight(device, x.dtype))),
    ):
        expected = base + residual * 0.5
        assert not torch.equal(expected, base)
        with LayerPatcher.apply_smart_model_patches(
            model=model,
            patches=[(ModelPatchRaw(layers={"0": adapter}), 0.5)],
            prefix="",
            dtype=x.dtype,
            force_sidecar_patching=True,
        ):
            patched = _profile(layer.to(device), x, native_chunks=1)
            assert _same_bf16(_profile(layer.cpu(), x, native_chunks=1), patched)
        if adapter is dora:
            assert _same_bf16(patched, expected)
        else:
            # A LoRA's residual is accumulated into the output unrounded, and rounded before it is added in `expected`.
            error = (patched.float() - expected.float()).norm()
            assert error < 0.01 * (residual.float() * 0.5).norm()
    for name, t in layer.named_buffers():
        assert torch.equal(original[name], t)
    for m in (1, 31, 127, 128, 129, 255, 256):
        rows = torch.randn((m, 128), generator=rng).to(device, x.dtype)
        streamed = _profile(layer.cpu(), rows, native_chunks=1)
        assert _same_bf16(_profile(layer.to(device), rows, native_chunks=1), streamed)
    print("Z-Image Turbo calibrated 128x128, native tails and sliced batch, LoRA/DoRA and residency checks passed")


def _measure_layer(sample):
    from invokeai.backend.quantization import nvfp4_validation
    from invokeai.backend.quantization.nvfp4_workspace import nvfp4_chunk_rows

    n, k = 4096, 2048
    device = sample.device
    fused = mm._fused_activation_qualified(sample) is True
    chunk = nvfp4_chunk_rows(n, k, fused=fused)
    assert chunk > 1
    m = chunk + min(129, chunk - 1)
    rng = torch.Generator().manual_seed(27)
    payload = quantize_dense_to_nvfp4(torch.randn(n, k, generator=rng), "qualification")
    layer = NVFP4Linear(payload.weight, payload.weight_scale, payload.weight_scale_2)
    x = torch.randn((m, k), generator=rng).to(device, torch.bfloat16)
    validate = nvfp4_validation.validate_nvfp4_result
    validations = []

    def count(**kwargs):
        validations.append(kwargs["x"].shape[0])
        return validate(**kwargs)

    for residency in ("resident", "streamed"):
        layer.to(device if residency == "resident" else "cpu")
        times, peaks = [], []
        for index in range(6):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            before = torch.cuda.memory_allocated(device)
            with patch.object(nvfp4_validation, "validate_nvfp4_result", count):
                start = time.perf_counter()
                out = layer(x)
                torch.cuda.synchronize(device)
                times.append(1000 * (time.perf_counter() - start))
            peaks.append(torch.cuda.max_memory_allocated(device) - before)
            if index == 0 and residency == "resident":
                baseline = out
            assert validations == [chunk, m - chunk], "Validate the expected full chunk and tail only on first use"
            assert _same_bf16(out, baseline)
            del out
        assert _same_bf16(_profile(layer, x, native_chunks=2), baseline)
        print(
            f"Generated native BF16 M/N/K={m}/{n}/{k} {fused=} {residency} synchronized wall ms "
            f"first={times[0]:.3f} warm median={statistics.median(times[1:]):.3f} "
            f"range={min(times[1:]):.3f}..{max(times[1:]):.3f} incremental CUDA peak bytes "
            f"first={peaks[0]} warm={max(peaks[1:])} validated rows={validations}"
        )


def _worker(mode):
    if not __debug__:
        raise RuntimeError("Qualification needs assertions enabled (PYTHONOPTIMIZE=0)")
    assert torch.version.cuda and torch.version.hip is None and torch.cuda.is_available()
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    assert len(devices) == (2 if mode == "pair" else 1)
    print(
        platform.platform(),
        torch.__version__,
        torch.version.cuda,
        driver_version(),
        {
            dist.name: dist.version
            for dist in metadata.distributions()
            if dist.name in {"torchvision", "triton", "triton-windows"}
        },
        os.environ["CUDA_VISIBLE_DEVICES"],
        [torch.cuda.get_device_properties(d) for d in devices],
        mode,
        flush=True,
    )
    if mode == "pair":
        _disable_peer_access(devices)
    with torch.inference_mode():
        mm.set_nvfp4_compute_enabled(True)
        try:
            for device in devices:
                x = torch.ones((129, 128), device=device, dtype=torch.bfloat16)
                layer = _published_layer()
                # A non-default stream must decode before any probe even on an admitted device.
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    expected = _profile(layer, x, native_chunks=0)
                stream.synchronize()
                if mode != "native":
                    assert _same_bf16(_profile(layer, x, native_chunks=0), expected)
                    print(f"Production decoded without probing on {device}")
                    continue
                start = time.perf_counter()
                assert mm.can_use_nvfp4_matmul(x, 128)
                print(f"Qualification probe wall ms {1000 * (time.perf_counter() - start):.3f}")
                _measure_layer(x)
                _check_residency(device)
                mm.set_nvfp4_compute_enabled(False)
                assert _same_bf16(_profile(layer, x, native_chunks=0), expected)
            if mode != "decoded":
                _stress_streams(devices)
        finally:
            mm.set_nvfp4_compute_enabled(None)


if __name__ == "__main__":
    if sys.argv[1:] not in (["native"], ["raw"], ["decoded"], ["pair"]):
        raise SystemExit("Run this module via pytest as documented above.")
    _worker(sys.argv[1])
