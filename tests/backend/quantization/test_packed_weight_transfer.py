"""Packed buffers left on the CPU by a partial load must not expose private mappings to CUDA."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch.overrides import TorchFunctionMode

from invokeai.backend.quantization import int8_convrot, int8_matmul, nvfp4
from invokeai.backend.util.triton_kernels import TritonKernelHealth
from tests.fixtures.quantized_payloads import nvfp4_signed_tensors, quantize_convrot, quantize_convrot_int4

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux file mapping policy")
_DEVICE = torch.device("cuda:1")


class _DeviceTensor(torch.Tensor):
    @property
    def device(self) -> torch.device:
        return _DEVICE


class _CudaCopies(TorchFunctionMode):
    """Run the forward on CPU and record the source of each emulated host-to-device copy."""

    def __init__(self) -> None:
        super().__init__()
        self.sources: set[torch.UntypedStorage] = set()
        self.casts: set[torch.UntypedStorage] = set()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is torch.Tensor.to and kwargs.get("device", args[1] if len(args) > 1 else None) == _DEVICE:
            src = args[0]
            dtype = kwargs.get("dtype", src.dtype)
            if dtype == src.dtype:
                self.sources.add(src.untyped_storage())
            else:
                self.casts.add(src.untyped_storage())
            return src.to(dtype=dtype, copy=True).as_subclass(_DeviceTensor)
        if func in (torch.empty_like, torch.empty) and kwargs.get("device") == _DEVICE:
            return func(*args, **{**kwargs, "device": "cpu"}).as_subclass(_DeviceTensor)
        if func is torch.Tensor.copy_ and isinstance(args[0], _DeviceTensor) and args[1].device.type == "cpu":
            self.sources.add(args[1].untyped_storage())
        return func(*args, **kwargs)


@pytest.mark.parametrize("scheme", ["int8", "int4", "nvfp4", "int8-kernel", "int8-cast"])
def test_streamed_packed_buffers_do_not_reach_the_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(is_integrated=index == 1))
    # Keep the emulated device out of the shared constant tables.
    monkeypatch.setattr(int8_convrot, "_HADAMARD_CACHE", {})
    monkeypatch.setattr(nvfp4, "_e2m1_pairs_on", nvfp4._e2m1_pairs_on.__wrapped__)
    monkeypatch.setattr(nvfp4, "_e4m3_values_on", nvfp4._e4m3_values_on.__wrapped__)
    rng = torch.Generator().manual_seed(7)
    weight = torch.randn(128, 256, generator=rng)
    bias = torch.randn(128, generator=rng)
    if scheme == "int8-cast":
        bias = bias.half()
    if scheme == "nvfp4":
        payload, dense = nvfp4_signed_tensors("layer", weight > 0)
        layer = nvfp4.NVFP4Linear(**{k.removeprefix("layer."): v for k, v in payload.items()}, bias=bias)
    else:
        quantize = quantize_convrot_int4 if scheme == "int4" else quantize_convrot
        linear = int8_convrot.Int4ConvrotLinear if scheme == "int4" else int8_convrot.Int8ConvrotLinear
        codes, scale, dense = quantize(weight)
        layer = linear(codes, scale, convrot=True, bias=bias)

    path = tmp_path / "layer.safetensors"
    save_file(layer.state_dict(), path)
    layer.load_state_dict(load_file(path), assign=True)
    mapped = {t.untyped_storage(): name for name, t in layer.named_buffers()}
    x = torch.randn(2, 256, generator=rng)
    expected = torch.nn.functional.linear(x, dense, bias.float())
    monkeypatch.setattr(int8_matmul, "_int8_compute_override", scheme == "int8-kernel")
    if scheme == "int8-kernel":
        # A small marker passes first-use validation but distinguishes a kernel result from the fallback.
        expected = expected + 0.01

        def w8a8_rows(rows, weight, scale, bias, out, bucket):
            decoded = int8_convrot.dequantize_convrot_weight(weight, scale, True, rows.dtype)
            out.copy_(torch.nn.functional.linear(rows, decoded, bias) + 0.01)

        monkeypatch.setattr(int8_matmul, "_health", TritonKernelHealth())
        monkeypatch.setattr(int8_matmul, "_available", {_DEVICE: True})
        monkeypatch.setattr(int8_matmul, "_HALF_PRECISION", (torch.float32,))
        monkeypatch.setattr(int8_matmul, "_load_kernels", lambda: SimpleNamespace(w8a8_rows=w8a8_rows))
        monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)

    with _CudaCopies() as copies:
        actual = layer(x.as_subclass(_DeviceTensor))
    torch.testing.assert_close(actual.as_subclass(torch.Tensor), expected)
    if scheme == "int8-cast":
        assert copies.casts == {layer.bias.untyped_storage()}
    assert copies.sources
    assert not {mapped[s] for s in copies.sources if s in mapped}
