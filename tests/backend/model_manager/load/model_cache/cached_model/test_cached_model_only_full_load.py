import logging
from types import SimpleNamespace
from typing import Callable
from unittest.mock import MagicMock

import gguf
import pytest
import torch
from torch.overrides import TorchFunctionMode

import invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load as full_load_module
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_only_full_load import (
    CachedModelOnlyFullLoad,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from invokeai.backend.quantization.sdnq.utils import SDNQQuantizationType
from invokeai.backend.util import weight_transfer
from tests.backend.model_manager.load.model_cache.cached_model.utils import (
    DummyModule,
    TiedWeightsModule,
    parameterize_keep_ram_copy,
    parameterize_mps_and_cuda,
    real_nf4_layer,
)

pytestmark = pytest.mark.usefixtures("stable_host_headroom")


class NonTorchModel:
    """A model that does not sub-class torch.nn.Module."""

    def __init__(self):
        self.linear = torch.nn.Linear(10, 32)

    def run_inference(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class HookCheckingLinear(torch.nn.Linear):
    """Child hook that requires a sibling key omitted by partial alias state dicts."""

    def __init__(self):
        super().__init__(64, 128, bias=False)
        self.register_buffer("scale", torch.ones(1))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        if prefix + "scale" not in state_dict:
            raise AssertionError("partial alias state dict reached child hook")
        state_dict.pop(prefix + "scale")
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


class TaggedParameter(torch.nn.Parameter):
    marker = "tagged"


@parameterize_keep_ram_copy
def test_full_load_never_hands_mapped_weights_or_buffers_directly_to_cuda(monkeypatch, keep_ram_copy):
    device = torch.device("cuda:1")
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(weight_transfer, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(weight_transfer, "_anonymous_ranges", lambda: [])
    source = torch.frombuffer(bytearray(64), dtype=torch.float32)
    source.copy_(torch.arange(16))
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(source[:8])
    model.register_buffer("scale", source[8:12])
    model.register_buffer("offset", source[12:], persistent=False)
    cached = CachedModelOnlyFullLoad(model, device, source.nbytes, keep_ram_copy)

    class CpuDestination(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.Tensor.to and len(args) > 1 and args[1] == device:
                assert args[0].untyped_storage() is not source.untyped_storage()
                return args[0]
            if func is torch.empty_like and kwargs.get("device") == device:
                return torch.empty_like(args[0], device="cpu")
            return func(*args, **kwargs)

    with CpuDestination():
        cached.full_load_to_vram()
    assert isinstance(model.weight, torch.nn.Parameter) and model.weight.requires_grad
    assert torch.equal(torch.cat([model.weight, model.scale, model.offset]), source)
    assert all(t.untyped_storage() is not source.untyped_storage() for t in [model.weight, model.scale, model.offset])


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_total_bytes(device: str, keep_ram_copy: bool):
    model = DummyModule()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=keep_ram_copy
    )
    assert cached_model.total_bytes() == 100


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_is_in_vram(device: str, keep_ram_copy: bool):
    model = DummyModule()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=keep_ram_copy
    )
    assert not cached_model.is_in_vram()
    assert cached_model.cur_vram_bytes() == 0

    cached_model.full_load_to_vram()
    assert cached_model.is_in_vram()
    assert cached_model.cur_vram_bytes() == 100

    cached_model.full_unload_from_vram()
    assert not cached_model.is_in_vram()
    assert cached_model.cur_vram_bytes() == 0


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_full_load_and_unload(device: str, keep_ram_copy: bool):
    model = DummyModule()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=keep_ram_copy
    )
    assert cached_model.full_load_to_vram() == 100
    assert cached_model.is_in_vram()
    assert all(p.device.type == device for p in cached_model.model.parameters())

    assert cached_model.full_unload_from_vram() == 100
    assert not cached_model.is_in_vram()
    assert all(p.device.type == "cpu" for p in cached_model.model.parameters())


@pytest.mark.parametrize("compress_statistics", [False, True], ids=["single-quant", "nested-quant"])
def test_nf4_shadow_restore_keeps_serialized_quant_state_marker_on_cpu(monkeypatch, compress_statistics: bool):
    layer = real_nf4_layer(compress_statistics)
    model = torch.nn.Sequential(layer)
    marker_key = "0.weight.quant_state.bitsandbytes__nf4"
    cpu_shadow = model.state_dict()
    if not compress_statistics:
        assert cpu_shadow[marker_key].nbytes == 79

    cached_model = CachedModelOnlyFullLoad(
        model=model,
        compute_device=torch.device("meta"),
        total_bytes=layer.weight.nbytes,
        keep_ram_copy=True,
    )
    restored_markers: list[torch.Tensor] = []
    original_load_state_dict = model.load_state_dict

    def track_restore(state_dict, *args, **kwargs):
        restored_markers.append(state_dict[marker_key])
        return original_load_state_dict(state_dict, *args, **kwargs)

    monkeypatch.setattr(model, "load_state_dict", track_restore)

    cached_model.full_load_to_vram()
    assert restored_markers[0].device.type == "cpu"
    assert model[0].weight.device.type == "meta"
    loaded_offset = model[0].weight.quant_state.offset
    if compress_statistics:
        assert loaded_offset is not None and loaded_offset.device.type == "meta" and loaded_offset.nbytes == 4

    cached_model.full_unload_from_vram()
    assert restored_markers[1].device.type == "cpu"
    assert model[0].weight.device.type == "cpu"
    if compress_statistics:
        unloaded_offset = model[0].weight.quant_state.offset
        assert unloaded_offset is not None and unloaded_offset.device.type == "cpu" and unloaded_offset.nbytes == 4
        assert unloaded_offset is not loaded_offset


@parameterize_keep_ram_copy
@pytest.mark.parametrize("shared_module", [True, False], ids=["repeated-module", "distinct-modules"])
def test_shared_nf4_weight_survives_full_transfer(keep_ram_copy: bool, shared_module: bool):
    first = real_nf4_layer(compress_statistics=True)
    second = first if shared_module else type(first)(256, 256, bias=False)
    second.weight = first.weight
    model = torch.nn.Sequential(first, second)
    original_data = first.weight.data
    state = first.weight.quant_state
    total_bytes = sum(
        t.nbytes
        for t in (original_data, state.code, state.absmax, state.offset, state.state2.code, state.state2.absmax)
    )
    # A shadow supports a real move to meta and back. CPU-only move mode keeps data available for the return trip.
    device = torch.device("meta" if keep_ram_copy else "cpu:0")
    cached_model = CachedModelOnlyFullLoad(model, device, total_bytes=total_bytes, keep_ram_copy=keep_ram_copy)

    assert cached_model.full_load_to_vram() == total_bytes
    assert first.weight is second.weight
    assert first.weight.device.type == first.weight.quant_state.absmax.device.type == device.type
    if not keep_ram_copy:
        assert first.weight.data_ptr() != original_data.data_ptr()
    # Each child load hook reconstructs its own four-byte offset before the two weights are retied.
    assert cached_model.host_bytes_needed_for_full_unload() == (8 if keep_ram_copy else 0)
    assert cached_model.full_unload_from_vram() == total_bytes
    assert first.weight is second.weight
    assert first.weight.device == first.weight.quant_state.absmax.device == torch.device("cpu")
    torch.testing.assert_close(first.weight.data, original_data)


@parameterize_keep_ram_copy
def test_nf4_full_unload_preserves_ordinary_ties_without_serialization(keep_ram_copy: bool, monkeypatch):
    model = TiedWeightsModule()
    model.quantized = real_nf4_layer(compress_statistics=False)
    model.register_buffer("tied_buffer", model.embed.weight.detach())
    cached_model = CachedModelOnlyFullLoad(model, torch.device("cpu"), total_bytes=100, keep_ram_copy=keep_ram_copy)
    cached_model.full_load_to_vram()
    assert cached_model.host_bytes_needed_for_full_unload() == 0

    def reject_serialization(*args, **kwargs):
        pytest.fail("serializing NF4 would allocate a quant-state marker after unload admission")

    monkeypatch.setattr(model, "state_dict", reject_serialization)
    monkeypatch.setattr(type(model.quantized.weight.quant_state), "as_dict", reject_serialization)
    assert cached_model.full_unload_from_vram() == 100
    assert model.embed.weight.data_ptr() == model.head.weight.data_ptr() == model.tied_buffer.data_ptr()


@parameterize_keep_ram_copy
def test_a_tie_broken_by_the_move_is_restored(keep_ram_copy: bool):
    """A tied weight is in the state dict under both names, and `nn.Module.to()` copies each module's parameters
    without a memo across the modules that share one: the weight arrives as two tensors, so the model holds memory it
    never reads through the second name and `total_bytes` (which counts it once) under-reports what is resident.

    The split is staged here rather than provoked with a real device, so this runs on any machine: the load has to
    put both names back on one tensor, whether it restores them from the RAM copy or re-points them afterwards.
    """
    model = TiedWeightsModule()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device("cpu"), total_bytes=100, keep_ram_copy=keep_ram_copy
    )
    model.head.weight = torch.nn.Parameter(model.embed.weight.clone())
    assert model.head.weight.data_ptr() != model.embed.weight.data_ptr()

    cached_model.full_load_to_vram()

    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")),
    ],
)
def test_tied_full_load_without_ram_copy_moves_one_source_copy_before_module_to(monkeypatch, device: str):
    """Moving a no-shadow model deduplicates tied tensors in both directions before normal module moves."""
    model = TiedWeightsModule()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=False
    )
    move_calls = []
    original_move_shared = full_load_module.move_shared

    def track_move_shared(tensor, device, moved):
        before = len(moved)
        result = original_move_shared(tensor, device, moved)
        if len(moved) > before:
            move_calls.append(tensor)
        return result

    monkeypatch.setattr(full_load_module, "move_shared", track_move_shared)
    module_to = MagicMock(wraps=model.to)
    monkeypatch.setattr(model, "to", module_to)

    cached_model.full_load_to_vram()
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()
    assert len(move_calls) == 1
    module_to.assert_called_once()

    move_calls.clear()
    cached_model.full_unload_from_vram()
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()
    assert len(move_calls) == 1
    assert module_to.call_count == 2


def test_cb_and_scb_sidecars_move_with_plain_parameter_on_load_and_unload():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), requires_grad=False)
    model.weight.CB = model.weight.detach()
    model.weight.SCB = torch.tensor([0.25, 0.5])
    original_weight = model.weight.detach()
    original_scb = model.weight.SCB
    expected_weight = original_weight.clone()
    expected_scb = original_scb.clone()

    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device("cpu:0"), total_bytes=24, keep_ram_copy=False
    )
    cached_model._offload_device = torch.device("cpu:1")

    cached_model.full_load_to_vram()

    assert model.weight.data_ptr() != original_weight.data_ptr()
    assert model.weight.SCB.data_ptr() != original_scb.data_ptr()
    assert model.weight.CB.data_ptr() == model.weight.data_ptr()
    assert torch.equal(model.weight, expected_weight)
    assert torch.equal(model.weight.SCB, expected_scb)
    loaded_weight = model.weight.detach()
    loaded_scb = model.weight.SCB

    cached_model.full_unload_from_vram()

    assert model.weight.data_ptr() != loaded_weight.data_ptr()
    assert isinstance(model.weight.SCB, torch.Tensor)
    assert model.weight.SCB.data_ptr() != loaded_scb.data_ptr()
    assert model.weight.CB.data_ptr() == model.weight.data_ptr()
    assert torch.equal(model.weight, expected_weight)
    assert torch.equal(model.weight.SCB, expected_scb)


@pytest.mark.parametrize(
    "device",
    [
        "cpu:0",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")),
    ],
)
def test_tied_transfer_does_not_call_child_state_dict_hooks(device: str):
    model = TiedWeightsModule()
    model.head = HookCheckingLinear()
    model.head.weight = model.embed.weight
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=False
    )

    cached_model.full_load_to_vram()
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()
    cached_model.full_unload_from_vram()
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()


@pytest.mark.parametrize(
    "device",
    [
        "cpu:0",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")),
    ],
)
def test_tied_transfer_preserves_parameter_subclass(device: str):
    model = TiedWeightsModule()
    ordinary = model.embed.weight
    tagged = TaggedParameter(ordinary.detach())
    model.head.weight = tagged
    model.register_buffer("shared_buffer", ordinary.data)
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=False
    )

    cached_model.full_load_to_vram()
    assert isinstance(model.embed.weight, torch.nn.Parameter)
    assert isinstance(model.head.weight, TaggedParameter)
    assert model.head.weight.marker == "tagged"
    assert model.embed.weight is not model.head.weight
    assert model.embed.weight.data_ptr() == model.head.weight.data_ptr()
    assert model.shared_buffer.data_ptr() == model.embed.weight.data_ptr()
    cached_model.full_unload_from_vram()
    assert isinstance(model.embed.weight, torch.nn.Parameter)
    assert isinstance(model.head.weight, TaggedParameter)
    assert model.head.weight.marker == "tagged"
    assert model.embed.weight is not model.head.weight
    assert model.embed.weight.data_ptr() == model.head.weight.data_ptr()
    assert model.shared_buffer.data_ptr() == model.embed.weight.data_ptr()


@pytest.mark.parametrize(
    "device",
    [
        "cpu:0",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")),
    ],
)
@pytest.mark.parametrize("keep_ram_copy", [False, True])
def test_tied_invoke_int8_parameter_uses_specialized_conversion(keep_ram_copy: bool, device: str):
    """The specialized tie must reach BnB conversion and survive dtype restoration."""
    pytest.importorskip("bitsandbytes")
    from invokeai.backend.quantization.bnb_llm_int8 import InvokeInt8Params, InvokeLinear8bitLt

    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(128, 64)
    model.linear = InvokeLinear8bitLt(input_features=64, output_features=128, has_fp16_weights=False)
    model.linear.weight = InvokeInt8Params(
        data=model.embed.weight.data,
        requires_grad=False,
        has_fp16_weights=False,
        CB=None,
        SCB=None,
    )
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=keep_ram_copy
    )

    inputs = torch.randn(2, 64, device=device)
    expected = None
    for _ in range(2):
        cached_model.full_load_to_vram()
        assert model.linear.weight.CB is not None
        assert model.linear.weight.SCB is not None
        cached_model.restore_counted_dtypes()
        assert model.linear.weight.dtype == torch.int8
        output = model.linear(inputs)
        assert output.shape == (2, 128)
        if expected is not None:
            torch.testing.assert_close(output, expected)
        expected = output
        cached_model.full_unload_from_vram()


@pytest.mark.parametrize(
    "device",
    [
        "cpu:0",
        pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")),
    ],
)
def test_prequantized_int8_sidecars_move_with_weight_without_ram_copy(device: str):
    """A no-shadow full transfer must move pre-quantized CB and SCB with the parameter and preserve inference."""
    pytest.importorskip("bitsandbytes")
    from invokeai.backend.quantization.bnb_llm_int8 import InvokeLinear8bitLt

    torch.manual_seed(0)
    source = torch.nn.Linear(64, 32)
    layer = InvokeLinear8bitLt(input_features=64, output_features=32, has_fp16_weights=False)
    layer.load_state_dict(source.state_dict())
    layer.to(device)
    inputs = torch.randn(2, 64, device=device)
    expected = layer(inputs)

    # Start from a pre-quantized CPU layer, as the model loader does.
    cpu_state_dict = {key: value.to("cpu") for key, value in layer.state_dict().items()}
    layer.load_state_dict(cpu_state_dict)

    cached_model = CachedModelOnlyFullLoad(layer, torch.device(device), total_bytes=100, keep_ram_copy=False)
    cached_model.full_load_to_vram()
    assert layer.weight.device.type == torch.device(device).type
    assert layer.weight.CB is not None and layer.weight.CB.device.type == torch.device(device).type
    assert layer.weight.CB.data_ptr() == layer.weight.data.data_ptr()
    assert layer.weight.SCB is not None and layer.weight.SCB.device.type == torch.device(device).type
    assert torch.allclose(layer(inputs), expected, atol=1e-5)

    cached_model.full_unload_from_vram()
    assert layer.weight.device.type == "cpu"
    assert layer.weight.CB is not None and layer.weight.CB.device.type == "cpu"
    assert layer.weight.CB.data_ptr() == layer.weight.data.data_ptr()
    assert layer.weight.SCB is not None and layer.weight.SCB.device.type == "cpu"

    cached_model.full_load_to_vram()
    assert layer.weight.CB is not None and layer.weight.CB.device.type == torch.device(device).type
    assert layer.weight.CB.data_ptr() == layer.weight.data.data_ptr()
    assert layer.weight.SCB is not None and layer.weight.SCB.device.type == torch.device(device).type
    assert torch.allclose(layer(inputs), expected, atol=1e-5)


@pytest.mark.parametrize("keep_ram_copy", [False, True])
def test_last_unlock_preserves_tied_invoke_int8_state_for_reload(keep_ram_copy: bool):
    """The unlock dtype restore must not replace quantized data under a live CB/SCB pair."""
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA to exercise bitsandbytes conversion")
    from invokeai.backend.quantization.bnb_llm_int8 import InvokeInt8Params, InvokeLinear8bitLt

    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(128, 64)
    model.linear = InvokeLinear8bitLt(input_features=64, output_features=128, has_fp16_weights=False)
    model.linear.weight = InvokeInt8Params(
        data=model.embed.weight.data,
        requires_grad=False,
        has_fp16_weights=False,
        CB=None,
        SCB=None,
    )
    cache = ModelCache(
        execution_device_working_mem_gb=1.0,
        enable_partial_loading=False,
        keep_ram_copy_of_weights=keep_ram_copy,
        execution_device="cuda",
        storage_device="cpu",
        logger=logging.getLogger(__name__),
        shared_cpu_weights=None,
    )
    try:
        cache.put("model", model)
        record = cache.get("model")
        assert record is not None
        assert cache.lock(record, None)
        inputs = torch.randn(2, 64, device="cuda")
        expected = model.linear(inputs)
        cache.unlock(record)
        assert model.linear.weight.data.dtype == torch.int8
        assert model.linear.weight.CB is not None
        assert model.linear.weight.SCB is not None
        record.cached_model.full_unload_from_vram()
        record.cached_model.full_load_to_vram()
        actual = model.linear(inputs)
        assert torch.allclose(actual, expected, atol=1e-5)
    finally:
        cache.shutdown()


def test_restore_counted_dtypes_skips_untied_specialized_parameter():
    class SpecializedParameter(torch.nn.Parameter):
        def __new__(cls, data):
            return super().__new__(cls, data, requires_grad=False)

        def cuda(self, device=None):
            return self

    model = torch.nn.Module()
    model.untied = SpecializedParameter(torch.randn(8, 8))
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device("cpu"), total_bytes=100, keep_ram_copy=False
    )
    model.untied.data = torch.ones_like(model.untied, dtype=torch.int8)
    model.untied.CB = model.untied.data
    model.untied.SCB = torch.ones(8)

    cached_model.restore_counted_dtypes()

    assert model.untied.data.dtype == torch.int8
    assert model.untied.CB is not None
    assert model.untied.SCB is not None


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_a_tied_weight_survives_a_device_round_trip(device: str, keep_ram_copy: bool):
    model = TiedWeightsModule()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=keep_ram_copy
    )

    cached_model.full_load_to_vram()

    assert model.head.weight.device.type == device
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()

    cached_model.full_unload_from_vram()

    assert model.head.weight.device.type == "cpu"
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()


@parameterize_mps_and_cuda
def test_cached_model_get_cpu_state_dict(device: str):
    model = DummyModule()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=True
    )
    assert not cached_model.is_in_vram()

    # The CPU state dict can be accessed and has the expected properties.
    cpu_state_dict = cached_model.get_cpu_state_dict()
    assert cpu_state_dict is not None
    assert len(cpu_state_dict) == len(model.state_dict())
    assert all(p.device.type == "cpu" for p in cpu_state_dict.values())

    # Full load the model into VRAM.
    cached_model.full_load_to_vram()
    assert cached_model.is_in_vram()

    # The CPU state dict is still available, and still on the CPU.
    cpu_state_dict = cached_model.get_cpu_state_dict()
    assert cpu_state_dict is not None
    assert len(cpu_state_dict) == len(model.state_dict())
    assert all(p.device.type == "cpu" for p in cpu_state_dict.values())


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_full_load_and_inference(device: str, keep_ram_copy: bool):
    model = DummyModule()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=keep_ram_copy
    )
    assert not cached_model.is_in_vram()

    # Run inference on the CPU.
    x = torch.randn(1, 10)
    output1 = model(x)
    assert output1.device.type == "cpu"

    # Full load the model into VRAM.
    cached_model.full_load_to_vram()
    assert cached_model.is_in_vram()

    # Run inference on the GPU.
    output2 = model(x.to(device))
    assert output2.device.type == device

    # The outputs should be the same for both runs.
    assert torch.allclose(output1, output2.to("cpu"))


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_non_torch_model(device: str, keep_ram_copy: bool):
    model = NonTorchModel()
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=keep_ram_copy
    )
    assert not cached_model.is_in_vram()

    # The model does not have a CPU state dict.
    assert cached_model.get_cpu_state_dict() is None

    # Attempting to load the model into VRAM should have no effect.
    cached_model.full_load_to_vram()
    assert not cached_model.is_in_vram()
    assert cached_model.cur_vram_bytes() == 0

    # Attempting to unload the model from VRAM should have no effect.
    cached_model.full_unload_from_vram()
    assert not cached_model.is_in_vram()
    assert cached_model.cur_vram_bytes() == 0

    # Running inference on the CPU should work.
    output1 = model.run_inference(torch.randn(1, 10))
    assert output1.device.type == "cpu"


def _gguf_q8_0_weight(weight: torch.Tensor) -> torch.nn.Parameter:
    raw = gguf.quantize(weight.numpy(), gguf.GGMLQuantizationType.Q8_0)
    return torch.nn.Parameter(
        GGMLTensor(torch.from_numpy(raw), gguf.GGMLQuantizationType.Q8_0, weight.shape, torch.float32),
        requires_grad=False,
    )


def _sdnq_int8_weight(weight: torch.Tensor) -> torch.nn.Parameter:
    scale = weight.abs().amax(dim=1, keepdim=True) / 127
    data = torch.round(weight / scale).to(torch.int8)
    return torch.nn.Parameter(
        SDNQTensor(data, SDNQQuantizationType.INT8_SYM, weight.shape, torch.float32, scale=scale),
        requires_grad=False,
    )


def _packed_payloads(weight: torch.Tensor) -> list[torch.Tensor]:
    """The tensors a packed weight keeps as Python attributes, beside its wrapper."""
    if isinstance(weight, SDNQTensor):
        return [weight.quantized_data, weight._scale]
    assert isinstance(weight, GGMLTensor)
    return [weight.quantized_data]


def _model_with_packed_weight(
    module_name: str, make_packed_weight: Callable[[torch.Tensor], torch.nn.Parameter]
) -> torch.nn.Module:
    torch.manual_seed(0)
    linear = torch.nn.Linear(64, 64, bias=False)
    linear.weight = make_packed_weight(linear.weight.detach())
    model = torch.nn.Module()
    model.add_module(module_name, linear)
    return model


parameterize_packed_weight = pytest.mark.parametrize(
    "make_packed_weight", [_gguf_q8_0_weight, _sdnq_int8_weight], ids=["gguf", "sdnq"]
)


@parameterize_mps_and_cuda
@parameterize_packed_weight
@parameterize_keep_ram_copy
def test_a_quantized_weight_runs_on_the_device_and_returns_to_the_cpu(
    device: str, make_packed_weight: Callable[[torch.Tensor], torch.nn.Parameter], keep_ram_copy: bool
):
    model = _model_with_packed_weight("proj_in", make_packed_weight)
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device(device), total_bytes=100, keep_ram_copy=keep_ram_copy
    )
    x = torch.randn(2, 64)
    expected = model.proj_in(x)

    cached_model.full_load_to_vram()

    assert {t.device.type for t in _packed_payloads(model.proj_in.weight)} == {device}
    assert torch.allclose(model.proj_in(x.to(device)).cpu(), expected, atol=1e-4)

    cached_model.full_unload_from_vram()

    assert {t.device.type for t in _packed_payloads(model.proj_in.weight)} == {"cpu"}


@parameterize_packed_weight
def test_a_quantized_weight_shared_by_two_layers_moves_as_one_copy(
    make_packed_weight: Callable[[torch.Tensor], torch.nn.Parameter],
):
    """Moving each layer's parameter on its own would give the shared weight two copies on the device, and the re-tie
    after the move cannot rejoin them: a packed weight has no storage of its own to recognize the alias by. The meta
    device takes the same replace-the-parameter path the load uses on every device, so this runs without a GPU.
    """
    model = _model_with_packed_weight("proj_in", make_packed_weight)
    model.add_module("proj_out", torch.nn.Linear(64, 64, bias=False))
    model.proj_out.weight = model.proj_in.weight
    cached_model = CachedModelOnlyFullLoad(
        model=model, compute_device=torch.device("meta"), total_bytes=100, keep_ram_copy=False
    )

    cached_model.full_load_to_vram()

    assert model.proj_in.weight.quantized_data.device.type == "meta"
    assert model.proj_out.weight.quantized_data is model.proj_in.weight.quantized_data
