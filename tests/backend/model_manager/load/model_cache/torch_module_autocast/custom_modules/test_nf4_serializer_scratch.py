"""The NF4 serializer scratch bound must cover what bnb serialization actually allocates.

`bnb.nn.Linear4bit._save_to_state_dict` packs the quant-state metadata into a marker
tensor and clones the nested quant map for every serialized path. The model cache
reserves `NF4_SERIALIZER_SCRATCH_BYTES` per NF4 path as host scratch before that
serialization runs during a partial unload. This measures the real per-path
allocation with real tensor operations and asserts the bound covers it.

The measurement separates host storage (new CPU tensors in the returned state dict),
device transient bytes (CUDA peak allocation delta) and Python-object overhead
(tracemalloc; torch storages are allocated outside the Python allocator, so the
three figures are disjoint).
"""

import tracemalloc

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.cached_model.bnb_state_dict import (
    NF4_SERIALIZER_SCRATCH_BYTES,
)


def _build_model(device: torch.device, compress_statistics: bool) -> torch.nn.Module:
    pytest.importorskip("bitsandbytes")

    from invokeai.backend.quantization.bnb_nf4 import InvokeLinearNF4

    torch.manual_seed(1)
    plain = torch.nn.Linear(64, 16)
    layer = InvokeLinearNF4(
        plain.in_features,
        plain.out_features,
        bias=plain.bias is not None,
        compress_statistics=compress_statistics,
    )
    layer.load_state_dict(plain.state_dict())
    return torch.nn.Sequential(layer).to(device)


def _reachable_data_ptrs(model: torch.nn.Module) -> set[int]:
    ptrs: set[int] = set()
    for param in list(model.parameters()) + list(model.buffers()):
        ptrs.add(param.data_ptr())
        quant_state = getattr(param, "quant_state", None)
        if quant_state is None:
            continue
        for attr in ("absmax", "code", "offset"):
            tensor = getattr(quant_state, attr, None)
            if isinstance(tensor, torch.Tensor):
                ptrs.add(tensor.data_ptr())
        state2 = getattr(quant_state, "state2", None)
        if state2 is not None:
            for attr in ("absmax", "code"):
                tensor = getattr(state2, attr, None)
                if isinstance(tensor, torch.Tensor):
                    ptrs.add(tensor.data_ptr())
    return ptrs


def _measure_one_state_dict(model: torch.nn.Module) -> int:
    """Total bytes one serialization allocates: host storage + device transient + Python objects."""
    if tracemalloc.is_tracing():
        pytest.skip("Measuring the serializer peak requires its own tracemalloc session")

    model.state_dict()  # warm up so lazy initialization is not charged to the measurement
    before = _reachable_data_ptrs(model)
    on_cuda = next(model.parameters()).device.type == "cuda"
    if on_cuda:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()
    try:
        tm_base = tracemalloc.get_traced_memory()[0]
        state_dict = model.state_dict()
        tm_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    host_storage = sum(
        tensor.untyped_storage().nbytes()
        for tensor in state_dict.values()
        if tensor.data_ptr() not in before and tensor.device.type == "cpu"
    )
    device_transient = 0
    if on_cuda:
        torch.cuda.synchronize()
        device_transient = torch.cuda.max_memory_allocated() - base
    del state_dict
    return host_storage + device_transient + (tm_peak - tm_base)


@pytest.mark.parametrize("compress_statistics", [False, True])
def test_serializer_scratch_bound_covers_the_measured_per_path_allocation(compress_statistics: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_model(device, compress_statistics)
    measured = max(_measure_one_state_dict(model) for _ in range(3))
    assert NF4_SERIALIZER_SCRATCH_BYTES >= measured, (
        f"NF4 serializer scratch bound {NF4_SERIALIZER_SCRATCH_BYTES} bytes undercharges the "
        f"measured {measured} bytes allocated per serialized NF4 path "
        f"(compress_statistics={compress_statistics}, device={device})."
    )
