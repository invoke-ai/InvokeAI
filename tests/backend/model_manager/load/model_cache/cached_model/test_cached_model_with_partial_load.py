import itertools
from unittest.mock import MagicMock, patch

import pytest
import torch

from invokeai.backend.model_manager.load.model_cache.cached_model.bnb_state_dict import (
    NF4_SERIALIZED_STATE_SUFFIX,
    NF4_SERIALIZER_SCRATCH_BYTES,
)
from invokeai.backend.model_manager.load.model_cache.cached_model.cached_model_with_partial_load import (
    CachedModelWithPartialLoad,
    HostMemoryAdmissionError,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_module_mixin import (
    CustomModuleMixin,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
    apply_custom_layers_to_model,
)
from invokeai.backend.util.calc_tensor_size import calc_tensor_size
from tests.backend.model_manager.load.model_cache.cached_model.utils import (
    DummyModule,
    TiedRequiredParameterModule,
    TiedWeightsModule,
    parameterize_keep_ram_copy,
    parameterize_mps_and_cuda,
    real_nf4_layer,
)


class _NF4StateDictModule(torch.nn.Module, CustomModuleMixin):
    """CPU-testable stand-in for bitsandbytes' packed weight and serialized quantization sidecars."""

    def __init__(self, regenerate_quant_state_on_cpu: bool = False):
        super().__init__()
        CustomModuleMixin.__init__(self)
        self.regenerate_quant_state_on_cpu = regenerate_quant_state_on_cpu
        self.weight = torch.nn.Parameter(torch.arange(16, dtype=torch.uint8).reshape(4, 4), requires_grad=False)
        self.absmax = torch.ones(4, dtype=torch.uint8)
        self.quant_map = torch.ones(16)
        self.nested_absmax = torch.ones(1)
        self.nested_quant_map = torch.ones(8)
        self.quant_state = torch.ones(12, dtype=torch.uint8)

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        destination[prefix + "weight"] = self.weight if keep_vars else self.weight.detach()
        for suffix, tensor in (
            ("weight.absmax", self.absmax),
            ("weight.quant_map", self.quant_map),
            ("weight.nested_absmax", self.nested_absmax),
            ("weight.nested_quant_map", self.nested_quant_map),
            ("weight.quant_state.bitsandbytes__nf4", self.quant_state),
        ):
            if (
                self.regenerate_quant_state_on_cpu
                and suffix == "weight.quant_state.bitsandbytes__nf4"
                and self.weight.device.type != "cpu"
            ):
                tensor = torch.ones_like(tensor, device="cpu")
            destination[prefix + suffix] = tensor if keep_vars else tensor.detach()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        self.weight = torch.nn.Parameter(state_dict.pop(prefix + "weight"), requires_grad=False)
        self.absmax = state_dict.pop(prefix + "weight.absmax")
        self.quant_map = state_dict.pop(prefix + "weight.quant_map")
        self.nested_absmax = state_dict.pop(prefix + "weight.nested_absmax")
        self.nested_quant_map = state_dict.pop(prefix + "weight.nested_quant_map")
        self.quant_state = state_dict.pop(prefix + "weight.quant_state.bitsandbytes__nf4")

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(input, self.weight.float())


def _nf4_cached_model(
    keep_ram_copy: bool, regenerate_quant_state_on_cpu: bool = False
) -> tuple[_NF4StateDictModule, CachedModelWithPartialLoad]:
    model = torch.nn.Module()
    model.linear = _NF4StateDictModule(regenerate_quant_state_on_cpu)
    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=keep_ram_copy)
    return model.linear, cached_model


def _real_nf4_cached_model(
    keep_ram_copy: bool, compress_statistics: bool
) -> tuple[torch.nn.Module, torch.nn.Module, CachedModelWithPartialLoad, dict[str, torch.Tensor]]:
    layer = real_nf4_layer(compress_statistics)
    model = torch.nn.Module()
    model.linear = layer
    cpu_state_dict = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=keep_ram_copy)
    return model, layer, cached_model, cpu_state_dict


@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["shadow", "no-shadow"])
@pytest.mark.parametrize("compress_statistics", [False, True], ids=["flat", "nested"])
@pytest.mark.parametrize("request_total", [False, True], ids=["zero", "total"])
def test_real_nf4_noop_unload_does_not_serialize_or_need_host_bytes(
    keep_ram_copy: bool,
    compress_statistics: bool,
    request_total: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, layer, cached_model, _ = _real_nf4_cached_model(keep_ram_copy, compress_statistics)

    def unexpected_state_dict(*_args, **_kwargs):
        pytest.fail("a no-op unload must not serialize NF4 metadata")

    monkeypatch.setattr(model, "state_dict", unexpected_state_dict)
    assert (
        cached_model.partial_unload_from_vram(
            cached_model.total_bytes() if request_total else 0,
            host_bytes_available=0,
        )
        == 0
    )
    assert layer.weight.device.type == "cpu"


@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["shadow", "no-shadow"])
@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_real_nf4_flat_marker_admission_precedes_state_dict(
    keep_ram_copy: bool, fits: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, layer, cached_model, cpu_state_dict = _real_nf4_cached_model(keep_ram_copy, compress_statistics=False)
    host_bytes_needed = NF4_SERIALIZER_SCRATCH_BYTES + (0 if keep_ram_copy else cached_model.total_bytes())
    assert cached_model.partial_load_to_vram(cached_model.total_bytes()) == cached_model.total_bytes()

    real_state_dict = model.state_dict
    state_dict_calls = 0

    def tracked_state_dict(*args, **kwargs):
        nonlocal state_dict_calls
        state_dict_calls += 1
        return real_state_dict(*args, **kwargs)

    monkeypatch.setattr(model, "state_dict", tracked_state_dict)
    transfer_calls = 0

    def restore_cpu(_state_dict, _keys_to_convert, target_device):
        nonlocal transfer_calls
        transfer_calls += 1
        assert target_device.type == "cpu"
        model.load_state_dict(cpu_state_dict, assign=True)

    monkeypatch.setattr(cached_model, "_load_state_dict_with_device_conversion", restore_cpu)

    if not fits:
        with pytest.raises(HostMemoryAdmissionError):
            cached_model.partial_unload_from_vram(
                cached_model.total_bytes(), host_bytes_available=host_bytes_needed - 1
            )
        assert state_dict_calls == 0
        assert transfer_calls == 0
        assert layer.weight.device.type == "meta"
        assert cached_model.cur_vram_bytes() == cached_model.total_bytes()
        return

    assert (
        cached_model.partial_unload_from_vram(cached_model.total_bytes(), host_bytes_available=host_bytes_needed)
        == cached_model.total_bytes()
    )
    assert state_dict_calls == 1
    assert transfer_calls == 1
    assert layer.weight.device.type == "cpu"
    assert cached_model.cur_vram_bytes() == 0


@pytest.mark.parametrize("keep_ram_copy", [True, False])
def test_nf4_partial_load_admits_packed_weight_and_sidecars_as_one_group(keep_ram_copy: bool) -> None:
    layer, cached_model = _nf4_cached_model(keep_ram_copy)
    packed_bytes = cached_model._state_dict_bytes["linear.weight"]
    group_bytes = cached_model.total_bytes()

    assert cached_model.partial_load_to_vram(packed_bytes - 1) == 0
    assert all(tensor.device.type == "cpu" for tensor in layer.state_dict().values())
    assert cached_model.cur_vram_bytes() == 0

    assert cached_model.partial_load_to_vram(packed_bytes) == 0
    assert all(tensor.device.type == "cpu" for tensor in layer.state_dict().values())
    assert cached_model.cur_vram_bytes() == 0

    assert cached_model.partial_load_to_vram(group_bytes) == group_bytes
    state_dict = layer.state_dict()
    assert state_dict["weight.quant_state.bitsandbytes__nf4"].device.type == "cpu"
    assert all(
        tensor.device.type == "meta"
        for key, tensor in state_dict.items()
        if not key.endswith(".quant_state.bitsandbytes__nf4")
    )
    assert cached_model.cur_vram_bytes() == group_bytes


@pytest.mark.parametrize("keep_ram_copy", [True, False])
@pytest.mark.parametrize("host_budget", ["below-packed", "packed-only"])
def test_nf4_partial_unload_refuses_packed_weight_without_sidecars(keep_ram_copy: bool, host_budget: str) -> None:
    layer, cached_model = _nf4_cached_model(keep_ram_copy)
    packed_bytes = cached_model._state_dict_bytes["linear.weight"]
    group_bytes = cached_model.total_bytes()
    cached_model.partial_load_to_vram(group_bytes)

    host_bytes_available = packed_bytes - (1 if host_budget == "below-packed" else 0)
    if keep_ram_copy:
        # The retained CPU shadow supplies all packed payloads and sidecars; this fixture has no nested live offset.
        assert cached_model.partial_unload_from_vram(group_bytes, host_bytes_available=host_bytes_available) == (
            group_bytes
        )
        assert all(tensor.device.type == "cpu" for tensor in layer.state_dict().values())
        assert cached_model.cur_vram_bytes() == 0
        return

    with pytest.raises(HostMemoryAdmissionError):
        cached_model.partial_unload_from_vram(group_bytes, host_bytes_available=host_bytes_available)

    state_dict = layer.state_dict()
    assert state_dict["weight.quant_state.bitsandbytes__nf4"].device.type == "cpu"
    assert all(
        tensor.device.type == "meta"
        for key, tensor in state_dict.items()
        if not key.endswith(".quant_state.bitsandbytes__nf4")
    )
    assert cached_model.cur_vram_bytes() == group_bytes


@pytest.mark.parametrize("keep_ram_copy", [True, False])
def test_nf4_partial_unload_admits_exact_group(keep_ram_copy: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    layer, cached_model = _nf4_cached_model(keep_ram_copy)
    cpu_state_dict = {key: tensor.clone() for key, tensor in layer.state_dict().items()}
    group_bytes = cached_model.total_bytes()
    assert cached_model.partial_load_to_vram(group_bytes) == group_bytes

    def restore_cpu_state_dict(*_args) -> None:
        layer.load_state_dict(dict(cpu_state_dict))

    # Meta tensors cannot materialize back to CPU; keep this CPU-CI test focused on unload selection and accounting.
    monkeypatch.setattr(cached_model, "_load_state_dict_with_device_conversion", restore_cpu_state_dict)
    assert cached_model.partial_unload_from_vram(group_bytes, host_bytes_available=group_bytes) == group_bytes
    assert all(tensor.device.type == "cpu" for tensor in layer.state_dict().values())
    assert cached_model.cur_vram_bytes() == 0


def test_nf4_sidecar_on_another_device_costs_host_bytes_without_freeing_local_bytes(monkeypatch: pytest.MonkeyPatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    layer, cached = _nf4_cached_model(keep_ram_copy=False)
    cpu_state_dict = layer.state_dict()
    total = cached.full_load_to_vram()
    with FakeTensorMode():
        layer.absmax = torch.empty(4, dtype=torch.uint8, device="cuda:1")
    assert cached.cur_vram_bytes() == total - 4
    with pytest.raises(HostMemoryAdmissionError):
        cached.partial_unload_from_vram(total, host_bytes_available=total - 1)

    # The synthetic accelerator tensors have no backing storage to copy to the host.
    monkeypatch.setattr(
        cached, "_load_state_dict_with_device_conversion", lambda *_: layer.load_state_dict(cpu_state_dict)
    )
    assert cached.partial_unload_from_vram(total, host_bytes_available=total) == total - 4
    assert cached.cur_vram_bytes() == 0


def test_failed_streamed_nf4_forward_keeps_nested_scales_in_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    model = torch.nn.Sequential(real_nf4_layer(compress_statistics=True))
    apply_custom_layers_to_model(model, device_autocasting_enabled=True)
    quant_state = model[0].weight.quant_state
    move = type(quant_state).to

    def fail_after_scales(state, device):
        move(state, device)
        raise torch.OutOfMemoryError("packed weight")

    monkeypatch.setattr(type(quant_state), "to", fail_after_scales)
    with pytest.raises(torch.OutOfMemoryError, match="packed weight"):
        model(torch.empty(1, 256, device="meta"))
    state = model[0].weight.quant_state
    assert state.absmax.device.type == state.state2.absmax.device.type == state.offset.device.type == "cpu"


def test_nf4_vector_streams_weight_and_scales_across_gpu_indices(monkeypatch: pytest.MonkeyPatch) -> None:
    model = torch.nn.Sequential(real_nf4_layer(compress_statistics=True))
    apply_custom_layers_to_model(model, device_autocasting_enabled=True)
    cached_weight = model[0].weight
    source, target = torch.device("cuda:0"), torch.device("cuda:1")

    class IndexedDevices(torch.overrides.TorchFunctionMode):
        """Expose CPU and meta as two GPUs while letting Params4bit move its own nested state."""

        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func == torch.Tensor.device.__get__:
                return target if args[0].is_meta else source
            if func is torch.Tensor.to:
                device = kwargs.get("device", args[1] if len(args) > 1 else None)
                if isinstance(device, (str, torch.device)):
                    assert torch.device(device) == target
                    return func(args[0], "meta")
            return func(*args, **kwargs)

    def devices(weight, state):
        return {
            t.device for t in (weight, state.absmax, state.code, state.offset, state.state2.absmax, state.state2.code)
        }

    def dequantize(weight, quant_state):
        assert devices(weight, quant_state) == {target}
        return torch.empty(quant_state.shape, device="meta")

    def unsafe_matmul(*_args, **_kwargs):
        pytest.fail("a streamed single vector must bypass bitsandbytes gemv_4bit")

    monkeypatch.setattr("bitsandbytes.functional.dequantize_4bit", dequantize)
    monkeypatch.setattr("bitsandbytes.matmul_4bit", unsafe_matmul)
    with IndexedDevices():
        assert model(torch.empty(1, 256, device="meta")).device == target
        assert model[0].weight is cached_weight
        assert devices(cached_weight, cached_weight.quant_state) == {source}


def test_nf4_residency_recount_does_not_serialize_state_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    model, _, cached_model, _ = _real_nf4_cached_model(keep_ram_copy=False, compress_statistics=True)
    total_bytes = cached_model.total_bytes()
    assert cached_model.partial_load_to_vram(total_bytes) == total_bytes

    cached_model._cur_vram_bytes = None
    serialized_state_dict = MagicMock(wraps=model.state_dict)
    monkeypatch.setattr(model, "state_dict", serialized_state_dict)

    assert cached_model.cur_vram_bytes() == total_bytes
    serialized_state_dict.assert_not_called()


@pytest.mark.parametrize("keep_ram_copy", [True, False])
def test_nf4_regenerated_cpu_sidecar_does_not_recharge_resident_weight(
    keep_ram_copy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer, cached_model = _nf4_cached_model(keep_ram_copy, regenerate_quant_state_on_cpu=True)
    cpu_state_dict = {key: tensor.clone() for key, tensor in layer.state_dict().items()}
    group_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0
    assert cached_model.partial_load_to_vram(group_bytes) == group_bytes
    resident_bytes = cached_model.cur_vram_bytes()

    # bitsandbytes builds this serialization tensor anew on CPU for each state_dict() call.
    for _ in range(2):
        state_dict = layer.state_dict()
        assert state_dict["weight"].device.type == "meta"
        assert state_dict["weight.quant_state.bitsandbytes__nf4"].device.type == "cpu"
        layer.absmax = torch.ones(4, dtype=torch.uint8)
        assert not cached_model._group_is_on_device(
            cached_model.model.state_dict(), "linear.weight", torch.device("meta")
        )
        layer.absmax = torch.ones(4, dtype=torch.uint8, device="meta")
        assert cached_model.partial_load_to_vram(group_bytes) == 0
        assert cached_model.repair_required_tensors_on_compute_device() == 0
        assert cached_model.cur_vram_bytes() == resident_bytes

    if not keep_ram_copy:
        # Meta tensors cannot materialize back to CPU; exercise public unload selection and accounting only.
        monkeypatch.setattr(
            cached_model,
            "_load_state_dict_with_device_conversion",
            lambda *_args: layer.load_state_dict(dict(cpu_state_dict)),
        )
    assert cached_model.partial_unload_from_vram(group_bytes) == resident_bytes
    assert all(tensor.device.type == "cpu" for tensor in layer.state_dict().values())
    assert cached_model.cur_vram_bytes() == 0


@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["shadow", "no-shadow"])
@pytest.mark.parametrize("load_method", ["full", "partial"])
@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_real_nf4_nested_offset_and_marker_admission(
    keep_ram_copy: bool, load_method: str, fits: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer = real_nf4_layer(compress_statistics=True)
    model = torch.nn.Sequential(layer)
    cpu_state_dict = model.state_dict()
    marker_key = "0.weight.quant_state.bitsandbytes__nf4"
    offset = layer.weight.quant_state.offset
    assert offset is not None and offset.device.type == "cpu" and offset.nbytes == 4
    expected_bytes = sum(tensor.nbytes for key, tensor in cpu_state_dict.items() if key != marker_key) + offset.nbytes
    unload_host_bytes = NF4_SERIALIZER_SCRATCH_BYTES
    if not keep_ram_copy:
        unload_host_bytes += expected_bytes

    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=keep_ram_copy)
    assert cached_model.total_bytes() == expected_bytes
    assert cached_model.required_weight_bytes_to_load() == expected_bytes

    loaded_markers: list[torch.Tensor] = []
    original_load_from_state_dict = layer._load_from_state_dict

    def capture_marker(state_dict, *args, **kwargs):
        marker_tensors = [
            tensor for key, tensor in state_dict.items() if key.endswith("weight.quant_state.bitsandbytes__nf4")
        ]
        assert len(marker_tensors) == 1
        loaded_markers.append(marker_tensors[0])
        return original_load_from_state_dict(state_dict, *args, **kwargs)

    monkeypatch.setattr(layer, "_load_from_state_dict", capture_marker)
    loaded_bytes = (
        cached_model.full_load_to_vram() if load_method == "full" else cached_model.partial_load_to_vram(expected_bytes)
    )
    assert loaded_bytes == expected_bytes
    assert loaded_markers[0].device.type == "cpu"
    assert layer.weight.device.type == "meta"
    assert layer.weight.quant_state.offset is not None
    assert layer.weight.quant_state.offset.device.type == "meta"
    assert layer.weight.quant_state.offset.nbytes == 4
    assert layer.weight.quant_state.state2 is not None
    assert layer.weight.quant_state.state2.code.device.type == "meta"
    loaded_weight = layer.weight
    loaded_offset = layer.weight.quant_state.offset

    # BnB serializes the nested offset with `.item()`, which meta tensors cannot provide. The synthetic state dict
    # keeps the real target residency for admission while the saved CPU state restores the model after exact-fit.
    unload_state_dict = {
        key: tensor if key == marker_key else torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
        for key, tensor in cpu_state_dict.items()
    }
    state_dict_calls = 0

    def tracked_state_dict(*_args, **_kwargs):
        nonlocal state_dict_calls
        state_dict_calls += 1
        return unload_state_dict

    monkeypatch.setattr(model, "state_dict", tracked_state_dict)

    if not fits:
        with pytest.raises(HostMemoryAdmissionError):
            cached_model.partial_unload_from_vram(expected_bytes, host_bytes_available=unload_host_bytes - 1)
        assert state_dict_calls == 0
        assert layer.weight is loaded_weight
        assert layer.weight.quant_state.offset is loaded_offset
        assert layer.weight.quant_state.offset.device.type == "meta"
        assert cached_model.cur_vram_bytes() == expected_bytes
        return

    def restore_cpu(_state_dict, _keys_to_convert, target_device):
        assert target_device.type == "cpu"
        model.load_state_dict(cpu_state_dict, assign=True)

    monkeypatch.setattr(cached_model, "_load_state_dict_with_device_conversion", restore_cpu)
    if fits:
        assert (
            cached_model.partial_unload_from_vram(expected_bytes, host_bytes_available=unload_host_bytes)
            == expected_bytes
        )
        assert state_dict_calls == 1
    delattr(model, "state_dict")
    assert layer.weight.device.type == "cpu"
    assert layer.weight.quant_state.offset is not None
    assert layer.weight.quant_state.offset.device.type == "cpu"
    assert layer.state_dict()["weight.quant_state.bitsandbytes__nf4"].device.type == "cpu"


def test_real_nf4_nested_offset_is_admitted_when_owner_stays_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = real_nf4_layer(compress_statistics=True)
    layer.weight.quant_state.state2.absmax = layer.weight.quant_state.state2.absmax.to("meta")
    layer.weight.quant_state.state2.code = layer.weight.quant_state.state2.code.to("meta")
    model = torch.nn.Module()
    model.linear = layer
    initial_state_dict = model.state_dict()
    nested_absmax_bytes = initial_state_dict["linear.weight.nested_absmax"].nbytes
    nested_map_bytes = initial_state_dict["linear.weight.nested_quant_map"].nbytes
    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=False)

    selected_bytes = nested_absmax_bytes + nested_map_bytes
    host_bytes_needed = NF4_SERIALIZER_SCRATCH_BYTES + selected_bytes
    real_state_dict = model.state_dict
    state_dict_calls = 0

    def tracked_state_dict(*args, **kwargs):
        nonlocal state_dict_calls
        state_dict_calls += 1
        return real_state_dict(*args, **kwargs)

    monkeypatch.setattr(model, "state_dict", tracked_state_dict)
    transfer_calls = 0

    def track_transfer(*_args, **_kwargs):
        nonlocal transfer_calls
        transfer_calls += 1

    monkeypatch.setattr(cached_model, "_load_state_dict_with_device_conversion", track_transfer)

    with pytest.raises(HostMemoryAdmissionError):
        cached_model.partial_unload_from_vram(selected_bytes, host_bytes_available=host_bytes_needed - 1)
    assert state_dict_calls == 0
    assert transfer_calls == 0
    assert layer.weight.device.type == "cpu"
    assert layer.weight.quant_state.offset.device.type == "cpu"
    assert layer.weight.quant_state.state2.code.device.type == "meta"

    assert (
        cached_model.partial_unload_from_vram(selected_bytes, host_bytes_available=host_bytes_needed) == selected_bytes
    )
    assert state_dict_calls == 1
    assert transfer_calls == 1


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
def test_real_nf4_unselected_meta_owner_reconstruction_is_admitted(fits: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    nested_layer = real_nf4_layer(compress_statistics=True)
    model = torch.nn.Module()
    model.dense = torch.nn.Linear(2, 2, bias=False)
    model.nf4 = nested_layer
    initial_state_dict = model.state_dict()
    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=False)
    assert cached_model.partial_load_to_vram(cached_model.total_bytes()) == cached_model.total_bytes()
    cached_model._cur_vram_bytes = cached_model.total_bytes()

    marker_key = "nf4.weight.quant_state.bitsandbytes__nf4"
    dense_bytes = cached_model._state_dict_bytes["dense.weight"]
    host_bytes_needed = NF4_SERIALIZER_SCRATCH_BYTES + dense_bytes
    offload_state_dict = {
        key: tensor if key == marker_key else torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
        for key, tensor in initial_state_dict.items()
    }
    real_state_dict = model.state_dict
    state_dict_calls = 0

    def tracked_state_dict(*args, **kwargs):
        nonlocal state_dict_calls
        state_dict_calls += 1
        return offload_state_dict if state_dict_calls else real_state_dict(*args, **kwargs)

    monkeypatch.setattr(model, "state_dict", tracked_state_dict)
    transfer_calls = 0

    def track_transfer(*_args, **_kwargs):
        nonlocal transfer_calls
        transfer_calls += 1

    monkeypatch.setattr(cached_model, "_load_state_dict_with_device_conversion", track_transfer)
    available = host_bytes_needed if fits else host_bytes_needed - 1

    if fits:
        assert cached_model.partial_unload_from_vram(dense_bytes, host_bytes_available=available) == dense_bytes
        assert state_dict_calls == 1
        assert transfer_calls == 1
    else:
        with pytest.raises(HostMemoryAdmissionError):
            cached_model.partial_unload_from_vram(dense_bytes, host_bytes_available=available)
        assert state_dict_calls == 0
        assert transfer_calls == 0
        assert model.dense.weight.device.type == "meta"
        assert nested_layer.weight.device.type == "meta"


@pytest.mark.parametrize("fits", [True, False], ids=["exact-fit", "one-byte-short"])
@pytest.mark.parametrize("shared_module", [True, False], ids=["repeated-module", "distinct-modules"])
def test_real_nf4_aliased_nested_offsets_reconstruct_per_module(
    fits: bool, shared_module: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    layer_a = real_nf4_layer(compress_statistics=True)
    layer_b = layer_a if shared_module else type(layer_a)(256, 256, bias=False)
    shared_weight = layer_a.weight
    layer_b.weight = shared_weight
    model = torch.nn.Module()
    model.a = layer_a
    model.b = layer_b
    assert model.a.weight is model.b.weight
    assert model.a.weight.quant_state.offset is model.b.weight.quant_state.offset
    initial_state_dict = model.state_dict()
    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=False)
    assert cached_model.cur_vram_bytes() == 0
    moved = cached_model.full_load_to_vram()
    # Read live packed and sidecar storage, not state_dict()'s temporary nested-map clones.
    live_storages = set()
    for layer in (model.a, model.b):
        weight = layer.weight
        state = weight.quant_state
        for tensor in (weight, state.absmax, state.code, state.offset, state.state2.absmax, state.state2.code):
            assert tensor.device.type == "meta"
            live_storages.add(tensor.untyped_storage())
    projected_total_bytes = sum(storage.nbytes() for storage in live_storages)
    assert (model.a.weight.quant_state.offset is model.b.weight.quant_state.offset) is shared_module
    assert (model.a.weight.quant_state.state2.code is model.b.weight.quant_state.state2.code) is shared_module
    assert moved == cached_model.total_bytes() == cached_model.cur_vram_bytes() == projected_total_bytes
    cached_model._cur_vram_bytes = None
    assert cached_model.cur_vram_bytes() == projected_total_bytes

    # Serialization visits both registration paths even when there is only one live slot.
    host_bytes_needed = 2 * NF4_SERIALIZER_SCRATCH_BYTES + projected_total_bytes
    marker_keys = {key for key in initial_state_dict if key.endswith(NF4_SERIALIZED_STATE_SUFFIX)}
    offload_state_dict = {
        key: tensor if key in marker_keys else torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")
        for key, tensor in initial_state_dict.items()
    }
    state_dict_calls = 0

    def tracked_state_dict(*_args, **_kwargs):
        nonlocal state_dict_calls
        state_dict_calls += 1
        return offload_state_dict

    monkeypatch.setattr(model, "state_dict", tracked_state_dict)
    transfer_calls = 0

    def track_transfer(*_args, **_kwargs):
        nonlocal transfer_calls
        transfer_calls += 1

    monkeypatch.setattr(cached_model, "_load_state_dict_with_device_conversion", track_transfer)
    available = host_bytes_needed if fits else host_bytes_needed - 1

    if fits:
        assert cached_model.partial_unload_from_vram(cached_model.total_bytes(), host_bytes_available=available) == (
            cached_model.total_bytes()
        )
        assert state_dict_calls == 1
        assert transfer_calls == 1
        assert cached_model.cur_vram_bytes() == 0
    else:
        with pytest.raises(HostMemoryAdmissionError):
            cached_model.partial_unload_from_vram(cached_model.total_bytes(), host_bytes_available=available)
        assert state_dict_calls == 0
        assert transfer_calls == 0
        assert model.a.weight.device.type == "meta"
        assert model.b.weight.device.type == "meta"
        assert cached_model.cur_vram_bytes() == projected_total_bytes


@pytest.mark.parametrize("keep_ram_copy", [True, False], ids=["shadow", "no-shadow"])
def test_real_nf4_serializer_scratch_is_admitted_before_state_dict(
    keep_ram_copy: bool, monkeypatch: pytest.MonkeyPatch
):
    nf4 = real_nf4_layer(compress_statistics=True)
    model = torch.nn.Module()
    model.nf4 = nf4
    model.dense = torch.nn.Linear(2, 2, bias=False)
    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=keep_ram_copy)

    # Leave the nested NF4 sibling on CPU and select only the dense sibling for unload.
    model.dense.weight = torch.nn.Parameter(torch.empty_like(model.dense.weight, device="meta"))
    initial_state_dict = model.state_dict()
    marker = initial_state_dict["nf4.weight.quant_state.bitsandbytes__nf4"]
    nested_map = initial_state_dict["nf4.weight.nested_quant_map"]
    offset = nf4.weight.quant_state.offset
    assert offset is not None
    serializer_bytes = NF4_SERIALIZER_SCRATCH_BYTES
    assert marker.nbytes + nested_map.nbytes + 2 * offset.nbytes < serializer_bytes
    selected_bytes = model.dense.weight.nbytes
    host_transfer_bytes = selected_bytes if not keep_ram_copy else 0

    real_state_dict = model.state_dict
    state_dict_calls = 0

    def tracked_state_dict(*args, **kwargs):
        nonlocal state_dict_calls
        state_dict_calls += 1
        return real_state_dict(*args, **kwargs)

    monkeypatch.setattr(model, "state_dict", tracked_state_dict)
    monkeypatch.setattr(cached_model, "_load_state_dict_with_device_conversion", MagicMock())

    with pytest.raises(HostMemoryAdmissionError):
        cached_model.partial_unload_from_vram(
            selected_bytes + 1, host_bytes_available=serializer_bytes + host_transfer_bytes - 1
        )
    assert state_dict_calls == 0

    assert (
        cached_model.partial_unload_from_vram(
            selected_bytes + 1, host_bytes_available=serializer_bytes + host_transfer_bytes
        )
        == selected_bytes
    )
    assert state_dict_calls == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and bitsandbytes NF4 kernels")
@pytest.mark.parametrize("keep_ram_copy", [True, False])
def test_nf4_quant_state_sidecars_move_with_weight(keep_ram_copy: bool):
    """A no-shadow partial transfer must keep the NF4 weight and all quantization metadata together."""
    pytest.importorskip("bitsandbytes")

    from invokeai.backend.quantization.bnb_nf4 import InvokeLinearNF4

    torch.manual_seed(0)
    source = torch.nn.Linear(64, 4)
    layer = InvokeLinearNF4(64, 4)
    layer.load_state_dict(source.state_dict())
    layer.to("cuda")
    input = torch.randn(2, 64, device="cuda")
    expected = layer(input)

    # Start from a pre-quantized CPU layer, as the model loader does.
    cpu_state_dict = {key: value.to("cpu") for key, value in layer.state_dict().items()}
    layer.load_state_dict(cpu_state_dict)
    model = torch.nn.Module()
    model.linear = layer

    cached_model = CachedModelWithPartialLoad(model, torch.device("cuda"), keep_ram_copy=keep_ram_copy)
    assert cached_model.cur_vram_bytes() == 0
    assert cached_model.partial_load_to_vram(cached_model.total_bytes()) == cached_model.total_bytes()

    assert model.linear.weight.device.type == "cuda"
    assert model.linear.weight.quant_state is not None
    assert model.linear.weight.quant_state.absmax.device.type == "cuda"
    assert model.linear.weight.quant_state.code.device.type == "cuda"
    assert torch.allclose(model.linear(input), expected, atol=1e-5)

    resident_bytes = cached_model.cur_vram_bytes()
    for _ in range(2):
        state_dict = model.linear.state_dict()
        assert state_dict["weight"].device.type == "cuda"
        assert state_dict["weight.quant_state.bitsandbytes__nf4"].device.type == "cpu"
        assert cached_model.partial_load_to_vram(cached_model.total_bytes()) == 0
        assert cached_model.repair_required_tensors_on_compute_device() == 0
        assert cached_model.cur_vram_bytes() == resident_bytes
        assert torch.allclose(model.linear(input), expected, atol=1e-5)

    assert (
        cached_model.partial_unload_from_vram(
            cached_model.total_bytes(),
            host_bytes_available=NF4_SERIALIZER_SCRATCH_BYTES + (0 if keep_ram_copy else cached_model.total_bytes()),
        )
        == resident_bytes
    )
    assert model.linear.weight.device.type == "cpu"
    assert model.linear.weight.quant_state.absmax.device.type == "cpu"
    assert model.linear.weight.quant_state.code.device.type == "cpu"
    assert cached_model.cur_vram_bytes() == 0

    cached_model.full_load_to_vram()
    assert model.linear.weight.quant_state.absmax.device.type == "cuda"
    assert model.linear.weight.quant_state.code.device.type == "cuda"
    assert torch.allclose(model.linear(input), expected, atol=1e-5)


def test_sidecars_group_under_both_paths_of_shared_child():
    shared = torch.nn.Linear(2, 2, bias=False)
    model = torch.nn.Module()
    model.a = shared
    model.b = shared
    cached_model = CachedModelWithPartialLoad(model, torch.device("cpu"), keep_ram_copy=False)

    state_dict = {
        "a.weight": shared.weight,
        "a.weight.absmax": torch.ones(1),
        "b.weight": shared.weight,
        "b.weight.absmax": torch.ones(1),
    }

    grouped = cached_model._group_state_dict_keys_by_module_prefix(state_dict)

    assert grouped["a"] == ["a.weight", "a.weight.absmax"]
    assert grouped["b"] == ["b.weight", "b.weight.absmax"]


class _ScriptableModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(2, 2)
        self.register_buffer("scale", torch.ones(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) * self.scale


def test_torchscript_module_state_dict_keys_are_grouped_by_module():
    model = torch.jit.script(_ScriptableModule())
    cached_model = CachedModelWithPartialLoad(model, torch.device("cpu"), keep_ram_copy=False)

    grouped = cached_model._group_state_dict_keys_by_module_prefix(model.state_dict())

    assert grouped == {"": ["scale"], "linear": ["linear.weight", "linear.bias"]}


@pytest.fixture
def model():
    # Keep the weights and inference inputs reproducible across test orders.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(0)
        model = DummyModule()
        apply_custom_layers_to_model(model)
        yield model


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_total_bytes(device: str, model: DummyModule, keep_ram_copy: bool):
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    linear1_numel = 10 * 32 + 32
    linear2_numel = 32 * 64 + 64
    buffer1_numel = 64
    # Note that the non-persistent buffer (buffer2) is not included in .total_bytes() calculation.
    assert cached_model.total_bytes() == (linear1_numel + linear2_numel + buffer1_numel) * 4


@parameterize_keep_ram_copy
def test_a_tied_weight_is_counted_once(keep_ram_copy: bool):
    """The state dict lists a tied weight under every name it has, so summing it charges the same memory twice.

    The cache decides what to evict from that total: a Qwen3 4B encoder looked 0.7 GiB larger than it is, an 8B
    encoder 1.2 GiB.
    """
    model = TiedWeightsModule()

    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device("cpu"), keep_ram_copy=keep_ram_copy
    )

    assert cached_model.total_bytes() == calc_tensor_size(model.embed.weight) + calc_tensor_size(
        model.linear.weight
    ) + calc_tensor_size(model.linear.bias)


@parameterize_keep_ram_copy
def test_a_budget_too_small_for_a_tied_group_leaves_all_of_it_behind(keep_ram_copy: bool):
    """The bytes of a tied group are charged to one of its names. Letting the other name — charged 0, so it fits any
    budget — pull the group in would move the memory past the budget the caller computed from free VRAM, and leave
    the charged name behind on the CPU.

    Runs against the meta device so it covers machines without an accelerator; the tensors it moves are real.
    """
    model = TiedWeightsModule()
    apply_custom_layers_to_model(model)
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device("meta"), keep_ram_copy=keep_ram_copy
    )
    # Room for the untied linear, one byte short of the tied matrix.
    budget = calc_tensor_size(model.linear.weight) + calc_tensor_size(model.linear.bias)

    loaded_bytes = cached_model.partial_load_to_vram(budget)

    assert loaded_bytes <= budget
    assert not model.embed.weight.is_meta
    assert not model.head.weight.is_meta
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()


def test_a_tied_group_with_a_required_member_is_kept_on_the_device():
    """`keep_required_weights_in_vram` protects the weights a partially-loaded model cannot run without. Offloading
    such a weight through a tied name that is not itself required would leave the next forward with its tensors on
    two devices."""
    model = TiedRequiredParameterModule()
    apply_custom_layers_to_model(model)
    cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)
    cached_model.full_load_to_vram()

    freed_bytes = cached_model.partial_unload_from_vram(cached_model.total_bytes(), keep_required_weights_in_vram=True)

    assert freed_bytes == 0
    assert model.required.is_meta
    assert model.linear.weight.is_meta


class _VideoVAEModule(torch.nn.Module):
    """A video VAE's two kinds of layers: the cache streams the 2D convolution, and not the 3D one."""

    def __init__(self):
        super().__init__()
        self.conv3d = torch.nn.Conv3d(4, 4, 3, bias=False)
        self.conv2d = torch.nn.Conv2d(4, 4, 3, bias=False)


class _RequiredTieNamedLastModule(torch.nn.Module):
    """The tie's first name, which carries its bytes, belongs to a module the cache streams; the last one does not."""

    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 128, bias=False)
        self.tail = torch.nn.Module()
        self.tail.weight = self.linear.weight


@pytest.mark.parametrize(
    ("module", "required_values"),
    [
        (_VideoVAEModule, 4 * 4 * 3**3),
        (TiedRequiredParameterModule, 64 * 128),
        (_RequiredTieNamedLastModule, 64 * 128),
        (TiedWeightsModule, 0),
    ],
)
def test_the_required_bytes_are_what_a_load_without_a_budget_still_puts_on_the_device(module, required_values):
    model = module()
    apply_custom_layers_to_model(model)
    cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)

    loaded_bytes = cached_model.partial_load_to_vram(0)

    assert cached_model.required_weight_bytes() == loaded_bytes == required_values * 4


def test_only_the_selected_gpu_contributes_residency_and_offload_bytes():
    from torch._subclasses.fake_tensor import FakeTensorMode

    model = torch.nn.Module()
    model.register_buffer("foreign", torch.ones(8))
    model.register_buffer("local", torch.ones(4))
    cached = CachedModelWithPartialLoad(model, torch.device("cuda:1"), keep_ram_copy=True)
    with FakeTensorMode():
        model.foreign = torch.empty(8, device="cuda:0")
        model.local = torch.empty(4, device="cuda:1")

    assert cached.cur_vram_bytes() == 16
    assert cached.required_weight_bytes_to_load() == 32
    assert cached.partial_unload_from_vram(cached.total_bytes()) == 16
    assert cached.cur_vram_bytes() == 0
    assert model.local.device.type == "cpu"
    assert model.foreign.device == torch.device("cuda:0")


@pytest.mark.parametrize("budget,cap,moved,truncated", [(0, None, 0, False), (16, None, 16, False), (48, 16, 16, True)])
def test_partial_load_counts_only_local_weights_after_external_move(budget, cap, moved, truncated):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        model = torch.nn.Sequential(*(torch.nn.Linear(2, 2, bias=False) for _ in range(3)))
        apply_custom_layers_to_model(model)
        cached = CachedModelWithPartialLoad(model, torch.device("cuda:0"))
        model[-1].weight = torch.nn.Parameter(torch.empty(2, 2, device="cuda:0"), requires_grad=False)
        assert cached.cur_vram_bytes() == 16
        model[-1].weight = torch.nn.Parameter(model[-1].weight.to("cuda:1"), requires_grad=False)

        assert cached.partial_load_to_vram_chunk(budget, cap) == (moved, truncated)
        assert model[-1].weight.device == torch.device("cuda:1")
        assert cached.cur_vram_bytes() == moved


@pytest.mark.parametrize("target,freed,remaining", [(0, 0, 24), (1, 16, 8)])
def test_partial_unload_recounts_after_external_move(target: int, freed: int, remaining: int):
    model = torch.nn.Module()
    model.register_buffer("local", torch.ones(4))
    model.register_buffer("moved", torch.ones(8))
    model.register_buffer("tied", torch.ones(2))
    model.register_buffer("alias", model.tied)
    cached = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=True)
    cached.full_load_to_vram()
    assert cached.cur_vram_bytes() == 56

    # The holder moved one weight and split a tie. The other name still occupies device memory.
    model.moved = torch.ones(8)
    model.tied = torch.ones(2)
    assert cached.partial_unload_from_vram(target) == freed
    assert cached.cur_vram_bytes() == remaining
    assert model.alias.is_meta


def test_partial_unload_restores_device_autocasting(model: DummyModule):
    cached = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=True)
    cached.full_load_to_vram()
    assert not model.linear1.is_device_autocasting_enabled()

    assert 0 < cached.partial_unload_from_vram(1, keep_required_weights_in_vram=True) < cached.total_bytes()
    assert model.linear1.is_device_autocasting_enabled()
    assert model.linear2.is_device_autocasting_enabled()


def test_full_unload_restores_both_gpus_and_resets_stale_residency():
    from torch._subclasses.fake_tensor import FakeTensorMode

    model = torch.nn.Module()
    model.register_buffer("local", torch.ones(4))
    model.register_buffer("foreign", torch.ones(8))
    cached = CachedModelWithPartialLoad(model, torch.device("cuda:1"), keep_ram_copy=True)
    with FakeTensorMode():
        model.local = torch.empty(4, device="cuda:1")
        model.foreign = torch.empty(8, device="cuda:1")
        assert cached.cur_vram_bytes() == 48
        model.foreign = torch.empty(8, device="cuda:0")

    assert cached.full_unload_from_vram() == 16
    assert model.local.device.type == model.foreign.device.type == "cpu"
    assert cached.cur_vram_bytes() == 0


@pytest.mark.parametrize(
    "target,first,second,host_bytes,local_bytes",
    [
        (None, "cpu", "cuda:0", 0, 0),
        (None, "cuda:1", "cpu", 0, 16),
        (None, "cuda:0", "cuda:1", 16, 16),
        (None, "cuda:1", "cuda:1", 16, 16),
        (16, "cuda:0", "cuda:1", 16, 16),
    ],
)
def test_unload_restores_a_split_tie_with_at_most_one_host_copy(target, first, second, host_bytes, local_bytes):
    from torch._subclasses.fake_tensor import FakeTensorMode

    model = torch.nn.Module()
    weight = torch.ones(4)
    model.register_buffer("a", weight)
    model.register_buffer("b", weight)
    cached = CachedModelWithPartialLoad(model, torch.device("cuda:1"), keep_ram_copy=False)
    with FakeTensorMode():
        if first != "cpu":
            model.a = torch.empty(4, device=first)
        if second != "cpu":
            model.b = torch.empty(4, device=second)

    assert cached.cur_vram_bytes() == local_bytes
    if host_bytes:
        with pytest.raises(HostMemoryAdmissionError):
            cached.partial_unload_from_vram(target, host_bytes_available=host_bytes - 1)
        assert (model.a.device, model.b.device) == (torch.device(first), torch.device(second))

    assert cached.partial_unload_from_vram(target, host_bytes_available=host_bytes) == local_bytes
    assert cached.cur_vram_bytes() == 0
    assert model.a.device.type == model.b.device.type == "cpu"
    assert model.a.untyped_storage() is model.b.untyped_storage()
    if not host_bytes:
        assert model.a.untyped_storage() is weight.untyped_storage()


def test_partial_unload_checks_selected_host_bytes_before_transfer():
    """Host admission prices the selected tensors, not the full resident partial model."""
    with torch.device("meta"):
        model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)
    cached_model.full_load_to_vram()
    selected_bytes = calc_tensor_size(model[0].weight) + calc_tensor_size(model[0].bias)
    moved = patch.object(cached_model, "_load_state_dict_with_device_conversion", MagicMock())
    with moved as transfer:
        with pytest.raises(HostMemoryAdmissionError) as refusal:
            cached_model.partial_unload_from_vram(selected_bytes, host_bytes_available=selected_bytes - 1)
        assert "Unloading 0.00MB to host memory" in str(refusal.value)
        assert "0.00MB available" in str(refusal.value)
        assert "bytes" not in str(refusal.value)
        transfer.assert_not_called()
        assert (
            cached_model.partial_unload_from_vram(selected_bytes, host_bytes_available=selected_bytes) == selected_bytes
        )
        transfer.assert_called_once()


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_a_tied_weight_stays_one_tensor_across_the_device(device: str, keep_ram_copy: bool):
    """Moving each name separately put a second copy on the compute device and untied the two, so the model spent
    VRAM it never reads through the second name."""
    model = TiedWeightsModule()
    apply_custom_layers_to_model(model)
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    if device == "cuda":
        torch.cuda.empty_cache()
        allocated_before = torch.cuda.memory_allocated()

    loaded_bytes = cached_model.full_load_to_vram()

    assert loaded_bytes == cached_model.total_bytes()
    assert model.head.weight.device.type == device
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()
    if device == "cuda":
        # The device really holds one copy, not two tensors that happen to compare equal. The bound allows the
        # allocator's block rounding but not a second embedding matrix.
        assert torch.cuda.memory_allocated() - allocated_before < cached_model.total_bytes() + calc_tensor_size(
            model.embed.weight
        )

    freed_bytes = cached_model.partial_unload_from_vram(cached_model.total_bytes())

    assert freed_bytes == loaded_bytes
    assert model.head.weight.device.type == "cpu"
    assert model.head.weight.data_ptr() == model.embed.weight.data_ptr()


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_cur_vram_bytes(device: str, model: DummyModule, keep_ram_copy: bool):
    # Model starts in CPU memory.
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    assert cached_model.cur_vram_bytes() == 0

    # Full load the model into VRAM.
    cached_model.full_load_to_vram()
    assert cached_model.cur_vram_bytes() > 0
    assert cached_model.cur_vram_bytes() == cached_model.total_bytes()
    assert all(p.device.type == device for p in model.parameters())
    assert all(p.device.type == device for p in model.buffers())


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_partial_load(device: str, model: DummyModule, keep_ram_copy: bool):
    # Model starts in CPU memory.
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Partially load the model into VRAM.
    target_vram_bytes = int(model_total_bytes * 0.6)
    loaded_bytes = cached_model.partial_load_to_vram(target_vram_bytes)

    # Check that the model is partially loaded into VRAM.
    assert loaded_bytes > 0
    assert loaded_bytes < model_total_bytes
    assert loaded_bytes == cached_model.cur_vram_bytes()
    assert loaded_bytes == sum(
        calc_tensor_size(p)
        for n, p in itertools.chain(model.named_parameters(), model.named_buffers())
        if p.device.type == device and n != "buffer2"
    )

    # Check that the model's modules have device autocasting enabled.
    assert model.linear1.is_device_autocasting_enabled()
    assert model.linear2.is_device_autocasting_enabled()


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_partial_unload(device: str, model: DummyModule, keep_ram_copy: bool):
    # Model starts in CPU memory.
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Full load the model into VRAM.
    cached_model.full_load_to_vram()
    assert cached_model.cur_vram_bytes() == model_total_bytes

    # Partially unload the model from VRAM.
    bytes_to_free = int(model_total_bytes * 0.4)
    freed_bytes = cached_model.partial_unload_from_vram(bytes_to_free)

    # Check that the model is partially unloaded from VRAM.
    assert freed_bytes >= bytes_to_free
    assert freed_bytes < model_total_bytes
    assert freed_bytes == model_total_bytes - cached_model.cur_vram_bytes()
    assert freed_bytes == sum(
        calc_tensor_size(p) for p in itertools.chain(model.parameters(), model.buffers()) if p.device.type == "cpu"
    )

    # Check that the model's modules still have device autocasting enabled.
    assert model.linear1.is_device_autocasting_enabled()
    assert model.linear2.is_device_autocasting_enabled()


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_partial_unload_keep_required_weights_in_vram(
    device: str, model: DummyModule, keep_ram_copy: bool
):
    # Model starts in CPU memory.
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Full load the model into VRAM.
    cached_model.full_load_to_vram()
    assert cached_model.cur_vram_bytes() == model_total_bytes

    # Partially unload the model from VRAM, but request the required weights to be kept in VRAM.
    bytes_to_free = int(model_total_bytes)
    freed_bytes = cached_model.partial_unload_from_vram(bytes_to_free, keep_required_weights_in_vram=True)

    # Check that the model is partially unloaded from VRAM.
    assert freed_bytes < model_total_bytes
    assert freed_bytes == model_total_bytes - cached_model.cur_vram_bytes()
    assert freed_bytes == sum(
        calc_tensor_size(p) for p in itertools.chain(model.parameters(), model.buffers()) if p.device.type == "cpu"
    )
    # The parameters should be offloaded to the CPU, because they are in Linear layers.
    assert all(p.device.type == "cpu" for p in model.parameters())
    # The buffer should still be on the device, because it is in a layer that does not support autocast.
    assert all(p.device.type == device for p in model.buffers())

    # Check that the model's modules still have device autocasting enabled.
    assert model.linear1.is_device_autocasting_enabled()
    assert model.linear2.is_device_autocasting_enabled()


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_full_load_and_unload(device: str, model: DummyModule, keep_ram_copy: bool):
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )

    # Model starts in CPU memory.
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Full load the model into VRAM.
    loaded_bytes = cached_model.full_load_to_vram()
    assert loaded_bytes > 0
    assert loaded_bytes == model_total_bytes
    assert loaded_bytes == cached_model.cur_vram_bytes()
    assert all(p.device.type == device for p in itertools.chain(model.parameters(), model.buffers()))
    assert not model.linear1.is_device_autocasting_enabled()
    assert not model.linear2.is_device_autocasting_enabled()

    # Full unload the model from VRAM.
    unloaded_bytes = cached_model.full_unload_from_vram()

    # Check that the model is fully unloaded from VRAM.
    assert unloaded_bytes > 0
    assert unloaded_bytes == model_total_bytes
    assert cached_model.cur_vram_bytes() == 0
    # Note that the non-persistent buffer (buffer2) is not required to be unloaded from VRAM.
    assert all(
        p.device.type == "cpu"
        for n, p in itertools.chain(model.named_parameters(), model.named_buffers())
        if n != "buffer2"
    )


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_full_load_from_partial(device: str, model: DummyModule, keep_ram_copy: bool):
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )

    # Model starts in CPU memory.
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Partially load the model into VRAM.
    target_vram_bytes = int(model_total_bytes * 0.6)
    loaded_bytes = cached_model.partial_load_to_vram(target_vram_bytes)
    assert loaded_bytes > 0
    assert loaded_bytes < model_total_bytes
    assert loaded_bytes == cached_model.cur_vram_bytes()
    assert model.linear1.is_device_autocasting_enabled()
    assert model.linear2.is_device_autocasting_enabled()

    # Full load the rest of the model into VRAM.
    loaded_bytes_2 = cached_model.full_load_to_vram()
    assert loaded_bytes_2 > 0
    assert loaded_bytes_2 < model_total_bytes
    assert loaded_bytes + loaded_bytes_2 == cached_model.cur_vram_bytes()
    assert loaded_bytes + loaded_bytes_2 == model_total_bytes
    assert all(p.device.type == device for p in itertools.chain(model.parameters(), model.buffers()))
    assert not model.linear1.is_device_autocasting_enabled()
    assert not model.linear2.is_device_autocasting_enabled()


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_full_unload_from_partial(device: str, model: DummyModule, keep_ram_copy: bool):
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )

    # Model starts in CPU memory.
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Partially load the model into VRAM.
    target_vram_bytes = int(model_total_bytes * 0.6)
    loaded_bytes = cached_model.partial_load_to_vram(target_vram_bytes)
    assert loaded_bytes > 0
    assert loaded_bytes < model_total_bytes
    assert loaded_bytes == cached_model.cur_vram_bytes()

    # Full unload the model from VRAM.
    unloaded_bytes = cached_model.full_unload_from_vram()
    assert unloaded_bytes > 0
    assert unloaded_bytes == loaded_bytes
    assert cached_model.cur_vram_bytes() == 0
    # Note that the non-persistent buffer (buffer2) is not required to be unloaded from VRAM.
    assert all(
        p.device.type == "cpu"
        for n, p in itertools.chain(model.named_parameters(), model.named_buffers())
        if n != "buffer2"
    )


@parameterize_mps_and_cuda
def test_cached_model_get_cpu_state_dict(device: str, model: DummyModule):
    cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device(device), keep_ram_copy=True)

    # Model starts in CPU memory.
    assert cached_model.cur_vram_bytes() == 0

    # The CPU state dict can be accessed and has the expected properties.
    cpu_state_dict = cached_model.get_cpu_state_dict()
    assert cpu_state_dict is not None
    assert len(cpu_state_dict) == len(model.state_dict())
    assert all(p.device.type == "cpu" for p in cpu_state_dict.values())

    # Full load the model into VRAM.
    cached_model.full_load_to_vram()
    assert cached_model.cur_vram_bytes() == cached_model.total_bytes()

    # The CPU state dict is still available, and still on the CPU.
    cpu_state_dict = cached_model.get_cpu_state_dict()
    assert cpu_state_dict is not None
    assert len(cpu_state_dict) == len(model.state_dict())
    assert all(p.device.type == "cpu" for p in cpu_state_dict.values())


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_full_load_and_inference(device: str, model: DummyModule, keep_ram_copy: bool):
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    # Model starts in CPU memory.
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Run inference on the CPU.
    x = torch.randn(1, 10)
    output1 = model(x)
    assert output1.device.type == "cpu"

    # Full load the model into VRAM.
    loaded_bytes = cached_model.full_load_to_vram()
    assert loaded_bytes > 0
    assert loaded_bytes == model_total_bytes
    assert loaded_bytes == cached_model.cur_vram_bytes()
    assert all(p.device.type == device for p in itertools.chain(model.parameters(), model.buffers()))

    # Run inference on the GPU.
    output2 = model(x.to(device))
    assert output2.device.type == device

    # The outputs should be the same for both runs.
    assert torch.allclose(output1, output2.to("cpu"))


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_partial_load_and_inference(device: str, model: DummyModule, keep_ram_copy: bool):
    # Model starts in CPU memory.
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # Run inference on the CPU.
    x = torch.randn(1, 10)
    output1 = model(x)
    assert output1.device.type == "cpu"

    # Partially load the model into VRAM.
    target_vram_bytes = int(model_total_bytes * 0.6)
    loaded_bytes = cached_model.partial_load_to_vram(target_vram_bytes)

    # Check that the model is partially loaded into VRAM.
    assert loaded_bytes > 0
    assert loaded_bytes < model_total_bytes
    assert loaded_bytes == cached_model.cur_vram_bytes()
    assert loaded_bytes == sum(
        calc_tensor_size(p)
        for n, p in itertools.chain(model.named_parameters(), model.named_buffers())
        if p.device.type == device and n != "buffer2"
    )
    # Check that the model's modules have device autocasting enabled.
    assert model.linear1.is_device_autocasting_enabled()
    assert model.linear2.is_device_autocasting_enabled()

    # Run inference on the GPU.
    output2 = model(x.to(device))
    assert output2.device.type == device

    # The output should be the same as the output from the CPU.
    assert torch.allclose(output1, output2.to("cpu"))


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_partial_load_chunked_full_residency(device: str, model: DummyModule, keep_ram_copy: bool):
    """Paced passes (max_bytes) must converge to exactly the state one uncapped call reaches."""
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    model_total_bytes = cached_model.total_bytes()
    assert cached_model.cur_vram_bytes() == 0

    # A cap far below the total forces several passes.
    max_bytes = model_total_bytes // 4
    passes = 0
    truncated = True
    while truncated:
        remaining_budget = model_total_bytes - cached_model.cur_vram_bytes()
        _, truncated = cached_model.partial_load_to_vram_chunk(remaining_budget, max_bytes=max_bytes)
        passes += 1
        assert passes < 100, "paced load did not converge"

    assert passes > 1, "cap did not actually split the load into multiple passes"
    assert cached_model.cur_vram_bytes() == model_total_bytes
    assert all(p.device.type == device for p in model.parameters())
    # Fully resident: the settled pass must have disabled device autocasting.
    assert not model.linear1.is_device_autocasting_enabled()
    assert not model.linear2.is_device_autocasting_enabled()

    # Inference still works after the paced load.
    x = torch.randn(1, 10).to(device)
    assert model(x).device.type == device


@parameterize_mps_and_cuda
@parameterize_keep_ram_copy
def test_cached_model_partial_load_chunked_matches_uncapped_budget(
    device: str, model: DummyModule, keep_ram_copy: bool
):
    """With a capacity budget below the total, paced passes settle at the same residency as one
    uncapped call with the same budget, and autocasting stays enabled while truncated."""
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    model_total_bytes = cached_model.total_bytes()
    target_vram_bytes = int(model_total_bytes * 0.6)

    # Reference: an identical (by architecture) model loaded with one uncapped call.
    reference_model = DummyModule()
    apply_custom_layers_to_model(reference_model)
    reference_cached = CachedModelWithPartialLoad(
        model=reference_model, compute_device=torch.device(device), keep_ram_copy=keep_ram_copy
    )
    reference_loaded = reference_cached.partial_load_to_vram(target_vram_bytes)

    passes = 0
    truncated = True
    while truncated:
        remaining_budget = target_vram_bytes - cached_model.cur_vram_bytes()
        _, truncated = cached_model.partial_load_to_vram_chunk(remaining_budget, max_bytes=1024)
        passes += 1
        if truncated:
            # Mid-stream the model must stay runnable: autocasting stays enabled.
            assert model.linear1.is_device_autocasting_enabled()
            assert model.linear2.is_device_autocasting_enabled()
        assert passes < 100, "paced load did not converge"

    assert passes > 1, "cap did not actually split the load into multiple passes"
    assert cached_model.cur_vram_bytes() == reference_loaded
    assert cached_model.cur_vram_bytes() < model_total_bytes
    # Still partially loaded, so autocasting remains enabled after settling too.
    assert model.linear1.is_device_autocasting_enabled()
    assert model.linear2.is_device_autocasting_enabled()


@pytest.mark.parametrize("operation", ["load", "unload"])
def test_partial_transfer_failure_invalidates_vram_accounting(operation: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed transfer must not leave a stale cached VRAM byte count."""
    if operation == "load":
        model = torch.nn.Linear(4, 4)
        cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)
        transfer = cached_model.partial_load_to_vram
    else:
        model = torch.nn.Linear(4, 4, device="meta")
        cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)
        transfer = cached_model.partial_unload_from_vram

    cached_model.cur_vram_bytes()

    def fail_transfer(*args, **kwargs):
        raise RuntimeError("simulated transfer failure")

    monkeypatch.setattr(cached_model, "_load_state_dict_with_device_conversion", fail_transfer)

    with pytest.raises(RuntimeError, match="simulated transfer failure"):
        transfer(cached_model.total_bytes())

    assert cached_model._cur_vram_bytes is None


@pytest.mark.parametrize("operation", ["load", "unload"])
def test_transfer_failure_after_one_module_recounts_actual_residency(operation: str, monkeypatch: pytest.MonkeyPatch):
    """OOM/device errors can interrupt the module-by-module transfer after earlier modules changed devices."""
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    apply_custom_layers_to_model(model)
    first_bytes = sum(param.numel() * param.element_size() for param in model[0].parameters())
    second_bytes = sum(param.numel() * param.element_size() for param in model[1].parameters())
    cached_model = CachedModelWithPartialLoad(
        model=model, compute_device=torch.device("meta"), keep_ram_copy=operation == "unload"
    )
    if operation == "unload":
        # Start from fully loaded state so failure must re-enable custom autocast.
        cached_model.full_load_to_vram()
        assert not model[0].is_device_autocasting_enabled()
        assert not model[1].is_device_autocasting_enabled()
        transfer = cached_model.partial_unload_from_vram
        assert cached_model.cur_vram_bytes() == first_bytes + second_bytes
        expected_devices = ("cpu", "meta")
        expected_bytes = second_bytes
    else:
        transfer = cached_model.partial_load_to_vram
        assert cached_model.cur_vram_bytes() == 0
        expected_devices = ("meta", "cpu")
        expected_bytes = first_bytes

    def fail_second_module(*args, **kwargs):
        raise RuntimeError("second module transfer failed")

    monkeypatch.setattr(model[1], "_load_from_state_dict", fail_second_module)

    with pytest.raises(RuntimeError, match="second module transfer failed"):
        transfer(first_bytes + second_bytes)

    assert tuple(module.weight.device.type for module in model) == expected_devices
    assert cached_model.cur_vram_bytes() == expected_bytes
    assert model[0].is_device_autocasting_enabled()
    assert model[1].is_device_autocasting_enabled()


def test_partial_load_buffer_failure_invalidates_accounting_and_enables_autocast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = DummyModule()
    apply_custom_layers_to_model(model)
    cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)

    def fail_buffer_move(device: torch.device) -> None:
        raise RuntimeError("simulated buffer transfer failure")

    monkeypatch.setattr(cached_model, "_move_non_persistent_buffers_to_device", fail_buffer_move)

    with pytest.raises(RuntimeError, match="simulated buffer transfer failure"):
        cached_model.full_load_to_vram()

    assert cached_model._cur_vram_bytes is None
    assert model.linear1.is_device_autocasting_enabled()
    assert model.linear2.is_device_autocasting_enabled()


def test_partial_load_retry_after_failure_accounts_actual_residency(monkeypatch: pytest.MonkeyPatch) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Linear(4, 2))
    cached_model = CachedModelWithPartialLoad(model=model, compute_device=torch.device("meta"), keep_ram_copy=False)
    original_load = model[1]._load_from_state_dict

    def fail_second_module(*args, **kwargs):
        raise RuntimeError("second module transfer failed")

    monkeypatch.setattr(model[1], "_load_from_state_dict", fail_second_module)
    with pytest.raises(RuntimeError, match="second module transfer failed"):
        cached_model.full_load_to_vram()

    monkeypatch.setattr(model[1], "_load_from_state_dict", original_load)
    cached_model.full_load_to_vram()

    assert cached_model.cur_vram_bytes() == cached_model.total_bytes()


def test_partial_load_budgets_shared_non_persistent_buffers_before_optional_weights():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    apply_custom_layers_to_model(model)
    scale = torch.ones(16)
    model.register_buffer("scale", scale, persistent=False)
    model[0].register_buffer("scale", scale, persistent=False)
    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"))

    moved, _ = cached_model.partial_load_to_vram_chunk(scale.nbytes, None)
    assert moved == 0
    assert model[0].weight.device.type == "cpu"
    assert model.scale.is_meta and model.scale is model[0].scale

    assert cached_model.partial_load_to_vram_chunk(model[0].weight.nbytes, None) == (model[0].weight.nbytes, False)
    assert model[0].weight.is_meta


def test_full_load_budget_includes_shared_non_persistent_buffers():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))
    apply_custom_layers_to_model(model)
    scale = torch.ones(16)
    model.register_buffer("scale", scale, persistent=False)
    model[0].register_buffer("scale", scale, persistent=False)
    cached_model = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=False)

    assert cached_model.full_load_to_vram() == cached_model.total_bytes()
    assert model[0].weight.is_meta
    assert model.scale.is_meta and model[0].scale is model.scale


def test_eviction_counts_only_buffer_storage_beyond_live_weights_and_their_shadows():
    backing = torch.zeros(16)
    model = torch.nn.Module()
    model.register_parameter("weight", torch.nn.Parameter(backing[:8]))
    model.register_buffer("extended_view", backing, persistent=False)
    cached = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=True)
    model.weight = torch.nn.Parameter(model.weight.to("meta"))
    model.register_buffer("weight_alias", model.weight.detach(), persistent=False)

    # The CPU view extends beyond the retained weight shadow. The device buffer aliases the live weight exactly.
    assert cached.non_persistent_eviction_bytes(torch.device("meta")) == (backing[8:].nbytes, 0)


@pytest.mark.parametrize("keep_ram_copy", [True, False])
def test_real_nf4_resident_marker_does_not_reconstruct_weight(keep_ram_copy: bool):
    model, layer, cached, cpu_state_dict = _real_nf4_cached_model(keep_ram_copy, compress_statistics=False)
    total = cached.total_bytes()
    assert cached.full_load_to_vram() == total
    weight = layer.weight
    assert weight.device.type == weight.quant_state.absmax.device.type == weight.quant_state.code.device.type == "meta"
    assert model.state_dict()["linear.weight.quant_state.bitsandbytes__nf4"].device.type == "cpu"

    assert cached.partial_load_to_vram(total) == 0
    assert cached.repair_required_tensors_on_compute_device() == 0
    assert layer.weight is weight  # Zero bytes alone does not detect a redundant deserialization.
    assert cached.cur_vram_bytes() == total
    if keep_ram_copy:
        # The real flat NF4 serializer and the retained CPU shadow can complete the return leg from meta.
        assert cached.partial_unload_from_vram(total, host_bytes_available=NF4_SERIALIZER_SCRATCH_BYTES) == total
        assert cached.cur_vram_bytes() == 0
        assert layer.weight.device.type == "cpu"
        torch.testing.assert_close(layer.weight.data, cpu_state_dict["linear.weight"])
        torch.testing.assert_close(layer.weight.quant_state.absmax, cpu_state_dict["linear.weight.absmax"])
        torch.testing.assert_close(layer.weight.quant_state.code, cpu_state_dict["linear.weight.quant_map"])


def test_prequantized_int8_marker_is_not_a_resident_weight():
    pytest.importorskip("bitsandbytes")
    from invokeai.backend.quantization.bnb_llm_int8 import InvokeLinear8bitLt

    layer = InvokeLinear8bitLt(8, 4, bias=False, has_fp16_weights=False)
    packed = torch.arange(32, dtype=torch.int8).reshape(4, 8)
    scales = torch.ones(4)
    layer.load_state_dict({"weight": packed, "SCB": scales})
    model = torch.nn.Sequential(layer)
    cached = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=True)
    expected_bytes = packed.nbytes + scales.nbytes
    assert cached.total_bytes() == expected_bytes

    for _ in range(2):
        assert cached.full_load_to_vram() == expected_bytes
        assert layer.weight.device.type == layer.weight.SCB.device.type == "meta"
        assert model.state_dict()["0.weight_format"].device.type == "cpu"
        assert cached.partial_load_to_vram(expected_bytes) == 0
        assert cached.cur_vram_bytes() == expected_bytes
        assert cached.full_unload_from_vram() == expected_bytes
        assert cached.cur_vram_bytes() == 0
        torch.testing.assert_close(layer.weight.data, packed)
        torch.testing.assert_close(layer.weight.SCB, scales)


def test_registered_weight_format_buffer_moves_and_counts():
    model = torch.nn.Module()
    model.weight = torch.nn.Parameter(torch.ones(2))
    model.register_buffer("SCB", torch.ones(4))
    model.weight.SCB = model.SCB
    model.register_buffer("weight_format", torch.ones(2, dtype=torch.uint8))
    cached = CachedModelWithPartialLoad(model, torch.device("meta"), keep_ram_copy=True)
    expected_bytes = model.weight.nbytes + model.SCB.nbytes + model.weight_format.nbytes
    assert cached.total_bytes() == expected_bytes
    assert cached.full_load_to_vram() == expected_bytes
    assert model.weight_format.device.type == "meta"
    assert cached.full_unload_from_vram() == expected_bytes
    assert model.weight_format.device.type == "cpu"
