import threading
import weakref
from contextlib import contextmanager
from itertools import chain
from typing import Iterator

import torch

from invokeai.backend.model_manager.load.model_cache.counted_dtypes import return_to_counted_dtypes
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.model_manager.load.model_cache.tensor_aliases import (
    StorageKey,
    analyze_state_dict,
    move_shared,
    storage_key,
)
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.custom_modules.custom_module_mixin import (
    CustomModuleMixin,
)
from invokeai.backend.util.calc_tensor_size import calc_tensor_size
from invokeai.backend.util.logging import InvokeAILogger

_NF4_SERIALIZED_STATE_SUFFIX = ".quant_state.bitsandbytes__nf4"
MB = 2**20


class HostMemoryAdmissionError(torch.OutOfMemoryError):
    """Host-memory refusal raised before a device-to-host transfer begins."""


class CachedModelWithPartialLoad:
    """A wrapper around a PyTorch model to handle partial loads and unloads between the CPU and the compute device.

    Note: "VRAM" is used throughout this class to refer to the memory on the compute device. It could be CUDA memory,
    MPS memory, etc.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        compute_device: torch.device,
        keep_ram_copy: bool = False,
        shared_store: SharedCpuWeightsStore | None = None,
        cache_key: str | None = None,
    ):
        self._model = model
        self._compute_device = compute_device
        # When set, this model's CPU weights are a shared canonical copy owned by `shared_store`
        # under `cache_key`; `release_shared_weights()` must be called exactly once on eviction.
        self._shared_store: SharedCpuWeightsStore | None = None
        self._shared_key: str | None = None
        self._shared_release_finalizer: weakref.finalize | None = None
        # Assigned for real at the end of __init__; initialized here so the acquire-failure path
        # below can call release_shared_weights(), which reads it, before that assignment runs.
        self._cpu_state_dict: dict[str, torch.Tensor] | None = None
        # The page-locked CPU weights this model streams with `async_weight_streaming`; created on the first load that
        # leaves streaming weights in RAM. `release_pinned_weights()` releases them on eviction, the finalizer if the
        # wrapper is dropped without one.
        self._pin_holder: weight_streaming.PinHolder | None = None
        self._pin_release_finalizer: weakref.finalize | None = None
        # Set on eviction. An evicted record can still finish a lock that was under way; it must not pin again, as
        # nothing would release that before the wrapper is collected.
        self._pinning_retired = False
        # Whether weights moved since the pins were last brought up to date (`pin_streamed_weights`).
        self._pins_stale = True
        # Serializes `pin_streamed_weights`: two threads locking this model at once (a session and the image index
        # worker) would otherwise both create a holder, or one would return while the other's update still runs.
        # Releases do not take it: eviction must not wait behind a slow first pin.
        self._pin_lock = threading.Lock()
        # The cache locks of this wrapper (`begin_streaming_lock`), the storages they locked in the registry (None
        # while the feature is not in use for them), and whether the lock planned VRAM for streaming copies.
        self._streaming_locks = 0
        self._locked_keys: frozenset | None = None
        self._ram_storages: list[torch.UntypedStorage] | None = None
        self._ram_keys: frozenset | None = None
        self._registration_planned = True

        model_state_dict = model.state_dict()
        self._state_dict_keys = tuple(model_state_dict)
        self._state_dict_initial_devices = {key: tensor.device for key, tensor in model_state_dict.items()}
        # A CPU read-only copy of the model's state dict. Used for faster model unloads from VRAM, and to speed up LoRA
        # patching. Set to `None` if keep_ram_copy is False.
        cpu_state_dict: dict[str, torch.Tensor] | None = model_state_dict if keep_ram_copy else None

        # A dictionary of the size of each tensor in the state dict.
        # HACK(ryand): We use this dictionary any time we are doing byte tracking calculations. We do this for
        # consistency in case the application code has modified the model's size (e.g. by casting to a different
        # precision). Of course, this means that we are making model cache load/unload decisions based on model size
        # data that may not be fully accurate.
        #
        # Note: these are computed from the model's own state dict *before* the shared-weights re-point
        # below. The re-point only swaps tensor storage; keys, shapes and dtypes are unchanged, so the
        # metadata is identical either way. Computing it first keeps the acquire the last (and only
        # failure-prone) step, so a failure there can release the reference cleanly without leaking it.
        #
        # Tied weights share one tensor under several keys. Their bytes are charged to the first of those keys and
        # the rest are charged 0, so every sum over this dict counts the memory once; `_aliases` below keeps tied
        # names and serialized quantization sidecars moving as a unit.
        aliases = analyze_state_dict(model_state_dict)
        alias_groups: dict[str, set[str]] = {key: set(group) for key, group in aliases.groups.items()}
        # Bitsandbytes serializes NF4 quantization metadata below the packed parameter key (for example,
        # `weight.quant_state.bitsandbytes__nf4`). These tensors have distinct storage, but moving only the packed
        # bytes leaves the quantization state on the source device and makes the layer unusable.
        parameter_keys: set[str] = set()
        bnb_parameter_keys: set[str] = set()
        parameter_offset_bytes: dict[str, int] = {}
        nested_parameter_keys: set[str] = set()
        counted_offset_slots: set[tuple[int, str]] = set()
        # Nested BnB state reconstructs this live offset from marker metadata, so it is absent from state_dict sizes.
        for module_name, module in self._model.named_modules(remove_duplicate=False):
            for name, parameter in module._parameters.items():
                if parameter is None:
                    continue
                key = f"{module_name + '.' if module_name else ''}{name}"
                parameter_keys.add(key)
                quant_state = getattr(parameter, "quant_state", None)
                if quant_state is not None and f"{key}{_NF4_SERIALIZED_STATE_SUFFIX}" in model_state_dict:
                    bnb_parameter_keys.add(key)
                state2 = getattr(quant_state, "state2", None)
                if state2 is not None:
                    nested_parameter_keys.add(key)
                offset = getattr(quant_state, "offset", None)
                if isinstance(offset, torch.Tensor):
                    # A state-dict load reconstructs one offset per module slot. Repeated paths for the same module
                    # still refer to one slot, while distinct modules sharing a Params4bit need separate projections.
                    offset_slot = (id(module), name)
                    if offset_slot not in counted_offset_slots:
                        parameter_offset_bytes[key] = offset.nbytes
                        counted_offset_slots.add(offset_slot)
        self._parameter_keys = parameter_keys
        self._bnb_parameter_keys = bnb_parameter_keys
        self._parameter_offset_bytes = parameter_offset_bytes
        self._nested_parameter_keys = nested_parameter_keys
        self._bnb_marker_bytes_by_parameter = {
            key: tensor.nbytes
            for key in bnb_parameter_keys
            if isinstance(tensor := model_state_dict.get(f"{key}{_NF4_SERIALIZED_STATE_SUFFIX}"), torch.Tensor)
        }
        self._bnb_nested_map_bytes_by_parameter = {
            key: tensor.nbytes
            for key in nested_parameter_keys
            if isinstance(tensor := model_state_dict.get(f"{key}.nested_quant_map"), torch.Tensor)
        }
        self._state_dict_key_to_parameter_key: dict[str, str] = {}
        for key in model_state_dict:
            parts = key.split(".")
            for split_at in range(len(parts) - 1, 0, -1):
                parent = ".".join(parts[:split_at])
                if parent not in parameter_keys:
                    continue
                self._state_dict_key_to_parameter_key[key] = parent
                group = alias_groups.get(parent, {parent}) | alias_groups.get(key, {key})
                for group_key in group:
                    alias_groups[group_key] = group
                break
        self._aliases = {key: tuple(group) for key, group in alias_groups.items() if len(group) > 1}
        self._state_dict_bytes = {
            key: (0 if key.endswith(_NF4_SERIALIZED_STATE_SUFFIX) else size) + parameter_offset_bytes.get(key, 0)
            for key, size in aliases.bytes_by_key.items()
        }
        self._total_bytes = sum(self._state_dict_bytes.values())
        # The dtype each of those byte counts is in. A holder may cast weights in place (the SD VAE nodes upcast the
        # VAE to fp32); the last unlock returns them to these dtypes (see `restore_counted_dtypes`), so between locks
        # the bytes on each device are what `cur_vram_bytes()` and `total_bytes()` report.
        self._state_dict_dtypes = {key: tensor.dtype for key, tensor in model_state_dict.items()}
        self._cur_vram_bytes: int | None = None
        self._modules_that_support_autocast = self._find_modules_that_support_autocast()
        self._keys_in_modules_that_do_not_support_autocast = self._find_keys_in_modules_that_do_not_support_autocast(
            model_state_dict
        )
        self._state_dict_keys_by_module_prefix = self._group_state_dict_keys_by_module_prefix(model_state_dict)
        # What `cast_to_device` could stream asynchronously at most; bounds the VRAM reserve of a streaming lock.
        self._streamable_bytes = sum(
            self._state_dict_bytes[key]
            for key, tensor in model_state_dict.items()
            if key not in self._keys_in_modules_that_do_not_support_autocast
            and weight_streaming.is_streamable_tensor(tensor)
        )

        # In multi-GPU mode, share a single canonical CPU copy of the weights across the per-device
        # caches instead of keeping one copy per device (see SharedCpuWeightsStore). If another
        # device already registered this key, re-point our module's params at the shared tensors and
        # drop our freshly-built duplicate so the weights live once in RAM.
        if cpu_state_dict is not None and shared_store is not None and cache_key is not None:
            canonical = shared_store.acquire(cache_key, cpu_state_dict)
            self._cpu_state_dict = canonical  # Release this exact entry if construction fails.
            self._shared_store = shared_store
            self._shared_key = cache_key
            try:
                if canonical is not cpu_state_dict:
                    self._model.load_state_dict(canonical, assign=True)
                cpu_state_dict = canonical
                # A cache dropped without a shutdown() never routes its records through
                # _delete_cache_entry, so nothing would call release_shared_weights() and the
                # canonical tensors would stay resident (and counted by the RAM budget) forever.
                # The finalizer must not reference `self` (its args are held strongly — that would
                # make the wrapper immortal) and must not take the store's non-reentrant lock (it
                # runs in GC context): release_deferred only enqueues; the store applies it on its
                # next operation. release_shared_weights() detaches this on the normal eviction
                # path, so the release happens exactly once either way. Registered inside this try
                # so a failure here (e.g. MemoryError) releases the just-acquired reference too.
                self._shared_release_finalizer = weakref.finalize(
                    self, shared_store.release_deferred, cache_key, canonical
                )
                self._shared_release_finalizer.atexit = False
            except BaseException:
                # The re-point or finalizer registration failed after acquiring a reference;
                # release it so the shared entry's refcount isn't leaked (this wrapper will never
                # be inserted into the cache).
                self.release_shared_weights()
                raise

        self._cpu_state_dict = cpu_state_dict

    def _group_is_on_device(self, state_dict: dict[str, torch.Tensor], key: str, device: torch.device) -> bool:
        return not self._group_off_device_keys(state_dict, key, device)

    def _state_dict_for_residency(self) -> dict[str, torch.Tensor]:
        """Return state-dict keys and live devices without serializing BnB quantization metadata."""
        if not self._bnb_parameter_keys:
            return self._model.state_dict()

        named_tensors = dict(self._model.named_parameters(remove_duplicate=False))
        named_tensors.update(self._model.named_buffers(remove_duplicate=False))
        state_dict: dict[str, torch.Tensor] = {}
        for key in self._state_dict_keys:
            tensor = named_tensors.get(key)
            if tensor is not None:
                state_dict[key] = tensor
                continue

            parameter_key = self._state_dict_key_to_parameter_key.get(key)
            parameter = named_tensors.get(parameter_key) if parameter_key is not None else None
            quant_state = getattr(parameter, "quant_state", None)
            suffix = key[len(parameter_key) + 1 :] if parameter_key is not None else ""
            if suffix == "absmax":
                tensor = getattr(quant_state, "absmax", None)
            elif suffix == "quant_map":
                tensor = getattr(quant_state, "code", None)
            elif suffix == "nested_absmax":
                tensor = getattr(getattr(quant_state, "state2", None), "absmax", None)
            elif suffix == "nested_quant_map":
                tensor = getattr(getattr(quant_state, "state2", None), "code", None)
            else:
                # The packed marker is rebuilt by serialization and is never moved to the compute device.
                tensor = parameter
            if not isinstance(tensor, torch.Tensor):
                initial_device = self._state_dict_initial_devices[key]
                tensor = torch.empty(0, device=initial_device)
            state_dict[key] = tensor
        return state_dict

    def _bnb_unload_host_bytes_needed(
        self,
        state_dict: dict[str, torch.Tensor],
        keys_to_offload: set[str],
        transferred_bytes: int,
    ) -> int:
        """Estimate host allocations not already covered by retained state or selected transfer bytes."""
        if not keys_to_offload:
            return 0
        if not self._bnb_parameter_keys:
            return transferred_bytes if self._cpu_state_dict is None else 0

        selected_parameter_keys = {
            key if key in self._parameter_keys else self._state_dict_key_to_parameter_key.get(key)
            for key in keys_to_offload
        }
        selected_parameter_keys.discard(None)

        # BnB always packs non-tensor metadata into a newly allocated CPU marker and clones each nested quant map while
        # serializing, regardless of the map's source device. A selected device-to-CPU map is already charged as a
        # transferred tensor below, but the serializer clone is an additional allocation.
        serializer_bytes = sum(self._bnb_marker_bytes_by_parameter.values())
        serializer_bytes += sum(self._bnb_nested_map_bytes_by_parameter.values())

        # ``load_state_dict(assign=True)`` reconstructs every nested QuantState offset, even for owners that are not
        # selected for this partial unload. CPU targets allocate the scalar once; non-CPU targets briefly retain the
        # CPU scalar and allocate a destination scalar. Count this per parameter/module rather than per backing
        # storage because aliased Params4bit instances each rebuild their own offset. A selected non-CPU owner whose
        # offset was counted in the transferred state-dict bytes gets that one offset credited back below.
        offset_reconstruction_bytes = 0
        offset_transfer_credit = 0
        for key in self._nested_parameter_keys:
            offset_bytes = self._parameter_offset_bytes.get(key, 0)
            if not offset_bytes:
                continue
            target_device_type = "cpu" if key in selected_parameter_keys else state_dict[key].device.type
            offset_reconstruction_bytes += offset_bytes if target_device_type == "cpu" else 2 * offset_bytes
            if self._cpu_state_dict is None and key in selected_parameter_keys and state_dict[key].device.type != "cpu":
                offset_transfer_credit += self._parameter_offset_bytes.get(key, 0)
        offset_reconstruction_bytes -= offset_transfer_credit

        return (
            serializer_bytes + offset_reconstruction_bytes + (transferred_bytes if self._cpu_state_dict is None else 0)
        )

    def _group_off_device_keys(
        self, state_dict: dict[str, torch.Tensor], key: str, device: torch.device
    ) -> tuple[str, ...]:
        group = self._aliases.get(key, (key,))
        owner_on_device = any(
            group_key in self._parameter_keys and state_dict[group_key].device.type == device.type
            for group_key in group
        )
        return tuple(
            group_key
            for group_key in group
            if state_dict[group_key].device.type != device.type
            and not (owner_on_device and group_key.endswith(_NF4_SERIALIZED_STATE_SUFFIX))
        )

    def _find_modules_that_support_autocast(self) -> dict[str, torch.nn.Module]:
        """Find all modules that support autocasting and let the cache stream their weights."""
        return {
            n: m
            for n, m in self._model.named_modules()
            if isinstance(m, CustomModuleMixin) and m.streams_weights  # type: ignore
        }

    def _find_keys_in_modules_that_do_not_support_autocast(self, state_dict: dict[str, torch.Tensor]) -> set[str]:
        keys_in_modules_that_do_not_support_autocast: set[str] = set()
        for key in state_dict.keys():
            for module_name in self._modules_that_support_autocast.keys():
                if key.startswith(module_name):
                    break
            else:
                keys_in_modules_that_do_not_support_autocast.add(key)
        return keys_in_modules_that_do_not_support_autocast

    def _group_state_dict_keys_by_module_prefix(self, state_dict: dict[str, torch.Tensor]) -> dict[str, list[str]]:
        """A helper function that groups state dict keys by module prefix.

        Example:
        ```
        state_dict = {
            "weight": ...,
            "module.submodule.weight": ...,
            "module.submodule.bias": ...,
            "module.other_submodule.weight": ...,
            "module.other_submodule.bias": ...,
        }

        output = group_state_dict_keys_by_module_prefix(state_dict)

        # The output will be:
        output = {
            "": [
                "weight",
            ],
            "module.submodule": [
                "module.submodule.weight",
                "module.submodule.bias",
            ],
            "module.other_submodule": [
                "module.other_submodule.weight",
                "module.other_submodule.bias",
            ],
        }
        ```
        """
        state_dict_keys_by_module_prefix: dict[str, list[str]] = {}
        named_modules = dict(self._model.named_modules(remove_duplicate=False))
        for key in state_dict.keys():
            # Bitsandbytes serializes metadata for a parameter below its key (e.g. `weight.quant_state.*`). Those
            # keys belong to the module that owns `weight`, not to a child module named `weight`.
            parts = key.split(".")
            module_name = None
            for split_at in range(len(parts) - 1, -1, -1):
                candidate = ".".join(parts[:split_at])
                module = named_modules.get(candidate)
                if module is not None and parts[split_at] in module._parameters | module._buffers:
                    module_name = candidate
                    break
            if module_name is None:
                split = key.rsplit(".", 1)
                # `split` will have length 1 if the root module has parameters.
                module_name = split[0] if len(split) > 1 else ""
            if module_name not in state_dict_keys_by_module_prefix:
                state_dict_keys_by_module_prefix[module_name] = []
            state_dict_keys_by_module_prefix[module_name].append(key)
        return state_dict_keys_by_module_prefix

    def _non_persistent_buffers(self) -> Iterator[tuple[torch.nn.Module, str, torch.Tensor]]:
        for module in self._model.modules():
            for name in module._non_persistent_buffers_set:
                buffer = module._buffers.get(name)
                if buffer is not None:
                    yield module, name, buffer

    def _non_persistent_buffer_moves(self, device: torch.device) -> Iterator[tuple[torch.nn.Module, str, torch.Tensor]]:
        for module, name, buffer in self._non_persistent_buffers():
            if buffer.device.type != device.type or (device.index is not None and buffer.device.index != device.index):
                yield module, name, buffer

    def non_persistent_eviction_bytes(self, device: torch.device) -> tuple[int, int]:
        """Additional shared-pool and device bytes a whole-record drop can release.

        Count each backing allocation once even for differently shaped views. State-dict weights
        and their CPU shadows are already priced separately by the cache.
        """

        def allocation(tensor: torch.Tensor) -> torch.UntypedStorage | int:
            try:
                return tensor.untyped_storage()
            except (NotImplementedError, RuntimeError):
                # Packed tensor subclasses can own their data outside the PyTorch storage API.
                return id(tensor)

        remaining: dict[torch.UntypedStorage | int, int] = {}
        on_device: set[torch.UntypedStorage | int] = set()
        for _, _, buffer in self._non_persistent_buffers():
            resident = buffer.device.type == device.type and (device.index is None or buffer.device == device)
            if not resident and buffer.device.type != "cpu":
                continue
            storage = allocation(buffer)
            remaining[storage] = calc_tensor_size(buffer) if isinstance(storage, int) else storage.nbytes()
            if resident:
                on_device.add(storage)
        if remaining:
            # Read the live tensors directly. Serializing some quantized modules to a state dict
            # allocates their metadata, which is undesirable while deciding what to evict.
            for key, weight in chain(
                self._model.named_parameters(remove_duplicate=False), self._model.named_buffers(remove_duplicate=False)
            ):
                counted = self._state_dict_bytes.get(key, 0)
                if not counted:
                    continue
                live = allocation(weight)
                if live in remaining:
                    remaining[live] = max(0, remaining[live] - counted)
                if self._cpu_state_dict is not None and key in self._cpu_state_dict:
                    shadow = allocation(self._cpu_state_dict[key])
                    if shadow != live and shadow in remaining:
                        remaining[shadow] = max(0, remaining[shadow] - counted)
        return sum(remaining.values()), sum(remaining[s] for s in on_device)

    def non_persistent_bytes_to_load(self) -> int:
        """Device copies outside the state dict, including the scales of FP8 layers."""
        return sum(
            {
                storage_key(buffer): buffer.nbytes
                for _, _, buffer in self._non_persistent_buffer_moves(self._compute_device)
            }.values()
        )

    def _move_non_persistent_buffers_to_device(self, device: torch.device) -> None:
        moved: dict[StorageKey, torch.Tensor] = {}
        for module, name, buffer in self._non_persistent_buffer_moves(device):
            module._buffers[name] = move_shared(buffer, device, moved)

    def _required_load(self, state_dict: dict[str, torch.Tensor]) -> tuple[set[str], int]:
        """Mandatory state-dict keys and the additional device bytes that their transfer requires."""
        keys: set[str] = set()
        nbytes = 0
        for key in self._keys_in_modules_that_do_not_support_autocast:
            off_device = self._group_off_device_keys(state_dict, key, self._compute_device)
            if off_device:
                nbytes += sum(self._state_dict_bytes[k] for k in off_device if k not in keys)
                keys.update(self._aliases.get(key, (key,)))
        return keys, nbytes

    def required_weight_bytes_to_load(self) -> int:
        _, required_bytes = self._required_load(self._state_dict_for_residency())
        return required_bytes

    def _set_autocast_enabled_in_all_modules(self, enabled: bool):
        """Set autocast_enabled flag in all modules that support device autocasting."""
        for module in self._modules_that_support_autocast.values():
            module.set_device_autocasting_enabled(enabled)

    @contextmanager
    def _transfer_operation(self) -> Iterator[None]:
        """Invalidate derived residency state if a transfer leaves the model partially changed."""
        try:
            yield
        except BaseException:
            self._cur_vram_bytes = None
            self._pins_stale = True
            self._set_autocast_enabled_in_all_modules(True)
            raise

    @property
    def model(self) -> torch.nn.Module:
        return self._model

    def get_cpu_state_dict(self) -> dict[str, torch.Tensor] | None:
        """Get a read-only copy of the model's state dict in RAM."""
        # TODO(ryand): Document this better.
        return self._cpu_state_dict

    @property
    def uses_shared_weights(self) -> bool:
        """True if this model's CPU weights are deduplicated in a SharedCpuWeightsStore.

        When True, its RAM is accounted by the store (counted once across devices); when False, its
        RAM is per-instance and must be counted by the RamBudget's non-shared total.
        """
        return self._shared_store is not None

    def release_shared_weights(self) -> None:
        """Release this model's reference to its shared canonical CPU weights, if any.

        Must be called exactly once when the cache entry is evicted. Idempotent: a second call is a
        no-op. After release, the shared store frees the canonical tensors once the last device that
        held this key releases it.
        """
        if self._shared_release_finalizer is not None:
            # The eviction path is releasing synchronously; the collection-time fallback must not
            # release the same reference a second time.
            self._shared_release_finalizer.detach()
            self._shared_release_finalizer = None
        if self._shared_store is not None and self._shared_key is not None:
            self._shared_store.release(self._shared_key, self._cpu_state_dict)
            self._shared_store = None
            self._shared_key = None

    def release_pinned_weights(self) -> bool:
        """Release this model's page-locked CPU weights (see `pin_streamed_weights`); whether it had any. Called on
        eviction; idempotent. Storages another holder (a wrapper on another GPU sharing these weights) still uses stay
        pinned."""
        # Set first: a `pin_streamed_weights` running concurrently checks it again after registering and undoes that.
        self._pinning_retired = True
        if self._pin_release_finalizer is not None:
            self._pin_release_finalizer.detach()
            self._pin_release_finalizer = None
        holder, self._pin_holder = self._pin_holder, None
        return holder is not None and weight_streaming.PINNED_STORAGES.release(holder)

    def _streams_weights(self) -> bool:
        return not self._pinning_retired and weight_streaming.can_stream_weights_to(
            self._compute_device, has_ram_copy=self._cpu_state_dict is not None
        )

    def _streamable_ram_storages(self) -> list[torch.UntypedStorage]:
        """The storages of the RAM copy the custom modules could stream: all that can ever be registered for this model.
        Fixed for the wrapper's life, so listed once."""
        if self._ram_storages is None:
            ram_copy = self._cpu_state_dict
            assert ram_copy is not None  # Callers check `has_ram_copy`.
            self._ram_storages = [
                tensor.untyped_storage()
                for key, tensor in ram_copy.items()
                if key not in self._keys_in_modules_that_do_not_support_autocast
                and weight_streaming.is_streamable_tensor(tensor)
            ]
        return self._ram_storages

    def begin_streaming_lock(self) -> None:
        """Called by the cache as it takes a lock on this model, under its lock and before anything moves.

        While the lock lasts, the storages of the RAM copy are not unregistered (see `PinnedStorageRegistry`): the
        cache's partial loads, the repair of required weights, the synchronous fallback copies and the unpatching of
        LoRAs all copy from them on this thread's own streams, and the registry cannot see those copies. Another
        thread that is unregistering one of them makes this wait for it. Also withdraws the plan for streaming copies
        (`weight_streaming_reserve_bytes`) until this lock plans it again.
        """
        if self._streaming_locks == 0:
            self._registration_planned = False
            if weight_streaming.can_stream_weights_to(self._compute_device, self._cpu_state_dict is not None):
                if self._ram_keys is None:
                    self._ram_keys = weight_streaming.storage_keys(self._streamable_ram_storages())
                weight_streaming.PINNED_STORAGES.lock(self._ram_keys)
                self._locked_keys = self._ram_keys
        self._streaming_locks += 1

    def end_streaming_lock(self) -> None:
        """Called by the cache as a lock on this model ends, whether or not it settled."""
        self._streaming_locks -= 1
        if self._streaming_locks == 0 and self._locked_keys is not None:
            keys, self._locked_keys = self._locked_keys, None
            registry = weight_streaming.PINNED_STORAGES
            registry.unlock(keys)
            # Unregisters what an eviction left pending behind this lock. A thread holding the registration lock drains
            # when it releases it.
            registry.drain_deferred()

    def weight_streaming_reserve_bytes(self) -> int:
        """VRAM a lock that leaves streamed weights in RAM needs beyond the model's resident weights and the working
        memory: the copies in flight, at most `weight_streaming.STREAM_BUDGET_BYTES`. The layer being computed needs
        no reserve, the synchronous path holds it as well.

        The answer is the plan: when it is 0 (nothing streams, or the pinned-RAM cap leaves no room), this lock
        registers nothing new, so no streaming starts that nobody reserved VRAM for.
        """
        self._registration_planned = False
        if self._streamable_bytes == 0 or not self._streams_weights():
            return 0
        registry = weight_streaming.PINNED_STORAGES
        if not registry.can_register(self._compute_device):
            return 0
        if not registry.has_room_for_any(self._streamable_ram_storages()):
            return 0
        self._registration_planned = True
        return min(weight_streaming.STREAM_BUDGET_BYTES, self._streamable_bytes)

    def pin_streamed_weights(self) -> None:
        """Page-lock the CPU-resident weights the custom modules stream, so `cast_to_device` copies them
        asynchronously (`async_weight_streaming`), and mark them as streamed by this lock. What earlier locks pinned
        stays pinned (see `PinnedStorageRegistry`): models that take turns in VRAM pay for registration once.

        Called by the holder of a settled lock, outside the cache lock. Integrated CUDA callers take the model-load
        read lock before device-allocation admission; dedicated devices pin without those global locks. Page-locking
        weights still mapped from their file reads them into RAM (about 2.5 s/GiB measured).

        Only with a RAM copy: its tensors are the ones the parameters point to while offloaded, and they stay put
        across loads and unloads. Without one, offloaded weights are fresh allocations on every unload.
        """
        with self._pin_lock:
            self._pin_streamed_weights_locked()

    def mark_streamed_weights_idle(self) -> None:
        """Called by the cache when the model's last lock ends: its pins stay, but another model's registration may
        reclaim them under the pinned-RAM cap."""
        holder = self._pin_holder
        if holder is not None:
            weight_streaming.PINNED_STORAGES.idle(holder)

    def _pin_streamed_weights_locked(self) -> None:
        registry = weight_streaming.PINNED_STORAGES
        if not self._streams_weights():
            # Also covers the setting being switched off while pins are held.
            holder = self._pin_holder
            if holder is not None:
                registry.release(holder)
                self._pins_stale = True
            return
        holder = self._pin_holder
        if not self._pins_stale and holder is not None and registry.activate(holder):
            return  # Nothing moved since the last lock, and all it streams is still pinned.
        if holder is None:
            holder = weight_streaming.PinHolder(self._compute_device)
            # Like the shared-weights finalizer: must not reference `self`, and only enqueues (GC context).
            finalizer = weakref.finalize(self, registry.release_deferred, holder)
            finalizer.atexit = False
            self._pin_holder, self._pin_release_finalizer = holder, finalizer
        self._pins_stale = False
        ram_copy = self._cpu_state_dict
        assert ram_copy is not None  # `_streams_weights` requires it.
        # Only storages of the RAM copy: they live as long as this wrapper, so the registry holding them keeps nothing
        # alive that would otherwise be freed (a holder may have cast weights in place, see `restore_counted_dtypes`).
        streamed = [
            tensor.untyped_storage()
            for key, tensor in self._model.state_dict().items()
            if tensor.device.type == "cpu"
            and key not in self._keys_in_modules_that_do_not_support_autocast
            and weight_streaming.is_streamable_tensor(tensor)
            and key in ram_copy
            and ram_copy[key].untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        ]
        try:
            registry.update(holder, streamed, register_new=self._registration_planned)
        except BaseException:
            self._pins_stale = True
            raise
        if self._pinning_retired:
            # Evicted while registering: `release_pinned_weights` may have released before this update.
            registry.release(holder)

    def total_bytes(self) -> int:
        """Get the total size (in bytes) of all the weights in the model."""
        return self._total_bytes

    def cur_vram_bytes(self) -> int:
        """Get the size (in bytes) of the weights that are currently in VRAM."""
        if self._cur_vram_bytes is None:
            cur_state_dict = self._state_dict_for_residency()
            self._cur_vram_bytes = sum(
                self._state_dict_bytes[key]
                for key, tensor in cur_state_dict.items()
                if tensor.device.type == self._compute_device.type
            )
        return self._cur_vram_bytes

    @property
    def compute_device(self) -> torch.device:
        """Return the compute device for this model."""
        return self._compute_device

    def full_load_to_vram(self) -> int:
        """Load all weights into VRAM."""
        return self.partial_load_to_vram(self.total_bytes() + self.non_persistent_bytes_to_load())

    def full_unload_from_vram(self) -> int:
        """Unload all weights from VRAM."""
        return self.partial_unload_from_vram(self.total_bytes())

    @torch.no_grad()
    def repair_required_tensors_on_compute_device(self) -> int:
        """Repair required non-autocast tensors that were left off the compute device.

        This can happen if an interrupted run leaves the model in a partially inconsistent state. Any repaired device
        movement invalidates the cached VRAM accounting.
        """
        cur_state_dict = self._model.state_dict()
        keys_to_repair: set[str] = set()
        repaired_required_tensors = 0
        for key in self._keys_in_modules_that_do_not_support_autocast:
            off_device_keys = self._group_off_device_keys(cur_state_dict, key, self._compute_device)
            if off_device_keys:
                # Tied names come along, but the count stays what the caller asked about: required tensors repaired.
                keys_to_repair.update(self._aliases.get(key, (key,)))
                repaired_required_tensors += 1
        with self._transfer_operation():
            if keys_to_repair:
                self._load_state_dict_with_device_conversion(cur_state_dict, keys_to_repair, self._compute_device)
            self._move_non_persistent_buffers_to_device(self._compute_device)
            if keys_to_repair:
                self._cur_vram_bytes = None
        if keys_to_repair:
            self._pins_stale = True
        return repaired_required_tensors

    def restore_counted_dtypes(self) -> None:
        """Return every weight a holder cast in place to the dtype `cur_vram_bytes()` and `total_bytes()` count it in.

        The cache calls this when the last lock ends (see `ModelCache._unpin`) and `return_to_counted_dtypes` does the
        work. Weights keep their devices, so a VRAM count already taken stays true, unless a tied weight's names were
        split across devices: they all get the tensor of the first name visited, on its device.
        """
        return_to_counted_dtypes(self._model, self._state_dict_dtypes, self._aliases, self._cpu_state_dict)

    def _load_state_dict_with_device_conversion(
        self, state_dict: dict[str, torch.Tensor], keys_to_convert: set[str], target_device: torch.device
    ):
        keys_to_convert = {key for key in keys_to_convert if not key.endswith(_NF4_SERIALIZED_STATE_SUFFIX)}
        if self._cpu_state_dict is not None:
            # Run the fast version.
            self._load_state_dict_with_fast_device_conversion(
                state_dict=state_dict,
                keys_to_convert=keys_to_convert,
                target_device=target_device,
                cpu_state_dict=self._cpu_state_dict,
            )
        else:
            # Run the low-virtual-memory version.
            self._load_state_dict_with_jit_device_conversion(
                state_dict=state_dict,
                keys_to_convert=keys_to_convert,
                target_device=target_device,
            )

    def _load_state_dict_with_jit_device_conversion(
        self,
        state_dict: dict[str, torch.Tensor],
        keys_to_convert: set[str],
        target_device: torch.device,
    ):
        """A custom state dict loading implementation with good peak memory properties.

        This implementation has the important property that it copies parameters to the target device one module at a time
        rather than applying all of the device conversions and then calling load_state_dict(). This is done to minimize the
        peak virtual memory usage. Specifically, we want to avoid a case where we hold references to all of the CPU weights
        and CUDA weights simultaneously, because Windows will reserve virtual memory for both.
        """
        moved: dict[StorageKey, torch.Tensor] = {}
        for module_name, module in self._model.named_modules():
            module_keys = self._state_dict_keys_by_module_prefix.get(module_name, [])
            # Calculate the length of the module name prefix.
            prefix_len = len(module_name)
            if prefix_len > 0:
                prefix_len += 1

            module_state_dict = {}
            for key in module_keys:
                if key in keys_to_convert:
                    # It is important that we overwrite `state_dict[key]` to avoid keeping two copies of the same
                    # parameter.
                    state_dict[key] = move_shared(state_dict[key], target_device, moved)
                # Note that we keep parameters that have not been moved to a new device in case the module implements
                # weird custom state dict loading logic that requires all parameters to be present.
                module_state_dict[key[prefix_len:]] = state_dict[key]

            if len(module_state_dict) > 0:
                # We set strict=False, because if `module` has both parameters and child modules, then we are loading a
                # state dict that only contains the parameters of `module` (not its children).
                # We assume that it is rare for non-leaf modules to have parameters. Calling load_state_dict() on non-leaf
                # modules will recurse through all of the children, so is a bit wasteful.
                incompatible_keys = module.load_state_dict(module_state_dict, strict=False, assign=True)
                # Missing keys are ok, unexpected keys are not.
                assert len(incompatible_keys.unexpected_keys) == 0

    def _load_state_dict_with_fast_device_conversion(
        self,
        state_dict: dict[str, torch.Tensor],
        keys_to_convert: set[str],
        target_device: torch.device,
        cpu_state_dict: dict[str, torch.Tensor],
    ):
        """Convert parameters to the target device and load them into the model. Leverages the `cpu_state_dict` to speed
        up transfers of weights to the CPU.
        """
        moved: dict[StorageKey, torch.Tensor] = {}
        for key in keys_to_convert:
            if target_device.type == "cpu":
                # The CPU copy already shares one tensor between tied keys, so this restores the tie too.
                state_dict[key] = cpu_state_dict[key]
            else:
                state_dict[key] = move_shared(state_dict[key], target_device, moved)

        self._model.load_state_dict(state_dict, assign=True)

    @torch.no_grad()
    def partial_load_to_vram(self, vram_bytes_to_load: int) -> int:
        """Load more weights into VRAM without exceeding vram_bytes_to_load.

        Returns:
            The number of resident state-dict weight bytes added.
        """
        vram_bytes_loaded, _truncated = self.partial_load_to_vram_chunk(vram_bytes_to_load, max_bytes=None)
        return vram_bytes_loaded

    @torch.no_grad()
    def partial_load_to_vram_chunk(self, vram_bytes_to_load: int, max_bytes: int | None) -> tuple[int, bool]:
        """Load more weights into VRAM without exceeding vram_bytes_to_load, optionally stopping after max_bytes.

        `vram_bytes_to_load` is the capacity budget (how much VRAM the weights may occupy);
        `max_bytes` is a per-call pacing cap that lets a caller split one long RAM->VRAM stream
        into bounded passes (so a lock held around each pass is released between passes).
        Successive calls resume from the current residency, so calling until `truncated` is False
        reaches exactly the state a single uncapped call would have reached.

        Returns:
            (resident state-dict weight bytes added, truncated): `truncated` is True iff the scan stopped because
            `max_bytes` was reached while more weights would otherwise have been selected — i.e.
            another call can make further progress toward the same `vram_bytes_to_load` budget.
        """
        if max_bytes is not None and max_bytes <= 0:
            # A non-positive cap would return (0, truncated=True) forever and spin any caller that
            # loops until settled.
            raise ValueError(f"max_bytes must be positive when set; got {max_bytes}.")

        truncated = False
        cur_state_dict = self._model.state_dict()
        keys_to_load, required_weight_bytes = self._required_load(cur_state_dict)
        buffer_bytes = self.non_persistent_bytes_to_load()
        vram_bytes_loaded = required_weight_bytes + buffer_bytes

        if vram_bytes_loaded > vram_bytes_to_load:
            logger = InvokeAILogger.get_logger()
            logger.warning(
                f"Loading {vram_bytes_loaded / 2**20} MB into VRAM, but only {vram_bytes_to_load / 2**20} MB were "
                "requested. This is the minimum set of weights in VRAM required to run the model."
            )

        # Next, process the keys that can optionally be loaded into VRAM.
        fully_loaded = True
        for key in cur_state_dict:
            # Skip the keys that have already been processed above.
            if key in keys_to_load:
                continue

            off_device_keys = self._group_off_device_keys(cur_state_dict, key, self._compute_device)
            if not off_device_keys:
                continue

            if max_bytes is not None and vram_bytes_loaded >= max_bytes:
                # The pacing cap is reached and at least one more off-device key exists. Whether
                # that key would have fit the capacity budget is deliberately not checked here —
                # the next pass re-derives it with a fresh budget.
                truncated = True
                break

            candidate_keys = self._aliases.get(key, (key,))
            candidate_bytes = sum(
                self._state_dict_bytes[group_key] for group_key in off_device_keys if group_key not in keys_to_load
            )
            if vram_bytes_loaded + candidate_bytes > vram_bytes_to_load:
                # TODO(ryand): Should we just break here? If we couldn't fit this parameter into VRAM, is it really
                # worth continuing to search for a smaller parameter that would fit?
                fully_loaded = False
                continue

            keys_to_load.update(candidate_keys)
            vram_bytes_loaded += candidate_bytes

        with self._transfer_operation():
            if len(keys_to_load) > 0:
                # We load the entire state dict, not just the parameters that changed, in case there are modules that
                # override _load_from_state_dict() and do some funky stuff that requires the entire state dict.
                # Alternatively, in the future, grouping parameters by module could probably solve this problem.
                self._load_state_dict_with_device_conversion(cur_state_dict, keys_to_load, self._compute_device)

            if self._cur_vram_bytes is not None:
                self._cur_vram_bytes += vram_bytes_loaded - buffer_bytes

            if fully_loaded and not truncated:
                self._set_autocast_enabled_in_all_modules(False)
            else:
                # Not fully resident (or a truncated pass whose remaining keys are unknown): the
                # autocast wrappers must stay enabled so the model stays runnable either way.
                self._set_autocast_enabled_in_all_modules(True)

            # These buffers share the transfer budget above, but are outside the resident
            # state-dict weights that partial_unload_from_vram can offload.
            self._move_non_persistent_buffers_to_device(self._compute_device)

        if keys_to_load:
            self._pins_stale = True

        return vram_bytes_loaded - buffer_bytes, truncated

    @torch.no_grad()
    def partial_unload_from_vram(
        self,
        vram_bytes_to_free: int,
        keep_required_weights_in_vram: bool = False,
        host_bytes_available: int | None = None,
    ) -> int:
        """Unload weights from VRAM until vram_bytes_to_free bytes are freed. Or the entire model is unloaded.

        :param keep_required_weights_in_vram: If True, any weights that must be kept in VRAM to run the model will be
            kept in VRAM.

        Returns:
            The number of bytes unloaded from VRAM.
        """
        vram_bytes_freed = 0
        required_weights_in_vram = 0

        offload_device = "cpu"
        available = max(host_bytes_available, 0) if host_bytes_available is not None else None
        cur_state_dict = self._state_dict_for_residency()

        # Identify the keys that will be offloaded to CPU.
        keys_to_offload: set[str] = set()

        for key in cur_state_dict:
            if vram_bytes_freed >= vram_bytes_to_free:
                break

            if cur_state_dict[key].device.type == offload_device:
                continue

            # A group is kept whenever any of its names is required: offloading it through one of its other names
            # would take the required tensor to the CPU with it, and the next forward would fail on the device
            # mismatch.
            if keep_required_weights_in_vram and any(
                group_key in self._keys_in_modules_that_do_not_support_autocast
                for group_key in self._aliases.get(key, (key,))
            ):
                required_weights_in_vram += self._state_dict_bytes[key]
                continue

            group = self._aliases.get(key, (key,))
            vram_bytes_freed += sum(
                self._state_dict_bytes[group_key]
                for group_key in group
                if group_key not in keys_to_offload and cur_state_dict[group_key].device.type != offload_device
            )
            keys_to_offload.update(group)

        if available is not None:
            host_bytes_needed = self._bnb_unload_host_bytes_needed(cur_state_dict, keys_to_offload, vram_bytes_freed)

        if available is not None and host_bytes_needed > available:
            raise HostMemoryAdmissionError(
                f"Unloading {host_bytes_needed / MB:.2f}MB to host memory needs more than the "
                f"{available / MB:.2f}MB available."
            )

        if self._bnb_parameter_keys and keys_to_offload:
            # Only now serialize: BnB state allocates cloned metadata and packed CPU markers for every layer.
            cur_state_dict = self._model.state_dict()

        with self._transfer_operation():
            if len(keys_to_offload) > 0:
                self._load_state_dict_with_device_conversion(cur_state_dict, keys_to_offload, torch.device("cpu"))

            if self._cur_vram_bytes is not None:
                self._cur_vram_bytes -= vram_bytes_freed

            # We may have gone from a fully-loaded model to a partially-loaded model, so we need to reapply the custom
            # layers.
            self._set_autocast_enabled_in_all_modules(True)

        if keys_to_offload:
            self._pins_stale = True
        return vram_bytes_freed
