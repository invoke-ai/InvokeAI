import weakref
from itertools import chain
from typing import Any

import torch

from invokeai.backend.model_manager.load.model_cache.cached_model.bnb_state_dict import bnb_state_dict_metadata
from invokeai.backend.model_manager.load.model_cache.counted_dtypes import return_to_counted_dtypes
from invokeai.backend.model_manager.load.model_cache.shared_cpu_weights import SharedCpuWeightsStore
from invokeai.backend.model_manager.load.model_cache.tensor_aliases import (
    StorageKey,
    analyze_state_dict,
    move_shared,
    storage_key,
)
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from invokeai.backend.util.devices import device_is_integrated_cuda
from invokeai.backend.util.weight_transfer import (
    copy_weight_to_device,
    needs_bounded_transfer,
    synchronous_transfer_reserve_bytes,
)

# Tensor subclasses whose packed data lives in Python attributes beside the wrapper (see `_move_packed_params`).
_PACKED_TENSOR_TYPES = (GGMLTensor, SDNQTensor)


class CachedModelOnlyFullLoad:
    """A wrapper around a PyTorch model to handle full loads and unloads between the CPU and the compute device.
    Note: "VRAM" is used throughout this class to refer to the memory on the compute device. It could be CUDA memory,
    MPS memory, etc.
    """

    def __init__(
        self,
        model: torch.nn.Module | Any,
        compute_device: torch.device,
        total_bytes: int,
        keep_ram_copy: bool = False,
        shared_store: SharedCpuWeightsStore | None = None,
        cache_key: str | None = None,
    ):
        """Initialize a CachedModelOnlyFullLoad.
        Args:
            model (torch.nn.Module | Any): The model to wrap. Should be on the CPU.
            compute_device (torch.device): The compute device to move the model to.
            total_bytes (int): The total size (in bytes) of all the weights in the model.
            keep_ram_copy (bool): Whether to keep a read-only copy of the model's state dict in RAM. Keeping a RAM copy
                increases RAM usage, but speeds up model offload from VRAM and LoRA patching (assuming there is
                sufficient RAM).
            shared_store (SharedCpuWeightsStore | None): If provided (along with cache_key), share a single canonical
                CPU copy of the weights across per-device caches instead of one copy per device.
            cache_key (str | None): The model cache key used to identify shared weights in `shared_store`.
        """
        # model is often a torch.nn.Module, but could be any model type. Throughout this class, we handle both cases.
        self._model = model
        self._compute_device = compute_device
        self._offload_device = torch.device("cpu")
        # When set, this model's CPU weights are a shared canonical copy owned by `shared_store`
        # under `cache_key`; `release_shared_weights()` must be called exactly once on eviction.
        self._shared_store: SharedCpuWeightsStore | None = None
        self._shared_key: str | None = None
        self._shared_release_finalizer: weakref.finalize | None = None

        state_dict = model.state_dict() if isinstance(model, torch.nn.Module) else None
        self._alias_groups: dict[str, tuple[str, ...]] = {}
        self._specialized_alias_groups: set[tuple[str, ...]] = set()
        self._specialized_parameter_keys: set[str] = set()
        self._shared_nf4_keys: list[list[str]] = []
        self._shadow_restore_offset_bytes = 0
        self._serialized_marker_keys: set[str] = set()
        if state_dict is not None:
            registered: dict[str, torch.Tensor] = dict(model.named_parameters(remove_duplicate=False))
            specialized_keys = {key for key, p in registered.items() if type(p).cuda is not torch.Tensor.cuda}
            nf4_parameters, _, restore_offset_bytes, self._serialized_marker_keys = bnb_state_dict_metadata(
                model, state_dict
            )
            if keep_ram_copy:
                self._shadow_restore_offset_bytes = restore_offset_bytes
            nf4_keys: dict[int, list[str]] = {}
            for key, param in nf4_parameters.items():
                nf4_keys.setdefault(id(param), []).append(key)
            self._shared_nf4_keys = [keys for keys in nf4_keys.values() if len(keys) > 1]
            registered.update(model.named_buffers(remove_duplicate=False))
            # Serialization hooks expose additional tensors (NF4 scales, codebooks and markers) that are not slots.
            self._alias_groups = analyze_state_dict({k: v for k, v in registered.items() if k in state_dict}).groups
            self._specialized_alias_groups = {
                group for key, group in self._alias_groups.items() if key in specialized_keys
            }
            self._specialized_parameter_keys = specialized_keys | {
                key for group in self._specialized_alias_groups for key in group
            }
        self._counted_dtypes = (
            {key: tensor.dtype for key, tensor in state_dict.items()} if state_dict is not None else None
        )
        self._has_packed_params = isinstance(model, torch.nn.Module) and any(
            isinstance(p, _PACKED_TENSOR_TYPES) for p in model.parameters()
        )

        # A CPU read-only copy of the model's state dict.
        self._cpu_state_dict: dict[str, torch.Tensor] | None = state_dict if keep_ram_copy else None
        try:
            # Adopt the shared shadow before classifying any source storage.
            if self._cpu_state_dict is not None and shared_store is not None and cache_key is not None:
                canonical = shared_store.acquire(cache_key, self._cpu_state_dict)
                self._cpu_state_dict = canonical  # Release this exact entry if construction fails.
                self._shared_store = shared_store
                self._shared_key = cache_key
                if canonical is not state_dict:
                    model.load_state_dict(canonical, assign=True)
                    self._move_shared_nf4(self._offload_device)
                # A cache dropped without a shutdown() never routes its records through
                # _delete_cache_entry, so nothing would call release_shared_weights() and the
                # canonical tensors would stay resident (and counted by the RAM budget)
                # forever. The finalizer must not reference `self` (its args are held strongly
                # — that would make the wrapper immortal) and must not take the store's
                # non-reentrant lock (it runs in GC context): release_deferred only enqueues;
                # the store applies it on its next operation. release_shared_weights() detaches
                # this on the normal eviction path, so the release happens exactly once either
                # way. Registered inside this try so a failure here (e.g. MemoryError)
                # releases the just-acquired reference too.
                self._shared_release_finalizer = weakref.finalize(
                    self, shared_store.release_deferred, cache_key, canonical
                )
                self._shared_release_finalizer.atexit = False

            self._cpu_state_dict_bytes = (
                sum(analyze_state_dict(self._cpu_state_dict).bytes_by_key.values())
                if self._cpu_state_dict is not None
                else 0
            )
            self.transfer_scratch_bytes = self._transfer_scratch_bytes()
        except BaseException:
            # A failed adoption or transfer classification never reaches cache eviction.
            self.release_shared_weights()
            raise

        self._total_bytes = total_bytes
        self._is_in_vram = False

    def _transfer_scratch_bytes(self) -> int:
        if not isinstance(self._model, torch.nn.Module):
            return 0
        # A shadow can include serialized tensors, and live slots include nonpersistent buffers.
        shadow = self._cpu_state_dict.values() if self._cpu_state_dict is not None else ()
        return synchronous_transfer_reserve_bytes(
            chain(self._model.parameters(), self._model.buffers(), shadow), self._compute_device
        )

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

    def release_shared_weights(self) -> int:
        """Release this model's reference and return any canonical CPU bytes freed.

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
            released = self._shared_store.release(self._shared_key, self._cpu_state_dict)
            self._shared_store = None
            self._shared_key = None
            return released
        return 0

    def total_bytes(self) -> int:
        """Get the total size (in bytes) of all the weights in the model."""
        return self._total_bytes

    def cpu_state_dict_bytes(self) -> int:
        """Get the alias-aware size of the retained CPU state dict, or zero when no shadow is retained."""
        return self._cpu_state_dict_bytes

    def cur_vram_bytes(self) -> int:
        """Get the size (in bytes) of the weights that are currently in VRAM."""
        if self._is_in_vram:
            return self._total_bytes
        else:
            return 0

    def host_bytes_needed_for_full_unload(self) -> int:
        """Get host bytes needed for buffers and quantization state absent from a retained CPU shadow."""
        if not self._is_in_vram or not isinstance(self._model, torch.nn.Module):
            return 0
        if self._cpu_state_dict is None:
            return 0
        accounted_keys = self._cpu_state_dict
        compute_device = self._compute_device
        return self._shadow_restore_offset_bytes + sum(
            buffer.nbytes
            for module_name, module in self._model.named_modules()
            for buffer_name, buffer in module.named_buffers(recurse=False, remove_duplicate=False)
            for key in (f"{module_name}.{buffer_name}" if module_name else buffer_name,)
            if key not in accounted_keys
            and buffer.device.type == compute_device.type
            and (compute_device.index is None or buffer.device.index == compute_device.index)
        )

    def is_in_vram(self) -> bool:
        """Return true if the model is currently in VRAM."""
        return self._is_in_vram

    @property
    def compute_device(self) -> torch.device:
        """Return the compute device for this model."""
        return self._compute_device

    def full_load_to_vram(self) -> int:
        """Load all weights into VRAM (if supported by the model).
        Returns:
            The number of bytes loaded into VRAM.
        """
        if self._is_in_vram:
            # Already in VRAM.
            return 0

        if not hasattr(self._model, "to"):
            # Model doesn't support moving to a device.
            return 0

        if self._cpu_state_dict is not None:
            # Tied weights appear under several keys; copying each name on its own would put two copies on the device
            # and untie them (see `tensor_aliases`).
            copied: dict[StorageKey, torch.Tensor] = {}
            new_state_dict: dict[str, torch.Tensor] = {}
            specialized_keys = {key for group in self._specialized_alias_groups for key in group}
            for k, v in self._cpu_state_dict.items():
                # A specialized tie moves through its Parameter.to, with its sidecars. NF4 markers are read on CPU.
                if (
                    k in specialized_keys
                    or k.rpartition(".")[0] in specialized_keys
                    or k in self._serialized_marker_keys
                ):
                    new_state_dict[k] = v
                    continue
                key = storage_key(v)
                if key not in copied:
                    copied[key] = copy_weight_to_device(v, self._compute_device, copy=True, placement=True)
                new_state_dict[k] = copied[key]
            self._model.load_state_dict(new_state_dict, assign=True)
        elif isinstance(self._model, torch.nn.Module) and self._alias_groups:
            self._bind_ordinary_aliases(self._compute_device)

        self._move_shared_nf4(self._compute_device)
        if self._has_packed_params:
            self._move_packed_params(self._compute_device)
        if isinstance(self._model, torch.nn.Module) and device_is_integrated_cuda(self._compute_device):
            # Leave ordinary allocations and tensor subclasses to Module.to and its conversion hooks.
            for module in self._model.modules():
                for name, tensor in chain(module._parameters.items(), module._buffers.items()):
                    if tensor is not None and needs_bounded_transfer(tensor, self._compute_device):
                        source = tensor.detach() if name in module._parameters else tensor
                        self._bind_slot(
                            module, name, copy_weight_to_device(source, self._compute_device, placement=True)
                        )
        self._model.to(self._compute_device)
        self._move_quantized_param_sidecars(self._compute_device)

        self._bind_ordinary_aliases()
        self._is_in_vram = True
        return self._total_bytes

    def full_unload_from_vram(self) -> int:
        """Unload all weights from VRAM.
        Returns:
            The number of bytes unloaded from VRAM.
        """
        if not self._is_in_vram:
            # Already in RAM.
            return 0

        if self._cpu_state_dict is not None:
            # The RAM copy still has its tied names pointing at one tensor, so this restores the tie as well.
            self._model.load_state_dict(self._cpu_state_dict, assign=True)
        elif isinstance(self._model, torch.nn.Module) and self._alias_groups:
            self._bind_ordinary_aliases(self._offload_device)

        self._move_shared_nf4(self._offload_device)
        if self._has_packed_params:
            self._move_packed_params(self._offload_device)
        self._model.to(self._offload_device)
        self._move_quantized_param_sidecars(self._offload_device)

        self._bind_ordinary_aliases()
        if self.transfer_scratch_bytes:
            # Device copies return to owned CPU storage, but a restored shadow can still be mapped.
            self.transfer_scratch_bytes = self._transfer_scratch_bytes()
        self._is_in_vram = False
        return self._total_bytes

    def restore_counted_dtypes(self) -> None:
        """Return every weight a holder cast in place to the dtype the cache counts it in.

        The cache calls this when the last lock ends (see `ModelCache._unpin`); see `return_to_counted_dtypes`. The
        cache charges the model `total_bytes` in RAM and as the room it makes in VRAM, and a `cpu_only` model is never
        moved, so nothing else would put it back.
        """
        if self._counted_dtypes is not None:
            counted_dtypes = {
                key: dtype for key, dtype in self._counted_dtypes.items() if key not in self._specialized_parameter_keys
            }
            alias_groups = {
                key: group
                for key, group in self._alias_groups.items()
                if not any(group_key in self._specialized_parameter_keys for group_key in group)
            }
            return_to_counted_dtypes(self._model, counted_dtypes, alias_groups, self._cpu_state_dict)

    def _move_packed_params(self, device: torch.device) -> None:
        """Move the GGUF and SDNQ parameters to `device` by replacing them, before `nn.Module.to()` sees them.

        Between the CPU and an accelerator, `.to()` updates a parameter in place with `param.data = moved`, which swaps
        only the wrapper's tensor metadata: the packed data, a Python attribute, stays behind, and every forward
        dequantizes there and copies the result over. Torch's global `set_overwrite_module_params_on_conversion` would
        replace them instead, but per-device caches load concurrently and would race on it. A parameter shared by
        several modules is moved once, since the alias pass cannot recognize packed copies as one weight.
        """
        moved_by_id: dict[int, torch.nn.Parameter] = {}
        for module in self._model.modules():
            for name, param in module._parameters.items():
                if not isinstance(param, _PACKED_TENSOR_TYPES):
                    continue
                if id(param) not in moved_by_id:
                    moved = param.to(device)
                    if moved is not param:
                        moved = torch.nn.Parameter(moved, requires_grad=param.requires_grad)
                    moved_by_id[id(param)] = moved
                module._parameters[name] = moved_by_id[id(param)]

    def _move_quantized_param_sidecars(self, device: torch.device) -> None:
        """Move bitsandbytes' CB/SCB attributes, which ``Module.to`` does not update with parameter data."""
        if not isinstance(self._model, torch.nn.Module):
            return
        for module in self._model.modules():
            for param in module._parameters.values():
                if param is None:
                    continue
                for name in ("CB", "SCB"):
                    sidecar = getattr(param, name, None)
                    if not isinstance(sidecar, torch.Tensor):
                        continue
                    if name == "CB" and sidecar.shape == param.data.shape and sidecar.dtype == param.data.dtype:
                        # bitsandbytes' quantized CB is the packed parameter data; keep one storage allocation after
                        # Module.to() has replaced param.data and the old CB reference became stale.
                        param.CB = param.data  # type: ignore[attr-defined]
                    elif sidecar.device != device:
                        setattr(param, name, sidecar.to(device))

    def _move_shared_nf4(self, device: torch.device) -> None:
        # Restore one whole Params4bit, including its quantization state, before Module.to visits its owners.
        for keys in self._shared_nf4_keys:
            parameter = self._model.get_parameter(keys[0])
            if parameter.device != device:
                parameter = parameter.to(device)
            for key in keys:
                prefix, _, name = key.rpartition(".")
                self._model.get_submodule(prefix)._parameters[name] = parameter

    def _bind_ordinary_aliases(self, device: torch.device | None = None) -> None:
        """Bind each ordinary tie to one registered tensor, optionally moving it before Module.to."""
        moved: dict[StorageKey, torch.Tensor] = {}
        for group in dict.fromkeys(self._alias_groups.values()):
            if group in self._specialized_alias_groups:
                continue
            prefix, _, name = group[0].rpartition(".")
            source = getattr(self._model.get_submodule(prefix), name)
            if isinstance(source, _PACKED_TENSOR_TYPES):
                continue
            tensor = source.detach()
            if device is not None:
                tensor = move_shared(tensor, device, moved)
            for key in group:
                prefix, _, name = key.rpartition(".")
                self._bind_slot(self._model.get_submodule(prefix), name, tensor)

    @staticmethod
    def _bind_slot(module: torch.nn.Module, name: str, tensor: torch.Tensor) -> None:
        parameter = module._parameters.get(name)
        if parameter is not None:
            if torch._has_compatible_shallow_copy_type(parameter, tensor):
                parameter.data = tensor
            else:
                module._parameters[name] = torch.nn.Parameter(tensor, requires_grad=parameter.requires_grad)
        elif name in module._buffers:
            module._buffers[name] = tensor
