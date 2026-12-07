import weakref
from typing import Any

import torch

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

        # The keys of every tied weight, so a device change can re-point them at one tensor (see
        # `_retie_shared_weights`). Empty for models that are not `nn.Module`s and for the usual untied ones.
        self._alias_groups: dict[str, tuple[str, ...]] = (
            analyze_state_dict(model.state_dict()).groups if isinstance(model, torch.nn.Module) else {}
        )
        specialized_parameter_keys = (
            {
                f"{module_name + '.' if module_name else ''}{name}"
                for module_name, module in model.named_modules(remove_duplicate=False)
                for name, parameter in module._parameters.items()
                if parameter is not None and type(parameter).cuda is not torch.Tensor.cuda
            }
            if isinstance(model, torch.nn.Module)
            else set()
        )
        self._specialized_alias_groups = {
            group
            for group in dict.fromkeys(self._alias_groups.values())
            if any(key in specialized_parameter_keys for key in group)
        }
        self._specialized_parameter_keys = specialized_parameter_keys | {
            key for group in self._specialized_alias_groups for key in group
        }
        # The dtype the cache counted each weight in, which the last unlock returns weights a holder cast in place to
        # (see `restore_counted_dtypes`). None for models that are not `nn.Module`s.
        self._counted_dtypes: dict[str, torch.dtype] | None = (
            {key: tensor.dtype for key, tensor in model.state_dict().items()}
            if isinstance(model, torch.nn.Module)
            else None
        )
        self._has_packed_params = isinstance(model, torch.nn.Module) and any(
            isinstance(p, _PACKED_TENSOR_TYPES) for p in model.parameters()
        )

        # A CPU read-only copy of the model's state dict.
        self._cpu_state_dict: dict[str, torch.Tensor] | None = None
        if isinstance(model, torch.nn.Module) and keep_ram_copy:
            cpu_state_dict = model.state_dict()
            # In multi-GPU mode, share one canonical CPU copy across the per-device caches (see
            # SharedCpuWeightsStore). If another device already registered this key, re-point our
            # module at the shared tensors and drop our duplicate so the weights live once in RAM.
            if shared_store is not None and cache_key is not None:
                canonical = shared_store.acquire(cache_key, cpu_state_dict)
                self._cpu_state_dict = canonical  # Release this exact entry if construction fails.
                self._shared_store = shared_store
                self._shared_key = cache_key
                try:
                    if canonical is not cpu_state_dict:
                        model.load_state_dict(canonical, assign=True)
                    cpu_state_dict = canonical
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
                except BaseException:
                    # The re-point or finalizer registration failed after acquiring a reference;
                    # release it so the shared entry's refcount isn't leaked (this wrapper will
                    # never enter the cache).
                    self.release_shared_weights()
                    raise
            self._cpu_state_dict = cpu_state_dict
        self._cpu_state_dict_bytes = (
            sum(analyze_state_dict(self._cpu_state_dict).bytes_by_key.values())
            if self._cpu_state_dict is not None
            else 0
        )

        self._total_bytes = total_bytes
        self._is_in_vram = False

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
        """Get accelerator buffers that unloading must newly materialize on the CPU."""
        if not self._is_in_vram or not isinstance(self._model, torch.nn.Module):
            return 0
        if self._cpu_state_dict is None:
            return 0
        accounted_keys = self._cpu_state_dict
        compute_device = self._compute_device
        return sum(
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
                if k in specialized_keys:
                    new_state_dict[k] = v
                    continue
                key = storage_key(v)
                if key not in copied:
                    copied[key] = v.to(self._compute_device, copy=True)
                new_state_dict[k] = copied[key]
            self._model.load_state_dict(new_state_dict, assign=True)
        elif isinstance(self._model, torch.nn.Module) and self._alias_groups:
            self._move_alias_groups_to_device(self._model.state_dict(), self._compute_device)

        if self._has_packed_params:
            self._move_packed_params(self._compute_device)
        self._model.to(self._compute_device)
        self._move_quantized_param_sidecars(self._compute_device)

        self._retie_shared_weights()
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
            self._move_alias_groups_to_device(self._model.state_dict(), self._offload_device)

        if self._has_packed_params:
            self._move_packed_params(self._offload_device)
        self._model.to(self._offload_device)
        self._move_quantized_param_sidecars(self._offload_device)

        self._retie_shared_weights()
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
        several modules is moved once, since `_retie_shared_weights` cannot recognize packed copies as one weight.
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

    def _move_alias_groups_to_device(self, state_dict: dict[str, torch.Tensor], device: torch.device) -> None:
        """Move ordinary tied groups once; `.to()` handles all remaining tensors and buffers."""
        moved: dict[StorageKey, torch.Tensor] = {}
        for group in dict.fromkeys(self._alias_groups.values()):
            if group in self._specialized_alias_groups:
                continue
            source = state_dict[group[0]]
            if not isinstance(source, _PACKED_TENSOR_TYPES):
                self._bind_alias_group(group, move_shared(source, device, moved))

    def _bind_alias_group(self, group: tuple[str, ...], tensor: torch.Tensor) -> None:
        """Bind registered parameters or buffers directly, avoiding partial state-dict hooks."""
        parameter_slots: list[tuple[torch.nn.Module, str, torch.nn.Parameter]] = []
        buffer_slots: list[tuple[torch.nn.Module, str]] = []
        for key in group:
            prefix, name = key.rsplit(".", 1) if "." in key else ("", key)
            module = self._model.get_submodule(prefix) if prefix else self._model
            parameter = module._parameters.get(name)
            if parameter is not None:
                parameter_slots.append((module, name, parameter))
            elif name in module._buffers:
                buffer_slots.append((module, name))
        if parameter_slots:
            for module, name, parameter in parameter_slots:
                if torch._has_compatible_shallow_copy_type(parameter, tensor):
                    parameter.data = tensor
                else:
                    module._parameters[name] = torch.nn.Parameter(tensor, requires_grad=parameter.requires_grad)
            for module, name in buffer_slots:
                module._buffers[name] = tensor
        else:
            for module, name in buffer_slots:
                module._buffers[name] = tensor

    def _retie_shared_weights(self) -> None:
        """Re-point the names of a tied weight at one tensor after a device change.

        The no-shadow path pre-moves each tied group once before `nn.Module.to()` handles the remaining tensors, so
        `.to()` sees those parameters already on the target device. The RAM-shadow path similarly moves one copy per
        distinct tensor above. This final bind preserves aliases directly without invoking partial state-dict hooks.
        """
        if not self._alias_groups:
            return
        state_dict = self._model.state_dict()
        for group in dict.fromkeys(self._alias_groups.values()):
            if group in self._specialized_alias_groups:
                continue
            source = state_dict[group[0]]
            if not isinstance(source, _PACKED_TENSOR_TYPES):
                self._bind_alias_group(group, source)
