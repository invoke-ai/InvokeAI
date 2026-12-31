"""Returning weights a holder cast in place to the dtypes the model cache counts them in."""

import torch

from invokeai.backend.util.weight_transfer import copy_weight_to_device

_PLAIN_TENSOR_TYPES = (torch.Tensor, torch.nn.Parameter)


def _shares_storage(tensor: torch.Tensor, other: torch.Tensor) -> bool:
    """Whether `tensor` already holds the memory of `other`.

    A storage keeps its Python object while it lives, so identity is exact; were it not kept, the answer would cost a
    needless re-point, never a missed one. Packed tensor subclasses (GGUF, SDNQ) answer True: their storage says nothing
    about the packed data, and a cast never changes them.
    """
    if type(tensor) not in _PLAIN_TENSOR_TYPES or type(other) not in _PLAIN_TENSOR_TYPES:
        return True
    return tensor.untyped_storage() is other.untyped_storage()


class LossyCastError(RuntimeError):
    """A holder cast a weight to a dtype that cannot represent its counted values, and there is no RAM copy to restore
    them from: casting back would keep the rounding, so the weight cannot be returned to what the cache counted."""


def _float8(*names: str) -> frozenset[torch.dtype]:
    return frozenset(getattr(torch, name) for name in names if hasattr(torch, name))


_WIDER_FLOATS = frozenset({torch.float16, torch.bfloat16, torch.float32, torch.float64})
_LOSSLESS_CASTS: dict[torch.dtype, frozenset[torch.dtype]] = {
    # Every value of the narrower float is a value of the wider one. fp16 and bf16 each cover the other's neither, and
    # the float8 formats fit fp16 and bf16 with their ranges (e8m0 has bf16's exponent, not fp16's).
    torch.float32: frozenset({torch.float64}),
    torch.float16: frozenset({torch.float32, torch.float64}),
    torch.bfloat16: frozenset({torch.float32, torch.float64}),
    **dict.fromkeys(_float8("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz"), _WIDER_FLOATS),
    **dict.fromkeys(_float8("float8_e8m0fnu"), frozenset({torch.bfloat16, torch.float32, torch.float64})),
}


def _is_lossless_cast(counted: torch.dtype, current: torch.dtype) -> bool:
    """Whether a weight cast from `counted` to `current` holds every counted value, so that casting back is exact. A
    table, so that a dtype `torch.promote_types` has no rule for (the float8 formats) cannot raise; a pair it does not
    list is treated as lossy. Non-floating dtypes are never cast by `Module.to(dtype)`: nothing to restore."""
    return counted == current or current in _LOSSLESS_CASTS.get(counted, frozenset())


def cast_back_to_counted_dtype(
    tensor: torch.Tensor, counted_dtype: torch.dtype, ram_copy: torch.Tensor | None
) -> torch.Tensor:
    """`tensor`, a weight a holder cast away from its `counted_dtype`, back in `counted_dtype`.

    A widening cast (`_is_lossless_cast`: fp32 from fp16 or bf16, fp16 or bf16 from float8) is undone exactly by casting
    back. Any other dtype (fp16 to bf16, fp32 to fp16) left rounded weights, and casting those back would keep the
    rounding, so a later run of the model would depend on which dtype ran before it. Such a weight is restored from its
    RAM copy, which holds the counted values, through the bounded transfer (`copy_weight_to_device`: on integrated
    CUDA a direct copy of a mapped copy can turn its pages into private memory). A model without a RAM copy
    (`cpu_state_dict` None) cannot be restored: this raises `LossyCastError`, and the cache drops the model so that its
    next use reloads it from the source. A weight of a non-floating dtype is cast, as `Module.to(dtype)` never changes
    one.
    """
    if not (tensor.dtype.is_floating_point and counted_dtype.is_floating_point):
        return tensor.to(dtype=counted_dtype)
    if _is_lossless_cast(counted_dtype, tensor.dtype):
        return tensor.to(dtype=counted_dtype)
    if ram_copy is None:
        raise LossyCastError(
            f"a weight cast to {tensor.dtype} cannot be restored to {counted_dtype} without a RAM copy"
        )
    return copy_weight_to_device(ram_copy, tensor.device, dtype=counted_dtype, placement=True)


@torch.no_grad()
def return_to_counted_dtypes(
    model: torch.nn.Module,
    counted_dtypes: dict[str, torch.dtype],
    alias_groups: dict[str, tuple[str, ...]],
    cpu_state_dict: dict[str, torch.Tensor] | None,
) -> None:
    """Return every weight of `model` to the memory the cache counts for it: its counted dtype, one tensor for all names
    of a tied weight, and on the CPU the RAM copy in `cpu_state_dict` when there is one.

    `counted_dtypes` maps each state dict key to the dtype the cache counted it in, and `alias_groups` names the keys of
    each tied weight (see `tensor_aliases`). A holder may cast the model it holds (the SD VAE nodes run the VAE in fp32,
    bf16 or fp16), and `Module.to(dtype)` gives each `Parameter` its own cast copy. The cache's moves and the multi-GPU
    adoption of another device's RAM copy re-point weights with `load_state_dict(assign=True)`, which gives each name of
    a tied weight its own `Parameter` over the one tensor, so a cast unties it. A cast back to the counted dtype leaves
    it untied, and leaves a CPU weight beside its RAM copy: the dtype alone does not show a weight is back, so every
    name of a tied weight and every CPU weight with a RAM copy is checked against the tensor it should hold.

    The tensors are re-pointed through `Parameter.data` and `Module._buffers`, never `load_state_dict(assign=True)`:
    assignment goes through `register_parameter`, which a construction on another thread
    (`accelerate.init_empty_weights` patches it process-wide) would route to the meta device, and this runs without
    MODEL_LOAD_LOCK. Parameter objects stay as they are, and one weight at a time holds both dtypes. Every weight keeps
    its device, except that the names of a tied weight found on different devices all get the tensor of the first name
    visited, on its device; the cache moves a group as a unit, so that takes a group someone else split. Packed tensors
    (GGUF, SDNQ) refuse a dtype change, so a cast never changed theirs and nothing here re-points them.

    Raises `LossyCastError` for a weight (on the CPU too) a holder cast narrower with no RAM copy to restore it from;
    the cache then drops the model (`ModelCache._restore_counted_dtypes`).
    """
    # The tensor all names of a tied weight hold after the restore, keyed by the group's first key.
    group_tensors: dict[str, torch.Tensor] = {}
    # A module registered under two names is visited under both, as `state_dict()` lists it under both.
    for module_name, module in model.named_modules(remove_duplicate=False):
        prefix = f"{module_name}." if module_name else ""
        for slots in (module._parameters, module._buffers):
            for name, tensor in slots.items():
                key = prefix + name
                counted_dtype = counted_dtypes.get(key)
                # Keys outside the state dict (non-persistent buffers) are not counted.
                if tensor is None or counted_dtype is None:
                    continue
                group = alias_groups.get(key)
                new = group_tensors.get(group[0]) if group is not None else None
                if new is None:
                    if tensor.device.type == "cpu" and cpu_state_dict is not None:
                        new = cpu_state_dict[key]
                    elif tensor.dtype != counted_dtype:
                        new = cast_back_to_counted_dtype(
                            tensor, counted_dtype, cpu_state_dict[key] if cpu_state_dict else None
                        )
                    elif group is not None:
                        new = tensor.detach()
                    else:
                        continue
                    if group is not None:
                        group_tensors[group[0]] = new
                if tensor.dtype == new.dtype and _shares_storage(tensor, new):
                    continue
                if isinstance(tensor, torch.nn.Parameter):
                    tensor.data = new
                else:
                    slots[name] = new
