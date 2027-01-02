"""Small checks shared by the published-quantization dense decoders."""

from typing import Any, Iterator

import torch

from invokeai.backend.quantization.fp8_scaled import is_castable_float

FINITE_CHECK_MAX_ELEMENTS = 1 << 20
FINITE_CHECK_FLOAT8_MAX_ELEMENTS = 1 << 13
FINITE_CHECK_COPY_BYTES = 1 << 16
FINITE_CHECK_SCRATCH_BYTES = FINITE_CHECK_COPY_BYTES + 64


def tensor_view_key(tensor: torch.Tensor) -> tuple[Any, ...]:
    """Identify an exact tensor view so aliases can share one load-time decode."""
    if tensor.is_meta:
        return ("meta", id(tensor))
    return (
        tensor.device.type,
        tensor.device.index,
        tensor.untyped_storage().data_ptr(),
        tensor.storage_offset(),
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
    )


def finite_check_scratch_bytes(shape: torch.Size | tuple[int, ...]) -> int:
    """Bound scratch for a bounded amin/max check, including the FP8-to-FP32 fallback."""
    elements = 1
    for dimension in shape:
        elements *= dimension
    return FINITE_CHECK_SCRATCH_BYTES if elements else 0


def _in_memory_order(weight: torch.Tensor) -> torch.Tensor:
    """A view of the weight with its dimensions permuted into memory order (largest stride first).

    Min and max do not depend on element order. A weight that is contiguous under some order of its dimensions
    (a transpose, say) is then read without a copy, and the slabs of any other layout are row-major, so neither
    a slab copy nor ``aminmax`` goes through torch's transposed copy and its block buffer.
    """
    if weight.is_contiguous():
        return weight
    return weight.permute(sorted(range(weight.dim()), key=weight.stride, reverse=True))


def _finite_check_slabs(weight: torch.Tensor, max_elements: int) -> Iterator[torch.Tensor]:
    """Yield bounded views without flattening a possibly non-contiguous tensor."""
    if weight.is_contiguous():
        yield from weight.view(-1).split(max_elements)
        return
    if weight.numel() <= max_elements:
        yield weight
        return

    dimension = max(range(weight.dim()), key=lambda index: weight.shape[index])
    other_elements = weight.numel() // weight.shape[dimension]
    elements_per_slab = max(1, max_elements // other_elements)
    for start in range(0, weight.shape[dimension], elements_per_slab):
        length = min(elements_per_slab, weight.shape[dimension] - start)
        yield from _finite_check_slabs(weight.narrow(dimension, start, length), max_elements)


def cast_dense_aliases(
    state_dict: dict[str, Any], dtype: torch.dtype, aliases: dict[str, str], *, skip_keys: set[str] | None = None
) -> None:
    """Cast aliased weight paths once, following state-dict order, and restore their shared tensor identity."""
    weight_aliases = {
        f"{path}.weight": f"{representative}.weight"
        for path, representative in aliases.items()
        if path != representative
    }
    skipped = skip_keys or set()
    alias_keys = set(weight_aliases)
    for key, tensor in state_dict.items():
        if key in skipped or key in alias_keys:
            continue
        if is_castable_float(tensor):
            state_dict[key] = tensor.to(dtype)
    for alias, representative in weight_aliases.items():
        if (
            alias not in skipped
            and representative not in skipped
            and alias in state_dict
            and representative in state_dict
        ):
            state_dict[alias] = state_dict[representative]


def require_finite_dense_weight(
    weight: Any, *, architecture: str, path: str, source: str, dtype: torch.dtype, error_message: str | None = None
) -> None:
    """Reject non-finite decoded values with reduction scratch bounded independently of weight size."""
    if not isinstance(weight, torch.Tensor) or weight.is_meta:
        raise ValueError(f"{architecture} {source} layer '{path}' cannot be validated as a dense {dtype} weight.")
    if weight.numel() == 0:
        return
    if weight.dtype is torch.bool:
        return
    weight = _in_memory_order(weight)
    max_elements = (
        FINITE_CHECK_MAX_ELEMENTS
        if weight.is_contiguous()
        else min(FINITE_CHECK_MAX_ELEMENTS, FINITE_CHECK_COPY_BYTES // weight.element_size())
    )
    if weight.dtype.is_floating_point and weight.element_size() == 1:
        # aminmax has no float8 CPU kernel. Convert only a small view, not the whole decoded weight.
        max_elements = min(max_elements, FINITE_CHECK_FLOAT8_MAX_ELEMENTS)
    for slab in _finite_check_slabs(weight, max_elements):
        if weight.dtype.is_floating_point and weight.element_size() == 1:
            slab = slab.to(torch.float32)
        elif not slab.is_contiguous():
            slab = slab.contiguous()
        minimum, maximum = torch.aminmax(slab)
        if not (torch.isfinite(minimum) & torch.isfinite(maximum)).item():
            if error_message is None:
                error_message = (
                    f"{architecture} {source} layer '{path}' does not decode to finite dense values in the requested "
                    f"dtype {dtype}. Dense storage is unsafe."
                )
            raise ValueError(error_message)
