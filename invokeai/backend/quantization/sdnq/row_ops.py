"""Row operations on SDNQ tensors that keep the weight packed."""

import math
from collections.abc import Sequence

import torch

from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from invokeai.backend.quantization.sdnq.utils import SDNQQuantizationType

# Packed formats, which unpack to output rows however they are stored.
_PACKED_TYPES = (SDNQQuantizationType.UINT4_ASYM, SDNQQuantizationType.INT5_ASYM)


def chunk_rows(value: SDNQTensor, chunks: int) -> tuple[SDNQTensor, ...]:
    """Cut an SDNQTensor into ``chunks`` equal parts along its leading (output) dimension, still packed.

    Each part owns its storage, so dropping the whole releases its memory. Packed data is regrouped by output
    row first: uint4 may be stored flat and int5 as ``(rows * in / 8, 5)``. Scale, zero point and ``svd_up``
    are cut with the rows when they have one entry per row; otherwise (per-tensor scale) they are copied.
    ``svd_down`` is shared. Quantization type, group size and compute dtype are kept. The caller checks that
    the rows divide evenly.
    """
    if value._svd_blocks is not None:
        raise ValueError("Cannot cut an SDNQ tensor that was itself fused from parts")
    rows = value.tensor_shape[0]
    data = value.quantized_data
    trailing = math.prod(data.shape[1:])
    per_row, remainder = divmod(data.numel(), rows)
    if remainder != 0 or per_row % trailing != 0:
        raise ValueError(
            f"SDNQ tensor of shape {tuple(value.tensor_shape)} is stored as {tuple(data.shape)}, "
            "which does not hold whole output rows"
        )

    step = rows // chunks
    by_row = data.reshape(rows, -1)

    def cut(t: torch.Tensor | None, index: int) -> torch.Tensor | None:
        if t is None:
            return None
        if t.dim() > 0 and t.shape[0] == rows:
            t = t[index * step : (index + 1) * step]
        return t.clone()

    return tuple(
        SDNQTensor(
            data=by_row[index * step : (index + 1) * step].reshape(-1, *data.shape[1:]).clone(),
            quantization_type=value._quantization_type,
            tensor_shape=torch.Size((step, *value.tensor_shape[1:])),
            compute_dtype=value.compute_dtype,
            scale=cut(value._scale, index),
            zero_point=cut(value._zero_point, index),
            svd_up=cut(value._svd_up, index),
            svd_down=value._svd_down,
            group_size=value._group_size,
        )
        for index in range(chunks)
    )


def can_cat_rows(parts: Sequence[torch.Tensor]) -> bool:
    """Whether ``cat_rows`` can join ``parts`` without unpacking them. Reads no tensor values."""
    if not parts or not all(isinstance(p, SDNQTensor) and len(p.tensor_shape) == 2 for p in parts):
        return False
    first = parts[0]

    def layout(p: SDNQTensor) -> tuple:
        data = p.quantized_data
        return (
            p._quantization_type,
            p._group_size,
            p.compute_dtype,
            p.tensor_shape[1],
            data.dtype,
            data.shape[1:],
            data.device,
            p._scale.dtype,
            None if p._zero_point is None else p._zero_point.dtype,
        )

    def whole_rows(p: SDNQTensor) -> bool:
        # Other formats decode in their stored shape, where a scale per row needs the rows as a dimension.
        if p._quantization_type not in _PACKED_TYPES:
            return p.quantized_data.shape == p.tensor_shape
        per_row, remainder = divmod(p.quantized_data.numel(), p.tensor_shape[0])
        return remainder == 0 and per_row % math.prod(p.quantized_data.shape[1:]) == 0

    def by_row(tensors: list[torch.Tensor | None]) -> bool:
        # One value per weight can be repeated for every row. Anything else needs an entry per row already.
        shapes = {_row_entries(t, p.tensor_shape[0]) for t, p in zip(tensors, parts, strict=True) if t is not None}
        return None not in shapes and len(shapes) <= 1

    corrected = [p for p in parts if p.has_svd]
    return (
        all(layout(p) == layout(first) and whole_rows(p) and p._svd_blocks is None for p in parts)
        and by_row([p._scale for p in parts])
        and by_row([p._zero_point for p in parts])
        and all(p._svd_up.shape == (p.tensor_shape[0], p._svd_down.shape[0]) for p in corrected)
        and len({(p._svd_up.dtype, p._svd_down.dtype) for p in corrected}) <= 1
    )


def _row_entries(t: torch.Tensor, rows: int) -> tuple[int, ...] | None:
    """Trailing shape of ``t`` once it has one entry per row, or None when it cannot be given one."""
    if t.numel() == 1:
        return (1,)
    if t.shape[0] != rows:
        return None
    return tuple(t.shape[1:]) or (1,)


def _cat_per_row(tensors: list[torch.Tensor], rows: list[int]) -> torch.Tensor:
    return torch.cat(
        [
            t.reshape(1, 1).expand(n, 1) if t.numel() == 1 else t.reshape(n, *(t.shape[1:] or (1,)))
            for t, n in zip(tensors, rows, strict=True)
        ]
    )


def cat_rows_nbytes(parts: Sequence[SDNQTensor]) -> int:
    """Bytes ``cat_rows`` allocates for its result, computed from shapes alone."""
    total = 0
    for p in parts:
        rows = p.tensor_shape[0]
        total += p.quantized_data.nbytes
        for t in (p._scale, p._zero_point):
            if t is not None:
                total += (rows if t.numel() == 1 else t.numel()) * t.element_size()
        if p.has_svd:
            total += p._svd_up.nbytes + p._svd_down.nbytes
    return total


def cat_rows(parts: Sequence[SDNQTensor]) -> SDNQTensor:
    """Join SDNQTensors along their output rows, still packed. The inverse of ``chunk_rows``.

    Each part keeps its own SVD correction (see ``SDNQTensor._svd_blocks``), so the result dequantizes to
    exactly the concatenation of the dequantized parts and holds no more than they did, except that a single
    per-weight scale becomes one per row. The caller checks ``can_cat_rows`` first.
    """
    if not can_cat_rows(parts):
        raise ValueError("These SDNQ tensors cannot be joined without unpacking them")
    first = parts[0]
    rows = [p.tensor_shape[0] for p in parts]
    zero_points = [p._zero_point for p in parts if p._zero_point is not None]
    corrected = [p for p in parts if p.has_svd]
    return SDNQTensor(
        data=torch.cat([p.quantized_data for p in parts]),
        quantization_type=first._quantization_type,
        tensor_shape=torch.Size((sum(rows), first.tensor_shape[1])),
        compute_dtype=first.compute_dtype,
        scale=_cat_per_row([p._scale for p in parts], rows),
        zero_point=_cat_per_row(zero_points, rows) if zero_points else None,
        svd_up=torch.cat([p._svd_up.reshape(-1) for p in corrected]) if corrected else None,
        svd_down=torch.cat([p._svd_down for p in corrected]) if corrected else None,
        group_size=first._group_size,
        svd_blocks=tuple((n, p._svd_down.shape[0] if p.has_svd else 0) for p, n in zip(parts, rows, strict=True))
        if corrected
        else None,
    )
