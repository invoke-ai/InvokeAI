"""Row operations on SDNQ tensors that keep the weight packed."""

import math

import torch

from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor


def chunk_rows(value: SDNQTensor, chunks: int) -> tuple[SDNQTensor, ...]:
    """Cut an SDNQTensor into ``chunks`` equal parts along its leading (output) dimension, still packed.

    Each part owns its storage, so dropping the whole releases its memory. Packed data is regrouped by output
    row first: uint4 may be stored flat and int5 as ``(rows * in / 8, 5)``. Scale, zero point and ``svd_up``
    are cut with the rows when they have one entry per row; otherwise (per-tensor scale) they are copied.
    ``svd_down`` is shared. Quantization type, group size and compute dtype are kept. The caller checks that
    the rows divide evenly.
    """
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
