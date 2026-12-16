"""Cutting an SDNQTensor into row parts keeps it packed, and each part dequantizes to its rows."""

import pytest
import torch

from invokeai.backend.quantization.sdnq.row_ops import chunk_rows
from tests.fixtures.quantized_payloads import fused_sdnq

KINDS = ["int8_sym_channel", "int8_sym_tensor", "int8_asym", "uint4_2d", "uint4_flat", "int5"]


@pytest.mark.parametrize("kind", KINDS)
def test_each_part_is_exactly_its_rows_and_stays_packed(kind: str) -> None:
    fused = fused_sdnq(kind)

    parts = chunk_rows(fused, 3)

    for part, third in zip(parts, fused.get_dequantized_tensor().chunk(3), strict=True):
        assert part.compute_dtype is fused.compute_dtype and part._group_size == fused._group_size
        assert part.quantized_data.dtype == fused.quantized_data.dtype
        assert torch.equal(part.get_dequantized_tensor(), third)
    assert sum(part.quantized_data.numel() for part in parts) == fused.quantized_data.numel()


@pytest.mark.parametrize("kind", KINDS)
def test_svd_correction_follows_the_rows(kind: str) -> None:
    fused = fused_sdnq(kind, svd=True)

    parts = chunk_rows(fused, 3)

    # The correction is a matmul; BLAS need not give a third of the rows bit-identical results.
    for part, third in zip(parts, fused.get_dequantized_tensor().chunk(3), strict=True):
        torch.testing.assert_close(part.get_dequantized_tensor(), third, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_each_part_owns_storage_the_size_of_its_share(kind: str) -> None:
    fused = fused_sdnq(kind, svd=True)

    parts = chunk_rows(fused, 3)

    # `svd_down` is the one tensor the parts share.
    owned = [[t for t in part.storage_tensors() if t is not part._svd_down] for part in parts]
    pointers = [t.untyped_storage().data_ptr() for tensors in owned for t in tensors]
    assert len(set(pointers)) == len(pointers)
    for tensors in owned:
        for t in tensors:
            assert t.untyped_storage().nbytes() == t.nbytes
    assert parts[0]._svd_down is parts[1]._svd_down is fused._svd_down


def test_data_that_does_not_hold_whole_rows_is_refused() -> None:
    fused = fused_sdnq("uint4_flat")
    fused.quantized_data = fused.quantized_data[:-1]

    with pytest.raises(ValueError, match="whole output rows"):
        chunk_rows(fused, 3)
